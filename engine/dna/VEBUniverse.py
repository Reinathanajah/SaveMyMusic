from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import sqlite3
import struct
from pathlib import Path

import numpy as np
from pydantic import Field
from engine.Schema import CamelModel

from engine.dna.BitstringCodec import MASK_ALL, computeInternalNorm, maskedHammingDistance
from engine.dna.Schema import BarFootprintNode
from engine.dna.VEBTree import SparseVEBTree, packNodeBlob, unpackNodeBlob

BLACKBOX_SCHEMA_VERSION = "3pp.v1"

_UNIVERSE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS universe_manifest (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    schema_version TEXT NOT NULL,
    compiled_at_utc TEXT NOT NULL,
    preset_name TEXT NOT NULL,
    codec_profile TEXT NOT NULL,
    total_nodes INTEGER NOT NULL,
    blackbox_mode INTEGER NOT NULL DEFAULT 1,
    style_counts_json TEXT NOT NULL,
    sha256_digest TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS style_catalog (
    style_id INTEGER PRIMARY KEY,
    style_label TEXT NOT NULL UNIQUE,
    era_group TEXT NOT NULL,
    idiom_summary TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS compiled_bar_nodes (
    node_id INTEGER PRIMARY KEY AUTOINCREMENT,
    morton_u24 INTEGER NOT NULL,
    b1_bits_u24 INTEGER NOT NULL,
    b2_bits_u20 INTEGER NOT NULL,
    b3_bits_u20 INTEGER NOT NULL,
    style_id INTEGER NOT NULL,
    instrument_family INTEGER NOT NULL,
    measure_number INTEGER NOT NULL,
    note_count INTEGER NOT NULL,
    exemplar_hint TEXT NOT NULL,
    packed_blob BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_bar_nodes_morton ON compiled_bar_nodes(morton_u24);
CREATE INDEX IF NOT EXISTS idx_bar_nodes_style ON compiled_bar_nodes(style_id);
CREATE INDEX IF NOT EXISTS idx_bar_nodes_b1 ON compiled_bar_nodes(b1_bits_u24);
"""

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class UniverseManifest(CamelModel):
    schemaVersion: str = BLACKBOX_SCHEMA_VERSION
    compiledAtUtc: str
    presetName: str
    codecProfile: str
    totalNodes: int = Field(ge=0)
    blackboxMode: bool = True
    styleCounts: dict[str, int] = Field(default_factory=dict)
    sha256Digest: str


class UniverseQueryHit(CamelModel):
    nodeId: int
    styleLabel: str
    eraGroup: str
    mortonU24: int
    bitstringU64: int
    maskedHamming: float = Field(ge=0.0, le=1.0)
    internalNorm: float = Field(ge=0.0, le=1.0)
    exemplarHint: str
    node: BarFootprintNode


def _splitU64(u64: int) -> tuple[int, int, int]:
    return (u64 >> 40) & ((1 << 24) - 1), (u64 >> 20) & ((1 << 20) - 1), u64 & ((1 << 20) - 1)


def _joinU64(b1: int, b2: int, b3: int) -> int:
    return ((b1 & ((1 << 24) - 1)) << 40) | ((b2 & ((1 << 20) - 1)) << 20) | (b3 & ((1 << 20) - 1))


class _HotEntry:
    __slots__ = (
        "nodeId", "styleLabel", "eraGroup", "mortonU24", "bitstringU64",
        "exemplarHint", "_instrumentFamily", "_measureNumber", "_noteCount", "_packedBlob", "_node",
    )

    def __init__(
        self,
        nodeId: int, styleLabel: str, eraGroup: str, mortonU24: int,
        bitstringU64: int, exemplarHint: str, node: BarFootprintNode | None = None,
        *, instrumentFamily: int = 0, measureNumber: int = 1, noteCount: int = 0, packedBlob: bytes = b"",
    ) -> None:
        self.nodeId = nodeId
        self.styleLabel = styleLabel
        self.eraGroup = eraGroup
        self.mortonU24 = mortonU24
        self.bitstringU64 = bitstringU64
        self.exemplarHint = exemplarHint
        self._instrumentFamily = instrumentFamily
        self._measureNumber = measureNumber
        self._noteCount = noteCount
        self._packedBlob = packedBlob
        self._node = node

    @property
    def node(self) -> BarFootprintNode:
        if self._node is None:
            self._node = unpackNodeBlob(
                blob=self._packedBlob, styleLabel=self.styleLabel, measureNumber=self._measureNumber,
                noteCount=self._noteCount, mortonU24=self.mortonU24,
                bitstringU64=self.bitstringU64, instrumentFamily=self._instrumentFamily,
            )
        return self._node


class DNAUniverseStore:
    """Invariant, pre-compiled hot local blackbox store for Stage 3++ Music DNA."""

    def __init__(self, dbPath: str | Path) -> None:
        self.dbPath = Path(dbPath)
        self.dbPath.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_UNIVERSE_SCHEMA_SQL)
        self._veb: SparseVEBTree | None = None
        self._mortonBuckets: dict[int, list[_HotEntry]] = {}
        self._entries: list[_HotEntry] = []
        self._u64Arr: np.ndarray = np.empty(0, dtype=np.uint64)
        self._loaded: bool = False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.dbPath))
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def writeCompiledUniverse(
        self,
        nodesWithHints: list[tuple[BarFootprintNode, str]],
        styleCatalog: dict[str, tuple[str, str]],
        presetName: str,
        codecProfile: str,
    ) -> UniverseManifest:
        """Atomically replace the blackbox store with freshly compiled bar footprints."""
        hasher = hashlib.sha256()
        styleCounts: dict[str, int] = {}
        with self._connect() as conn:
            conn.execute("DELETE FROM compiled_bar_nodes;")
            conn.execute("DELETE FROM style_catalog;")
            conn.execute("DELETE FROM universe_manifest;")
            styleToId: dict[str, int] = {}
            for idx, (label, (era, summary)) in enumerate(sorted(styleCatalog.items()), start=1):
                styleToId[label] = idx
                conn.execute(
                    "INSERT INTO style_catalog (style_id, style_label, era_group, idiom_summary) VALUES (?, ?, ?, ?);",
                    (idx, label, era, summary),
                )
            rowsToInsert = []
            for node, hint in nodesWithHints:
                lbl = node.styleLabel
                if lbl not in styleToId:
                    newId = len(styleToId) + 1
                    styleToId[lbl] = newId
                    conn.execute(
                        "INSERT INTO style_catalog (style_id, style_label, era_group, idiom_summary) VALUES (?, ?, ?, ?);",
                        (newId, lbl, "custom", "External compiled reference style"),
                    )
                b1Bits, b2Bits, b3Bits = _splitU64(node.bitstringU64)
                famIdx = int(np.argmax(node.basis3.familyOnehot5))
                blob = packNodeBlob(node)
                hasher.update(struct.pack("<IIIIII", node.mortonU24, b1Bits, b2Bits, b3Bits, styleToId[lbl], famIdx))
                hasher.update(blob)
                styleCounts[lbl] = styleCounts.get(lbl, 0) + 1
                rowsToInsert.append((node.mortonU24, b1Bits, b2Bits, b3Bits, styleToId[lbl], famIdx, node.measureNumber, node.noteCount, hint, blob))

            conn.executemany(
                "INSERT INTO compiled_bar_nodes (morton_u24, b1_bits_u24, b2_bits_u20, b3_bits_u20, style_id, instrument_family, measure_number, note_count, exemplar_hint, packed_blob) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                rowsToInsert,
            )
            compiledAt = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            digest = hasher.hexdigest()
            conn.execute(
                "INSERT INTO universe_manifest (id, schema_version, compiled_at_utc, preset_name, codec_profile, total_nodes, blackbox_mode, style_counts_json, sha256_digest) VALUES (1, ?, ?, ?, ?, ?, 1, ?, ?);",
                (BLACKBOX_SCHEMA_VERSION, compiledAt, presetName, codecProfile, len(rowsToInsert), json.dumps(styleCounts, sort_keys=True), digest),
            )
        self._loaded = False
        return UniverseManifest(
            schemaVersion=BLACKBOX_SCHEMA_VERSION, compiledAtUtc=compiledAt,
            presetName=presetName, codecProfile=codecProfile, totalNodes=len(nodesWithHints),
            blackboxMode=True, styleCounts=styleCounts, sha256Digest=digest,
        )

    def readManifest(self) -> UniverseManifest | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT schema_version, compiled_at_utc, preset_name, codec_profile, total_nodes, blackbox_mode, style_counts_json, sha256_digest FROM universe_manifest WHERE id = 1;"
            ).fetchone()
        if row is None:
            return None
        return UniverseManifest(
            schemaVersion=str(row[0]), compiledAtUtc=str(row[1]), presetName=str(row[2]),
            codecProfile=str(row[3]), totalNodes=int(row[4]), blackboxMode=bool(row[5]),
            styleCounts=json.loads(str(row[6])), sha256Digest=str(row[7]),
        )

    def verifyIntegrity(self) -> bool:
        """Recompute SHA-256 over all compiled binary nodes and verify against manifest."""
        manifest = self.readManifest()
        if manifest is None:
            return False
        hasher = hashlib.sha256()
        count = 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT morton_u24, b1_bits_u24, b2_bits_u20, b3_bits_u20, style_id, instrument_family, packed_blob FROM compiled_bar_nodes ORDER BY node_id ASC;"
            ).fetchall()
            for r in rows:
                hasher.update(struct.pack("<IIIIII", r[0], r[1], r[2], r[3], r[4], r[5]))
                hasher.update(bytes(r[6]))
                count += 1
        return count == manifest.totalNodes and hasher.hexdigest() == manifest.sha256Digest

    def loadHotIndex(self) -> int:
        """Load compiled binary blackbox into RAM and construct the SparseVEBTree (U = 2^24)."""
        veb = SparseVEBTree(bits=24)
        buckets: dict[int, list[_HotEntry]] = {}
        entries: list[_HotEntry] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT n.node_id, s.style_label, s.era_group, n.morton_u24, n.b1_bits_u24, n.b2_bits_u20, n.b3_bits_u20, n.instrument_family, n.measure_number, n.note_count, n.exemplar_hint, n.packed_blob FROM compiled_bar_nodes n JOIN style_catalog s ON s.style_id = n.style_id ORDER BY n.node_id ASC;"
            ).fetchall()
        for r in rows:
            morton = int(r[3])
            entry = _HotEntry(
                int(r[0]), str(r[1]), str(r[2]), morton, _joinU64(int(r[4]), int(r[5]), int(r[6])), str(r[10]), None,
                instrumentFamily=int(r[7]), measureNumber=int(r[8]), noteCount=int(r[9]), packedBlob=bytes(r[11]),
            )
            entries.append(entry)
            if morton not in buckets:
                buckets[morton] = []
                veb.insert(morton)
            buckets[morton].append(entry)
        self._veb, self._mortonBuckets, self._entries = veb, buckets, entries
        self._u64Arr = np.array([e.bitstringU64 for e in entries], dtype=np.uint64)
        self._loaded = True
        return len(entries)

    def _collectCandidates(
        self, queryNode: BarFootprintNode, basisMask: int, topK: int, vebKeyRadius: int
    ) -> dict[int, _HotEntry]:
        candidateMap: dict[int, _HotEntry] = {}
        if basisMask == MASK_ALL and self._veb is not None:
            for mk in self._veb.kNearestKeys(queryNode.mortonU24, k=max(topK * 2, vebKeyRadius)):
                for ent in self._mortonBuckets.get(mk, ()):
                    candidateMap[ent.nodeId] = ent
        shortlistN = min(len(self._entries), max(topK * 12, vebKeyRadius * 3))
        if len(self._u64Arr) > 0 and basisMask != 0:
            xorBytes = ((self._u64Arr ^ np.uint64(int(queryNode.bitstringU64))) & np.uint64(basisMask)).view(np.uint8).reshape(-1, 8)
            popcounts = _POPCOUNT_LUT[xorBytes].sum(axis=1)
            topIdx = np.argpartition(popcounts, shortlistN - 1)[:shortlistN] if shortlistN < len(popcounts) else np.arange(len(popcounts))
            for idx in topIdx.tolist():
                ent = self._entries[idx]
                candidateMap[ent.nodeId] = ent
        return candidateMap

    def queryMaskedUniverse(
        self,
        queryNode: BarFootprintNode,
        basisMask: int = MASK_ALL,
        topK: int = 8,
        vebKeyRadius: int = 32,
        wSym: float = 0.65,
        wComplex: float = 0.35,
    ) -> list[UniverseQueryHit]:
        """Masked Joint Universe Lookup via SparseVEBTree + masked Hamming + Internal Norm."""
        if not self._loaded:
            self.loadHotIndex()
        if not self._entries:
            return []
        candidateMap = self._collectCandidates(queryNode, basisMask, topK, vebKeyRadius)
        qU64 = int(queryNode.bitstringU64)
        hits = [
            UniverseQueryHit(
                nodeId=ent.nodeId, styleLabel=ent.styleLabel, eraGroup=ent.eraGroup,
                mortonU24=ent.mortonU24, bitstringU64=ent.bitstringU64,
                maskedHamming=maskedHammingDistance(qU64, ent.bitstringU64, basisMask),
                internalNorm=computeInternalNorm(queryNode, ent.node, basisMask=basisMask, wSym=wSym, wComplex=wComplex),
                exemplarHint=ent.exemplarHint, node=ent.node,
            )
            for ent in candidateMap.values()
        ]
        hits.sort(key=lambda h: (h.internalNorm, h.maskedHamming, h.nodeId))
        return hits[: max(1, topK)]
