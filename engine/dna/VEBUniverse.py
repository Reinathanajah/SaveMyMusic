from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import zlib

import numpy as np
from pydantic import Field

from engine.dna.BitstringCodec import (
    MASK_ALL,
    MASK_BASIS2,
    MASK_BASIS3,
    computeInternalNorm,
    maskedHammingDistance,
)
from engine.dna.CSRIndex import (
    CSRHotIndex,
    buildCsrIndex,
    csrCachePathForDigest,
    loadCsrCache,
    saveCsrCache,
)
from engine.dna.Schema import BarFootprintNode
from engine.dna.VEBTree import SparseVEBTree, packNodeBlob, unpackNodeBlob
from engine.Schema import CamelModel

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


class DNAUniverseStore:
    """Invariant, pre-compiled hot local blackbox store for Stage 3++ Music DNA (3pp.v1 + CSR-IVF)."""

    def __init__(self, dbPath: str | Path) -> None:
        self.dbPath = Path(dbPath)
        self.dbPath.parent.mkdir(parents=True, exist_ok=True)
        if not self.dbPath.exists() or self.dbPath.stat().st_size == 0:
            with self._connect() as conn:
                conn.executescript(_UNIVERSE_SCHEMA_SQL)
        self._csrIndex: CSRHotIndex | None = None
        self._loaded: bool = False
        self._loadedKey: tuple[int, int, int, int, str] | None = None
        self._verifiedKey: tuple[int, int, int, int, str] | None = None

    def _fileSig(self) -> tuple[int, int, int, int]:
        st = self.dbPath.stat() if self.dbPath.exists() else None
        walPath = Path(f"{self.dbPath}-wal")
        wst = walPath.stat() if walPath.exists() else None
        return (
            st.st_mtime_ns if st else 0,
            st.st_size if st else 0,
            wst.st_mtime_ns if wst else 0,
            wst.st_size if wst else 0,
        )

    @contextmanager
    def _connectRead(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.dbPath))
        try:
            yield conn
        finally:
            conn.close()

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
        styleNames: list[str] = []
        eraNames: list[str] = []
        styleToPos: dict[str, int] = {}
        rawVecs = np.empty((len(nodesWithHints), 48), dtype=np.float32)
        nodeIdsArr = np.arange(1, len(nodesWithHints) + 1, dtype=np.int32)
        styleIdxArr = np.empty(len(nodesWithHints), dtype=np.uint16)
        mortonArr = np.empty(len(nodesWithHints), dtype=np.uint32)
        u64Arr = np.empty(len(nodesWithHints), dtype=np.uint64)
        famArr = np.empty(len(nodesWithHints), dtype=np.uint8)
        measArr = np.empty(len(nodesWithHints), dtype=np.uint16)
        cntArr = np.empty(len(nodesWithHints), dtype=np.uint16)

        with self._connect() as conn:
            conn.execute("DELETE FROM compiled_bar_nodes;")
            conn.execute("DELETE FROM style_catalog;")
            conn.execute("DELETE FROM universe_manifest;")
            conn.execute("DELETE FROM sqlite_sequence WHERE name = 'compiled_bar_nodes';")
            styleToId: dict[str, int] = {}
            for idx, (label, (era, summary)) in enumerate(sorted(styleCatalog.items()), start=1):
                styleToId[label] = idx
                styleToPos[label] = len(styleNames)
                styleNames.append(label)
                eraNames.append(era)
                conn.execute(
                    "INSERT INTO style_catalog (style_id, style_label, era_group, idiom_summary) VALUES (?, ?, ?, ?);",
                    (idx, label, era, summary),
                )
            rowsToInsert = []
            for rowI, (node, hint) in enumerate(nodesWithHints):
                lbl = node.styleLabel
                if lbl not in styleToId:
                    newId = len(styleToId) + 1
                    styleToId[lbl] = newId
                    styleToPos[lbl] = len(styleNames)
                    styleNames.append(lbl)
                    eraNames.append("custom")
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
                rawVecs[rowI] = node.planarVector48()
                styleIdxArr[rowI] = styleToPos[lbl]
                mortonArr[rowI] = node.mortonU24
                u64Arr[rowI] = node.bitstringU64
                famArr[rowI] = famIdx
                measArr[rowI] = min(65535, max(1, int(node.measureNumber)))
                cntArr[rowI] = min(65535, max(0, int(node.noteCount)))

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
        self._loadedKey = None
        self._verifiedKey = None
        self._csrIndex = None
        if nodesWithHints:
            csrIdx = buildCsrIndex(
                digest=digest, styleNames=styleNames, eraNames=eraNames,
                rawVec48=rawVecs, nodeIds=nodeIdsArr, styleIdx=styleIdxArr,
                mortonU24=mortonArr, bitstringU64=u64Arr, instFamily=famArr,
                measureNumber=measArr, noteCount=cntArr,
            )
            saveCsrCache(csrIdx, csrCachePathForDigest(digest))
        return UniverseManifest(
            schemaVersion=BLACKBOX_SCHEMA_VERSION, compiledAtUtc=compiledAt,
            presetName=presetName, codecProfile=codecProfile, totalNodes=len(nodesWithHints),
            blackboxMode=True, styleCounts=styleCounts, sha256Digest=digest,
        )

    def readManifest(self) -> UniverseManifest | None:
        with self._connectRead() as conn:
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
        """Recompute SHA-256 over all compiled binary nodes and verify against manifest (cached per file sig)."""
        manifest = self.readManifest()
        if manifest is None:
            return False
        curKey = (*self._fileSig(), manifest.sha256Digest)
        if self._verifiedKey == curKey:
            return True
        hasher = hashlib.sha256()
        count = 0
        with self._connectRead() as conn:
            rows = conn.execute(
                "SELECT morton_u24, b1_bits_u24, b2_bits_u20, b3_bits_u20, style_id, instrument_family, packed_blob FROM compiled_bar_nodes ORDER BY node_id ASC;"
            ).fetchall()
            for r in rows:
                hasher.update(struct.pack("<IIIIII", r[0], r[1], r[2], r[3], r[4], r[5]))
                hasher.update(bytes(r[6]))
                count += 1
        ok = count == manifest.totalNodes and hasher.hexdigest() == manifest.sha256Digest
        if ok:
            self._verifiedKey = curKey
        return ok

    def _buildCsrFromSqlite(self, manifest: UniverseManifest) -> CSRHotIndex:
        with self._connectRead() as conn:
            catRows = conn.execute("SELECT style_id, style_label, era_group FROM style_catalog ORDER BY style_id ASC;").fetchall()
            rows = conn.execute(
                "SELECT node_id, style_id, morton_u24, b1_bits_u24, b2_bits_u20, b3_bits_u20, instrument_family, measure_number, note_count, packed_blob FROM compiled_bar_nodes ORDER BY node_id ASC;"
            ).fetchall()
        styleNames = [str(r[1]) for r in catRows]
        eraNames = [str(r[2]) for r in catRows]
        sidToPos = {int(r[0]): pos for pos, r in enumerate(catRows)}
        n = len(rows)
        if n == 0:
            return buildCsrIndex(
                manifest.sha256Digest, styleNames, eraNames,
                np.empty((0, 48), dtype=np.float32), np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint8),
                np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.uint16),
            )
        rawBuf = b"".join(zlib.decompress(r[9]) for r in rows)
        rawVec48 = np.frombuffer(rawBuf, dtype="<f4").reshape(n, 75)[:, :48]
        nodeIds = np.fromiter((int(r[0]) for r in rows), dtype=np.int32, count=n)
        styleIdx = np.fromiter((sidToPos[int(r[1])] for r in rows), dtype=np.uint16, count=n)
        morton = np.fromiter((int(r[2]) for r in rows), dtype=np.uint32, count=n)
        u64 = np.fromiter((_joinU64(int(r[3]), int(r[4]), int(r[5])) for r in rows), dtype=np.uint64, count=n)
        fam = np.fromiter((int(r[6]) for r in rows), dtype=np.uint8, count=n)
        meas = np.fromiter((min(65535, max(1, int(r[7]))) for r in rows), dtype=np.uint16, count=n)
        cnt = np.fromiter((min(65535, max(0, int(r[8]))) for r in rows), dtype=np.uint16, count=n)
        csrIdx = buildCsrIndex(
            manifest.sha256Digest, styleNames, eraNames,
            rawVec48, nodeIds, styleIdx, morton, u64, fam, meas, cnt,
        )
        saveCsrCache(csrIdx, csrCachePathForDigest(manifest.sha256Digest))
        return csrIdx

    def loadHotIndex(self) -> int:
        """Load compiled binary blackbox into RAM as a compact float16 CSR-IVF index (<8 ms cached)."""
        manifest = self.readManifest()
        if manifest is None:
            self._csrIndex, self._loaded, self._loadedKey = None, True, None
            return 0
        curKey = (*self._fileSig(), manifest.sha256Digest)
        if self._loaded and self._csrIndex is not None and self._loadedKey == curKey:
            return self._csrIndex.nNodes
        cached = loadCsrCache(csrCachePathForDigest(manifest.sha256Digest), manifest.sha256Digest, manifest.totalNodes)
        self._csrIndex = cached if cached is not None else self._buildCsrFromSqlite(manifest)
        self._loaded = True
        self._loadedKey = curKey
        return self._csrIndex.nNodes

    def _fetchHintsAndBlobs(self, nodeIds: list[int]) -> dict[int, tuple[str, bytes]]:
        if not nodeIds:
            return {}
        uniq = sorted(set(int(nid) for nid in nodeIds))
        placeholders = ",".join("?" for _ in uniq)
        with self._connectRead() as conn:
            rows = conn.execute(
                f"SELECT node_id, exemplar_hint, packed_blob FROM compiled_bar_nodes WHERE node_id IN ({placeholders});",
                uniq,
            ).fetchall()
        return {int(r[0]): (str(r[1]), bytes(r[2])) for r in rows}

    def _fetchHintsOnly(self, nodeIds: list[int]) -> dict[int, str]:
        if not nodeIds:
            return {}
        uniq = sorted(set(int(nid) for nid in nodeIds))
        placeholders = ",".join("?" for _ in uniq)
        with self._connectRead() as conn:
            rows = conn.execute(
                f"SELECT node_id, exemplar_hint FROM compiled_bar_nodes WHERE node_id IN ({placeholders});",
                uniq,
            ).fetchall()
        return {int(r[0]): str(r[1]) for r in rows}

    def queryBatchForSolver(
        self,
        nodes: list[BarFootprintNode],
        basisMask: int = MASK_ALL,
        similarityTau: float = 0.22,
        nprobe: int = 16,
        topK: int | None = None,
    ) -> tuple[np.ndarray, tuple[str, ...], list[tuple[int, str, int, float, float, str] | None]]:
        """Vectorized single-GEMM symbolic batch query (wComplex=0.0) for solveSongDna."""
        if not self._loaded:
            self.loadHotIndex()
        idx = self._csrIndex
        if idx is None or idx.nNodes == 0 or not nodes:
            return np.zeros((len(nodes), 0), dtype=np.float64), (), [None] * len(nodes)
        qRaw48 = np.stack([n.planarVector48() for n in nodes], axis=0).astype(np.float32, copy=False)
        qU64 = np.array([int(n.bitstringU64) for n in nodes], dtype=np.uint64)
        perIdiom, top1Csr, top1Norm, top1Ham = idx.queryBatchPerIdiom(
            qRaw48, qU64, basisMask=basisMask, similarityTau=similarityTau, nprobe=nprobe, topK=topK,
        )
        validIds = [int(idx.nodeIds[c]) for c in top1Csr.tolist() if c >= 0]
        hintMap = self._fetchHintsOnly(validIds)
        top1Meta: list[tuple[int, str, int, float, float, str] | None] = []
        for b, c in enumerate(top1Csr.tolist()):
            if c < 0:
                top1Meta.append(None)
                continue
            nid = int(idx.nodeIds[c])
            stLbl = idx.styleNames[int(idx.styleIdx[c])]
            top1Meta.append((nid, stLbl, int(idx.bitstringU64[c]), float(top1Norm[b]), float(top1Ham[b]), hintMap.get(nid, "")))
        return perIdiom, idx.styleNames, top1Meta

    def queryMaskedUniverse(
        self,
        queryNode: BarFootprintNode,
        basisMask: int = MASK_ALL,
        topK: int = 8,
        vebKeyRadius: int = 32,
        wSym: float = 0.65,
        wComplex: float = 0.35,
    ) -> list[UniverseQueryHit]:
        """Masked Joint Universe Lookup via CSR-IVF float16 single-GEMM + lazy top-K hydration."""
        if not self._loaded:
            self.loadHotIndex()
        idx = self._csrIndex
        if idx is None or idx.nNodes == 0:
            return []
        effWComplex = wComplex if (basisMask & (MASK_BASIS2 | MASK_BASIS3)) else 0.0
        kWanted = max(1, int(topK))
        shortlistK = kWanted if effWComplex <= 0.0 else min(idx.nNodes, max(kWanted * 8, vebKeyRadius * 2))
        qRaw48 = queryNode.planarVector48()[None, :]
        qU64 = np.array([int(queryNode.bitstringU64)], dtype=np.uint64)
        csrIdxs, symNorms, hams = idx.queryBatchTopK(qRaw48, qU64, basisMask=basisMask, topK=shortlistK)
        candPos = csrIdxs[0].tolist()
        candNodeIds = [int(idx.nodeIds[c]) for c in candPos]
        blobMap = self._fetchHintsAndBlobs(candNodeIds)

        hits: list[UniverseQueryHit] = []
        for rank, c in enumerate(candPos):
            nid = int(idx.nodeIds[c])
            hint, blob = blobMap[nid]
            stPos = int(idx.styleIdx[c])
            stLbl, eraGrp = idx.styleNames[stPos], idx.eraNames[stPos]
            morton = int(idx.mortonU24[c])
            u64Val = int(idx.bitstringU64[c])
            node = unpackNodeBlob(
                blob=blob, styleLabel=stLbl, measureNumber=int(idx.measureNumber[c]),
                noteCount=int(idx.noteCount[c]), mortonU24=morton,
                bitstringU64=u64Val, instrumentFamily=int(idx.instFamily[c]),
            )
            normVal = (
                float(symNorms[0, rank])
                if effWComplex <= 0.0
                else computeInternalNorm(queryNode, node, basisMask=basisMask, wSym=wSym, wComplex=wComplex)
            )
            hamVal = float(hams[0, rank]) if effWComplex <= 0.0 else maskedHammingDistance(int(queryNode.bitstringU64), u64Val, basisMask)
            hits.append(
                UniverseQueryHit(
                    nodeId=nid, styleLabel=stLbl, eraGroup=eraGrp, mortonU24=morton,
                    bitstringU64=u64Val, maskedHamming=hamVal, internalNorm=normVal,
                    exemplarHint=hint, node=node,
                )
            )
        if effWComplex > 0.0:
            hits.sort(key=lambda h: (h.internalNorm, h.maskedHamming, h.nodeId))
        return hits[:kWanted]


__all__ = [
    "BLACKBOX_SCHEMA_VERSION",
    "DNAUniverseStore",
    "SparseVEBTree",
    "UniverseManifest",
    "UniverseQueryHit",
    "packNodeBlob",
    "unpackNodeBlob",
]
