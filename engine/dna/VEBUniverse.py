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
    _C_BASIS1, _C_BASIS2, _C_BASIS3, _H_BASIS1, _H_BASIS2, _H_BASIS3,
    _SIMHASH_ORIGIN_BIAS, _W_BASIS3,
    MASK_ALL, MASK_BASIS2, MASK_BASIS3, computeInternalNorm, maskedHammingDistance,
)
from engine.dna.CSRIndex import CSRHotIndex, buildCsrIndex, csrCachePathForDigest, loadCsrCache, saveCsrCache
from engine.dna.Schema import BarFootprintNode
from engine.dna.VEBTree import _PACKED_FLOAT_COUNT, _PACKED_STRUCT, packNodeBlob, unpackNodeBlob
from engine.Schema import CamelModel

BLACKBOX_SCHEMA_VERSION = "3pp.v2"
_LEGACY_SCHEMA_VERSION = "3pp.v1"
_SUPPORTED_SCHEMA_VERSIONS = frozenset((_LEGACY_SCHEMA_VERSION, BLACKBOX_SCHEMA_VERSION))
_SQL_IN_CHUNK_SIZE = 500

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
    style_id INTEGER NOT NULL REFERENCES style_catalog(style_id),
    instrument_family INTEGER NOT NULL,
    measure_number INTEGER NOT NULL,
    note_count INTEGER NOT NULL,
    exemplar_hint TEXT NOT NULL,
    packed_blob BLOB NOT NULL
);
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


def _simhashBatch(x: np.ndarray, h: np.ndarray, c: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    centered = (x.astype(np.float64, copy=False) - c) * (w if w is not None else 1.0)
    lifted = np.empty((x.shape[0], x.shape[1] + 1), dtype=np.float64)
    lifted[:, :-1], lifted[:, -1] = centered, _SIMHASH_ORIGIN_BIAS
    shifts = np.arange(h.shape[0], dtype=np.uint64)
    return ((lifted @ h.T >= 0.0).astype(np.uint64) << shifts).sum(axis=1, dtype=np.uint64)


def _extractU64Column(rows: list[tuple], rawVec48: np.ndarray, schemaVersion: str) -> np.ndarray:
    if schemaVersion != BLACKBOX_SCHEMA_VERSION:
        h1 = _simhashBatch(rawVec48[:, :20], _H_BASIS1, _C_BASIS1)
        h2 = _simhashBatch(rawVec48[:, 20:32], _H_BASIS2, _C_BASIS2)
        h3 = _simhashBatch(rawVec48[:, 32:48], _H_BASIS3, _C_BASIS3, _W_BASIS3)
        return (h1 << np.uint64(40)) | (h2 << np.uint64(20)) | h3
    return np.fromiter((_joinU64(int(r[3]), int(r[4]), int(r[5])) for r in rows), dtype=np.uint64, count=len(rows))


def _updateLenBytes(hasher: hashlib._Hash, data: bytes) -> None:
    hasher.update(struct.pack("<I", len(data)))
    hasher.update(data)


def _computeFullDigest(
    schemaVersion: str,
    presetName: str,
    codecProfile: str,
    totalNodes: int,
    blackboxMode: bool,
    styleCountsJson: str,
    catalogRows: list[tuple[int, str, str, str]],
    nodeRows: list[tuple[int, int, int, int, int, int, int, int, int, str, bytes]],
) -> str:
    """Compute tamper-evident SHA-256 over manifest, style_catalog, and ALL compiled_bar_nodes columns."""
    h = hashlib.sha256()
    for s in (schemaVersion, presetName, codecProfile, styleCountsJson):
        _updateLenBytes(h, s.encode("utf-8"))
    h.update(struct.pack("<II", int(totalNodes), 1 if blackboxMode else 0))
    h.update(struct.pack("<I", len(catalogRows)))
    for sid, label, era, summary in catalogRows:
        h.update(struct.pack("<I", int(sid)))
        for s in (label, era, summary):
            _updateLenBytes(h, s.encode("utf-8"))
    h.update(struct.pack("<I", len(nodeRows)))
    for nid, morton, b1, b2, b3, sid, fam, meas, cnt, hint, blob in nodeRows:
        h.update(struct.pack("<IIIIIIIII", int(nid), int(morton), int(b1), int(b2), int(b3), int(sid), int(fam), int(meas), int(cnt)))
        _updateLenBytes(h, hint.encode("utf-8"))
        _updateLenBytes(h, bytes(blob))
    return h.hexdigest()


def _decodeNodeBlobs(rows: list[tuple]) -> np.ndarray:
    """Decompress and strictly validate every packed_blob against VEBTree._PACKED_STRUCT."""
    n = len(rows)
    out = np.empty((n, 48), dtype=np.float32)
    expectedBytes = _PACKED_STRUCT.size
    for idx, r in enumerate(rows):
        nid = int(r[0])
        try:
            raw = zlib.decompress(bytes(r[9]))
        except zlib.error as exc:
            raise ValueError(f"Corrupt zlib packed_blob at node_id={nid}") from exc
        if len(raw) != expectedBytes:
            raise ValueError(f"Invalid packed_blob length at node_id={nid}: expected {expectedBytes}B ({_PACKED_FLOAT_COUNT} floats), got {len(raw)}B")
        vec48 = np.frombuffer(raw, dtype="<f4", count=48)
        if not bool(np.all(np.isfinite(vec48))):
            raise ValueError(f"Non-finite feature vector in packed_blob at node_id={nid}")
        out[idx] = vec48
    return out


class DNAUniverseStore:
    """Invariant, pre-compiled hot local blackbox store for Stage 3++ Music DNA (3pp.v2 + CSR-IVF)."""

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
        return (st.st_mtime_ns if st else 0, st.st_size if st else 0, wst.st_mtime_ns if wst else 0, wst.st_size if wst else 0)

    @contextmanager
    def _connectRead(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.dbPath))
        try:
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.dbPath))
        try:
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _prepareCompiledPayload(
        self,
        nodesWithHints: list[tuple[BarFootprintNode, str]],
        styleCatalog: dict[str, tuple[str, str]],
    ) -> tuple[list[tuple[int, str, str, str]], list[tuple], dict[str, int], list[str], list[str], dict[str, np.ndarray]]:
        presentLabels = sorted({n.styleLabel for n, _ in nodesWithHints})
        catalogRows: list[tuple[int, str, str, str]] = []
        styleToId: dict[str, int] = {}
        styleToPos: dict[str, int] = {}
        styleNames: list[str] = []
        eraNames: list[str] = []
        for idx, lbl in enumerate(presentLabels, start=1):
            era, summary = styleCatalog.get(lbl, ("external", "External compiled reference style"))
            styleToId[lbl] = idx
            styleToPos[lbl] = len(styleNames)
            styleNames.append(lbl)
            eraNames.append(era)
            catalogRows.append((idx, lbl, era, summary))

        n = len(nodesWithHints)
        arrays: dict[str, np.ndarray] = {
            "rawVec48": np.empty((n, 48), dtype=np.float32),
            "nodeIds": np.arange(1, n + 1, dtype=np.int32),
            "styleIdx": np.empty(n, dtype=np.uint16),
            "mortonU24": np.empty(n, dtype=np.uint32),
            "bitstringU64": np.empty(n, dtype=np.uint64),
            "instFamily": np.empty(n, dtype=np.uint8),
            "measureNumber": np.empty(n, dtype=np.uint16),
            "noteCount": np.empty(n, dtype=np.uint16),
        }
        styleCounts: dict[str, int] = {}
        nodeRows: list[tuple[int, int, int, int, int, int, int, int, int, str, bytes]] = []
        for rowI, (node, hint) in enumerate(nodesWithHints):
            vec48 = node.planarVector48()
            if not bool(np.all(np.isfinite(vec48))):
                raise ValueError(f"Non-finite BarFootprintNode planarVector48 at index {rowI}")
            lbl = node.styleLabel
            b1Bits, b2Bits, b3Bits = _splitU64(int(node.bitstringU64))
            famVec = node.basis3.familyOnehot5
            famIdx = int(np.argmax(famVec)) if max(famVec) > 0.0 else 0
            meas = min(65535, max(1, int(node.measureNumber)))
            cnt = min(65535, max(0, int(node.noteCount)))
            blob = packNodeBlob(node)
            styleCounts[lbl] = styleCounts.get(lbl, 0) + 1
            nodeRows.append((rowI + 1, int(node.mortonU24), b1Bits, b2Bits, b3Bits, styleToId[lbl], famIdx, meas, cnt, hint, blob))
            arrays["rawVec48"][rowI] = vec48
            arrays["styleIdx"][rowI] = styleToPos[lbl]
            arrays["mortonU24"][rowI] = int(node.mortonU24)
            arrays["bitstringU64"][rowI] = int(node.bitstringU64)
            arrays["instFamily"][rowI] = famIdx
            arrays["measureNumber"][rowI] = meas
            arrays["noteCount"][rowI] = cnt
        return catalogRows, nodeRows, styleCounts, styleNames, eraNames, arrays

    def writeCompiledUniverse(
        self,
        nodesWithHints: list[tuple[BarFootprintNode, str]],
        styleCatalog: dict[str, tuple[str, str]],
        presetName: str,
        codecProfile: str,
    ) -> UniverseManifest:
        """Atomically replace SQLite blackbox and CSR cache (rolls back DB if cache write fails)."""
        catalogRows, nodeRows, styleCounts, styleNames, eraNames, arrays = self._prepareCompiledPayload(nodesWithHints, styleCatalog)
        compiledAt = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        countsJson = json.dumps(styleCounts, sort_keys=True)
        digest = _computeFullDigest(BLACKBOX_SCHEMA_VERSION, presetName, codecProfile, len(nodeRows), True, countsJson, catalogRows, nodeRows)
        csrIdx = buildCsrIndex(digest=digest, styleNames=styleNames, eraNames=eraNames, **arrays) if nodeRows else None

        with self._connect() as conn:
            conn.execute("DELETE FROM compiled_bar_nodes;")
            conn.execute("DELETE FROM style_catalog;")
            conn.execute("DELETE FROM universe_manifest;")
            conn.execute("DELETE FROM sqlite_sequence WHERE name = 'compiled_bar_nodes';")
            conn.executemany("INSERT INTO style_catalog (style_id, style_label, era_group, idiom_summary) VALUES (?, ?, ?, ?);", catalogRows)
            conn.executemany(
                "INSERT INTO compiled_bar_nodes (node_id, morton_u24, b1_bits_u24, b2_bits_u20, b3_bits_u20, style_id, instrument_family, measure_number, note_count, exemplar_hint, packed_blob) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                nodeRows,
            )
            conn.execute(
                "INSERT INTO universe_manifest (id, schema_version, compiled_at_utc, preset_name, codec_profile, total_nodes, blackbox_mode, style_counts_json, sha256_digest) VALUES (1, ?, ?, ?, ?, ?, 1, ?, ?);",
                (BLACKBOX_SCHEMA_VERSION, compiledAt, presetName, codecProfile, len(nodeRows), countsJson, digest),
            )
            if csrIdx is not None:
                # Write cache BEFORE SQLite commit so any OSError rolls back the DB transaction atomically
                saveCsrCache(csrIdx, csrCachePathForDigest(digest))

        curSig = self._fileSig()
        self._csrIndex = csrIdx
        self._loaded = True
        self._loadedKey = (*curSig, digest) if csrIdx is not None else None
        self._verifiedKey = None
        return UniverseManifest(
            schemaVersion=BLACKBOX_SCHEMA_VERSION, compiledAtUtc=compiledAt,
            presetName=presetName, codecProfile=codecProfile, totalNodes=len(nodeRows),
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

    def _verifyLegacyV1(self, conn: sqlite3.Connection, manifest: UniverseManifest) -> bool:
        catRows = conn.execute("SELECT style_id, style_label FROM style_catalog;").fetchall()
        sidToLabel = {int(r[0]): str(r[1]) for r in catRows}
        rows = conn.execute(
            "SELECT morton_u24, b1_bits_u24, b2_bits_u20, b3_bits_u20, style_id, instrument_family, packed_blob FROM compiled_bar_nodes ORDER BY node_id ASC;"
        ).fetchall()
        h = hashlib.sha256()
        actualCounts: dict[str, int] = {}
        for r in rows:
            lbl = sidToLabel.get(int(r[4]))
            if lbl is None:
                return False
            actualCounts[lbl] = actualCounts.get(lbl, 0) + 1
            h.update(struct.pack("<IIIIII", r[0], r[1], r[2], r[3], r[4], r[5]))
            h.update(bytes(r[6]))
        return len(rows) == manifest.totalNodes and actualCounts == manifest.styleCounts and h.hexdigest() == manifest.sha256Digest

    def _verifyFullV2(self, conn: sqlite3.Connection, manifest: UniverseManifest) -> bool:
        catRows = [(int(r[0]), str(r[1]), str(r[2]), str(r[3])) for r in conn.execute("SELECT style_id, style_label, era_group, idiom_summary FROM style_catalog ORDER BY style_id ASC;").fetchall()]
        nodeRows = [
            (int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5]), int(r[6]), int(r[7]), int(r[8]), str(r[9]), bytes(r[10]))
            for r in conn.execute(
                "SELECT node_id, morton_u24, b1_bits_u24, b2_bits_u20, b3_bits_u20, style_id, instrument_family, measure_number, note_count, exemplar_hint, packed_blob FROM compiled_bar_nodes ORDER BY node_id ASC;"
            ).fetchall()
        ]
        countsJson = json.dumps(manifest.styleCounts, sort_keys=True)
        digest = _computeFullDigest(manifest.schemaVersion, manifest.presetName, manifest.codecProfile, manifest.totalNodes, manifest.blackboxMode, countsJson, catRows, nodeRows)
        return len(nodeRows) == manifest.totalNodes and digest == manifest.sha256Digest

    def verifyIntegrity(self) -> bool:
        """Recompute SHA-256 over manifest, style_catalog, and all node columns (cached per file sig)."""
        manifest = self.readManifest()
        if manifest is None or manifest.schemaVersion not in _SUPPORTED_SCHEMA_VERSIONS or not manifest.blackboxMode:
            return False
        curKey = (*self._fileSig(), manifest.sha256Digest)
        if self._verifiedKey == curKey:
            return True
        with self._connectRead() as conn:
            ok = self._verifyFullV2(conn, manifest) if manifest.schemaVersion == BLACKBOX_SCHEMA_VERSION else self._verifyLegacyV1(conn, manifest)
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
                manifest.sha256Digest, styleNames, eraNames, np.empty((0, 48), dtype=np.float32),
                np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.uint16),
            )
        rawVec48 = _decodeNodeBlobs(rows)
        nodeIds = np.fromiter((int(r[0]) for r in rows), dtype=np.int32, count=n)
        try:
            styleIdx = np.fromiter((sidToPos[int(r[1])] for r in rows), dtype=np.uint16, count=n)
        except KeyError as exc:
            raise ValueError(f"Orphan style_id={exc.args[0]} in compiled_bar_nodes") from exc
        morton = np.fromiter((int(r[2]) for r in rows), dtype=np.uint32, count=n)
        u64 = _extractU64Column(rows, rawVec48, manifest.schemaVersion)
        fam = np.fromiter((int(r[6]) for r in rows), dtype=np.uint8, count=n)
        meas = np.fromiter((min(65535, max(1, int(r[7]))) for r in rows), dtype=np.uint16, count=n)
        cnt = np.fromiter((min(65535, max(0, int(r[8]))) for r in rows), dtype=np.uint16, count=n)
        csrIdx = buildCsrIndex(manifest.sha256Digest, styleNames, eraNames, rawVec48, nodeIds, styleIdx, morton, u64, fam, meas, cnt)
        saveCsrCache(csrIdx, csrCachePathForDigest(manifest.sha256Digest))
        return csrIdx

    def loadHotIndex(self) -> int:
        """Load compiled binary blackbox into RAM as a compact float16 CSR-IVF index (always checks _fileSig)."""
        manifest = self.readManifest()
        if manifest is None:
            self._csrIndex, self._loaded, self._loadedKey = None, False, None
            return 0
        curKey = (*self._fileSig(), manifest.sha256Digest)
        if self._loaded and self._csrIndex is not None and self._loadedKey == curKey:
            return self._csrIndex.nNodes
        cached = loadCsrCache(csrCachePathForDigest(manifest.sha256Digest), manifest.sha256Digest, manifest.totalNodes)
        self._csrIndex = cached if cached is not None else self._buildCsrFromSqlite(manifest)
        self._loaded = True
        self._loadedKey = curKey
        return self._csrIndex.nNodes

    def getHotIndex(self) -> CSRHotIndex | None:
        self.loadHotIndex()
        return self._csrIndex

    def _fetchHintsAndBlobs(self, nodeIds: list[int]) -> dict[int, tuple[str, bytes]]:
        if not nodeIds:
            return {}
        uniq = sorted(set(int(nid) for nid in nodeIds))
        out: dict[int, tuple[str, bytes]] = {}
        with self._connectRead() as conn:
            for start in range(0, len(uniq), _SQL_IN_CHUNK_SIZE):
                chunk = uniq[start : start + _SQL_IN_CHUNK_SIZE]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT node_id, exemplar_hint, packed_blob FROM compiled_bar_nodes WHERE node_id IN ({placeholders});",
                    chunk,
                ).fetchall()
                for r in rows:
                    out[int(r[0])] = (str(r[1]), bytes(r[2]))
        return out

    def _fetchHintsOnly(self, nodeIds: list[int]) -> dict[int, str]:
        if not nodeIds:
            return {}
        uniq = sorted(set(int(nid) for nid in nodeIds))
        out: dict[int, str] = {}
        with self._connectRead() as conn:
            for start in range(0, len(uniq), _SQL_IN_CHUNK_SIZE):
                chunk = uniq[start : start + _SQL_IN_CHUNK_SIZE]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT node_id, exemplar_hint FROM compiled_bar_nodes WHERE node_id IN ({placeholders});",
                    chunk,
                ).fetchall()
                for r in rows:
                    out[int(r[0])] = str(r[1])
        return out

    def queryBatchForSolver(
        self,
        nodes: list[BarFootprintNode],
        basisMask: int = MASK_ALL,
        similarityTau: float = 0.22,
        nprobe: int = 16,
        topK: int | None = None,
        allowedStyles: set[str] | frozenset[str] | None = None,
    ) -> tuple[np.ndarray, tuple[str, ...], list[tuple[int, str, int, float, float, str] | None]]:
        """Vectorized symbolic batch query (wComplex=0.0) for solveSongDna; auto-reloads on disk change."""
        self.loadHotIndex()
        idx = self._csrIndex
        if idx is None or idx.nNodes == 0 or not nodes:
            return np.zeros((len(nodes), 0), dtype=np.float64), (), [None] * len(nodes)
        qRaw48 = np.stack([n.planarVector48() for n in nodes], axis=0).astype(np.float32, copy=False)
        qU64 = np.array([int(n.bitstringU64) for n in nodes], dtype=np.uint64)
        perIdiom, top1Csr, top1Norm, top1Ham = idx.queryBatchPerIdiom(
            qRaw48, qU64, basisMask=basisMask, similarityTau=similarityTau, nprobe=nprobe, topK=topK,
            allowedStyles=allowedStyles,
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
        """Masked Joint Universe Lookup via CSR-IVF + hybrid complex shortlist + lazy top-K hydration."""
        if int(topK) <= 0:
            raise ValueError(f"topK must be positive, got {topK}")
        self.loadHotIndex()
        idx = self._csrIndex
        if idx is None or idx.nNodes == 0:
            return []
        effWComplex = wComplex if (basisMask & (MASK_BASIS2 | MASK_BASIS3)) else 0.0
        kWanted = int(topK)
        if effWComplex <= 0.0:
            shortlistK = min(idx.nNodes, kWanted)
        elif wSym <= 0.0:
            shortlistK = idx.nNodes  # Pure complex query cannot rely on symbolic-only pre-filtering
        else:
            shortlistK = min(idx.nNodes, max(kWanted * 16, vebKeyRadius * 4))

        qRaw48 = queryNode.planarVector48()[None, :]
        qU64 = np.array([int(queryNode.bitstringU64)], dtype=np.uint64)
        effNprobe = int(idx.centroids.shape[0]) if shortlistK >= idx.nNodes else 16
        csrIdxs, symNorms, hams = idx.queryBatchTopK(qRaw48, qU64, basisMask=basisMask, topK=shortlistK, nprobe=effNprobe)
        candPos = csrIdxs[0].tolist()
        blobMap = self._fetchHintsAndBlobs([int(idx.nodeIds[c]) for c in candPos])

        hits: list[UniverseQueryHit] = []
        for rank, c in enumerate(candPos):
            nid = int(idx.nodeIds[c])
            entry = blobMap.get(nid)
            if entry is None:
                continue
            hint, blob = entry
            stPos = int(idx.styleIdx[c])
            stLbl, eraGrp = idx.styleNames[stPos], idx.eraNames[stPos]
            morton, u64Val = int(idx.mortonU24[c]), int(idx.bitstringU64[c])
            node = unpackNodeBlob(
                blob=blob, styleLabel=stLbl, measureNumber=int(idx.measureNumber[c]),
                noteCount=int(idx.noteCount[c]), mortonU24=morton,
                bitstringU64=u64Val, instrumentFamily=int(idx.instFamily[c]),
            )
            normVal = float(symNorms[0, rank]) if effWComplex <= 0.0 else computeInternalNorm(queryNode, node, basisMask=basisMask, wSym=wSym, wComplex=wComplex)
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


__all__ = ["BLACKBOX_SCHEMA_VERSION", "DNAUniverseStore", "UniverseManifest", "UniverseQueryHit", "packNodeBlob", "unpackNodeBlob"]
