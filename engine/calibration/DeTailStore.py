from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import math
import os
import sqlite3
from pathlib import Path

import numpy as np

from engine.calibration.DeTailBasis import (
    _SCHEMA_SQL,
    _SINGLE_DYNAMIC_FALLBACKS,
    _UPSERT_TEMPLATE_SQL,
    MultiDynamicBasis,
    _blendMatchedLayers,
    _buildBasisIndexMaps,
    _codecFallbackOrder,
    _codecWeightCandidates,
    _decodeFloat32Blob,
    _decodeTemplateRow,
    _normalizeInstrumentIds,
    _serializeTemplateRow,
)
from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.Config import CQTConfig
from engine.Schema import DeTailRecord, ResidualBar


def _configureDiskConnection(conn: sqlite3.Connection, readonly: bool) -> None:
    conn.execute("PRAGMA busy_timeout=30000;")
    if readonly:
        conn.execute("PRAGMA query_only=ON;")
        return
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
    except sqlite3.OperationalError as exc:
        if "readonly" not in str(exc).lower():
            raise


class DeTailStore:
    """SQLite storage for MuseScore 4 timbre/de-tail spectral templates and slice residuals."""

    def __init__(self, dbPath: str | Path) -> None:
        self._isMemory = str(dbPath).strip() == ":memory:"
        self.dbPath = Path(dbPath)
        self._memConn: sqlite3.Connection | None = None
        self._hasSustainNormCol = True
        self._hasTailNormCol = True

        if self._isMemory:
            self._memConn = sqlite3.connect(":memory:", timeout=30.0)
            with self._connect() as conn:
                conn.executescript(_SCHEMA_SQL)
            return

        if self.dbPath.exists() and not os.access(self.dbPath, os.W_OK):
            with self._connect(readonly=True) as conn:
                cols = {row[1] for row in conn.execute("PRAGMA table_info(calibration_templates)").fetchall()}
            self._hasSustainNormCol = "sustain_cqt_norm" in cols
            self._hasTailNormCol = "tail_cqt_norm" in cols
            return

        self.dbPath.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            cols = {row[1] for row in conn.execute("PRAGMA table_info(calibration_templates)").fetchall()}
            if "sustain_cqt_norm" not in cols:
                conn.execute("ALTER TABLE calibration_templates ADD COLUMN sustain_cqt_norm REAL NOT NULL DEFAULT 0.0")
            if "tail_cqt_norm" not in cols:
                conn.execute("ALTER TABLE calibration_templates ADD COLUMN tail_cqt_norm REAL NOT NULL DEFAULT 0.0")

    def close(self) -> None:
        if self._memConn is not None:
            self._memConn.close()
            self._memConn = None

    @contextmanager
    def _connect(self, readonly: bool = False) -> Iterator[sqlite3.Connection]:
        if self._isMemory:
            if self._memConn is None:
                raise RuntimeError("In-memory DeTailStore connection is closed.")
            conn = self._memConn
            conn.execute("PRAGMA query_only=ON;" if readonly else "PRAGMA query_only=OFF;")
            closeAfter = False
        else:
            conn = sqlite3.connect(str(self.dbPath), timeout=30.0)
            _configureDiskConnection(conn, readonly)
            closeAfter = True
        try:
            yield conn
            if not readonly and conn.in_transaction:
                conn.commit()
        except Exception:
            if not readonly and conn.in_transaction:
                conn.rollback()
            raise
        finally:
            if closeAfter:
                conn.close()
            else:
                conn.execute("PRAGMA query_only=OFF;")

    def upsertTemplate(
        self, presetName: str, record: DeTailRecord, sustainCqt: np.ndarray, tailCqt: np.ndarray
    ) -> None:
        row = _serializeTemplateRow(presetName, record, sustainCqt, tailCqt)
        with self._connect() as conn:
            conn.execute(_UPSERT_TEMPLATE_SQL, row)

    def upsertMany(
        self, presetName: str, items: list[tuple[DeTailRecord, np.ndarray, np.ndarray]]
    ) -> int:
        rows = [_serializeTemplateRow(presetName, rec, sCqt, tCqt) for rec, sCqt, tCqt in items]
        with self._connect() as conn:
            conn.executemany(_UPSERT_TEMPLATE_SQL, rows)
        return len(rows)

    def countTemplates(
        self, presetName: str, dynamic: str = "mf", instrumentIds: list[str] | None = None
    ) -> int:
        reqInsts = _normalizeInstrumentIds(instrumentIds, presetName)
        query = "SELECT COUNT(*) FROM calibration_templates WHERE preset_name=? AND dynamic=?"
        params: list[object] = [presetName, dynamic]
        if reqInsts is not None:
            query += f" AND instrument_id IN ({','.join('?' for _ in reqInsts)})"
            params.extend(reqInsts)
        with self._connect(readonly=True) as conn:
            row = conn.execute(query, params).fetchone()
        return int(row[0]) if row else 0

    def listInstruments(self, presetName: str, dynamic: str = "mf") -> list[str]:
        with self._connect(readonly=True) as conn:
            rows = conn.execute(
                "SELECT DISTINCT instrument_id FROM calibration_templates WHERE preset_name=? AND dynamic=? ORDER BY instrument_id",
                (presetName, dynamic),
            ).fetchall()
        return [r[0] for r in rows]

    def _queryTemplateRows(
        self, presetName: str, dynamic: str, reqInsts: list[str] | None
    ) -> list[tuple[object, ...]]:
        susExpr = "sustain_cqt_norm" if self._hasSustainNormCol else "0.0"
        tailExpr = "tail_cqt_norm" if self._hasTailNormCol else "0.0"
        query = (
            "SELECT instrument_id, midi_pitch, dynamic, sample_rate, n_cqt_bins, "
            f"spectral_centroid_hz, attack_rms, sustain_rms, {susExpr}, {tailExpr}, tail_decay_sec, "
            "harmonic_ratios_json, sustain_cqt_blob, tail_cqt_blob "
            "FROM calibration_templates WHERE preset_name=? AND dynamic=?"
        )
        params: list[object] = [presetName, dynamic]
        if reqInsts is not None:
            query += f" AND instrument_id IN ({','.join('?' for _ in reqInsts)})"
            params.extend(reqInsts)
        query += " ORDER BY instrument_id, midi_pitch"
        with self._connect(readonly=True) as conn:
            return conn.execute(query, params).fetchall()

    def loadBasisMatrix(
        self, presetName: str, instrumentIds: list[str] | None = None,
        dynamic: str = "mf", cqtCfg: CQTConfig | None = None,
    ) -> tuple[np.ndarray, list[tuple[str, int]], list[DeTailRecord], np.ndarray]:
        """Return (W_sustain [n_bins, K], keys [(inst, midi)], records, W_tail [n_bins, K])."""
        reqInsts = _normalizeInstrumentIds(instrumentIds, presetName)
        rows = self._queryTemplateRows(presetName, dynamic, reqInsts)
        if not rows:
            raise RuntimeError(f"No calibration templates found for preset='{presetName}', dynamic='{dynamic}' in '{self.dbPath}'. Run calibration first.")
        if reqInsts is not None:
            missingInsts = sorted(set(reqInsts) - {str(r[0]) for r in rows})
            if missingInsts:
                raise RuntimeError(f"Partial calibration load for preset='{presetName}', dynamic='{dynamic}': missing instruments {missingInsts}.")

        cfg = cqtCfg if cqtCfg is not None else CQTConfig()
        decoded = [_decodeTemplateRow(presetName, row, int(cfg.nBins), int(cfg.sampleRate)) for row in rows]
        wSustain = np.column_stack([d[0] for d in decoded]).astype(np.float64)
        wTail = np.column_stack([d[1] for d in decoded]).astype(np.float64)
        return wSustain, [d[2] for d in decoded], [d[3] for d in decoded], wTail

    def saveResidualBar(
        self, runId: str, measureNumber: int, startSec: float, endSec: float, cqtResidual: float, confidence: float
    ) -> None:
        cleanRun = runId.strip() if isinstance(runId, str) else ""
        if not cleanRun:
            raise ValueError("runId must be a non-empty string.")
        bar = ResidualBar(
            measureNumber=measureNumber, startSec=startSec, endSec=endSec,
            cqtResidual=cqtResidual, confidence=confidence,
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO slice_residuals (run_id, measure_number, start_sec, end_sec, cqt_residual, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(run_id, measure_number) DO UPDATE SET "
                "start_sec=excluded.start_sec, end_sec=excluded.end_sec, "
                "cqt_residual=excluded.cqt_residual, confidence=excluded.confidence",
                (cleanRun, bar.measureNumber, bar.startSec, bar.endSec, bar.cqtResidual, bar.confidence),
            )

    def loadResidualBars(self, runId: str) -> list[ResidualBar]:
        """Load saved per-measure CQT residual bars for `runId`, ordered by measure number."""
        with self._connect(readonly=True) as conn:
            rows = conn.execute(
                "SELECT measure_number, start_sec, end_sec, cqt_residual, confidence "
                "FROM slice_residuals WHERE run_id=? ORDER BY measure_number",
                (runId,),
            ).fetchall()
        return [
            ResidualBar(measureNumber=int(m), startSec=float(s0), endSec=float(s1), cqtResidual=float(res), confidence=float(conf))
            for m, s0, s1, res, conf in rows
        ]

    def saveCodecWeights(
        self, presetName: str, codecProfile: str, weights: np.ndarray, channels: list[str]
    ) -> None:
        cleanChannels = [c.strip() for c in channels if isinstance(c, str) and c.strip()]
        if not cleanChannels:
            raise ValueError(f"Codec weights channels for ({presetName}, {codecProfile}) must be non-empty.")
        wVec = np.ascontiguousarray(weights, dtype=np.float32)
        if wVec.ndim != 1 or wVec.size == 0 or not np.all(np.isfinite(wVec)):
            raise ValueError(f"Codec weights for ({presetName}, {codecProfile}) must be non-empty finite 1D array.")
        if np.any(wVec < 0.0):
            raise ValueError(f"Codec weights for ({presetName}, {codecProfile}) must be non-negative.")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO codec_weights (preset_name, codec_profile, n_cqt_bins, channels_json, weights_blob) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(preset_name, codec_profile) DO UPDATE SET "
                "n_cqt_bins=excluded.n_cqt_bins, channels_json=excluded.channels_json, weights_blob=excluded.weights_blob",
                (presetName, codecProfile, int(len(wVec)), json.dumps(cleanChannels), sqlite3.Binary(wVec.tobytes())),
            )

    def loadCodecWeights(
        self, presetName: str, codecProfile: str, cqtCfg: CQTConfig | None = None
    ) -> tuple[np.ndarray, list[str]] | None:
        candidates = _codecWeightCandidates(codecProfile)
        row = None
        with self._connect(readonly=True) as conn:
            for cProf in candidates:
                row = conn.execute(
                    "SELECT n_cqt_bins, channels_json, weights_blob FROM codec_weights WHERE preset_name=? AND codec_profile=?",
                    (presetName, cProf),
                ).fetchone()
                if row:
                    break
        if not row:
            return None
        storedBins, channels = int(row[0]), json.loads(row[1])
        weights = _decodeFloat32Blob(row[2], f"codec_weights ({presetName}, {codecProfile})").astype(np.float64)
        expectedBins = int((cqtCfg if cqtCfg is not None else CQTConfig()).nBins)
        if storedBins != expectedBins or len(weights) != expectedBins:
            raise ValueError(f"Codec weights ({presetName}, {codecProfile}) have {len(weights)} CQT bins (stored={storedBins}), expected {expectedBins}. Recalibrate preset.")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError(f"Codec weights ({presetName}, {codecProfile}) contain non-finite or negative values.")
        return weights, channels

    def saveMeta(self, presetName: str, metaKey: str, metaValue: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO calibration_meta (preset_name, meta_key, meta_value) VALUES (?, ?, ?) "
                "ON CONFLICT(preset_name, meta_key) DO UPDATE SET meta_value=excluded.meta_value",
                (presetName, metaKey, str(metaValue)),
            )

    def loadMeta(self, presetName: str, metaKey: str, default: str | None = None) -> str | None:
        with self._connect(readonly=True) as conn:
            row = conn.execute(
                "SELECT meta_value FROM calibration_meta WHERE preset_name=? AND meta_key=?",
                (presetName, metaKey),
            ).fetchone()
        return str(row[0]) if row else default

    def loadSynTuningBins(self, presetName: str) -> float:
        raw = self.loadMeta(presetName, "syn_tuning_bins")
        if raw is None:
            return 0.0
        try:
            val = float(raw)
            return val if math.isfinite(val) else 0.0
        except ValueError:
            return 0.0

    def _hasTemplatesFor(self, presetName: str, dynamic: str, reqInsts: list[str] | None) -> bool:
        if reqInsts is None:
            return self.countTemplates(presetName, dynamic) > 0
        q = f"SELECT COUNT(DISTINCT instrument_id) FROM calibration_templates WHERE preset_name=? AND dynamic=? AND instrument_id IN ({','.join('?' for _ in reqInsts)})"
        with self._connect(readonly=True) as conn:
            row = conn.execute(q, [presetName, dynamic, *reqInsts]).fetchone()
        return bool(row and int(row[0]) == len(reqInsts))

    def _loadSingleDynamicFallback(
        self, presetName: str, reqInsts: list[str] | None, codecOrder: tuple[str, ...], cqtCfg: CQTConfig | None
    ) -> tuple[dict[str, tuple[np.ndarray, list[tuple[str, int]], list[DeTailRecord], np.ndarray]], list[tuple[str, float]], str] | None:
        from engine.ingress.CodecProfile import dynamicStorageKey

        for cProf in codecOrder:
            for dName, vCenter in _SINGLE_DYNAMIC_FALLBACKS:
                dKey = dynamicStorageKey(dName, cProf)  # type: ignore[arg-type]
                if self._hasTemplatesFor(presetName, dKey, reqInsts):
                    return {dName: self.loadBasisMatrix(presetName, reqInsts, dynamic=dKey, cqtCfg=cqtCfg)}, [(dName, vCenter)], cProf
        return None

    def loadMultiDynamicBasis(
        self, presetName: str, instrumentIds: list[str] | None = None,
        codecProfile: str = "none", cqtCfg: CQTConfig | None = None,
    ) -> MultiDynamicBasis:
        """Load calibrated dynamic layers for `presetName` under `codecProfile` (triples or single layer)."""
        from engine.ingress.CodecProfile import dynamicStorageKey

        reqInsts = _normalizeInstrumentIds(instrumentIds, presetName)
        codecOrder = _codecFallbackOrder(codecProfile)
        dynTriples = (
            (("p", 54.0), ("mf", 86.0), ("f", 112.0)),
            (("pp", 40.0), ("mf", 86.0), ("ff", 118.0)),
        )
        layers: dict[str, tuple[np.ndarray, list[tuple[str, int]], list[DeTailRecord], np.ndarray]] = {}
        anchors: list[tuple[str, float]] = []
        usedCodec = codecProfile

        for cProf in codecOrder:
            for dynSpecs in dynTriples:
                foundAny, foundAnchors = {}, []
                for dName, vCenter in dynSpecs:
                    dKey = dynamicStorageKey(dName, cProf)  # type: ignore[arg-type]
                    if self._hasTemplatesFor(presetName, dKey, reqInsts):
                        foundAny[dName] = self.loadBasisMatrix(presetName, reqInsts, dynamic=dKey, cqtCfg=cqtCfg)
                        foundAnchors.append((dName, vCenter))
                if len(foundAny) >= 2:
                    layers, anchors, usedCodec = foundAny, foundAnchors, cProf
                    break
            if layers:
                break

        if not layers:
            single = self._loadSingleDynamicFallback(presetName, reqInsts, codecOrder, cqtCfg)
            if single is not None:
                layers, anchors, usedCodec = single
        if not layers:
            raise RuntimeError(f"No calibration templates found for preset='{presetName}' (codec='{codecProfile}') in '{self.dbPath}'.")

        keyMaps, pitchMaps = _buildBasisIndexMaps(layers)
        return MultiDynamicBasis(
            presetName=presetName, codecProfile=usedCodec, synTuningBins=self.loadSynTuningBins(presetName),
            layers=layers, keyMaps=keyMaps, pitchMaps=pitchMaps, dynAnchors=tuple(sorted(anchors, key=lambda x: x[1])),
        )


__all__ = [
    "DeTailStore",
    "MultiDynamicBasis",
    "assignDuplicateTailVoices",
    "_blendMatchedLayers",
    "_buildBasisIndexMaps",
    "_codecFallbackOrder",
    "_decodeTemplateRow",
    "_serializeTemplateRow",
]
