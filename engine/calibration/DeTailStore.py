from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import json
import sqlite3
from pathlib import Path

import numpy as np

from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.Config import CQTConfig
from engine.Schema import DeTailRecord, NoteEvent


@dataclass
class MultiDynamicBasis:
    """
    F06/F07 3-Dynamic MuseSounds Core Basis (`p`, `mf`, `f`, with clean fallback to `pp/mf/ff`
    or single `mf` when a preset only has 1 dynamic layer calibrated).
    Supports continuous velocity interpolation across `[1..127]` so soft notes use warm felt
    harmonics (`p`), medium notes use `mf`, and forte notes use bright metallic harmonics (`f`).
    """

    presetName: str
    codecProfile: str
    synTuningBins: float
    layers: dict[str, tuple[np.ndarray, list[tuple[str, int]], list[DeTailRecord], np.ndarray]]
    keyMaps: dict[str, dict[tuple[str, int], int]]
    pitchMaps: dict[str, dict[int, int]]
    dynAnchors: tuple[tuple[str, float], ...]  # Sorted (dyn_name, vel_center)

    @property
    def primaryLayer(self) -> tuple[np.ndarray, list[tuple[str, int]], list[DeTailRecord], np.ndarray]:
        if "mf" in self.layers:
            return self.layers["mf"]
        return next(iter(self.layers.values()))

    def velocityWeights(self, velocity: int) -> list[tuple[str, float]]:
        """Compute continuous linear blend weights over available calibrated dynamic layers."""
        anchors = self.dynAnchors
        if len(anchors) == 1:
            return [(anchors[0][0], 1.0)]
        v = float(max(1, min(127, velocity)))
        if v <= anchors[0][1]:
            return [(anchors[0][0], 1.0)]
        if v >= anchors[-1][1]:
            return [(anchors[-1][0], 1.0)]
        for i in range(len(anchors) - 1):
            d0, v0 = anchors[i]
            d1, v1 = anchors[i + 1]
            if v0 <= v <= v1:
                t = (v - v0) / max(1e-6, v1 - v0)
                if t <= 1e-4:
                    return [(d0, 1.0)]
                if t >= 1.0 - 1e-4:
                    return [(d1, 1.0)]
                return [(d0, 1.0 - t), (d1, t)]
        return [(anchors[-1][0], 1.0)]

    def interpolateNoteTemplate(
        self,
        instrumentId: str,
        midiPitch: int,
        velocity: int = 84,
    ) -> tuple[np.ndarray, np.ndarray, float, list[float]] | None:
        """
        Return velocity-interpolated `(sustain_cqt_unit, tail_cqt_unit, tail_decay_sec, harmonic_ratios)`
        for a single `(instrument_id, midi_pitch, velocity)` on the canonical `A4=440 Hz` CQT grid.
        """
        vw = self.velocityWeights(velocity)
        susAcc: np.ndarray | None = None
        tailAcc: np.ndarray | None = None
        decAcc = 0.0
        harmAcc: np.ndarray | None = None
        wSum = 0.0

        for dName, w in vw:
            wS, _, recs, wT = self.layers[dName]
            idx = self.keyMaps[dName].get((instrumentId, midiPitch))
            if idx is None:
                idx = self.pitchMaps[dName].get(midiPitch)
            if idx is None:
                continue
            sCol = wS[:, idx]
            tCol = wT[:, idx]
            rec = recs[idx]
            if susAcc is None:
                susAcc = w * sCol
                tailAcc = w * tCol
                harmAcc = w * np.asarray(rec.harmonicRatios, dtype=np.float64)
            else:
                susAcc = susAcc + w * sCol
                tailAcc = tailAcc + w * tCol
                if harmAcc is not None and len(rec.harmonicRatios) == len(harmAcc):
                    harmAcc = harmAcc + w * np.asarray(rec.harmonicRatios, dtype=np.float64)
            decAcc += w * float(rec.tailDecaySec)
            wSum += w

        if susAcc is None or tailAcc is None or wSum <= 1e-9:
            return None
        sn = float(np.linalg.norm(susAcc))
        tn = float(np.linalg.norm(tailAcc))
        sUnit = (susAcc / sn) if sn > 1e-12 else susAcc
        tUnit = (tailAcc / tn) if tn > 1e-12 else tailAcc
        hList = [round(float(x / wSum), 6) for x in harmAcc] if harmAcc is not None else []
        return sUnit, tUnit, float(decAcc / wSum), hList


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS calibration_templates (
    preset_name TEXT NOT NULL,
    instrument_id TEXT NOT NULL,
    midi_pitch INTEGER NOT NULL,
    dynamic TEXT NOT NULL DEFAULT 'mf',
    sample_rate INTEGER NOT NULL,
    n_cqt_bins INTEGER NOT NULL,
    spectral_centroid_hz REAL NOT NULL,
    attack_rms REAL NOT NULL,
    sustain_rms REAL NOT NULL,
    sustain_cqt_norm REAL NOT NULL DEFAULT 0.0,
    tail_decay_sec REAL NOT NULL,
    harmonic_ratios_json TEXT NOT NULL,
    sustain_cqt_blob BLOB NOT NULL,
    tail_cqt_blob BLOB NOT NULL,
    PRIMARY KEY (preset_name, instrument_id, midi_pitch, dynamic)
);

CREATE TABLE IF NOT EXISTS slice_residuals (
    run_id TEXT NOT NULL,
    measure_number INTEGER NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    cqt_residual REAL NOT NULL,
    confidence REAL NOT NULL,
    PRIMARY KEY (run_id, measure_number)
);

CREATE TABLE IF NOT EXISTS codec_weights (
    preset_name TEXT NOT NULL,
    codec_profile TEXT NOT NULL,
    n_cqt_bins INTEGER NOT NULL,
    channels_json TEXT NOT NULL,
    weights_blob BLOB NOT NULL,
    PRIMARY KEY (preset_name, codec_profile)
);

CREATE TABLE IF NOT EXISTS calibration_meta (
    preset_name TEXT NOT NULL,
    meta_key TEXT NOT NULL,
    meta_value TEXT NOT NULL,
    PRIMARY KEY (preset_name, meta_key)
);
"""


_UPSERT_TEMPLATE_SQL = """
INSERT INTO calibration_templates (
    preset_name, instrument_id, midi_pitch, dynamic,
    sample_rate, n_cqt_bins, spectral_centroid_hz,
    attack_rms, sustain_rms, sustain_cqt_norm, tail_decay_sec,
    harmonic_ratios_json, sustain_cqt_blob, tail_cqt_blob
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(preset_name, instrument_id, midi_pitch, dynamic)
DO UPDATE SET
    sample_rate=excluded.sample_rate,
    n_cqt_bins=excluded.n_cqt_bins,
    spectral_centroid_hz=excluded.spectral_centroid_hz,
    attack_rms=excluded.attack_rms,
    sustain_rms=excluded.sustain_rms,
    sustain_cqt_norm=excluded.sustain_cqt_norm,
    tail_decay_sec=excluded.tail_decay_sec,
    harmonic_ratios_json=excluded.harmonic_ratios_json,
    sustain_cqt_blob=excluded.sustain_cqt_blob,
    tail_cqt_blob=excluded.tail_cqt_blob
"""


def _codecFallbackOrder(codecProfile: str) -> tuple[str, ...]:
    raw = (
        ("none", "social_lossy_mix", "youtube_opus128")
        if codecProfile == "none"
        else (codecProfile, "social_lossy_mix", "youtube_opus128", "none")
    )
    return tuple(dict.fromkeys(raw))


def _buildBasisIndexMaps(
    layers: dict[str, tuple[np.ndarray, list[tuple[str, int]], list[DeTailRecord], np.ndarray]],
) -> tuple[dict[str, dict[tuple[str, int], int]], dict[str, dict[int, int]]]:
    keyMaps: dict[str, dict[tuple[str, int], int]] = {}
    pitchMaps: dict[str, dict[int, int]] = {}
    for dName, (_, keys, _, _) in layers.items():
        keyMaps[dName] = {k: i for i, k in enumerate(keys)}
        pmap: dict[int, int] = {}
        for i, (_, p) in enumerate(keys):
            pmap.setdefault(p, i)
        pitchMaps[dName] = pmap
    return keyMaps, pitchMaps


def _serializeTemplateRow(
    presetName: str,
    record: DeTailRecord,
    sustainCqt: np.ndarray,
    tailCqt: np.ndarray,
) -> tuple[object, ...]:
    sVec = np.ascontiguousarray(sustainCqt, dtype=np.float32)
    tVec = np.ascontiguousarray(tailCqt, dtype=np.float32)
    return (
        presetName,
        record.instrumentId,
        record.midiPitch,
        record.dynamic,
        record.sampleRate,
        int(len(sVec)),
        float(record.spectralCentroidHz),
        float(record.attackRms),
        float(record.sustainRms),
        float(record.sustainCqtNorm),
        float(record.tailDecaySec),
        json.dumps([round(float(x), 6) for x in record.harmonicRatios]),
        sqlite3.Binary(sVec.tobytes()),
        sqlite3.Binary(tVec.tobytes()),
    )


class DeTailStore:
    """SQLite storage for MuseScore 4 timbre/de-tail spectral templates and slice residuals."""

    def __init__(self, dbPath: str | Path) -> None:
        self.dbPath = Path(dbPath)
        self.dbPath.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            # Safe schema upgrade for any pre-existing calibration DB missing sustain_cqt_norm
            cols = {row[1] for row in conn.execute("PRAGMA table_info(calibration_templates)").fetchall()}
            if "sustain_cqt_norm" not in cols:
                conn.execute(
                    "ALTER TABLE calibration_templates ADD COLUMN sustain_cqt_norm REAL NOT NULL DEFAULT 0.0"
                )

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

    def upsertTemplate(
        self,
        presetName: str,
        record: DeTailRecord,
        sustainCqt: np.ndarray,
        tailCqt: np.ndarray,
    ) -> None:
        row = _serializeTemplateRow(presetName, record, sustainCqt, tailCqt)
        with self._connect() as conn:
            conn.execute(_UPSERT_TEMPLATE_SQL, row)

    def upsertMany(
        self,
        presetName: str,
        items: list[tuple[DeTailRecord, np.ndarray, np.ndarray]],
    ) -> int:
        rows = [
            _serializeTemplateRow(presetName, record, sustainCqt, tailCqt)
            for record, sustainCqt, tailCqt in items
        ]
        with self._connect() as conn:
            conn.executemany(_UPSERT_TEMPLATE_SQL, rows)
        return len(rows)

    def countTemplates(self, presetName: str, dynamic: str = "mf") -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM calibration_templates WHERE preset_name=? AND dynamic=?",
                (presetName, dynamic),
            ).fetchone()
        return int(row[0]) if row else 0

    def listInstruments(self, presetName: str, dynamic: str = "mf") -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT instrument_id FROM calibration_templates WHERE preset_name=? AND dynamic=? ORDER BY instrument_id",
                (presetName, dynamic),
            ).fetchall()
        return [r[0] for r in rows]

    def loadBasisMatrix(
        self,
        presetName: str,
        instrumentIds: list[str] | None = None,
        dynamic: str = "mf",
    ) -> tuple[np.ndarray, list[tuple[str, int]], list[DeTailRecord], np.ndarray]:
        """Return (W_sustain [n_bins, K], keys [(inst, midi)], records, W_tail [n_bins, K])."""
        query = (
            "SELECT instrument_id, midi_pitch, dynamic, sample_rate, n_cqt_bins, "
            "spectral_centroid_hz, attack_rms, sustain_rms, sustain_cqt_norm, tail_decay_sec, "
            "harmonic_ratios_json, sustain_cqt_blob, tail_cqt_blob "
            "FROM calibration_templates WHERE preset_name=? AND dynamic=?"
        )
        params: list[object] = [presetName, dynamic]
        if instrumentIds:
            placeholders = ",".join("?" for _ in instrumentIds)
            query += f" AND instrument_id IN ({placeholders})"
            params.extend(instrumentIds)
        query += " ORDER BY instrument_id, midi_pitch"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        if not rows:
            raise RuntimeError(
                f"No calibration templates found for preset='{presetName}', dynamic='{dynamic}' in '{self.dbPath}'. "
                "Run calibration first."
            )

        sustainCols: list[np.ndarray] = []
        tailCols: list[np.ndarray] = []
        keys: list[tuple[str, int]] = []
        records: list[DeTailRecord] = []

        expectedBins = CQTConfig().nBins
        for row in rows:
            instId, midiPitch, dyn, sr, nBins, centroid, atkRms, susRms, susCqtNorm, decayS, hJson, sBlob, tBlob = row
            sVec = np.frombuffer(sBlob, dtype=np.float32).copy()
            tVec = np.frombuffer(tBlob, dtype=np.float32).copy()
            if len(sVec) != expectedBins or len(tVec) != expectedBins:
                raise ValueError(
                    f"Calibration template ({presetName}, {instId}, midi={midiPitch}, dyn={dyn}) has "
                    f"{len(sVec)}/{len(tVec)} CQT bins (stored={nBins}), expected {expectedBins}. Recalibrate preset."
                )
            sustainCols.append(sVec)
            tailCols.append(tVec)
            keys.append((str(instId), int(midiPitch)))
            records.append(
                DeTailRecord(
                    instrumentId=str(instId), midiPitch=int(midiPitch), dynamic=str(dyn),
                    sampleRate=int(sr), nCqtBins=expectedBins, spectralCentroidHz=float(centroid),
                    attackRms=float(atkRms), sustainRms=float(susRms), sustainCqtNorm=float(susCqtNorm),
                    tailDecaySec=float(decayS), harmonicRatios=json.loads(hJson),
                )
            )

        wSustain = np.column_stack(sustainCols).astype(np.float64)
        wTail = np.column_stack(tailCols).astype(np.float64)
        return wSustain, keys, records, wTail

    def saveResidualBar(
        self, runId: str, measureNumber: int, startSec: float, endSec: float, cqtResidual: float, confidence: float
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO slice_residuals (run_id, measure_number, start_sec, end_sec, cqt_residual, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(run_id, measure_number) DO UPDATE SET "
                "start_sec=excluded.start_sec, end_sec=excluded.end_sec, "
                "cqt_residual=excluded.cqt_residual, confidence=excluded.confidence",
                (runId, measureNumber, startSec, endSec, cqtResidual, confidence),
            )

    def saveCodecWeights(
        self, presetName: str, codecProfile: str, weights: np.ndarray, channels: list[str]
    ) -> None:
        wVec = np.ascontiguousarray(weights, dtype=np.float32)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO codec_weights (preset_name, codec_profile, n_cqt_bins, channels_json, weights_blob) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(preset_name, codec_profile) DO UPDATE SET "
                "n_cqt_bins=excluded.n_cqt_bins, channels_json=excluded.channels_json, weights_blob=excluded.weights_blob",
                (presetName, codecProfile, int(len(wVec)), json.dumps(list(channels)), sqlite3.Binary(wVec.tobytes())),
            )

    def loadCodecWeights(
        self,
        presetName: str,
        codecProfile: str,
    ) -> tuple[np.ndarray, list[str]] | None:
        candidates = (codecProfile,) if codecProfile == "none" else tuple(
            dict.fromkeys((codecProfile, "social_lossy_mix", "youtube_opus128"))
        )
        row = None
        with self._connect() as conn:
            for cProf in candidates:
                row = conn.execute(
                    "SELECT channels_json, weights_blob FROM codec_weights WHERE preset_name=? AND codec_profile=?",
                    (presetName, cProf),
                ).fetchone()
                if row:
                    break
        if not row:
            return None
        channels = json.loads(row[0])
        weights = np.frombuffer(row[1], dtype=np.float32).astype(np.float64).copy()
        expectedBins = CQTConfig().nBins
        if len(weights) != expectedBins:
            raise ValueError(
                f"Codec weights ({presetName}, {codecProfile}) have {len(weights)} CQT bins, "
                f"expected {expectedBins}. Recalibrate preset."
            )
        return weights, channels

    def saveMeta(self, presetName: str, metaKey: str, metaValue: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO calibration_meta (preset_name, meta_key, meta_value)
                VALUES (?, ?, ?)
                ON CONFLICT(preset_name, meta_key) DO UPDATE SET meta_value=excluded.meta_value
                """,
                (presetName, metaKey, str(metaValue)),
            )

    def loadMeta(self, presetName: str, metaKey: str, default: str | None = None) -> str | None:
        with self._connect() as conn:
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
            return float(raw)
        except ValueError:
            return 0.0

    def loadMultiDynamicBasis(
        self,
        presetName: str,
        instrumentIds: list[str] | None = None,
        codecProfile: str = "none",
    ) -> MultiDynamicBasis:
        """
        Load available calibrated dynamic layers for `presetName` under `codecProfile`
        (preferring `p/mf/f`, `pp/mf/ff`, then single `mf`, falling back across
        `social_lossy_mix`, `youtube_opus128`, and lossless `none`).
        """
        from engine.ingress.CodecProfile import dynamicStorageKey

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
                foundAny = {}
                foundAnchors = []
                for dName, vCenter in dynSpecs:
                    dKey = dynamicStorageKey(dName, cProf)  # type: ignore[arg-type]
                    if self.countTemplates(presetName, dKey) > 0:
                        foundAny[dName] = self.loadBasisMatrix(presetName, instrumentIds, dynamic=dKey)
                        foundAnchors.append((dName, vCenter))
                if len(foundAny) >= 2:
                    layers, anchors, usedCodec = foundAny, foundAnchors, cProf
                    break
            if layers:
                break

        if not layers:
            for cProf in codecOrder:
                dKey = dynamicStorageKey("mf", cProf)  # type: ignore[arg-type]
                if self.countTemplates(presetName, dKey) > 0:
                    layers["mf"] = self.loadBasisMatrix(presetName, instrumentIds, dynamic=dKey)
                    anchors, usedCodec = [("mf", 86.0)], cProf
                    break

        if not layers:
            raise RuntimeError(
                f"No calibration templates found for preset='{presetName}' (codec='{codecProfile}') in '{self.dbPath}'."
            )

        keyMaps, pitchMaps = _buildBasisIndexMaps(layers)
        return MultiDynamicBasis(
            presetName=presetName,
            codecProfile=usedCodec,
            synTuningBins=self.loadSynTuningBins(presetName),
            layers=layers,
            keyMaps=keyMaps,
            pitchMaps=pitchMaps,
            dynAnchors=tuple(sorted(anchors, key=lambda x: x[1])),
        )


__all__ = [
    "DeTailStore",
    "MultiDynamicBasis",
    "assignDuplicateTailVoices",
]
