from __future__ import annotations

from dataclasses import dataclass
import json
import math
import sqlite3

import numpy as np

from engine.Schema import DeTailRecord


_SINGLE_DYNAMIC_FALLBACKS: tuple[tuple[str, float], ...] = (
    ("mf", 86.0), ("f", 112.0), ("p", 54.0), ("ff", 118.0),
    ("pp", 40.0), ("mp", 68.0), ("fff", 124.0), ("ppp", 28.0),
)

_ALL_LOSSY_FALLBACKS: tuple[str, ...] = (
    "social_lossy_mix",
    "youtube_opus128",
    "youtube_aac128",
    "tiktok_aac96",
    "repost_mp3_128",
)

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
    tail_cqt_norm REAL NOT NULL DEFAULT 0.0,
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
    attack_rms, sustain_rms, sustain_cqt_norm, tail_cqt_norm, tail_decay_sec,
    harmonic_ratios_json, sustain_cqt_blob, tail_cqt_blob
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(preset_name, instrument_id, midi_pitch, dynamic)
DO UPDATE SET
    sample_rate=excluded.sample_rate, n_cqt_bins=excluded.n_cqt_bins,
    spectral_centroid_hz=excluded.spectral_centroid_hz, attack_rms=excluded.attack_rms,
    sustain_rms=excluded.sustain_rms, sustain_cqt_norm=excluded.sustain_cqt_norm,
    tail_cqt_norm=excluded.tail_cqt_norm, tail_decay_sec=excluded.tail_decay_sec,
    harmonic_ratios_json=excluded.harmonic_ratios_json,
    sustain_cqt_blob=excluded.sustain_cqt_blob, tail_cqt_blob=excluded.tail_cqt_blob
"""


@dataclass
class MultiDynamicBasis:
    """
    F06/F07 3-Dynamic MuseSounds Core Basis (`p`, `mf`, `f`, with clean fallback to `pp/mf/ff`
    or single dynamic layer). Supports continuous velocity interpolation across `[1..127]`.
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
        if not self.layers:
            raise RuntimeError(f"MultiDynamicBasis for preset='{self.presetName}' has no loaded layers.")
        if "mf" in self.layers:
            return self.layers["mf"]
        return next(iter(self.layers.values()))

    def velocityWeights(self, velocity: int | float) -> list[tuple[str, float]]:
        """Compute continuous linear blend weights over available calibrated dynamic layers."""
        anchors = self.dynAnchors
        if not anchors:
            raise RuntimeError(f"MultiDynamicBasis for preset='{self.presetName}' has no dynamic anchors.")
        vRaw = float(velocity)
        if not math.isfinite(vRaw):
            raise ValueError(f"velocity must be finite, got {velocity!r}")
        if len(anchors) == 1:
            return [(anchors[0][0], 1.0)]
        v = max(1.0, min(127.0, vRaw))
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

    def _lookupTemplateIndex(self, dName: str, instrumentId: str, midiPitch: int) -> int | None:
        return self.keyMaps[dName].get((instrumentId, midiPitch))

    def interpolateNoteTemplate(
        self, instrumentId: str, midiPitch: int, velocity: int = 84
    ) -> tuple[np.ndarray, np.ndarray, float, list[float]] | None:
        """Return velocity-interpolated `(sustainCqtUnit, tailCqtUnit, tailDecaySec, harmonicRatios)`."""
        if not self.layers or not self.dynAnchors:
            return None
        matched: list[tuple[float, np.ndarray, np.ndarray, DeTailRecord]] = []
        for dName, w in self.velocityWeights(velocity):
            idx = self._lookupTemplateIndex(dName, instrumentId, midiPitch)
            if idx is None:
                continue
            wS, _, recs, wT = self.layers[dName]
            sCol, tCol = wS[:, idx], wT[:, idx]
            if not (np.all(np.isfinite(sCol)) and np.all(np.isfinite(tCol))):
                raise ValueError(f"Non-finite template encountered for ({instrumentId}, midi={midiPitch}, dyn={dName})")
            matched.append((w, sCol, tCol, recs[idx]))
        if not matched:
            return None
        return _blendMatchedLayers(matched)


def _blendMatchedLayers(
    matched: list[tuple[float, np.ndarray, np.ndarray, DeTailRecord]],
) -> tuple[np.ndarray, np.ndarray, float, list[float]]:
    w0, s0, t0, r0 = matched[0]
    susAcc, tailAcc, decAcc, wSum = w0 * s0, w0 * t0, w0 * float(r0.tailDecaySec), w0
    harmAcc, harmWSum = w0 * np.asarray(r0.harmonicRatios, dtype=np.float64), w0
    for w, sCol, tCol, rec in matched[1:]:
        susAcc, tailAcc = susAcc + w * sCol, tailAcc + w * tCol
        decAcc, wSum = decAcc + w * float(rec.tailDecaySec), wSum + w
        if len(rec.harmonicRatios) == len(harmAcc):
            harmAcc, harmWSum = harmAcc + w * np.asarray(rec.harmonicRatios, dtype=np.float64), harmWSum + w
    sn, tn = float(np.linalg.norm(susAcc)), float(np.linalg.norm(tailAcc))
    sUnit = (susAcc / sn) if sn > 1e-12 else susAcc
    tUnit = (tailAcc / tn) if tn > 1e-12 else tailAcc
    return sUnit, tUnit, float(decAcc / wSum), [round(float(x / harmWSum), 6) for x in harmAcc]


def _codecFallbackOrder(codecProfile: str) -> tuple[str, ...]:
    raw = (
        ("none", *_ALL_LOSSY_FALLBACKS)
        if codecProfile == "none"
        else (codecProfile, *_ALL_LOSSY_FALLBACKS, "none")
    )
    return tuple(dict.fromkeys(raw))


def _codecWeightCandidates(codecProfile: str) -> tuple[str, ...]:
    if codecProfile == "none":
        return ("none",)
    return tuple(dict.fromkeys((codecProfile, *_ALL_LOSSY_FALLBACKS)))


def _normalizeInstrumentIds(instrumentIds: list[str] | None, presetName: str) -> list[str] | None:
    if instrumentIds is None:
        return None
    reqInsts = list(dict.fromkeys(instrumentIds))
    if not reqInsts:
        raise ValueError(f"instrumentIds must not be empty for preset='{presetName}'; pass None for all.")
    return reqInsts


def _decodeFloat32Blob(blob: object, label: str) -> np.ndarray:
    raw = bytes(blob) if isinstance(blob, (bytes, bytearray, memoryview)) else b""
    if len(raw) % 4 != 0:
        raise ValueError(f"Corrupt float32 blob for {label}: byte length {len(raw)} is not a multiple of 4.")
    return np.frombuffer(raw, dtype=np.float32).copy()


def _decodeTemplateRow(
    presetName: str, row: tuple[object, ...], expectedBins: int, expectedSr: int
) -> tuple[np.ndarray, np.ndarray, tuple[str, int], DeTailRecord]:
    instId, midiPitch, dyn, sr, nBins, centroid, atkRms, susRms, susCqtNorm, tailCqtNorm, decayS, hJson, sBlob, tBlob = row
    label = f"({presetName}, {instId}, midi={midiPitch}, dyn={dyn})"
    if int(sr) != expectedSr:
        raise ValueError(f"Calibration template {label} has sample_rate={sr}, expected {expectedSr}. Recalibrate preset.")
    sVec = _decodeFloat32Blob(sBlob, f"sustain {label}")
    tVec = _decodeFloat32Blob(tBlob, f"tail {label}")
    if len(sVec) != expectedBins or len(tVec) != expectedBins or int(nBins) != expectedBins:
        raise ValueError(f"Calibration template {label} has {len(sVec)}/{len(tVec)} CQT bins (stored={nBins}), expected {expectedBins}. Recalibrate preset.")
    if not (np.all(np.isfinite(sVec)) and np.all(np.isfinite(tVec))):
        raise ValueError(f"Calibration template {label} contains non-finite values.")
    rec = DeTailRecord(
        instrumentId=str(instId), midiPitch=int(midiPitch), dynamic=str(dyn),
        sampleRate=int(sr), nCqtBins=expectedBins, spectralCentroidHz=float(centroid),
        attackRms=float(atkRms), sustainRms=float(susRms), sustainCqtNorm=float(susCqtNorm),
        tailCqtNorm=float(tailCqtNorm), tailDecaySec=float(decayS), harmonicRatios=json.loads(str(hJson)),
    )
    return sVec, tVec, (str(instId), int(midiPitch)), rec


def _buildBasisIndexMaps(
    layers: dict[str, tuple[np.ndarray, list[tuple[str, int]], list[DeTailRecord], np.ndarray]],
) -> tuple[dict[str, dict[tuple[str, int], int]], dict[str, dict[int, int]]]:
    keyMaps: dict[str, dict[tuple[str, int], int]] = {}
    pitchMaps: dict[str, dict[int, int]] = {}
    for dName, (_, keys, _, _) in layers.items():
        keyMaps[dName] = {k: i for i, k in enumerate(keys)}
        pitchOwners: dict[int, list[int]] = {}
        for i, (_, p) in enumerate(keys):
            pitchOwners.setdefault(p, []).append(i)
        pitchMaps[dName] = {p: idxs[0] for p, idxs in pitchOwners.items() if len(idxs) == 1}
    return keyMaps, pitchMaps


def _serializeTemplateRow(
    presetName: str, record: DeTailRecord, sustainCqt: np.ndarray, tailCqt: np.ndarray
) -> tuple[object, ...]:
    sVec = np.ascontiguousarray(sustainCqt, dtype=np.float32)
    tVec = np.ascontiguousarray(tailCqt, dtype=np.float32)
    if sVec.ndim != 1 or tVec.ndim != 1:
        raise ValueError(f"Template vectors must be 1D, got sustain={sVec.ndim}D, tail={tVec.ndim}D")
    if len(sVec) != record.nCqtBins or len(tVec) != record.nCqtBins:
        raise ValueError(f"Template length mismatch: sustain={len(sVec)}, tail={len(tVec)}, nCqtBins={record.nCqtBins}")
    if not (np.all(np.isfinite(sVec)) and np.all(np.isfinite(tVec))):
        raise ValueError(f"Template vectors for ({presetName}, {record.instrumentId}, midi={record.midiPitch}) contain NaN/Inf")
    return (
        presetName, record.instrumentId, record.midiPitch, record.dynamic,
        record.sampleRate, int(len(sVec)), float(record.spectralCentroidHz),
        float(record.attackRms), float(record.sustainRms), float(record.sustainCqtNorm),
        float(record.tailCqtNorm), float(record.tailDecaySec),
        json.dumps([round(float(x), 6) for x in record.harmonicRatios]),
        sqlite3.Binary(sVec.tobytes()), sqlite3.Binary(tVec.tobytes()),
    )


__all__ = ["MultiDynamicBasis"]
