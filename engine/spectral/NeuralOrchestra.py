from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import librosa
import numpy as np

from engine.Config import DATA_DIR
from engine.coupled.YourMT3CacheBridge import buildYourmt3CacheKey, transcribeYourmt3WithCache
from engine.Schema import CandidateNoteGraph, FrozenCamelModel, InstrumentationPreset, StructureMap
from engine.spectral.NeuralOrchestraRouting import (  # noqa: F401
    _TESSITURA_CENTERS,
    _assignFamilyClusterToSpecs,
    _bucketNotesByFamily,
    _clusterSimultaneousOnsets,
    _dedupeOverlappingNotes,
    _gmFixedFamily,
    _gmLoudClimaxFamily,
    _gmToTargetFamily,
    _pruneMicroBleed,
    _registerStratifiedChoice,
    _routeFamilyNotes,
    _specialGmChoice,
    confidenceFromLogProb,
    mapYourmt3ToOrchestraPreset,
)

if TYPE_CHECKING:
    from engine.coupled.StateTensor import StateTensor

_B80_PS2_REL = Path("mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2") / "model.ckpt"
_D_DRIVE_MODELS_DIR = Path("D:/SaveMyMusicModels/yourmt3")

# Gate 0-B locked winner (`b80_ps2`, S03): prefer D:\ storage, fallback to local data/models/yourmt3.
DEFAULT_YOURMT3_CKPT = (
    (_D_DRIVE_MODELS_DIR / _B80_PS2_REL)
    if (_D_DRIVE_MODELS_DIR / _B80_PS2_REL).exists() or Path("D:/").exists()
    else (DATA_DIR / "models" / "yourmt3" / _B80_PS2_REL)
)
_YOURMT3_HF_URL = (
    "https://huggingface.co/spaces/mimbres/YourMT3/resolve/main/amt/logs/2024/"
    "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2/checkpoints/model.ckpt"
)

_CACHED_YOURMT3: Any | None = None
_CACHED_YOURMT3_KEY: tuple[str, str, str] | None = None


class RawMT3Note(FrozenCamelModel):
    gmProgram: int
    isDrum: bool
    midiPitch: int
    onsetSec: float
    offsetSec: float
    velocity: int
    channelId: int = -1
    tokenLogProb: float | None = None
    confidence: float | None = None


def getCachedYourmt3Key() -> tuple[str, str, str] | None:
    """Return active immutable `(ckpt_sha256, adapter_sha256, device)` cache key, or None if cold."""
    return _CACHED_YOURMT3_KEY


def ensureYourmt3Checkpoint(ckptPath: Path = DEFAULT_YOURMT3_CKPT) -> Path:
    """Ensure the pretrained YourMT3+ MoE checkpoint exists locally (downloads once if missing)."""
    if ckptPath.exists() and ckptPath.stat().st_size > 100_000_000:
        return ckptPath
    ckptPath.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=240.0, follow_redirects=True) as client:
        with client.stream("GET", _YOURMT3_HF_URL) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"Failed downloading YourMT3+ checkpoint: HTTP {resp.status_code}")
            tmp = ckptPath.with_suffix(".part")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    fh.write(chunk)
            tmp.replace(ckptPath)
    return ckptPath


def _loadYourmt3Model(
    device: str = "cpu",
    ckptPath: Path = DEFAULT_YOURMT3_CKPT,
    adapterPath: Path | None = None,
) -> Any:
    """Load and cache in-repo YourMT3+ MoE keyed by immutable `(ckpt_sha256, adapter_sha256, device)`."""
    global _CACHED_YOURMT3, _CACHED_YOURMT3_KEY
    path = ensureYourmt3Checkpoint(ckptPath)
    cacheKey = buildYourmt3CacheKey(path, device=device, adapterPath=adapterPath)
    if _CACHED_YOURMT3 is not None and _CACHED_YOURMT3_KEY == cacheKey:
        return _CACHED_YOURMT3

    from engine.neural.yourmt3.YourMT3Runner import loadYourmt3Native

    _CACHED_YOURMT3 = None
    _CACHED_YOURMT3 = loadYourmt3Native(checkpointPath=path, device=device)
    _CACHED_YOURMT3_KEY = cacheKey
    return _CACHED_YOURMT3


def _prepareYourmt3AudioAndRms(audio: np.ndarray, sampleRate: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample mono audio to 16 kHz for YourMT3+ while keeping 44.1 kHz RMS dB for velocity calibration."""
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:
        y = np.mean(y, axis=1).astype(np.float32)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0].astype(np.float64)
    rmsDb = 20.0 * np.log10(np.maximum(rms, 1e-7))
    activeDb = rmsDb[rms > 1e-4]
    refPeakDb = float(np.percentile(activeDb, 95)) if len(activeDb) >= 8 else float(np.max(rmsDb))

    targetSr = 16000
    if sampleRate != targetSr:
        import soxr

        y16 = soxr.resample(y, sampleRate, targetSr).astype(np.float32)
    else:
        y16 = y
    peak = float(np.max(np.abs(y16)))
    if peak > 1e-6 and (peak > 1.0 or peak < 0.25):
        y16 = (y16 / peak * 0.90).astype(np.float32)
    return y16, rmsDb, refPeakDb


def _calibratedVelocityFromRms(t0: float, t1: float, rmsDb: np.ndarray, refPeakDb: float, sampleRate: int) -> int:
    f0 = max(0, min(len(rmsDb) - 1, int(round(t0 * sampleRate / 512.0))))
    f1 = max(f0 + 1, min(len(rmsDb), int(round(t1 * sampleRate / 512.0))))
    localDb = float(np.percentile(rmsDb[f0:f1], 75))
    return int(round(np.clip(112.0 + 3.2 * (localDb - refPeakDb), 24.0, 122.0)))


def transcribeOrchestraRawYourmt3(
    audio: np.ndarray,
    sampleRate: int = 44100,
    minDurationSec: float = 0.025,
    device: str = "cpu",
    ckptPath: Path = DEFAULT_YOURMT3_CKPT,
    preset: InstrumentationPreset | None = None,
    stateTensor: "StateTensor | None" = None,
    useFsm: bool = True,
    soloOverlapStride: bool | None = None,
    adapterPath: Path | None = None,
) -> list[RawMT3Note]:
    """
    Transcribe multi-instrument audio using Gate 0-B `b80_ps2` YourMT3+ MoE (`35`-trained `MT3_FULL_PLUS`
    direct decode, `512**-0.5` logit scale, Token Grammar FSM, `fp16` `enc_raw` cache & MoE entropy hook).
    """
    if len(audio) < 2048 or float(np.max(np.abs(audio))) < 1e-6:
        return []

    y16, rmsDb, refPeakDb = _prepareYourmt3AudioAndRms(audio, sampleRate)
    runner = _loadYourmt3Model(device=device, ckptPath=ckptPath, adapterPath=adapterPath)
    decoded = transcribeYourmt3WithCache(
        runner=runner,
        audio16k=y16,
        sr=16000,
        preset=preset,
        stateTensor=stateTensor,
        useFsm=useFsm,
        soloOverlapStride=soloOverlapStride,
    )

    rawNotes: list[RawMT3Note] = []
    for n in decoded.notes:
        if n.isDrum:
            continue
        p = int(n.midiPitch)
        t0 = max(0.0, float(n.onsetSec))
        t1 = float(n.offsetSec)
        if not (21 <= p <= 108) or (t1 - t0) < minDurationSec:
            continue
        vel = _calibratedVelocityFromRms(t0, t1, rmsDb, refPeakDb, sampleRate)
        rawNotes.append(
            RawMT3Note(
                gmProgram=int(n.gmProgram),
                isDrum=False,
                midiPitch=p,
                onsetSec=round(t0, 4),
                offsetSec=round(t1, 4),
                velocity=vel,
                channelId=int(n.channelId),
                tokenLogProb=round(float(n.tokenLogProb), 5) if n.tokenLogProb is not None else None,
                confidence=confidenceFromLogProb(n.tokenLogProb),
            )
        )
    rawNotes.sort(key=lambda x: (x.onsetSec, x.gmProgram, x.midiPitch))
    return rawNotes


def transcribeOrchestraNeural(
    audio: np.ndarray,
    structure: StructureMap,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
    device: str = "cpu",
    ckptPath: Path = DEFAULT_YOURMT3_CKPT,
    stateTensor: "StateTensor | None" = None,
    useFsm: bool = True,
) -> CandidateNoteGraph:
    """
    WP-N4 Multi-Instrument Orchestral Neural AMT Frontend (`b80_ps2` + `MT3_FULL_PLUS` direct decode +
    `512**-0.5` logit scale + Token Grammar FSM + `fp16` `enc_raw` cache + MoE entropy hook).
    """
    rawNotes = transcribeOrchestraRawYourmt3(
        audio=audio,
        sampleRate=sampleRate,
        device=device,
        ckptPath=ckptPath,
        preset=preset,
        stateTensor=stateTensor,
        useFsm=useFsm,
    )
    notes = mapYourmt3ToOrchestraPreset(rawNotes, preset)

    counts: dict[str, int] = {i.id: 0 for i in preset.instruments}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1

    return CandidateNoteGraph(
        presetName=preset.name,
        durationSec=structure.durationSec,
        tempoBpm=structure.globalTempoBpm,
        timeSigNum=structure.globalTimeSigNum,
        timeSigDen=structure.globalTimeSigDen,
        keyFifths=structure.globalKeyFifths,
        keyMode=structure.globalKeyMode,
        notes=notes,
        nmfReconstructionError=0.0,
        notesPerInstrument=counts,
    )
