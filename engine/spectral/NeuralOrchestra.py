from __future__ import annotations

import hashlib
import inspect
import math
import os
import threading
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import librosa
import numpy as np
from pydantic import Field, model_validator

from engine.Config import DATA_DIR
from engine.coupled.YourMT3CacheBridge import buildYourmt3CacheKey, transcribeYourmt3WithCache
from engine.ingress.FFmpegLoader import prepareAudio16kForYourmt3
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
_YOURMT3_HF_URL = (
    "https://huggingface.co/spaces/mimbres/YourMT3/resolve/main/amt/logs/2024/"
    "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2/checkpoints/model.ckpt"
)


def _resolveDefaultYourmt3Ckpt() -> Path:
    """Resolve portable default YourMT3+ checkpoint via `SMM_YOURMT3_CKPT` or `DATA_DIR/models/yourmt3`."""
    envPath = os.environ.get("SMM_YOURMT3_CKPT", "").strip()
    if envPath:
        return Path(envPath)
    return DATA_DIR / "models" / "yourmt3" / _B80_PS2_REL


DEFAULT_YOURMT3_CKPT = _resolveDefaultYourmt3Ckpt()

_YOURMT3_CACHE_LOCK = threading.Lock()
_CACHED_YOURMT3: Any | None = None
_CACHED_YOURMT3_KEY: tuple[str, str, str] | None = None


class RawMT3Note(FrozenCamelModel):
    gmProgram: int = Field(ge=0, le=127)
    isDrum: bool
    midiPitch: int = Field(ge=0, le=127)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    velocity: int = Field(ge=1, le=127)
    channelId: int = -1
    tokenLogProb: float | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validateSpan(self) -> RawMT3Note:
        if self.offsetSec <= self.onsetSec:
            raise ValueError(f"RawMT3Note offsetSec ({self.offsetSec}) must exceed onsetSec ({self.onsetSec})")
        return self


def getCachedYourmt3Key() -> tuple[str, str, str] | None:
    """Return active immutable `(ckptSha256, adapterSha256, device)` cache key, or None if cold."""
    with _YOURMT3_CACHE_LOCK:
        return _CACHED_YOURMT3_KEY


def _fileSha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _downloadCheckpointAtomic(ckptPath: Path, expectedSha256: str | None) -> Path:
    """Download default YourMT3+ checkpoint via unique `.part` temp file with streaming SHA-256 verification."""
    ckptPath.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckptPath.parent / f"{ckptPath.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
    hasher = hashlib.sha256()
    try:
        with httpx.Client(timeout=240.0, follow_redirects=True) as client:
            with client.stream("GET", _YOURMT3_HF_URL) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"Failed downloading YourMT3+ checkpoint: HTTP {resp.status_code}")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
                        hasher.update(chunk)
        if expectedSha256 is not None and hasher.hexdigest().lower() != expectedSha256.lower():
            raise ValueError(f"Downloaded YourMT3+ checkpoint SHA-256 mismatch: got {hasher.hexdigest()}")
        tmp.replace(ckptPath)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return ckptPath


def ensureYourmt3Checkpoint(
    ckptPath: Path = DEFAULT_YOURMT3_CKPT,
    expectedSha256: str | None = None,
) -> Path:
    """Ensure YourMT3+ checkpoint exists locally without overwriting custom checkpoints, with atomic temp & SHA-256."""
    if not isinstance(ckptPath, Path):
        raise TypeError(f"ckptPath must be Path, got {type(ckptPath).__name__}")
    isDefault = ckptPath.resolve() == DEFAULT_YOURMT3_CKPT.resolve()
    if ckptPath.exists() and (not isDefault or ckptPath.stat().st_size > 100_000_000):
        if expectedSha256 is not None:
            got = _fileSha256(ckptPath)
            if got.lower() != expectedSha256.lower():
                raise ValueError(f"SHA-256 mismatch for {ckptPath}: expected {expectedSha256}, got {got}")
        return ckptPath
    if not isDefault:
        raise FileNotFoundError(f"Custom YourMT3+ checkpoint not found: {ckptPath}")
    return _downloadCheckpointAtomic(ckptPath, expectedSha256)


def _requireAdapterFile(adapterPath: Path | None) -> None:
    if adapterPath is not None and not Path(adapterPath).is_file():
        raise FileNotFoundError(f"YourMT3+ adapter weight missing at {adapterPath}")


def _loadYourmt3Model(
    device: str = "cpu",
    ckptPath: Path = DEFAULT_YOURMT3_CKPT,
    adapterPath: Path | None = None,
) -> Any:
    """Thread-safe load & cache of YourMT3+ MoE keyed by immutable `(ckptSha256, adapterSha256, device)`."""
    global _CACHED_YOURMT3, _CACHED_YOURMT3_KEY
    _requireAdapterFile(adapterPath)
    path = ensureYourmt3Checkpoint(ckptPath)
    cacheKey = buildYourmt3CacheKey(path, device=device, adapterPath=adapterPath)
    with _YOURMT3_CACHE_LOCK:
        if _CACHED_YOURMT3 is not None and _CACHED_YOURMT3_KEY == cacheKey:
            return _CACHED_YOURMT3

        from engine.neural.yourmt3.YourMT3Runner import loadYourmt3Native

        _CACHED_YOURMT3 = None
        _CACHED_YOURMT3_KEY = None
        params = inspect.signature(loadYourmt3Native).parameters
        hasVarKw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "adapterPath" in params or hasVarKw:
            loaded = loadYourmt3Native(checkpointPath=path, device=device, adapterPath=adapterPath)
        else:
            loaded = loadYourmt3Native(checkpointPath=path, device=device)
        _CACHED_YOURMT3 = loaded
        _CACHED_YOURMT3_KEY = cacheKey
        return _CACHED_YOURMT3


def _toMonoFiniteFloat32(audio: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D (`(N, C)` or `(C, N)`) audio safely to finite mono `float32`."""
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:
        axis = 0 if (y.shape[0] <= 8 and y.shape[1] > y.shape[0]) else 1
        y = np.mean(y, axis=axis, dtype=np.float32)
    elif y.ndim != 1:
        raise ValueError(f"audio must be 1D or 2D, got shape {y.shape}")
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return y


def _prepareYourmt3AudioAndRms(audio: np.ndarray, sampleRate: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample mono audio to 16 kHz for YourMT3+ via shared `prepareAudio16kForYourmt3` parity helper."""
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    y = _toMonoFiniteFloat32(audio)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0].astype(np.float64)
    rmsDb = 20.0 * np.log10(np.maximum(rms, 1e-7))
    activeDb = rmsDb[rms > 1e-4]
    refPeakDb = (
        float(np.percentile(activeDb, 95))
        if len(activeDb) >= 8
        else (float(np.max(rmsDb)) if rmsDb.size > 0 else -60.0)
    )
    y16 = prepareAudio16kForYourmt3(y, sampleRate=sampleRate, targetSr=16000, applyQuietGain=True)
    return y16, rmsDb, refPeakDb


def _calibratedVelocityFromRms(t0: float, t1: float, rmsDb: np.ndarray, refPeakDb: float, sampleRate: int) -> int:
    if rmsDb.size == 0 or sampleRate <= 0 or not (math.isfinite(t0) and math.isfinite(t1) and math.isfinite(refPeakDb)):
        return 72
    f0 = max(0, min(len(rmsDb) - 1, int(round(t0 * sampleRate / 512.0))))
    f1 = max(f0 + 1, min(len(rmsDb), int(round(t1 * sampleRate / 512.0))))
    seg = rmsDb[f0:f1]
    fin = seg[np.isfinite(seg)]
    if fin.size == 0:
        return 72
    localDb = float(np.percentile(fin, 75))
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
    """Transcribe multi-instrument audio using Gate 0-B `b80_ps2` YourMT3+ MoE with NaN & EOF guards."""
    _requireAdapterFile(adapterPath)
    mono = _toMonoFiniteFloat32(audio)
    if mono.size < 2048 or float(np.max(np.abs(mono))) < 1e-6:
        return []

    y16, rmsDb, refPeakDb = _prepareYourmt3AudioAndRms(mono, sampleRate)
    audioEndSec = float(len(y16)) / 16000.0
    runner = _loadYourmt3Model(device=device, ckptPath=ckptPath, adapterPath=adapterPath)
    cacheSig = inspect.signature(transcribeYourmt3WithCache).parameters
    extraKw = {"preNormalized": True} if "preNormalized" in cacheSig else {}
    decoded = transcribeYourmt3WithCache(
        runner=runner,
        audio16k=y16,
        sr=16000,
        preset=preset,
        stateTensor=stateTensor,
        useFsm=useFsm,
        soloOverlapStride=soloOverlapStride,
        **extraKw,
    )

    rawNotes: list[RawMT3Note] = []
    for n in decoded.notes:
        if n.isDrum:
            continue
        p = int(n.midiPitch)
        if not (math.isfinite(float(n.onsetSec)) and math.isfinite(float(n.offsetSec))):
            continue
        t0 = max(0.0, float(n.onsetSec))
        if t0 >= audioEndSec:
            continue
        t1 = min(audioEndSec, float(n.offsetSec))
        onR, offR = round(t0, 4), round(t1, 4)
        if not (21 <= p <= 108) or (t1 - t0) < minDurationSec or offR <= onR:
            continue
        vel = _calibratedVelocityFromRms(t0, t1, rmsDb, refPeakDb, sampleRate)
        lp = float(n.tokenLogProb) if (n.tokenLogProb is not None and math.isfinite(float(n.tokenLogProb))) else None
        rawNotes.append(
            RawMT3Note(
                gmProgram=max(0, min(127, int(n.gmProgram))),
                isDrum=False,
                midiPitch=p,
                onsetSec=onR,
                offsetSec=offR,
                velocity=vel,
                channelId=int(n.channelId),
                tokenLogProb=round(lp, 5) if lp is not None else None,
                confidence=confidenceFromLogProb(lp),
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
    adapterPath: Path | None = None,
) -> CandidateNoteGraph:
    """WP-N4 Multi-Instrument Orchestral Neural AMT Frontend (`b80_ps2` + Token Grammar FSM + cache)."""
    rawNotes = transcribeOrchestraRawYourmt3(
        audio=audio,
        sampleRate=sampleRate,
        device=device,
        ckptPath=ckptPath,
        preset=preset,
        stateTensor=stateTensor,
        useFsm=useFsm,
        adapterPath=adapterPath,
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
