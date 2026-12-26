from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib.util
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import Field, model_validator

from engine.Config import DATA_DIR
from engine.coupled.TranskunCacheBridge import transcribeWithCacheAndPosteriors
from engine.Schema import CandidateNoteGraph, FrozenCamelModel, InstrumentationPreset, NoteEvent, PedalEvent, StructureMap
from engine.spectral.PianoHandSplitter import (  # noqa: F401  (re-exported hand-splitting DP)
    _handPartitionCost,
    _velocityToInitialDynamic,
    splitPianoHandsDp,
)

if TYPE_CHECKING:
    from engine.coupled.StateTensor import StateTensor
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior

_CACHED_TRANSKUN: tuple[Any, int] | None = None
_CACHED_TRANSKUN_KEY: tuple[str, str, str] | None = None
_FILE_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
_MAX_SHA256_CACHE = 256
_NON_PIANO_KEYS = ("harpsichord", "organ", "celesta", "accordion", "synth", "clav")
_HAND_HINTS = ("rh", "lh", "right", "left", "treble", "bass", "upper", "lower")
_CC_TO_PEDAL: dict[int, Literal["sustain", "sostenuto", "una_corda"]] = {64: "sustain", 66: "sostenuto", 67: "una_corda"}
_CAL_SCALAR_KEYS: dict[str, str] = {"s0_temperature": "s0Temperature", "s0Temperature": "s0Temperature", "s0_bias": "s0Bias", "s0Bias": "s0Bias"}
_ADAPTER_META_KEYS: frozenset[str] = frozenset({"arch_meta", "adapter_meta", "upsample_mode", "use_pixel_unshuffle", "usePixelUnshuffleSkip"})


def _normalizeDeviceKey(device: str) -> str:
    devStr = str(device).strip()
    return "cuda:0" if devStr == "cuda" else devStr


class RawPianoNote(FrozenCamelModel):
    midiPitch: int = Field(ge=21, le=108)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    velocity: int = Field(ge=1, le=127)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    pActive: float | None = Field(default=None, ge=0.0, le=1.0)
    boundaryEntropy: float | None = Field(default=None, ge=0.0)
    s0Nat: float | None = None

    @model_validator(mode="after")
    def _validateSpan(self) -> "RawPianoNote":
        if not (math.isfinite(self.onsetSec) and math.isfinite(self.offsetSec)) or self.offsetSec <= self.onsetSec:
            raise ValueError(f"offsetSec ({self.offsetSec}) must be finite and > onsetSec ({self.onsetSec})")
        for fld in (self.confidence, self.pActive, self.boundaryEntropy, self.s0Nat):
            if fld is not None and not math.isfinite(fld):
                raise ValueError("RawPianoNote optional fields must be finite when set")
        return self


class PedalSpan(FrozenCamelModel):
    ccNumber: Literal[64, 66, 67]
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validateSpan(self) -> "PedalSpan":
        if not (math.isfinite(self.startSec) and math.isfinite(self.endSec)) or self.endSec <= self.startSec:
            raise ValueError(f"PedalSpan endSec ({self.endSec}) must be finite and > startSec ({self.startSec})")
        return self


def _computeFileSha256(path: Path | None) -> str:
    """Compute streamed SHA-256 digest cached with bounded LRU-like FIFO eviction."""
    if path is None:
        return ""
    resolved = path.resolve()
    st = resolved.stat()
    statKey = (str(resolved), int(st.st_size), int(st.st_mtime_ns))
    cached = _FILE_SHA256_CACHE.get(statKey)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with resolved.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    digest = h.hexdigest()
    if len(_FILE_SHA256_CACHE) >= _MAX_SHA256_CACHE:
        _FILE_SHA256_CACHE.pop(next(iter(_FILE_SHA256_CACHE)), None)
    _FILE_SHA256_CACHE[statKey] = digest
    return digest


def getCachedTranskunKey() -> tuple[str, str, str] | None:
    """Return active `(ckptSha256, adapterSha256, device)` cache key, or None if cold."""
    return _CACHED_TRANSKUN_KEY


def _resolveTranskunWeightPath(pkgDir: Path) -> Path:
    """Locate gitignored Transkun 2.0 weights in `data/models/transkun/` with venv fallback."""
    candidates = [DATA_DIR / "models" / "transkun" / "2.0.pt", pkgDir / "pretrained" / "2.0.pt"]
    for cand in candidates:
        if cand.exists():
            return cand
    spec = importlib.util.find_spec("transkun")
    if spec is not None and spec.origin:
        extWeight = Path(spec.origin).resolve().parent / "pretrained" / "2.0.pt"
        if extWeight.exists():
            return extWeight
    raise FileNotFoundError(f"Transkun 2.0 weight missing; place `2.0.pt` at {candidates[0]}")


def _loadAdapterPayload(adapterPath: Path, device: str) -> dict[str, Any]:
    import torch
    if adapterPath.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file
        payload = load_file(str(adapterPath), device=str(device))
    else:
        raw = torch.load(str(adapterPath), map_location=device, weights_only=True)
        payload = raw["best_state_dict"] if isinstance(raw, dict) and isinstance(raw.get("best_state_dict"), dict) else (raw["state_dict"] if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict) else raw)
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Transkun adapter at {adapterPath} must be a non-empty tensor dict")
    return payload


def _resolveLoraKeys(pref: str, payload: dict[str, Any]) -> tuple[str, str, str]:
    return (
        f"{pref}.lora_A.weight" if f"{pref}.lora_A.weight" in payload else f"{pref}.lora_A",
        f"{pref}.lora_B.weight" if f"{pref}.lora_B.weight" in payload else f"{pref}.lora_B",
        f"{pref}.lora_alpha",
    )


def _extractLoraAlpha(val: Any, rank: int, pref: str) -> float:
    import torch
    alpha = float(val.item()) if isinstance(val, torch.Tensor) else float(val)
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"Invalid LoRA alpha {alpha} for '{pref}'")
    return alpha


def _validateLoraMatrices(pref: str, matA: Any, matB: Any, adapterPath: Path) -> int:
    import torch
    if matA.ndim != 2 or matB.ndim != 2 or int(matA.shape[0]) <= 0 or int(matB.shape[1]) != int(matA.shape[0]):
        raise ValueError(f"Invalid LoRA matrix shapes for '{pref}': A={tuple(matA.shape)}, B={tuple(matB.shape)}")
    if not (bool(torch.isfinite(matA).all()) and bool(torch.isfinite(matB).all())):
        raise ValueError(f"Non-finite LoRA tensor for '{pref}' in {adapterPath}")
    return int(matA.shape[0])


def _mergeOneLoraPair(pref: str, payload: dict[str, Any], modelState: dict[str, Any], adapterPath: Path) -> tuple[set[str], str]:
    import torch
    kA, kB, kAlpha = _resolveLoraKeys(pref, payload)
    if kA not in payload or kB not in payload:
        raise ValueError(f"Incomplete LoRA pair for '{pref}' in {adapterPath}")
    targetKey = f"{pref}.weight"
    if targetKey not in modelState:
        raise KeyError(f"LoRA target '{targetKey}' not found in Transkun model")
    tgt = modelState[targetKey]
    matA, matB = payload[kA].to(device=tgt.device, dtype=tgt.dtype), payload[kB].to(device=tgt.device, dtype=tgt.dtype)
    rank = _validateLoraMatrices(pref, matA, matB, adapterPath)
    alpha = _extractLoraAlpha(payload[kAlpha], rank, pref) if kAlpha in payload else float(rank)
    delta = (alpha / float(rank)) * (matB @ matA)
    if tgt.ndim > 2 and tuple(delta.shape) == (int(tgt.shape[0]), int(tgt[0].numel())):
        delta = delta.reshape(tgt.shape)
    if tuple(delta.shape) != tuple(tgt.shape) or not bool(torch.isfinite(delta).all()):
        raise ValueError(f"LoRA shape/finiteness mismatch for '{targetKey}': delta={tuple(delta.shape)} vs {tuple(tgt.shape)}")
    tgt.add_(delta)
    return {kA, kB, kAlpha}, targetKey


def _applyCalScalarKey(model: Any, key: str, tensor: Any, adapterPath: Path) -> bool:
    import torch
    calAttr = _CAL_SCALAR_KEYS.get(key)
    if calAttr is None:
        return False
    val = float(tensor.item()) if isinstance(tensor, torch.Tensor) else float(tensor)
    if not math.isfinite(val) or (calAttr == "s0Temperature" and val <= 0.0):
        raise ValueError(f"Invalid Transkun calibration '{key}'={val} in {adapterPath}")
    setattr(model, calAttr, val)
    return True


def _wantsPixelUnshuffle(payload: dict[str, Any]) -> bool:
    if any(str(k).startswith("backbone.upConv1dPixelShuffle.") for k in payload):
        return True
    meta = payload.get("arch_meta") or payload.get("adapter_meta")
    sources = (meta, payload) if isinstance(meta, dict) else (payload,)
    for src in sources:
        if src.get("use_pixel_unshuffle") or src.get("usePixelUnshuffleSkip") or src.get("upsample_mode") == "pixel_unshuffle":
            return True
    return False


def _configurePixelUnshuffleSkip(model: Any, payload: dict[str, Any], device: str) -> None:
    import torch.nn as nn
    if not _wantsPixelUnshuffle(payload) or not hasattr(model, "backbone"):
        return
    bb = model.backbone
    bb.usePixelUnshuffleSkip = True
    if hasattr(bb, "upConv1dPixelShuffle"):
        return
    w = payload.get("backbone.upConv1dPixelShuffle.weight")
    if hasattr(w, "shape") and len(w.shape) == 3:
        bb.upConv1dPixelShuffle = nn.Conv1d(
            int(w.shape[1]), int(w.shape[0]), kernel_size=int(w.shape[2]), bias=("backbone.upConv1dPixelShuffle.bias" in payload)
        ).to(device)
    elif hasattr(bb, "upConv1dSkip"):
        sk = bb.upConv1dSkip
        bb.upConv1dPixelShuffle = nn.Conv1d(sk.in_channels, sk.out_channels, kernel_size=sk.kernel_size, bias=sk.bias is not None).to(device)


def _copyDirectAdapterTensor(k: str, tensor: Any, modelState: dict[str, Any], loraTargets: set[str], adapterPath: Path) -> None:
    import torch
    if k in loraTargets:
        raise ValueError(f"Conflicting LoRA and direct weight override for '{k}' in {adapterPath}")
    if k not in modelState:
        raise KeyError(f"Unknown Transkun adapter key '{k}' in {adapterPath}")
    if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != tuple(modelState[k].shape):
        raise ValueError(f"Adapter tensor shape mismatch for '{k}' in {adapterPath}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"Non-finite adapter tensor for '{k}' in {adapterPath}")
    modelState[k].copy_(tensor.to(device=modelState[k].device, dtype=modelState[k].dtype))


def _applyTranskunAdapter(model: Any, adapterPath: Path, device: str, payload: dict[str, Any] | None = None) -> None:
    """H-11: Fail-loud Transkun adapter loader supporting LoRA (2D/Conv, PEFT/raw), PixelUnshuffle & direct deltas."""
    import torch
    data = _loadAdapterPayload(adapterPath, device) if payload is None else payload
    _configurePixelUnshuffleSkip(model, data, device)
    modelState = model.state_dict()
    sfxList = (".lora_A.weight", ".lora_B.weight", ".lora_A", ".lora_B")
    loraPrefixes = {k[: -len(sfx)] for k in data for sfx in sfxList if k.endswith(sfx)}
    consumed: set[str] = set(_ADAPTER_META_KEYS)
    loraTargets: set[str] = set()
    with torch.no_grad():
        for pref in sorted(loraPrefixes):
            keysUsed, targetKey = _mergeOneLoraPair(pref, data, modelState, adapterPath)
            consumed.update(keysUsed)
            loraTargets.add(targetKey)
        for k, tensor in data.items():
            if k not in consumed and not _applyCalScalarKey(model, k, tensor, adapterPath):
                _copyDirectAdapterTensor(k, tensor, modelState, loraTargets, adapterPath)


def _instantiateTranskunFromMeta(confPath: Path, weightPath: Path, adapterPath: Path | None, device: str) -> Any:
    import moduleconf, torch
    confMgr = moduleconf.parseFromFile(str(confPath))
    model = confMgr["Model"].module.TransKun(conf=confMgr["Model"].config).to(device)
    ckpt = torch.load(str(weightPath), map_location=device, weights_only=False)
    state = ckpt["best_state_dict"] if isinstance(ckpt, dict) and "best_state_dict" in ckpt else (ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt)
    model.load_state_dict(state, strict=True)
    if adapterPath is not None:
        _applyTranskunAdapter(model, adapterPath, device)
    model.eval()
    if hasattr(model, "backbone") and hasattr(model.backbone, "useGradientCheckpoint"):
        model.backbone.useGradientCheckpoint = False
    return model


def _loadTranskunModel(device: str = "cpu", weightPath: Path | None = None, adapterPath: Path | None = None) -> tuple[Any, int]:
    """Load and cache in-repo Transkun 2.0 keyed by `(ckptSha256, adapterSha256, normalizedDevice)`."""
    global _CACHED_TRANSKUN, _CACHED_TRANSKUN_KEY
    pkgDir = Path(__file__).resolve().parents[1] / "neural" / "transkun"
    confPath = pkgDir / "pretrained" / "2.0.conf"
    if not confPath.exists():
        raise FileNotFoundError(f"Transkun 2.0 config missing at {confPath}")
    resolvedWeight = weightPath.resolve() if weightPath is not None else _resolveTranskunWeightPath(pkgDir)
    if not resolvedWeight.exists():
        raise FileNotFoundError(f"Transkun 2.0 weight missing at {resolvedWeight}")
    if adapterPath is not None and not adapterPath.exists():
        raise FileNotFoundError(f"Transkun adapter weight missing at {adapterPath}")
    cacheKey = (_computeFileSha256(resolvedWeight), _computeFileSha256(adapterPath), _normalizeDeviceKey(device))
    if _CACHED_TRANSKUN is not None and _CACHED_TRANSKUN_KEY == cacheKey:
        return _CACHED_TRANSKUN
    _CACHED_TRANSKUN, _CACHED_TRANSKUN_KEY = None, None
    model = _instantiateTranskunFromMeta(confPath, resolvedWeight, adapterPath, device)
    _CACHED_TRANSKUN, _CACHED_TRANSKUN_KEY = (model, int(model.fs)), cacheKey
    return _CACHED_TRANSKUN


def _prepareMonoPianoAudio(audio: np.ndarray, sampleRate: int) -> np.ndarray:
    """Validate sampleRate & finiteness and downmix stereo `(2, N)` / `(N, 2)` to contiguous `float32`."""
    if int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be positive, got {sampleRate}")
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:
        if y.shape[0] <= 2 and y.shape[1] > 2:
            y = np.mean(y, axis=0, dtype=np.float32)
        elif y.shape[1] <= 2:
            y = np.mean(y, axis=1, dtype=np.float32)
        else:
            raise ValueError(f"Unsupported 2D audio shape {y.shape}; expected mono or stereo")
    elif y.ndim != 1:
        raise ValueError(f"Expected 1D/stereo audio array, got ndim={y.ndim}")
    if y.size > 0 and not bool(np.all(np.isfinite(y))):
        raise ValueError("audio contains non-finite values (NaN or Inf)")
    return np.ascontiguousarray(y, dtype=np.float32)


def _safeOptFloat(val: Any, lo: float | None = None, hi: float | None = None) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    f = float(val)
    if lo is not None:
        f = max(lo, f)
    return round(min(hi, f) if hi is not None else f, 4)


def _rawEventToNoteOrPedal(ev: Any, minDurationSec: float, minVelocity: int) -> tuple[RawPianoNote | None, PedalSpan | None]:
    p, rawStart, rawEnd = int(ev.pitch), float(ev.start), float(ev.end)
    if not (math.isfinite(rawStart) and math.isfinite(rawEnd)) or rawEnd <= max(0.0, rawStart):
        return None, None
    t0, t1 = max(0.0, rawStart), rawEnd
    if p in (-64, -66, -67):
        return None, PedalSpan(ccNumber=-p, startSec=t0, endSec=t1)  # type: ignore[arg-type]
    rawVel = float(ev.velocity)
    if not math.isfinite(rawVel) or rawVel < float(minVelocity) or not (21 <= p <= 108) or (t1 - t0) < minDurationSec:
        return None, None
    return RawPianoNote(
        midiPitch=p, onsetSec=t0, offsetSec=t1, velocity=int(round(max(1.0, min(127.0, rawVel)))),
        confidence=_safeOptFloat(getattr(ev, "pOnset", None), 0.0, 1.0), pActive=_safeOptFloat(getattr(ev, "pActive", None), 0.0, 1.0),
        boundaryEntropy=_safeOptFloat(getattr(ev, "hBound", None), 0.0, None), s0Nat=_safeOptFloat(getattr(ev, "s0Nat", None)),
    ), None


def _popNearestPosterior(byPitch: dict[int, list[Any]], midiPitch: int, onsetSec: float, tolSec: float = 0.015) -> Any | None:
    bucket = byPitch.get(midiPitch)
    if not bucket:
        return None
    bestIdx, bestDt = -1, tolSec + 1e-12
    for idx, rec in enumerate(bucket):
        dt = abs(float(rec.onsetSec) - onsetSec)
        if dt <= tolSec and dt < bestDt:
            bestIdx, bestDt = idx, dt
    return bucket.pop(bestIdx) if bestIdx >= 0 else None


def _syncFilteredPosteriors(
    rawEvents: list[Any], rawPosteriors: list[Any], minDurationSec: float, minVelocity: int, stateTensor: "StateTensor | None",
) -> tuple[list[RawPianoNote], list[PedalSpan]]:
    """Filter raw Transkun events and synchronize `stateTensor.posteriors` 1-to-1 with kept notes."""
    srcPosts = list(rawPosteriors) if rawPosteriors else (list(stateTensor.posteriors) if stateTensor is not None else [])
    byPitch: dict[int, list[Any]] = {}
    for rec in srcPosts:
        byPitch.setdefault(int(rec.midiPitch), []).append(rec)
    keptPairs: list[tuple[RawPianoNote, Any | None]] = []
    pedals: list[PedalSpan] = []
    for ev in rawEvents:
        noteItem, pedalItem = _rawEventToNoteOrPedal(ev, minDurationSec, minVelocity)
        if noteItem is not None:
            keptPairs.append((noteItem, _popNearestPosterior(byPitch, noteItem.midiPitch, noteItem.onsetSec)))
        elif pedalItem is not None:
            pedals.append(pedalItem)
    keptPairs.sort(key=lambda pair: (pair[0].onsetSec, pair[0].midiPitch))
    pedals.sort(key=lambda s: s.startSec)
    if stateTensor is not None:
        stateTensor.posteriors = [rec for _, rec in keptPairs if rec is not None]
    return [n for n, _ in keptPairs], pedals


def transcribePianoRawTranskun(
    audio: np.ndarray, sampleRate: int = 44100, minDurationSec: float = 0.025, minVelocity: int = 8,
    device: str = "cpu", stateTensor: "StateTensor | None" = None, adapterPath: Path | None = None,
    computeMarginals: bool = True, timeScale: float = 1.0,
) -> tuple[list[RawPianoNote], list[PedalSpan]]:
    """Transcribe unified 88-key piano using Transkun 2.0 with clean stereo downmix, clip-only norm & synced posteriors."""
    y = _prepareMonoPianoAudio(audio, sampleRate)
    minSamples = max(256, int(round(0.023 * sampleRate)))
    if len(y) < minSamples or float(np.max(np.abs(y))) < 1e-6:
        return [], []
    import torch
    model, targetFs = _loadTranskunModel(device=device, adapterPath=adapterPath)
    if sampleRate != targetFs:
        import soxr
        y = soxr.resample(y, sampleRate, targetFs).astype(np.float32)
    peak = float(np.max(np.abs(y)))
    if peak > 1.0:
        y = (y / peak * 0.95).astype(np.float32)
    elif 0.025 <= peak < 0.25:
        y = (y * (1.0 + 1.8 * ((0.25 - peak) / 0.225) ** 2)).astype(np.float32)
    x = torch.from_numpy(y[:, None]).to(device)
    bridgeKw = {"timeScale": timeScale} if abs(float(timeScale) - 1.0) > 1e-9 else {}
    with torch.no_grad():
        rawEvents, rawPosteriors = transcribeWithCacheAndPosteriors(
            model=model, x=x, stateTensor=stateTensor, computeMarginals=computeMarginals, **bridgeKw,
        )
    return _syncFilteredPosteriors(rawEvents, rawPosteriors, minDurationSec, minVelocity, stateTensor)


def _resampleAudioForTuning(yF32: np.ndarray, sampleRate: int, tuningCents: float) -> tuple[np.ndarray, float]:
    tc = float(tuningCents)
    if not math.isfinite(tc):
        raise ValueError(f"tuningCents must be finite, got {tuningCents!r}")
    if abs(tc) < 6.0 or len(yF32) < max(256, int(round(0.023 * sampleRate))):
        return yF32, 1.0
    import soxr
    ratio = float(2.0 ** (tc / 1200.0))
    return soxr.resample(yF32, float(sampleRate) / ratio, float(sampleRate)).astype(np.float32), ratio


def _rescaleViewNotes(notes: list[RawPianoNote], invRatio: float) -> list[RawPianoNote]:
    return [RawPianoNote(
        midiPitch=n.midiPitch, onsetSec=round(n.onsetSec * invRatio, 4),
        offsetSec=round(max(n.onsetSec * invRatio + 0.025, n.offsetSec * invRatio), 4),
        velocity=n.velocity, confidence=n.confidence, pActive=n.pActive, boundaryEntropy=n.boundaryEntropy, s0Nat=n.s0Nat,
    ) for n in notes]


def _rescaleTuningOutputs(
    notes: list[RawPianoNote], pedals: list[PedalSpan], stateTensor: "StateTensor | None", invRatio: float,
) -> tuple[list[RawPianoNote], list[PedalSpan]]:
    scaledPedals = [PedalSpan(ccNumber=p.ccNumber, startSec=round(p.startSec * invRatio, 4), endSec=round(max(p.startSec * invRatio + 0.04, p.endSec * invRatio), 4)) for p in pedals]
    if stateTensor is not None and stateTensor.posteriors:
        stateTensor.posteriors = [replace(
            r, onsetSec=round(float(r.onsetSec) * invRatio, 4),
            offsetSec=round(max(float(r.onsetSec) * invRatio + 1e-4, float(r.offsetSec) * invRatio), 4),
            acousticOffsetSec=round(max(float(r.onsetSec) * invRatio + 1e-4, float(r.acousticOffsetSec) * invRatio), 4),
            notatedOffsetSec=round(max(float(r.onsetSec) * invRatio + 1e-4, float(r.notatedOffsetSec) * invRatio), 4),
        ) for r in stateTensor.posteriors]
    return _rescaleViewNotes(notes, invRatio), scaledPedals


def _runTunedRawTranskun(
    audio: np.ndarray, sampleRate: int, device: str, stateTensor: "StateTensor | None", adapterPath: Path | None, tuningCents: float,
) -> tuple[list[RawPianoNote], list[PedalSpan]]:
    tc = float(tuningCents)
    if not math.isfinite(tc):
        raise ValueError(f"tuningCents must be finite, got {tuningCents!r}")
    if abs(tc) < 6.0:
        return transcribePianoRawTranskun(audio=audio, sampleRate=sampleRate, device=device, stateTensor=stateTensor, adapterPath=adapterPath)
    yWork, ratio = _resampleAudioForTuning(_prepareMonoPianoAudio(audio, sampleRate), sampleRate, tc)
    rawNotes, pedals = transcribePianoRawTranskun(audio=yWork, sampleRate=sampleRate, device=device, stateTensor=stateTensor, adapterPath=adapterPath, timeScale=ratio)
    return _rescaleTuningOutputs(rawNotes, pedals, stateTensor, 1.0 / ratio) if abs(ratio - 1.0) > 1e-9 else (rawNotes, pedals)


def transcribePianoPhysicsMultiview(
    audio: np.ndarray, sampleRate: int = 44100, tuningCents: float = 0.0, hallRt60Sec: float = 0.0,
    device: str = "cpu", enableMultiview: bool = True,
    precomputedViews: dict[int, tuple[list[RawPianoNote], list[PedalSpan]]] | None = None,
    stateTensor: "StateTensor | None" = None, adapterPath: Path | None = None,
) -> tuple[dict[int, list[RawPianoNote]], list[PedalSpan]]:
    if precomputedViews is not None:
        if not precomputedViews:
            return {}, []
        vNotes = {int(k): list(v[0]) for k, v in precomputedViews.items()}
        primKey = 2 if 2 in precomputedViews else (1 if 1 in precomputedViews else next(iter(precomputedViews)))
        return vNotes, list(precomputedViews[primKey][1])
    yF32 = _prepareMonoPianoAudio(audio, sampleRate)
    notesV1, pedalsV1 = transcribePianoRawTranskun(audio=yF32, sampleRate=sampleRate, device=device, stateTensor=stateTensor, adapterPath=adapterPath)
    views: dict[int, list[RawPianoNote]] = {1: notesV1}
    if not enableMultiview or len(yF32) < sampleRate * 4:
        return views, pedalsV1
    yWork, ratio = _resampleAudioForTuning(yF32, sampleRate, tuningCents)
    if abs(ratio - 1.0) > 1e-9:
        notesV2St, _ = transcribePianoRawTranskun(audio=yWork, sampleRate=sampleRate, device=device, adapterPath=adapterPath, timeScale=ratio)
        views[2] = _rescaleViewNotes(notesV2St, 1.0 / ratio)
    if float(hallRt60Sec) >= 1.25:
        from engine.ingress.HallReverb import HallAcousticProfile, applyCausalHallDereverb, computeDereverbAlphaSub
        rawProf = HallAcousticProfile(rt60Sec=min(4.5, max(0.15, float(hallRt60Sec))))
        yDerev = applyCausalHallDereverb(yWork, rawProf, sampleRate=sampleRate)
        if stateTensor is not None:
            setattr(stateTensor, "dereverbedProfile", rawProf.model_copy(update={"alreadyDereverbedFraction": computeDereverbAlphaSub(rawProf)}))
        notesV3St, _ = transcribePianoRawTranskun(audio=yDerev, sampleRate=sampleRate, device=device, adapterPath=adapterPath, timeScale=ratio)
        views[3] = _rescaleViewNotes(notesV3St, 1.0 / ratio)
    return views, pedalsV1


def isSoloPianoPreset(preset: InstrumentationPreset) -> bool:
    """Return True only when the preset represents a single solo acoustic piano (1 or 2 RH/LH staves)."""
    insts = preset.instruments
    if not insts or len(insts) > 2:
        return False
    for inst in insts:
        txt = f"{inst.id} {inst.name}".lower()
        if inst.family != "keyboard" or int(inst.midiProgram) not in (1, 2, 3):
            return False
        if any(tok in txt for tok in _NON_PIANO_KEYS):
            return False
    if len(insts) == 2:
        ids = {i.id.lower() for i in insts}
        if ids == {"piano_rh", "piano_lh"}:
            return True
        return all(any(h in f"{i.id} {i.name}".lower() for h in _HAND_HINTS) for i in insts)
    return True


def _clampPedalSpans(pedals: list[PedalSpan], maxDur: float) -> list[PedalSpan]:
    return [PedalSpan(ccNumber=p.ccNumber, startSec=round(p.startSec, 4), endSec=round(min(p.endSec, maxDur), 4)) for p in pedals if round(min(p.endSec, maxDur), 4) - round(p.startSec, 4) >= 0.04]


def _pedalSpansToEvents(pedals: list[PedalSpan], maxDur: float | None = None) -> list[PedalEvent]:
    spans = _clampPedalSpans(pedals, maxDur) if maxDur is not None else pedals
    return [PedalEvent(ccNumber=p.ccNumber, pedalType=_CC_TO_PEDAL[p.ccNumber], startSec=round(p.startSec, 4), endSec=round(p.endSec, 4)) for p in spans if (p.endSec - p.startSec) >= 0.04]


def _buildSingleStaffPianoNotes(rawNotes: list[RawPianoNote], singleId: str, maxDur: float) -> list[NoteEvent]:
    notes: list[NoteEvent] = []
    for rn in rawNotes:
        t0 = round(rn.onsetSec, 4)
        if t0 >= maxDur - 1e-4:
            continue
        t1 = round(min(maxDur, max(t0 + 0.025, rn.offsetSec)), 4)
        if t1 > t0:
            notes.append(NoteEvent(
                instrumentId=singleId, midiPitch=rn.midiPitch, onsetSec=t0, offsetSec=t1, velocity=rn.velocity,
                confidence=round(float(np.clip(rn.confidence, 0.0, 1.0)), 4) if rn.confidence is not None else 0.5,
                voice=1, dynamic=_velocityToInitialDynamic(rn.velocity), articulation="none", source="neural_piano",
            ))
    return notes


def transcribeSoloPianoNeural(
    audio: np.ndarray, structure: StructureMap, preset: InstrumentationPreset,
    sampleRate: int = 44100, device: str = "cpu", prior: "OrchestrationPrior | None" = None,
    stateTensor: "StateTensor | None" = None, adapterPath: Path | None = None, tuningCents: float = 0.0,
) -> tuple[CandidateNoteGraph, list[PedalSpan]]:
    """Gate 1 Solo Piano Neural AMT Frontend preserving full `StructureMap` timing, 440Hz tuning & pedal events."""
    if not preset.instruments:
        raise ValueError("preset.instruments must be non-empty")
    rawNotes, pedals = _runTunedRawTranskun(audio, sampleRate, device, stateTensor, adapterPath, tuningCents)
    instIds, maxDur = [i.id for i in preset.instruments], float(structure.durationSec)
    if "piano_rh" in instIds and "piano_lh" in instIds:
        notes = splitPianoHandsDp(rawNotes, rhId="piano_rh", lhId="piano_lh", prior=prior, durationSec=maxDur)
    elif len(instIds) == 2:
        sortedInsts = sorted(preset.instruments, key=lambda i: (i.midiMax, i.midiMin, i.id))
        notes = splitPianoHandsDp(rawNotes, rhId=sortedInsts[1].id, lhId=sortedInsts[0].id, prior=prior, durationSec=maxDur)
    else:
        notes = _buildSingleStaffPianoNotes(rawNotes, instIds[0], maxDur)
    counts: dict[str, int] = {i.id: 0 for i in preset.instruments}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    clampedPedals = _clampPedalSpans(pedals, maxDur)
    graph = CandidateNoteGraph(
        presetName=preset.name, durationSec=structure.durationSec, tempoBpm=structure.globalTempoBpm,
        timeSigNum=structure.globalTimeSigNum, timeSigDen=structure.globalTimeSigDen,
        keyFifths=structure.globalKeyFifths, keyMode=structure.globalKeyMode,
        beatTimesSec=list(structure.beatTimesSec), downbeatBeatIndices=list(structure.downbeatBeatIndices),
        tempoChanges=list(structure.tempoChanges), regimeBoundariesSec=list(structure.regimeBoundariesSec),
        leadInSec=float(structure.leadInSec), pedals=_pedalSpansToEvents(clampedPedals),
        notes=notes, nmfReconstructionError=0.0, notesPerInstrument=counts,
    )
    return graph, clampedPedals
