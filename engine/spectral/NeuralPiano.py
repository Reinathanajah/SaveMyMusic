"""Transkun V2 Solo Piano Neural AMT Frontend with 440Hz tuning calibration and hand splitting."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib.util
import math
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import Field, model_validator

from engine.Config import DATA_DIR
from engine.coupled.TranskunCacheBridge import transcribeWithCacheAndPosteriors
from engine.Schema import CandidateNoteGraph, FrozenCamelModel, InstrumentationPreset, NoteEvent, PedalEvent, StructureMap
from engine.spectral.DilatedTcn import styleFilmScope
from engine.spectral.PianoHandSplitter import (
    _velocityToInitialDynamic,
    splitPianoHandsDp,
)
from engine.spectral.TranskunAdapter import applyTranskunAdapter as _applyTranskunAdapter
from engine.style.StylePrior import StylePriorBundle, inferStyleContext

if TYPE_CHECKING:
    from engine.coupled.StateTensor import StateTensor
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior

_CACHED_TRANSKUN: tuple[Any, int] | None = None
_CACHED_TRANSKUN_KEY: tuple[str, str, str] | None = None
_TRANSKUN_CACHE_LOCK = threading.Lock()
_FILE_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
_MAX_SHA256_CACHE = 256
_NON_PIANO_KEYS = ("harpsichord", "organ", "celesta", "accordion", "synth", "clav")
_HAND_HINTS = ("rh", "lh", "right", "left", "treble", "bass", "upper", "lower")
_CC_TO_PEDAL: dict[int, Literal["sustain", "sostenuto", "una_corda"]] = {64: "sustain", 66: "sostenuto", 67: "una_corda"}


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
    if path is None:
        return ""
    resolved = path.resolve()
    st = resolved.stat()
    statKey = (str(resolved), int(st.st_size), int(st.st_mtime_ns))
    if statKey in _FILE_SHA256_CACHE:
        return _FILE_SHA256_CACHE[statKey]
    h = hashlib.sha256()
    with resolved.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    digest = h.hexdigest()
    if len(_FILE_SHA256_CACHE) >= _MAX_SHA256_CACHE:
        _FILE_SHA256_CACHE.pop(next(iter(_FILE_SHA256_CACHE)), None)
    _FILE_SHA256_CACHE[statKey] = digest
    return digest


def _resolveTranskunWeightPath(pkgDir: Path) -> Path:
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


def _instantiateTranskunFromMeta(confPath: Path, weightPath: Path, adapterPath: Path | None, device: str) -> Any:
    import moduleconf
    import torch

    confMgr = moduleconf.parseFromFile(str(confPath))
    model = confMgr["Model"].module.TransKun(conf=confMgr["Model"].config).to(device)
    ckpt = torch.load(str(weightPath), map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "best_state_dict" in ckpt:
        state = ckpt["best_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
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
    from engine.coupled.DomainFusionContract import resolveInferenceDevice
    effDevice = resolveInferenceDevice(device)
    pkgDir = Path(__file__).resolve().parents[1] / "neural" / "transkun"
    confPath = pkgDir / "pretrained" / "2.0.conf"
    if not confPath.exists():
        raise FileNotFoundError(f"Transkun 2.0 config missing at {confPath}")
    resolvedWeight = weightPath.resolve() if weightPath is not None else _resolveTranskunWeightPath(pkgDir)
    if not resolvedWeight.exists():
        raise FileNotFoundError(f"Transkun 2.0 weight missing at {resolvedWeight}")
    if adapterPath is not None and not adapterPath.exists():
        raise FileNotFoundError(f"Transkun adapter weight missing at {adapterPath}")
    cacheKey = (_computeFileSha256(resolvedWeight), _computeFileSha256(adapterPath), _normalizeDeviceKey(effDevice))
    with _TRANSKUN_CACHE_LOCK:
        if _CACHED_TRANSKUN is not None and _CACHED_TRANSKUN_KEY == cacheKey:
            return _CACHED_TRANSKUN
        _CACHED_TRANSKUN = None
        _CACHED_TRANSKUN_KEY = None
        model = _instantiateTranskunFromMeta(confPath, resolvedWeight, adapterPath, effDevice)
        _CACHED_TRANSKUN = (model, int(model.fs))
        _CACHED_TRANSKUN_KEY = cacheKey
        return _CACHED_TRANSKUN


def _prepareMonoPianoAudio(audio: np.ndarray, sampleRate: int) -> np.ndarray:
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
    p = int(ev.pitch)
    rawStart = float(ev.start)
    rawEnd = float(ev.end)
    if not (math.isfinite(rawStart) and math.isfinite(rawEnd)) or rawEnd <= max(0.0, rawStart):
        return None, None
    t0 = max(0.0, rawStart)
    t1 = rawEnd
    if p in (-64, -66, -67):
        return None, PedalSpan(ccNumber=-p, startSec=t0, endSec=t1)  # type: ignore[arg-type]
    rawVel = float(ev.velocity)
    if not math.isfinite(rawVel) or rawVel < float(minVelocity) or not (21 <= p <= 108) or (t1 - t0) < minDurationSec:
        return None, None
    return (
        RawPianoNote(
            midiPitch=p,
            onsetSec=t0,
            offsetSec=t1,
            velocity=int(round(max(1.0, min(127.0, rawVel)))),
            confidence=_safeOptFloat(getattr(ev, "pOnset", None), 0.0, 1.0),
            pActive=_safeOptFloat(getattr(ev, "pActive", None), 0.0, 1.0),
            boundaryEntropy=_safeOptFloat(getattr(ev, "hBound", None), 0.0, None),
            s0Nat=_safeOptFloat(getattr(ev, "s0Nat", None)),
        ),
        None,
    )


def _syncFilteredPosteriors(
    rawEvents: list[Any],
    rawPosteriors: list[Any],
    minDurationSec: float,
    minVelocity: int,
    stateTensor: StateTensor | None,
) -> tuple[list[RawPianoNote], list[PedalSpan]]:
    if rawPosteriors:
        srcPosts = list(rawPosteriors)
    elif stateTensor is not None:
        srcPosts = list(stateTensor.posteriors)
    else:
        srcPosts = []
    byPitch: dict[int, list[Any]] = {}
    for rec in srcPosts:
        byPitch.setdefault(int(rec.midiPitch), []).append(rec)
    keptPairs: list[tuple[RawPianoNote, Any]] = []
    pedals: list[PedalSpan] = []
    for ev in rawEvents:
        noteItem, pedalItem = _rawEventToNoteOrPedal(ev, minDurationSec, minVelocity)
        if noteItem is not None:
            bucket = byPitch.get(noteItem.midiPitch)
            matched = None
            if bucket:
                bestIdx = -1
                bestDt = 0.015 + 1e-12
                for idx, rec in enumerate(bucket):
                    dt = abs(float(rec.onsetSec) - noteItem.onsetSec)
                    if dt <= 0.015 and dt < bestDt:
                        bestIdx = idx
                        bestDt = dt
                if bestIdx >= 0:
                    matched = bucket.pop(bestIdx)
            keptPairs.append((noteItem, matched))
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
    """Transcribe unified 88-key piano using Transkun 2.0 with clean stereo downmix & synced posteriors."""
    y = _prepareMonoPianoAudio(audio, sampleRate)
    if len(y) < max(256, int(round(0.023 * sampleRate))) or float(np.max(np.abs(y))) < 1e-6:
        return [], []
    import torch
    from engine.coupled.DomainFusionContract import resolveInferenceDevice
    effDevice = resolveInferenceDevice(device)
    model, targetFs = _loadTranskunModel(device=effDevice, adapterPath=adapterPath)
    if sampleRate != targetFs:
        import soxr
        y = soxr.resample(y, sampleRate, targetFs).astype(np.float32)
    from engine.ingress.FFmpegLoader import applySoftKneeQuietGain
    y = applySoftKneeQuietGain(y, peakCap=0.95)
    x = torch.from_numpy(y[:, None]).to(effDevice)
    bridgeKw = {"timeScale": timeScale} if abs(float(timeScale) - 1.0) > 1e-9 else {}
    with torch.no_grad():
        rawEvents, rawPosteriors = transcribeWithCacheAndPosteriors(
            model=model, x=x, stateTensor=stateTensor, computeMarginals=computeMarginals, **bridgeKw,
        )
    return _syncFilteredPosteriors(rawEvents, rawPosteriors, minDurationSec, minVelocity, stateTensor)


def _runTunedRawTranskun(
    audio: np.ndarray, sampleRate: int, device: str, stateTensor: "StateTensor | None", adapterPath: Path | None, tuningCents: float,
) -> tuple[list[RawPianoNote], list[PedalSpan]]:
    tc = float(tuningCents)
    if not math.isfinite(tc):
        raise ValueError(f"tuningCents must be finite, got {tuningCents!r}")
    if abs(tc) < 6.0:
        return transcribePianoRawTranskun(audio=audio, sampleRate=sampleRate, device=device, stateTensor=stateTensor, adapterPath=adapterPath)
    yF32 = _prepareMonoPianoAudio(audio, sampleRate)
    if len(yF32) < max(256, int(round(0.023 * sampleRate))):
        return [], []
    import soxr
    ratio = float(2.0 ** (tc / 1200.0))
    yWork = soxr.resample(yF32, float(sampleRate) / ratio, float(sampleRate)).astype(np.float32)
    rawNotes, pedals = transcribePianoRawTranskun(audio=yWork, sampleRate=sampleRate, device=device, stateTensor=stateTensor, adapterPath=adapterPath, timeScale=ratio)
    invRatio = 1.0 / ratio
    if stateTensor is not None and stateTensor.posteriors:
        stateTensor.posteriors = [replace(
            r, onsetSec=round(float(r.onsetSec) * invRatio, 4),
            offsetSec=round(max(float(r.onsetSec) * invRatio + 1e-4, float(r.offsetSec) * invRatio), 4),
            acousticOffsetSec=round(max(float(r.onsetSec) * invRatio + 1e-4, float(r.acousticOffsetSec) * invRatio), 4),
            notatedOffsetSec=round(max(float(r.onsetSec) * invRatio + 1e-4, float(r.notatedOffsetSec) * invRatio), 4),
        ) for r in stateTensor.posteriors]
    scaledNotes = [RawPianoNote(
        midiPitch=n.midiPitch, onsetSec=round(n.onsetSec * invRatio, 4),
        offsetSec=round(max(n.onsetSec * invRatio + 0.025, n.offsetSec * invRatio), 4),
        velocity=n.velocity, confidence=n.confidence, pActive=n.pActive, boundaryEntropy=n.boundaryEntropy, s0Nat=n.s0Nat,
    ) for n in rawNotes]
    scaledPedals = [PedalSpan(ccNumber=p.ccNumber, startSec=round(p.startSec * invRatio, 4), endSec=round(max(p.startSec * invRatio + 0.04, p.endSec * invRatio), 4)) for p in pedals]
    return scaledNotes, scaledPedals


def isSoloPianoPreset(preset: InstrumentationPreset) -> bool:
    insts = preset.instruments
    if not insts or len(insts) > 2:
        return False
    for inst in insts:
        txt = f"{inst.id} {inst.name}".lower()
        if inst.family != "keyboard" or int(inst.midiProgram) not in (1, 2, 3) or any(tok in txt for tok in _NON_PIANO_KEYS):
            return False
    if len(insts) == 2:
        ids = {i.id.lower() for i in insts}
        return ids == {"piano_rh", "piano_lh"} or all(any(h in f"{i.id} {i.name}".lower() for h in _HAND_HINTS) for i in insts)
    return True


def _clampPedalSpans(pedals: list[PedalSpan], maxDur: float) -> list[PedalSpan]:
    clamped: list[PedalSpan] = []
    for p in pedals:
        s0 = round(p.startSec, 4)
        e0 = round(min(p.endSec, maxDur), 4)
        if e0 - s0 >= 0.04:
            clamped.append(PedalSpan(ccNumber=p.ccNumber, startSec=s0, endSec=e0))
    return clamped


def _pedalSpansToEvents(pedals: list[PedalSpan]) -> list[PedalEvent]:
    events: list[PedalEvent] = []
    for p in pedals:
        if (p.endSec - p.startSec) >= 0.04:
            events.append(
                PedalEvent(
                    ccNumber=p.ccNumber,
                    pedalType=_CC_TO_PEDAL[p.ccNumber],
                    startSec=round(p.startSec, 4),
                    endSec=round(p.endSec, 4),
                )
            )
    return events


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
    styleBundle: StylePriorBundle | None = None,
) -> tuple[CandidateNoteGraph, list[PedalSpan]]:
    """Solo Piano Neural AMT Frontend preserving `StructureMap` timing, 440Hz tuning & pedal events."""
    if not preset.instruments:
        raise ValueError("preset.instruments must be non-empty")
    rawNotes, pedals = _runTunedRawTranskun(audio, sampleRate, device, stateTensor, adapterPath, tuningCents)
    instIds = [i.id for i in preset.instruments]
    maxDur = float(structure.durationSec)
    sustainSpans = [(p.startSec, p.endSec) for p in pedals if p.ccNumber == 64 and p.endSec > p.startSec]
    handFilm = (
        inferStyleContext(rawNotes, styleBundle, tempoBpm=structure.globalTempoBpm).filmByHead
        if (styleBundle is not None and rawNotes)
        else None
    )
    with styleFilmScope(handFilm):
        if "piano_rh" in instIds and "piano_lh" in instIds:
            notes = splitPianoHandsDp(rawNotes, rhId="piano_rh", lhId="piano_lh", prior=prior, durationSec=maxDur, pedalIntervals=sustainSpans)
        elif len(instIds) == 2:
            sortedInsts = sorted(preset.instruments, key=lambda i: (i.midiMax, i.midiMin, i.id))
            notes = splitPianoHandsDp(rawNotes, rhId=sortedInsts[1].id, lhId=sortedInsts[0].id, prior=prior, durationSec=maxDur, pedalIntervals=sustainSpans)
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
        notes=notes, notesPerInstrument=counts,
    )
    return graph, clampedPedals
