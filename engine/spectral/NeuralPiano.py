from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from engine.Config import DATA_DIR
from engine.coupled.TranskunCacheBridge import transcribeWithCacheAndPosteriors
from engine.Schema import CandidateNoteGraph, FrozenCamelModel, InstrumentationPreset, NoteEvent, StructureMap
from engine.spectral.PianoHandSplitter import (  # noqa: F401  (re-exported hand-splitting DP)
    _handPartitionCost,
    _velocityToInitialDynamic,
    splitPianoHandsDp,
)

if TYPE_CHECKING:
    from engine.coupled.StateTensor import StateTensor
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior

# Module-level single-slot cached Transkun 2.0 model keyed by (ckpt_sha256, adapter_sha256, device)
_CACHED_TRANSKUN: tuple[Any, int] | None = None
_CACHED_TRANSKUN_KEY: tuple[str, str, str] | None = None
_FILE_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


class RawPianoNote(FrozenCamelModel):
    midiPitch: int
    onsetSec: float
    offsetSec: float
    velocity: int
    confidence: float | None = None
    pActive: float | None = None
    boundaryEntropy: float | None = None
    s0Nat: float | None = None


class PedalSpan(FrozenCamelModel):
    ccNumber: int  # 64 = sustain, 67 = una corda
    startSec: float
    endSec: float


def _computeFileSha256(path: Path | None) -> str:
    """Compute streamed SHA-256 digest cached by `(resolved_path, size, mtime_ns)`."""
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
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    _FILE_SHA256_CACHE[statKey] = digest
    return digest


def getCachedTranskunKey() -> tuple[str, str, str] | None:
    """Return active `(ckpt_sha256, adapter_sha256, device)` cache key, or None if cold."""
    return _CACHED_TRANSKUN_KEY


def _resolveTranskunWeightPath(pkgDir: Path) -> Path:
    """Locate gitignored Transkun 2.0 weights in `data/models/transkun/` with venv fallback."""
    candidates = [
        DATA_DIR / "models" / "transkun" / "2.0.pt",
        pkgDir / "pretrained" / "2.0.pt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    try:
        import transkun as _extTranskun

        extWeight = Path(_extTranskun.__file__).resolve().parent / "pretrained" / "2.0.pt"
        if extWeight.exists():
            return extWeight
    except ImportError:
        pass
    raise FileNotFoundError(
        f"Transkun 2.0 weight missing; place `2.0.pt` at {candidates[0]}"
    )


def _loadAdapterPayload(adapterPath: Path, device: str) -> dict[str, Any]:
    import torch

    suffix = adapterPath.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file

        payload = load_file(str(adapterPath), device=str(device))
    else:
        raw = torch.load(str(adapterPath), map_location=device, weights_only=True)
        payload = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict) else raw
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Transkun adapter at {adapterPath} must be a non-empty tensor dict")
    return payload


def _mergeOneLoraPair(pref: str, payload: dict[str, Any], modelState: dict[str, Any], adapterPath: Path) -> set[str]:
    kA, kB, kAlpha = f"{pref}.lora_A", f"{pref}.lora_B", f"{pref}.lora_alpha"
    if kA not in payload or kB not in payload:
        raise ValueError(f"Incomplete LoRA pair for '{pref}' in {adapterPath}")
    targetKey = f"{pref}.weight"
    if targetKey not in modelState:
        raise KeyError(f"LoRA target '{targetKey}' not found in Transkun model")
    tgt = modelState[targetKey]
    matA = payload[kA].to(device=tgt.device, dtype=tgt.dtype)
    matB = payload[kB].to(device=tgt.device, dtype=tgt.dtype)
    rank = int(matA.shape[0])
    if rank <= 0:
        raise ValueError(f"Invalid LoRA rank {rank} for '{pref}'")
    alpha = float(payload[kAlpha].item()) if kAlpha in payload else float(rank)
    delta = (alpha / float(rank)) * (matB @ matA)
    if tuple(delta.shape) != tuple(tgt.shape):
        raise ValueError(f"LoRA shape mismatch for '{targetKey}': delta={tuple(delta.shape)} vs {tuple(tgt.shape)}")
    tgt.add_(delta)
    return {kA, kB, kAlpha}


def _applyTranskunAdapter(model: Any, adapterPath: Path, device: str) -> None:
    """H-11: Real fail-loud Transkun adapter loader supporting LoRA (lora_A/lora_B) & direct weight deltas."""
    import torch

    payload = _loadAdapterPayload(adapterPath, device)
    modelState = model.state_dict()
    loraPrefixes = {k[: -len(sfx)] for k in payload for sfx in (".lora_A", ".lora_B") if k.endswith(sfx)}
    consumed: set[str] = set()

    with torch.no_grad():
        for pref in sorted(loraPrefixes):
            consumed.update(_mergeOneLoraPair(pref, payload, modelState, adapterPath))
        for k, tensor in payload.items():
            if k in consumed:
                continue
            if k not in modelState:
                raise KeyError(f"Unknown Transkun adapter key '{k}' in {adapterPath}")
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != tuple(modelState[k].shape):
                raise ValueError(f"Adapter tensor shape mismatch for '{k}' in {adapterPath}")
            modelState[k].copy_(tensor.to(device=modelState[k].device, dtype=modelState[k].dtype))


def _loadTranskunModel(
    device: str = "cpu",
    weightPath: Path | None = None,
    adapterPath: Path | None = None,
) -> tuple[Any, int]:
    """Load and cache in-repo Transkun 2.0 keyed by `(ckpt_sha256, adapter_sha256, device)`."""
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

    cacheKey = (
        _computeFileSha256(resolvedWeight),
        _computeFileSha256(adapterPath),
        str(device),
    )
    if _CACHED_TRANSKUN is not None and _CACHED_TRANSKUN_KEY == cacheKey:
        return _CACHED_TRANSKUN

    # Single-slot eviction prevents RAM doubling across device/checkpoint switches.
    _CACHED_TRANSKUN = None
    _CACHED_TRANSKUN_KEY = None

    import moduleconf
    import torch

    confMgr = moduleconf.parseFromFile(str(confPath))
    modelCls = confMgr["Model"].module.TransKun
    modelConf = confMgr["Model"].config

    checkpoint = torch.load(str(resolvedWeight), map_location=device, weights_only=False)
    model = modelCls(conf=modelConf).to(device)
    state = checkpoint["best_state_dict"] if "best_state_dict" in checkpoint else checkpoint["state_dict"]
    model.load_state_dict(state, strict=True)
    if adapterPath is not None:
        _applyTranskunAdapter(model, adapterPath, device)
    model.eval()
    if hasattr(model, "backbone") and hasattr(model.backbone, "useGradientCheckpoint"):
        model.backbone.useGradientCheckpoint = False

    _CACHED_TRANSKUN = (model, int(model.fs))
    _CACHED_TRANSKUN_KEY = cacheKey
    return _CACHED_TRANSKUN


def _rawEventToNoteOrPedal(
    ev: Any,
    minDurationSec: float,
    minVelocity: int,
) -> tuple[RawPianoNote | None, PedalSpan | None]:
    p = int(ev.pitch)
    t0 = max(0.0, float(ev.start))
    t1 = float(ev.end)
    if t1 <= t0:
        return None, None
    if p in (-64, -67):
        return None, PedalSpan(ccNumber=-p, startSec=t0, endSec=t1)
    vel = int(round(max(1.0, min(127.0, float(ev.velocity)))))
    if not (21 <= p <= 108) or (t1 - t0) < minDurationSec or vel < minVelocity:
        return None, None
    pOn = getattr(ev, "pOnset", None)
    pAct = getattr(ev, "pActive", None)
    hBnd = getattr(ev, "hBound", None)
    s0 = getattr(ev, "s0Nat", None)
    return (
        RawPianoNote(
            midiPitch=p,
            onsetSec=t0,
            offsetSec=t1,
            velocity=vel,
            confidence=round(float(np.clip(pOn, 0.0, 1.0)), 4) if pOn is not None else None,
            pActive=round(float(np.clip(pAct, 0.0, 1.0)), 4) if pAct is not None else None,
            boundaryEntropy=round(max(0.0, float(hBnd)), 4) if hBnd is not None else None,
            s0Nat=round(float(s0), 4) if s0 is not None else None,
        ),
        None,
    )


def transcribePianoRawTranskun(
    audio: np.ndarray,
    sampleRate: int = 44100,
    minDurationSec: float = 0.025,
    minVelocity: int = 8,
    device: str = "cpu",
    stateTensor: "StateTensor | None" = None,
    adapterPath: Path | None = None,
    computeMarginals: bool = True,
) -> tuple[list[RawPianoNote], list[PedalSpan]]:
    """
    Transcribe unified 88-key piano performance using pretrained Transkun 2.0 (MAESTRO v3).
    Captures `hTarget_pre_up` (fp32) into optional `StateTensor` and calibrated `P_onset(+-1)`.
    """
    if len(audio) < 1024 or float(np.max(np.abs(audio))) < 1e-6:
        return [], []

    import torch

    model, targetFs = _loadTranskunModel(device=device, adapterPath=adapterPath)

    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:
        y = np.mean(y, axis=1).astype(np.float32)

    if sampleRate != targetFs:
        import soxr

        y = soxr.resample(y, sampleRate, targetFs).astype(np.float32)

    peak = float(np.max(np.abs(y)))
    if peak > 1e-6 and (peak > 1.0 or peak < 0.25):
        y = (y / peak * 0.90).astype(np.float32)

    x = torch.from_numpy(y[:, None]).to(device)  # [N_samples, 1]
    with torch.no_grad():
        rawEvents, _ = transcribeWithCacheAndPosteriors(
            model=model,
            x=x,
            stateTensor=stateTensor,
            computeMarginals=computeMarginals,
        )

    notes: list[RawPianoNote] = []
    pedals: list[PedalSpan] = []
    for ev in rawEvents:
        noteItem, pedalItem = _rawEventToNoteOrPedal(ev, minDurationSec, minVelocity)
        if noteItem is not None:
            notes.append(noteItem)
        elif pedalItem is not None:
            pedals.append(pedalItem)

    notes.sort(key=lambda n: (n.onsetSec, n.midiPitch))
    pedals.sort(key=lambda s: s.startSec)
    return notes, pedals


def transcribePianoPhysicsMultiview(
    audio: np.ndarray,
    sampleRate: int = 44100,
    tuningCents: float = 0.0,
    hallRt60Sec: float = 0.0,
    device: str = "cpu",
    enableMultiview: bool = True,
    precomputedViews: dict[int, tuple[list[RawPianoNote], list[PedalSpan]]] | None = None,
) -> tuple[dict[int, list[RawPianoNote]], list[PedalSpan]]:
    """
    Sprint 9 Physics-Guided Multi-View Neural Frontend (ZERO extra external models!):
      - View 1 (Raw): always runs on original audio.
      - View 2 (F04 Tuning-Normalized A4=440.00 Hz): activates automatically when
        `|tuning_cents| >= 6.0` (e.g. concert pianos at 443-445 Hz or flat antique pianos)
        using artifact-free polyphase `soxr.resample` and exact wall-clock timestamp inversion.
      - View 3 (F03 Causal Hall Dereverberation): activates automatically when
        `hall_rt60_sec >= 1.25s` (reverberant concert halls) to unmask quiet/fast notes buried
        under diffuse room reflections.
      Returns `(views_by_id, primary_pedals)` where view IDs are 1=raw, 2=440Hz, 3=dereverb.
    """
    if precomputedViews is not None:
        vNotes = {int(k): list(v[0]) for k, v in precomputedViews.items()}
        # Prefer View 2 (440Hz) or View 1 (raw) for primary pedal spans
        primPeds = (
            list(precomputedViews[1][1])
            if 1 in precomputedViews
            else list(next(iter(precomputedViews.values()))[1])
        )
        return vNotes, primPeds

    notesV1, pedalsV1 = transcribePianoRawTranskun(
        audio=audio, sampleRate=sampleRate, device=device
    )
    views: dict[int, list[RawPianoNote]] = {1: notesV1}
    if not enableMultiview or len(audio) < sampleRate * 4:
        return views, pedalsV1

    yF32 = np.asarray(audio, dtype=np.float32)
    if yF32.ndim == 2:
        yF32 = np.mean(yF32, axis=1).astype(np.float32)

    ratio = 1.0
    yWork = yF32

    # View 2 (F04): Artifact-free polyphase pitch normalization to canonical A4 = 440.00 Hz
    if abs(float(tuningCents)) >= 6.0:
        import soxr

        ratio = float(2.0 ** (float(tuningCents) / 1200.0))
        y440 = soxr.resample(yF32, float(sampleRate) / ratio, float(sampleRate)).astype(np.float32)
        notesV2St, _ = transcribePianoRawTranskun(
            audio=y440, sampleRate=sampleRate, device=device
        )
        views[2] = [
            RawPianoNote(
                midiPitch=n.midiPitch,
                onsetSec=round(n.onsetSec / ratio, 4),
                offsetSec=round(max(n.onsetSec / ratio + 0.025, n.offsetSec / ratio), 4),
                velocity=n.velocity,
            )
            for n in notesV2St
        ]
        yWork = y440

    # View 3 (F03): Causal Hall RT60 Late-Reverb Dereverberation
    if float(hallRt60Sec) >= 1.25:
        from engine.ingress.HallReverb import HallAcousticProfile, applyCausalHallDereverb

        hpTmp = HallAcousticProfile(rt60Sec=min(4.5, max(0.15, float(hallRt60Sec))))
        yDerev = applyCausalHallDereverb(yWork, hpTmp, sampleRate=sampleRate)
        notesV3St, _ = transcribePianoRawTranskun(
            audio=yDerev, sampleRate=sampleRate, device=device
        )
        invR = 1.0 / ratio
        views[3] = [
            RawPianoNote(
                midiPitch=n.midiPitch,
                onsetSec=round(n.onsetSec * invR, 4),
                offsetSec=round(max(n.onsetSec * invR + 0.025, n.offsetSec * invR), 4),
                velocity=n.velocity,
            )
            for n in notesV3St
        ]

    return views, pedalsV1


def isSoloPianoPreset(preset: InstrumentationPreset) -> bool:
    """Return True when the active preset represents a solo keyboard/piano score."""
    if not preset.instruments:
        return False
    return all(inst.family == "keyboard" for inst in preset.instruments)


def transcribeSoloPianoNeural(
    audio: np.ndarray,
    structure: StructureMap,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
    device: str = "cpu",
    prior: "OrchestrationPrior | None" = None,
    stateTensor: "StateTensor | None" = None,
    adapterPath: Path | None = None,
) -> tuple[CandidateNoteGraph, list[PedalSpan]]:
    """
    Gate 1 Solo Piano Neural AMT Frontend:
    Runs pretrained Transkun 2.0 (MAESTRO v3) for unified 88-key polyphonic transcription
    with calibrated `P_onset(+-1)` and ergonomic Beam-Viterbi RH/LH hand separation (`R3` prior).
    """
    rawNotes, pedals = transcribePianoRawTranskun(
        audio=audio,
        sampleRate=sampleRate,
        device=device,
        stateTensor=stateTensor,
        adapterPath=adapterPath,
    )

    instIds = [i.id for i in preset.instruments]
    if "piano_rh" in instIds and "piano_lh" in instIds:
        notes = splitPianoHandsDp(rawNotes, rhId="piano_rh", lhId="piano_lh", prior=prior)
    elif len(instIds) == 2:
        # Infer upper/lower staff by max MIDI pitch
        sortedInsts = sorted(preset.instruments, key=lambda i: i.midiMax)
        notes = splitPianoHandsDp(
            rawNotes, rhId=sortedInsts[1].id, lhId=sortedInsts[0].id, prior=prior
        )
    else:
        singleId = instIds[0]
        notes = [
            NoteEvent(
                instrumentId=singleId,
                midiPitch=rn.midiPitch,
                onsetSec=round(rn.onsetSec, 4),
                offsetSec=round(max(rn.onsetSec + 0.025, rn.offsetSec), 4),
                velocity=rn.velocity,
                confidence=round(float(np.clip(rn.confidence, 0.0, 1.0)), 4)
                if rn.confidence is not None
                else 0.5,
                voice=1,
                dynamic=_velocityToInitialDynamic(rn.velocity),
                articulation="none",
                source="neural_piano",
            )
            for rn in rawNotes
        ]

    counts: dict[str, int] = {i.id: 0 for i in preset.instruments}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1

    graph = CandidateNoteGraph(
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
    return graph, pedals
