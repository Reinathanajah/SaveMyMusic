from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from engine.Config import DATA_DIR
from engine.Schema import CandidateNoteGraph, FrozenCamelModel, InstrumentationPreset, NoteEvent, StructureMap
from engine.spectral.PianoHandSplitter import (  # noqa: F401  (re-exported hand-splitting DP)
    _handPartitionCost,
    _velocityToInitialDynamic,
    splitPianoHandsDp,
)

if TYPE_CHECKING:
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior

# Module-level cached Transkun 2.0 model instance (CPU inference)
_CACHED_TRANSKUN: tuple[Any, int] | None = None


class RawPianoNote(FrozenCamelModel):
    midiPitch: int
    onsetSec: float
    offsetSec: float
    velocity: int


class PedalSpan(FrozenCamelModel):
    ccNumber: int  # 64 = sustain, 67 = una corda
    startSec: float
    endSec: float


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


def _loadTranskunModel(device: str = "cpu") -> tuple[Any, int]:
    """Load and cache in-repo Transkun 2.0 (`engine.neural.transkun`) Transformer + Semi-CRF model."""
    global _CACHED_TRANSKUN
    if _CACHED_TRANSKUN is not None:
        return _CACHED_TRANSKUN

    import moduleconf
    import torch

    pkgDir = Path(__file__).resolve().parents[1] / "neural" / "transkun"
    confPath = pkgDir / "pretrained" / "2.0.conf"
    if not confPath.exists():
        raise FileNotFoundError(f"Transkun 2.0 config missing at {confPath}")
    weightPath = _resolveTranskunWeightPath(pkgDir)

    confMgr = moduleconf.parseFromFile(str(confPath))
    modelCls = confMgr["Model"].module.TransKun
    modelConf = confMgr["Model"].config

    checkpoint = torch.load(str(weightPath), map_location=device, weights_only=False)
    model = modelCls(conf=modelConf).to(device)
    state = checkpoint["best_state_dict"] if "best_state_dict" in checkpoint else checkpoint["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()

    _CACHED_TRANSKUN = (model, int(model.fs))
    return _CACHED_TRANSKUN


def transcribePianoRawTranskun(
    audio: np.ndarray,
    sampleRate: int = 44100,
    minDurationSec: float = 0.025,
    minVelocity: int = 8,
    device: str = "cpu",
) -> tuple[list[RawPianoNote], list[PedalSpan]]:
    """
    Transcribe unified 88-key piano performance using pretrained Transkun 2.0 (MAESTRO v3).
    Returns exact `(notes, pedal_spans)` with sub-frame onset/offset and MIDI velocity.
    """
    if len(audio) < 1024 or float(np.max(np.abs(audio))) < 1e-6:
        return [], []

    import torch

    model, targetFs = _loadTranskunModel(device=device)

    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:
        y = np.mean(y, axis=1).astype(np.float32)

    if sampleRate != targetFs:
        import soxr

        y = soxr.resample(y, sampleRate, targetFs).astype(np.float32)

    # Peak normalize safely into Transkun's expected ~[-0.95, 0.95] dynamic scale
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6 and (peak > 1.0 or peak < 0.25):
        y = (y / peak * 0.90).astype(np.float32)

    x = torch.from_numpy(y[:, None]).to(device)  # [N_samples, 1]

    with torch.no_grad():
        rawEvents = model.transcribe(x, discardSecondHalf=False)

    notes: list[RawPianoNote] = []
    pedals: list[PedalSpan] = []

    for ev in rawEvents:
        p = int(ev.pitch)
        t0 = max(0.0, float(ev.start))
        t1 = float(ev.end)
        if t1 <= t0:
            continue
        if p in (-64, -67):
            pedals.append(PedalSpan(ccNumber=-p, startSec=t0, endSec=t1))
            continue
        if not (21 <= p <= 108):
            continue
        dur = t1 - t0
        vel = int(round(max(1.0, min(127.0, float(ev.velocity)))))
        if dur < minDurationSec or vel < minVelocity:
            continue
        notes.append(
            RawPianoNote(
                midiPitch=p,
                onsetSec=t0,
                offsetSec=t1,
                velocity=vel,
            )
        )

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
) -> tuple[CandidateNoteGraph, list[PedalSpan]]:
    """
    Gate 1 Solo Piano Neural AMT Frontend:
    Runs pretrained Transkun 2.0 (MAESTRO v3) for unified 88-key polyphonic transcription
    followed by ergonomic Beam-Viterbi RH/LH hand separation.
    """
    rawNotes, pedals = transcribePianoRawTranskun(
        audio=audio,
        sampleRate=sampleRate,
        device=device,
    )

    instIds = [i.id for i in preset.instruments]
    if "piano_rh" in instIds and "piano_lh" in instIds:
        notes = splitPianoHandsDp(rawNotes, rhId="piano_rh", lhId="piano_lh")
    elif len(instIds) == 2:
        # Infer upper/lower staff by max MIDI pitch
        sortedInsts = sorted(preset.instruments, key=lambda i: i.midiMax)
        notes = splitPianoHandsDp(
            rawNotes, rhId=sortedInsts[1].id, lhId=sortedInsts[0].id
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
                confidence=0.92,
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
