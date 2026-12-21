from __future__ import annotations

import librosa
import numpy as np
from scipy.optimize import lsq_linear

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig, SynthesisConfig
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, MixerSolution, NoteEvent
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.synthesis.PhraseDynamics import _DYN_LEVELS, estimatePhraseDynamics  # noqa: F401  (re-exported)

# Musical loudness multipliers relative to mf (1.0)
DYNAMIC_GAIN_MAP: dict[str, float] = {
    "pp": 0.35,
    "p": 0.52,
    "mp": 0.74,
    "mf": 1.00,
    "f": 1.35,
    "ff": 1.75,
}

# Spectral centroid timbre thresholds relative to calibrated mf centroid
_CENTROID_DYNAMIC_THRESHOLDS: list[tuple[float, str]] = [
    (0.76, "pp"),
    (0.86, "p"),
    (0.95, "mp"),
    (1.08, "mf"),
    (1.22, "f"),
    (float("inf"), "ff"),
]


def _classifyDynamicFromTimbreScore(score: float) -> str:
    for upper, label in _CENTROID_DYNAMIC_THRESHOLDS:
        if score <= upper:
            return label
    return "ff"


def _harmonicCombCentroid(
    spec: np.ndarray,
    midiPitch: int,
    cqtCfg: CQTConfig,
    cqtFreqs: np.ndarray,
    avoidF0Bins: set[int] | None = None,
    maxHarmonics: int = 6,
) -> float | None:
    """
    Compute spectral centroid strictly along the note's harmonic comb (k * f0, k=1..6),
    avoiding bins colliding with simultaneously sounding other notes' fundamentals.
    """
    f0 = float(librosa.midi_to_hz(midiPitch))
    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    weightedSum = 0.0
    magSum = 0.0
    avoid = avoidF0Bins or set()

    for k in range(1, maxHarmonics + 1):
        fk = f0 * k
        if fk > cqtFreqs[-1]:
            break
        bIdx = int(round(cqtCfg.binsPerOctave * np.log2(fk / fmin)))
        if not (0 <= bIdx < len(spec)):
            continue
        # Skip upper harmonics that collide directly with another concurrent note's fundamental
        if k > 1 and any(abs(bIdx - ab) <= 1 for ab in avoid):
            continue
        lo = max(0, bIdx - 1)
        hi = min(len(spec), bIdx + 2)
        amp = float(np.max(spec[lo:hi]))
        weightedSum += fk * amp
        magSum += amp

    if magSum <= 1e-9:
        return None
    return weightedSum / magSum


def _concurrentFundamentalBins(notes: list[NoteEvent], idxN: int, ccfg: CQTConfig, fmin: float) -> set[int]:
    """Fundamental CQT bins of other concurrently sounding notes (to avoid harmonic bleed)."""
    n = notes[idxN]
    avoidBins: set[int] = set()
    for idxO, other in enumerate(notes):
        if idxO == idxN or other.midiPitch == n.midiPitch:
            continue
        if other.onsetSec < n.offsetSec and other.offsetSec > n.onsetSec:
            fo = float(librosa.midi_to_hz(other.midiPitch))
            avoidBins.add(int(round(ccfg.binsPerOctave * np.log2(fo / fmin))))
    return avoidBins


def _noteCentroidRatio(
    n: NoteEvent,
    colIdx: int | None,
    wSustain: np.ndarray,
    segSpec: np.ndarray,
    ccfg: CQTConfig,
    cqtFreqs: np.ndarray,
    avoidBins: set[int],
) -> float:
    """Observed / calibrated-mf harmonic-comb centroid ratio, clipped to [0.55, 1.65]."""
    if colIdx is None:
        return 1.0
    refCentroid = _harmonicCombCentroid(wSustain[:, colIdx], n.midiPitch, ccfg, cqtFreqs, avoidF0Bins=avoidBins)
    obsCentroid = _harmonicCombCentroid(segSpec, n.midiPitch, ccfg, cqtFreqs, avoidF0Bins=avoidBins)
    if refCentroid is not None and obsCentroid is not None and refCentroid > 1.0:
        return float(np.clip(obsCentroid / refCentroid, 0.55, 1.65))
    return 1.0


def estimateTimbreDynamics(
    notes: list[NoteEvent],
    audio: np.ndarray,
    preset: InstrumentationPreset,
    store: DeTailStore,
    cqtCfg: CQTConfig | None = None,
    dynamicRef: str = "mf",
    vObsPrecomputed: np.ndarray | None = None,
) -> tuple[list[NoteEvent], dict[str, str]]:
    """
    Top-down timbre dynamic assignment (pp..ff):
    Compares each note's measured harmonic-comb spectral centroid against the calibrated
    `mf` template's harmonic-comb centroid in SQLite `DeTailStore` (combined with relative
    velocity) BEFORE touching any mixer gain sliders.
    """
    if not notes:
        return [], {}

    ccfg = cqtCfg or CQTConfig()
    instIds = [i.id for i in preset.instruments]
    wSustain, keys, records, _ = store.loadBasisMatrix(
        presetName=preset.name,
        instrumentIds=instIds,
        dynamic=dynamicRef,
        cqtCfg=ccfg,
    )
    keyToCol = {k: idx for idx, k in enumerate(keys)}

    V = np.asarray(vObsPrecomputed, dtype=np.float64) if vObsPrecomputed is not None else computePhaseInvariantCqt(audio, ccfg)
    fmin = float(librosa.midi_to_hz(ccfg.fminMidi))
    cqtFreqs = librosa.cqt_frequencies(n_bins=ccfg.nBins, fmin=fmin, bins_per_octave=ccfg.binsPerOctave)
    frameSec = ccfg.frameDurationSec

    updated: list[NoteEvent] = []
    dynVotes: dict[str, list[float]] = {}
    for idxN, n in enumerate(notes):
        f0Idx = max(0, min(V.shape[1] - 1, int(round(n.onsetSec / frameSec))))
        f1Idx = max(f0Idx + 1, min(V.shape[1], int(round(n.offsetSec / frameSec))))
        segSpec = np.mean(V[:, f0Idx:f1Idx], axis=1)
        avoidBins = _concurrentFundamentalBins(notes, idxN, ccfg, fmin)
        colIdx = keyToCol.get((n.instrumentId, n.midiPitch))
        centroidRatio = _noteCentroidRatio(n, colIdx, wSustain, segSpec, ccfg, cqtFreqs, avoidBins)

        # Blend harmonic-comb brightness (65%) with MIDI velocity proxy (35%)
        velRatio = float(np.clip(n.velocity / 80.0, 0.55, 1.55))
        timbreScore = 0.65 * centroidRatio + 0.35 * velRatio
        updated.append(n.model_copy(update={"dynamic": _classifyDynamicFromTimbreScore(timbreScore)}))
        dynVotes.setdefault(n.instrumentId, []).append(timbreScore)

    instDynamics: dict[str, str] = {}
    for inst in preset.instruments:
        vals = dynVotes.get(inst.id)
        instDynamics[inst.id] = _classifyDynamicFromTimbreScore(float(np.median(vals))) if vals else "mf"
    return updated, instDynamics


def _bypassResult(
    graph: CandidateNoteGraph,
    dynNotes: list[NoteEvent],
    unityGains: dict[str, float],
    instDynamics: dict[str, str],
    reason: str,
    errBefore: float = 0.0,
    errAfter: float = 0.0,
) -> tuple[CandidateNoteGraph, MixerSolution]:
    """Unity-gain (bypassed) mixer solution plus the dynamics-annotated graph."""
    sol = MixerSolution(
        instrumentGains=unityGains,
        instrumentDynamics=instDynamics,
        predictedErrorBefore=round(errBefore, 5),
        predictedErrorAfter=round(errAfter, 5),
        mixerBypassed=True,
        reason=reason,
    )
    outGraph = graph.model_copy(update={"notes": dynNotes, "instrumentGains": unityGains, "mixerBypassed": True})
    return outGraph, sol


def _resolveDynamics(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    preset: InstrumentationPreset,
    store: DeTailStore | None,
    ccfg: CQTConfig,
    dynamicRef: str,
    vObsPrecomputed: np.ndarray | None = None,
) -> tuple[list[NoteEvent], dict[str, str]]:
    """Gate 4 phrase dynamics for real pieces, per-note spectral centroid for short probes."""
    isNeural = any(n.source in {"neural_piano", "neural_orchestra"} for n in graph.notes)
    isRealPiece = len(graph.notes) >= 16 or graph.durationSec >= 8.0 or isNeural
    if isRealPiece or store is None:
        return estimatePhraseDynamics(
            notes=graph.notes,
            audio=audio,
            preset=preset,
            sampleRate=ccfg.sampleRate,
            tempoBpm=graph.tempoBpm,
            timeSigNum=graph.timeSigNum,
            timeSigDen=graph.timeSigDen,
            beatTimesSec=graph.beatTimesSec,
        )
    return estimateTimbreDynamics(
        notes=graph.notes, audio=audio, preset=preset, store=store, cqtCfg=ccfg,
        dynamicRef=dynamicRef, vObsPrecomputed=vObsPrecomputed,
    )


def _noteCqtScale(rec, midiPitch: int) -> float:
    """Calibrated native CQT L2 norm (fallback: RMS scaled by sqrt(f0/440))."""
    if rec is not None and rec.sustainCqtNorm > 1e-6:
        return rec.sustainCqtNorm
    calRms = rec.sustainRms if rec is not None and rec.sustainRms > 1e-6 else 0.05
    f0Hz = float(librosa.midi_to_hz(midiPitch))
    return calRms / float(np.sqrt(max(20.0, f0Hz) / 440.0))


def _buildPredictedMatrix(
    dynNotes: list[NoteEvent],
    activeInsts: list[str],
    wSustain: np.ndarray,
    keyToCol: dict[tuple[str, int], int],
    recMap: dict,
    F: int,
    tSub: int,
    T: int,
    stride: int,
    frameSec: float,
) -> np.ndarray:
    """Per-instrument predicted CQT magnitude matrix A (F*T_sub x n_act) at unity mixer gain."""
    A = np.zeros((F * tSub, len(activeInsts)), dtype=np.float64)
    for j, instId in enumerate(activeInsts):
        pInst = np.zeros((F, tSub), dtype=np.float64)
        for n in dynNotes:
            if n.instrumentId != instId:
                continue
            colIdx = keyToCol.get((instId, n.midiPitch))
            if colIdx is None:
                continue
            cqtScale = _noteCqtScale(recMap.get((instId, n.midiPitch)), n.midiPitch)
            dynMult = DYNAMIC_GAIN_MAP.get(n.dynamic, 1.0)
            # Scale L2-unit basis vector by calibrated native CQT L2 norm * musical dynamic factor
            wScaled = wSustain[:, colIdx] * (cqtScale * dynMult)
            f0 = int(round(n.onsetSec / frameSec))
            f1 = max(f0 + 1, int(round(n.offsetSec / frameSec)))
            s0 = max(0, f0 // stride)
            s1 = min(tSub, max(s0 + 1, (f1 + stride - 1) // stride))
            pInst[:, s0:s1] += wScaled[:, None]
        A[:, j] = pInst.reshape(-1)
    return A


def _solveRelativeGains(
    aScaled: np.ndarray,
    b: np.ndarray,
    bNorm: float,
    scfg: SynthesisConfig,
) -> tuple[np.ndarray, float, float, float]:
    """Bounded ridge LSQ around g=1; returns (g_rel, err_before, err_after, max_dev)."""
    nAct = aScaled.shape[1]
    ones = np.ones(nAct, dtype=np.float64)
    errBefore = float(np.linalg.norm(aScaled @ ones - b) / bNorm)

    # Scale regularization relative to ||A_scaled||_F^2 / n_act so lambda is dimension-invariant
    colEnergy = float(np.mean(np.sum(aScaled**2, axis=0)))
    regScale = float(np.sqrt(max(1e-10, scfg.mixerRidgeLambda * colEnergy)))
    aAug = np.vstack([aScaled, regScale * np.eye(nAct, dtype=np.float64)])
    bAug = np.concatenate([b, regScale * ones])

    res = lsq_linear(aAug, bAug, bounds=(scfg.mixerGainMin, scfg.mixerGainMax), method="trf")
    gSolved = np.asarray(res.x, dtype=np.float64)
    # Re-normalize solved gains to geometric mean 1.0 so master level stays neutral
    gGeo = float(np.exp(np.mean(np.log(np.clip(gSolved, 1e-4, 100.0)))))
    gRel = np.clip(gSolved / max(1e-6, gGeo), scfg.mixerGainMin, scfg.mixerGainMax)

    # Recompute optimal global alpha with solved relative gains for fair error comparison
    predAfter = aScaled @ gRel
    alpha2 = float(np.dot(predAfter, b) / (float(np.dot(predAfter, predAfter)) + 1e-12))
    errAfter = float(np.linalg.norm(alpha2 * predAfter - b) / bNorm)
    return gRel, errBefore, errAfter, float(np.max(np.abs(gRel - 1.0)))


def _isMixerSleeping(
    enableLsqMixer: bool,
    dynNotes: list[NoteEvent],
    audio: np.ndarray,
    store: DeTailStore | None,
    preset: InstrumentationPreset,
) -> bool:
    isSoloKeyboard = bool(preset.instruments) and all(i.family == "keyboard" for i in preset.instruments)
    return (not enableLsqMixer) or not dynNotes or len(audio) < 1024 or store is None or isSoloKeyboard


def _fitLsqMixerGains(
    dynNotes: list[NoteEvent],
    activeInsts: list[str],
    instIds: list[str],
    audio: np.ndarray,
    preset: InstrumentationPreset,
    store: DeTailStore,
    ccfg: CQTConfig,
    scfg: SynthesisConfig,
    dynamicRef: str,
    vObsPrecomputed: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float] | str:
    """Return `(g_rel, err_before, err_after, max_dev)` or a bypass reason string."""
    wSustain, keys, records, _ = store.loadBasisMatrix(
        presetName=preset.name, instrumentIds=instIds, dynamic=dynamicRef, cqtCfg=ccfg
    )
    keyToCol = {k: idx for idx, k in enumerate(keys)}
    recMap = {(r.instrumentId, r.midiPitch): r for r in records}

    vObs = np.asarray(vObsPrecomputed, dtype=np.float64) if vObsPrecomputed is not None else computePhaseInvariantCqt(audio, ccfg)
    F, T = vObs.shape
    stride = max(1, 4 if T >= 40 else 1)
    tIndices = np.arange(0, T, stride)
    b = vObs[:, tIndices].reshape(-1)
    bNorm = float(np.linalg.norm(b))
    if bNorm < 1e-8:
        return "Observed audio spectrum is near-silent."

    A = _buildPredictedMatrix(
        dynNotes, activeInsts, wSustain, keyToCol, recMap, F, len(tIndices), T, stride, ccfg.frameDurationSec
    )
    aSum = np.sum(A, axis=1)
    denomA = float(np.dot(aSum, aSum))
    if denomA < 1e-12:
        return "Predicted basis matrix has zero energy."
    alpha = max(1e-6, float(np.dot(aSum, b) / denomA))
    return _solveRelativeGains(A * alpha, b, bNorm, scfg)


def solveDynamicsAndMixer(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    preset: InstrumentationPreset,
    store: DeTailStore | None,
    cqtCfg: CQTConfig | None = None,
    synthCfg: SynthesisConfig | None = None,
    dynamicRef: str = "mf",
    enableLsqMixer: bool = True,
    vObsPrecomputed: np.ndarray | None = None,
) -> tuple[CandidateNoteGraph, MixerSolution]:
    """
    Two-stage Dynamics + Mixer Balance Solver:
      1. Resolve musical dynamics (`pp..ff`) via Gate 4 phrase dynamics or per-note centroid.
      2. Build predicted energy matrix A per instrument and remove global recording scale alpha.
      3. Bypass mixer overrides if timbre dynamics already match within `mixer_bypass_tolerance`.
      4. Otherwise solve bounded Ridge least-squares around g = 1.0.
    """
    ccfg = cqtCfg or CQTConfig()
    scfg = synthCfg or SynthesisConfig()
    dynNotes, instDynamics = _resolveDynamics(
        graph, audio, preset, store, ccfg, dynamicRef, vObsPrecomputed=vObsPrecomputed
    )

    instIds = [i.id for i in preset.instruments]
    unityGains = {i: 1.0 for i in instIds}
    if _isMixerSleeping(enableLsqMixer, dynNotes, audio, store, preset):
        return _bypassResult(
            graph, dynNotes, unityGains, instDynamics,
            "LSQ multi-track mixer sleeping (GlobalController Tier 1 / solo or uncalibrated graph).",
        )
    assert store is not None
    activeInsts = [i for i in instIds if any(n.instrumentId == i for n in dynNotes)]
    if not activeInsts:
        return _bypassResult(graph, dynNotes, unityGains, instDynamics, "No preset instruments active.")

    fitted = _fitLsqMixerGains(
        dynNotes, activeInsts, instIds, audio, preset, store, ccfg, scfg, dynamicRef,
        vObsPrecomputed=vObsPrecomputed,
    )
    if isinstance(fitted, str):
        return _bypassResult(graph, dynNotes, unityGains, instDynamics, fitted)
    gRel, errBefore, errAfter, maxDev = fitted

    if errBefore <= scfg.mixerBypassTolerance or maxDev < 0.12 or (errBefore - errAfter) < 0.015:
        return _bypassResult(
            graph, dynNotes, unityGains, instDynamics,
            f"Bypassed mixer overrides: timbre dynamics already match "
            f"(err_before={errBefore:.3f}, err_after={errAfter:.3f}, max_dev={maxDev:.3f}).",
            errBefore, errAfter,
        )

    finalGains = dict(unityGains)
    for j, instId in enumerate(activeInsts):
        finalGains[instId] = round(float(gRel[j]), 4)
    sol = MixerSolution(
        instrumentGains=finalGains,
        instrumentDynamics=instDynamics,
        predictedErrorBefore=round(errBefore, 5),
        predictedErrorAfter=round(errAfter, 5),
        mixerBypassed=False,
        reason=f"Applied regularized LSQ mixer balance (err {errBefore:.3f} -> {errAfter:.3f}, max_dev={maxDev:.3f}).",
    )
    outGraph = graph.model_copy(update={"notes": dynNotes, "instrumentGains": finalGains, "mixerBypassed": False})
    return outGraph, sol
