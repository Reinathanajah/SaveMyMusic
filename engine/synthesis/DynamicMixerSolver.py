from __future__ import annotations

import heapq
import math

import librosa
import numpy as np
from scipy.optimize import lsq_linear

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig, SynthesisConfig
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, MixerSolution, NoteEvent
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.synthesis.PhraseDynamics import _DYN_LEVELS, estimatePhraseDynamics  # noqa: F401  (re-exported)

DYNAMIC_GAIN_MAP: dict[str, float] = {
    "ppp": 0.24, "pp": 0.35, "p": 0.52, "mp": 0.74, "mf": 1.00, "f": 1.35, "ff": 1.75, "fff": 2.25,
}
_DEFAULT_CQT_PER_RMS_440: float = 62.54
_CENTROID_DYNAMIC_THRESHOLDS: list[tuple[float, str]] = [
    (0.76, "pp"), (0.86, "p"), (0.95, "mp"), (1.08, "mf"), (1.22, "f"), (float("inf"), "ff"),
]


def _toMonoAudio(audio: np.ndarray) -> np.ndarray:
    """Fold 1D or stereo `(2, N)` / `(N, 2)` audio into 1D `float64`."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if arr.ndim == 2:
        return np.mean(arr, axis=1) if (arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]) else np.mean(arr, axis=0)
    return arr.reshape(-1)


def _audioSampleCount(audio: np.ndarray) -> int:
    """Return temporal sample length for 1D or 2D stereo `(2, N)` / `(N, 2)` arrays."""
    arr = np.asarray(audio)
    if arr.size == 0:
        return 0
    return int(max(arr.shape)) if arr.ndim == 2 else int(arr.size)


def _classifyDynamicFromTimbreScore(score: float) -> str:
    if not math.isfinite(score):
        return "mf"
    for upper, label in _CENTROID_DYNAMIC_THRESHOLDS:
        if score <= upper:
            return label
    return "ff"


def _harmonicCombCentroid(
    spec: np.ndarray, midiPitch: int, cqtCfg: CQTConfig, cqtFreqs: np.ndarray,
    avoidF0Bins: set[int] | None = None, maxHarmonics: int = 6,
) -> float | None:
    """Harmonic-comb centroid (`k*f0`, `k=1..6`); requires >=2 unoccluded harmonics."""
    if not np.all(np.isfinite(spec)):
        return None
    f0, fmin = float(librosa.midi_to_hz(midiPitch)), float(librosa.midi_to_hz(cqtCfg.fminMidi))
    weightedSum, magSum, activeHarmonics = 0.0, 0.0, 0
    avoid = avoidF0Bins or set()
    for k in range(1, maxHarmonics + 1):
        fk = f0 * k
        if fk > cqtFreqs[-1]:
            break
        bIdx = int(round(cqtCfg.binsPerOctave * np.log2(fk / fmin)))
        if not (0 <= bIdx < len(spec)) or (k > 1 and any(abs(bIdx - ab) <= 1 for ab in avoid)):
            continue
        amp = float(np.max(spec[max(0, bIdx - 1) : min(len(spec), bIdx + 2)]))
        weightedSum += fk * amp
        magSum += amp
        activeHarmonics += 1
    return (weightedSum / magSum) if (magSum > 1e-9 and activeHarmonics >= 2) else None


def _buildConcurrentFundamentalBinsMap(
    notes: list[NoteEvent], ccfg: CQTConfig, fmin: float
) -> list[set[int]]:
    """`O(N log N)` sweep-line map of concurrent other-pitch fundamental CQT bins per note."""
    avoidMap: list[set[int]] = [set() for _ in notes]
    if len(notes) < 2:
        return avoidMap
    pitchToBin = {
        p: int(round(ccfg.binsPerOctave * math.log2(float(librosa.midi_to_hz(p)) / fmin)))
        for p in {n.midiPitch for n in notes}
    }
    order = sorted(range(len(notes)), key=lambda i: (notes[i].onsetSec, notes[i].offsetSec))
    activeHeap: list[tuple[float, int, int, int]] = []
    for origIdx in order:
        n = notes[origIdx]
        nBin = pitchToBin[n.midiPitch]
        while activeHeap and activeHeap[0][0] <= n.onsetSec:
            heapq.heappop(activeHeap)
        for _, oIdx, oPitch, oBin in activeHeap:
            if oPitch != n.midiPitch:
                avoidMap[origIdx].add(oBin)
                avoidMap[oIdx].add(nBin)
        heapq.heappush(activeHeap, (n.offsetSec, origIdx, n.midiPitch, nBin))
    return avoidMap


def _concurrentFundamentalBins(notes: list[NoteEvent], idxN: int, ccfg: CQTConfig, fmin: float) -> set[int]:
    """Fundamental CQT bins of other concurrently sounding notes (compatibility wrapper)."""
    return _buildConcurrentFundamentalBinsMap(notes, ccfg, fmin)[idxN]


def _noteCentroidRatio(
    n: NoteEvent, colIdx: int | None, wSustain: np.ndarray, segSpec: np.ndarray,
    ccfg: CQTConfig, cqtFreqs: np.ndarray, avoidBins: set[int],
) -> float:
    """Observed / calibrated-ref harmonic-comb centroid ratio, clipped to `[0.55, 1.65]`."""
    if colIdx is None:
        return 1.0
    refCentroid = _harmonicCombCentroid(wSustain[:, colIdx], n.midiPitch, ccfg, cqtFreqs, avoidF0Bins=avoidBins)
    obsCentroid = _harmonicCombCentroid(segSpec, n.midiPitch, ccfg, cqtFreqs, avoidF0Bins=avoidBins)
    if refCentroid is not None and obsCentroid is not None and refCentroid > 1.0:
        return float(np.clip(obsCentroid / refCentroid, 0.55, 1.65))
    return 1.0


def estimateTimbreDynamics(
    notes: list[NoteEvent], audio: np.ndarray, preset: InstrumentationPreset, store: DeTailStore,
    cqtCfg: CQTConfig | None = None, dynamicRef: str = "mf", vObsPrecomputed: np.ndarray | None = None,
) -> tuple[list[NoteEvent], dict[str, str]]:
    """Top-down timbre dynamic assignment (`pp..ff`) comparing harmonic-comb centroid + MIDI velocity."""
    if not notes:
        return [], {}
    ccfg = cqtCfg or CQTConfig()
    instIds = list(dict.fromkeys(i.id for i in preset.instruments))
    wSustain, keys, _, _ = store.loadBasisMatrix(
        presetName=preset.name, instrumentIds=instIds, dynamic=dynamicRef, cqtCfg=ccfg,
    )
    keyToCol = {k: idx for idx, k in enumerate(keys)}
    V = (
        np.asarray(vObsPrecomputed, dtype=np.float64)
        if vObsPrecomputed is not None
        else computePhaseInvariantCqt(_toMonoAudio(audio), ccfg)
    )
    frameSec = float(ccfg.frameDurationSec)
    if V.ndim != 2 or V.shape[1] == 0 or frameSec <= 0.0:
        return [n.model_copy(update={"dynamic": "mf"}) for n in notes], {i: "mf" for i in instIds}

    fmin = float(librosa.midi_to_hz(ccfg.fminMidi))
    cqtFreqs = librosa.cqt_frequencies(n_bins=V.shape[0], fmin=fmin, bins_per_octave=ccfg.binsPerOctave)
    avoidMap = _buildConcurrentFundamentalBinsMap(notes, ccfg, fmin)
    updated: list[NoteEvent] = []
    dynVotes: dict[str, list[float]] = {}
    for idxN, n in enumerate(notes):
        f0Idx = max(0, min(V.shape[1] - 1, int(round(n.onsetSec / frameSec))))
        f1Idx = max(f0Idx + 1, min(V.shape[1], int(round(n.offsetSec / frameSec))))
        segSpec = np.mean(V[:, f0Idx:f1Idx], axis=1)
        colIdx = keyToCol.get((n.instrumentId, n.midiPitch)) if wSustain.shape[0] == V.shape[0] else None
        centroidRatio = _noteCentroidRatio(n, colIdx, wSustain, segSpec, ccfg, cqtFreqs, avoidMap[idxN])
        timbreScore = 0.65 * centroidRatio + 0.35 * float(np.clip(n.velocity / 80.0, 0.55, 1.55))
        updated.append(n.model_copy(update={"dynamic": _classifyDynamicFromTimbreScore(timbreScore)}))
        dynVotes.setdefault(n.instrumentId, []).append(timbreScore)

    instDynamics = {
        instId: _classifyDynamicFromTimbreScore(float(np.median(dynVotes[instId]))) if dynVotes.get(instId) else "mf"
        for instId in instIds
    }
    return updated, instDynamics


def _bypassResult(
    graph: CandidateNoteGraph, dynNotes: list[NoteEvent], unityGains: dict[str, float],
    instDynamics: dict[str, str], reason: str, errBefore: float = 0.0, errAfter: float = 0.0,
) -> tuple[CandidateNoteGraph, MixerSolution]:
    """Bypassed mixer solution preserving any calibrated upstream `graph.instrumentGains`."""
    preservedGains = {**unityGains, **{k: float(v) for k, v in (graph.instrumentGains or {}).items()}}
    sol = MixerSolution(
        instrumentGains=preservedGains, instrumentDynamics=instDynamics,
        predictedErrorBefore=round(errBefore, 5), predictedErrorAfter=round(errAfter, 5),
        mixerBypassed=True, reason=reason,
    )
    outGraph = graph.model_copy(update={"notes": dynNotes, "instrumentGains": preservedGains, "mixerBypassed": True})
    return outGraph, sol


def _resolveDynamics(
    graph: CandidateNoteGraph, audio: np.ndarray, preset: InstrumentationPreset, store: DeTailStore | None,
    ccfg: CQTConfig, dynamicRef: str, vObsPrecomputed: np.ndarray | None = None,
) -> tuple[list[NoteEvent], dict[str, str]]:
    """Gate 4 phrase dynamics for real pieces, per-note spectral centroid for short probes."""
    isNeural = any(n.source in {"neural_piano", "neural_orchestra"} for n in graph.notes)
    if len(graph.notes) >= 16 or graph.durationSec >= 8.0 or isNeural or store is None:
        return estimatePhraseDynamics(
            notes=graph.notes, audio=audio, preset=preset, sampleRate=ccfg.sampleRate, tempoBpm=graph.tempoBpm,
            timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen, beatTimesSec=graph.beatTimesSec,
        )
    return estimateTimbreDynamics(
        notes=graph.notes, audio=audio, preset=preset, store=store, cqtCfg=ccfg,
        dynamicRef=dynamicRef, vObsPrecomputed=vObsPrecomputed,
    )


def _estimateCqtPerRms440(recMap: dict) -> float:
    """Calibrate CQT-L2 / RMS conversion at 440 Hz from records that have both metrics."""
    ratios: list[float] = []
    for (_, midiPitch), rec in recMap.items():
        if rec is None or rec.sustainCqtNorm <= 1e-6 or rec.sustainRms <= 1e-6:
            continue
        f0Hz = float(librosa.midi_to_hz(midiPitch))
        ratios.append(float(rec.sustainCqtNorm) * float(np.sqrt(max(20.0, f0Hz) / 440.0)) / float(rec.sustainRms))
    return float(np.median(ratios)) if ratios else _DEFAULT_CQT_PER_RMS_440


def _noteCqtScale(rec, midiPitch: int, cqtPerRms440: float = _DEFAULT_CQT_PER_RMS_440) -> float:
    """Calibrated native CQT L2 norm (fallback: `cqtPerRms440 * RMS / sqrt(f0 / 440)`)."""
    if rec is not None and rec.sustainCqtNorm > 1e-6:
        return float(rec.sustainCqtNorm)
    calRms = float(rec.sustainRms) if rec is not None and rec.sustainRms > 1e-6 else 0.05
    f0Hz = float(librosa.midi_to_hz(midiPitch))
    return float(cqtPerRms440) * calRms / float(np.sqrt(max(20.0, f0Hz) / 440.0))


def _blockAverageSpectrum(vObs: np.ndarray, stride: int) -> np.ndarray:
    """Anti-aliased non-overlapping block average of `[F, T]` CQT magnitude over `stride` frames."""
    F, T = vObs.shape
    if stride <= 1 or T == 0:
        return vObs
    nFull = T // stride
    parts: list[np.ndarray] = []
    if nFull > 0:
        parts.append(vObs[:, : nFull * stride].reshape(F, nFull, stride).mean(axis=2))
    if T % stride != 0:
        parts.append(vObs[:, nFull * stride :].mean(axis=1, keepdims=True))
    return np.concatenate(parts, axis=1)


def _accumulateBlockNote(
    pInst: np.ndarray,
    wScaled: np.ndarray,
    f0: int,
    f1: int,
    T: int,
    tSub: int,
    stride: int,
) -> None:
    """Accumulate note span `[f0, f1)` into block-averaged `[F, tSub]` matrix with exact overlap fraction."""
    if stride <= 1:
        s0, s1 = max(0, f0), min(tSub, f1)
        if s0 < s1:
            pInst[:, s0:s1] += wScaled[:, None]
        return
    sStart = max(0, f0 // stride)
    sEnd = min(tSub, (f1 + stride - 1) // stride)
    for s in range(sStart, sEnd):
        b0 = s * stride
        b1 = min(T, b0 + stride)
        ov = min(f1, b1) - max(f0, b0)
        if ov > 0 and b1 > b0:
            pInst[:, s] += wScaled * (float(ov) / float(b1 - b0))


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
    dynamicRef: str = "mf",
) -> np.ndarray:
    """Per-instrument block-averaged predicted CQT matrix `A` `(F*tSub, nAct)` at unity mixer gain."""
    A = np.zeros((F * tSub, len(activeInsts)), dtype=np.float64)
    if frameSec <= 0.0 or T <= 0 or tSub <= 0:
        return A
    cqtPerRms440 = _estimateCqtPerRms440(recMap)
    refGain = DYNAMIC_GAIN_MAP.get(dynamicRef, 1.0)
    for j, instId in enumerate(activeInsts):
        pInst = np.zeros((F, tSub), dtype=np.float64)
        for n in dynNotes:
            if n.instrumentId != instId:
                continue
            colIdx = keyToCol.get((instId, n.midiPitch))
            if colIdx is None:
                continue
            cqtScale = _noteCqtScale(recMap.get((instId, n.midiPitch)), n.midiPitch, cqtPerRms440)
            dynMult = DYNAMIC_GAIN_MAP.get(n.dynamic, 1.0) / max(1e-6, refGain)
            wScaled = wSustain[:, colIdx] * (cqtScale * dynMult)
            f0 = max(0, int(round(n.onsetSec / frameSec)))
            f1 = min(T, max(f0 + 1, int(round(n.offsetSec / frameSec))))
            if f0 < f1:
                _accumulateBlockNote(pInst, wScaled, f0, f1, T, tSub, stride)
        A[:, j] = pInst.reshape(-1)
    return A


def _normalizeRelativeGainsSafe(
    gSolved: np.ndarray,
    colEnergies: np.ndarray,
    gainMin: float,
    gainMax: float,
) -> np.ndarray:
    """
    Energy-weighted geometric-mean normalization over active positive columns that preserves
    pairwise ratios exactly inside `[gainMin, gainMax]` and never explodes when a gain hits `0.0`.
    """
    activeCol = colEnergies > 1e-12
    posMask = activeCol & (gSolved > 1e-4)
    gRel = np.where(activeCol, gSolved, 1.0)
    if not np.any(posMask):
        return np.clip(gRel, gainMin, gainMax)

    weights = colEnergies[posMask]
    wNorm = weights / float(np.sum(weights))
    gGeo = float(np.exp(float(np.sum(wNorm * np.log(gSolved[posMask])))))
    sTarget = 1.0 / max(1e-6, gGeo)

    posVals = gSolved[posMask]
    sMin = float(np.max(gainMin / posVals)) if gainMin > 0.0 else 0.0
    sMax = float(np.min(gainMax / posVals))
    scale = float(np.clip(sTarget, min(sMin, sMax), max(sMin, sMax)))

    gNorm = gSolved.copy()
    gNorm[activeCol] = gSolved[activeCol] * scale
    gNorm[~activeCol] = 1.0
    return np.clip(gNorm, gainMin, gainMax)


def _solveRelativeGains(
    aScaled: np.ndarray,
    b: np.ndarray,
    bNorm: float,
    scfg: SynthesisConfig,
) -> tuple[np.ndarray, float, float, float]:
    """Bounded per-instrument ridge LSQ around g=1; returns `(gRel, errBefore, errAfter, maxDev)`."""
    if not (np.all(np.isfinite(aScaled)) and np.all(np.isfinite(b)) and math.isfinite(bNorm) and bNorm > 0.0):
        raise ValueError("Non-finite or invalid inputs to _solveRelativeGains")
    nAct = aScaled.shape[1]
    ones = np.ones(nAct, dtype=np.float64)
    errBefore = float(np.linalg.norm(aScaled @ ones - b) / bNorm)

    colEnergies = np.sum(aScaled**2, axis=0)
    regDiag = np.sqrt(np.maximum(1e-10, scfg.mixerRidgeLambda * colEnergies))
    aAug = np.vstack([aScaled, np.diag(regDiag)])
    bAug = np.concatenate([b, regDiag * ones])

    res = lsq_linear(aAug, bAug, bounds=(scfg.mixerGainMin, scfg.mixerGainMax), method="trf")
    gSolved = np.asarray(res.x, dtype=np.float64)
    gRel = _normalizeRelativeGainsSafe(gSolved, colEnergies, scfg.mixerGainMin, scfg.mixerGainMax)

    predAfter = aScaled @ gRel
    alpha2 = float(np.dot(predAfter, b) / (float(np.dot(predAfter, predAfter)) + 1e-12))
    errAfter = float(np.linalg.norm(alpha2 * predAfter - b) / bNorm)
    return gRel, errBefore, errAfter, float(np.max(np.abs(gRel - 1.0)))


def _physicalPlayerKey(instId: str) -> str:
    for suf in ("_rh", "_lh", "_ped", "_pedal"):
        if instId.endswith(suf) and len(instId) > len(suf):
            return instId[: -len(suf)]
    return instId


def _groupColumnsByPhysicalPlayer(A: np.ndarray, activeInsts: list[str]) -> tuple[np.ndarray, list[int]]:
    keys = [_physicalPlayerKey(i) for i in activeInsts]
    players = list(dict.fromkeys(keys))
    pIdx = {p: idx for idx, p in enumerate(players)}
    colMap = [pIdx[k] for k in keys]
    if len(players) == len(activeInsts):
        return A, colMap
    grouped = np.zeros((A.shape[0], len(players)), dtype=np.float64)
    for j, gIdx in enumerate(colMap):
        grouped[:, gIdx] += A[:, j]
    return grouped, colMap


def _isMixerSleeping(
    enableLsqMixer: bool,
    dynNotes: list[NoteEvent],
    audio: np.ndarray,
    store: DeTailStore | None,
    preset: InstrumentationPreset,
    vObsPrecomputed: np.ndarray | None = None,
) -> bool:
    uniqueIds = list(dict.fromkeys(i.id for i in preset.instruments))
    isSinglePhysicalInst = len(dict.fromkeys(_physicalPlayerKey(i) for i in uniqueIds)) < 2
    hasValidVobs = (
        vObsPrecomputed is not None
        and np.asarray(vObsPrecomputed).ndim == 2
        and np.asarray(vObsPrecomputed).shape[1] > 0
    )
    hasAudio = hasValidVobs or _audioSampleCount(audio) >= 1024
    return (not enableLsqMixer) or not dynNotes or (not hasAudio) or store is None or isSinglePhysicalInst


def _applyMixerHallAndCodecWeights(
    A: np.ndarray, vSub: np.ndarray, F: int, tSub: int, frameSec: float, stride: int,
    codecWeights: np.ndarray | None, hallProfile: object | None,
) -> tuple[np.ndarray, np.ndarray]:
    from engine.synthesis.BusPhysics import _causalExpFilterMatrix, _hallDecayFromProfile
    if hallProfile is not None and float(getattr(hallProfile, "rt60Sec", 0.0) or 0.0) > 0.05:
        gammaF, hfCurve = _hallDecayFromProfile(F, frameSec * float(max(1, stride)), hallProfile)  # type: ignore[arg-type]
        for j in range(A.shape[1]):
            mat = A[:, j].reshape(F, tSub)
            wet = _causalExpFilterMatrix(mat * hfCurve[:, None], gammaF)
            A[:, j] = (0.75 * mat + 0.25 * wet).reshape(-1)
    if codecWeights is not None and len(codecWeights) == F:
        wBin = np.clip(np.asarray(codecWeights, dtype=np.float64), 0.1, 1.0)
        vSub = vSub * wBin[:, None]
        for j in range(A.shape[1]):
            A[:, j] = (A[:, j].reshape(F, tSub) * wBin[:, None]).reshape(-1)
    return A, vSub


def _fitLsqMixerGains(
    dynNotes: list[NoteEvent], activeInsts: list[str], instIds: list[str],
    audio: np.ndarray, preset: InstrumentationPreset, store: DeTailStore,
    ccfg: CQTConfig, scfg: SynthesisConfig, dynamicRef: str,
    vObsPrecomputed: np.ndarray | None = None,
    codecWeights: np.ndarray | None = None,
    hallProfile: object | None = None,
) -> tuple[np.ndarray, float, float, float] | str:
    """Return `(gRel, errBefore, errAfter, maxDev)` or a bypass reason string."""
    wSustain, keys, records, _ = store.loadBasisMatrix(
        presetName=preset.name, instrumentIds=instIds, dynamic=dynamicRef, cqtCfg=ccfg
    )
    keyToCol = {k: idx for idx, k in enumerate(keys)}
    recMap = {(r.instrumentId, r.midiPitch): r for r in records}
    vObs = (
        np.asarray(vObsPrecomputed, dtype=np.float64)
        if vObsPrecomputed is not None
        else computePhaseInvariantCqt(_toMonoAudio(audio), ccfg)
    )
    if vObs.ndim != 2 or vObs.shape[1] == 0 or not np.all(np.isfinite(vObs)):
        return "Observed audio spectrum is empty or non-finite."
    F, T = vObs.shape
    if wSustain.shape[0] != F:
        return "Basis matrix bin count mismatches CQT spectrum."
    stride = max(1, 4 if T >= 40 else 1)
    vSub = _blockAverageSpectrum(vObs, stride)
    A = _buildPredictedMatrix(
        dynNotes, activeInsts, wSustain, keyToCol, recMap,
        F, vSub.shape[1], T, stride, ccfg.frameDurationSec, dynamicRef=dynamicRef,
    )
    A, vSub = _applyMixerHallAndCodecWeights(A, vSub, F, vSub.shape[1], ccfg.frameDurationSec, stride, codecWeights, hallProfile)
    b = vSub.reshape(-1)
    bNorm = float(np.linalg.norm(b))
    if not np.isfinite(bNorm) or bNorm < 1e-8:
        return "Observed audio spectrum is near-silent or non-finite."
    aSum = np.sum(A, axis=1)
    denomA = float(np.dot(aSum, aSum))
    if denomA < 1e-12:
        return "Predicted basis matrix has zero energy."
    proj = float(np.dot(aSum, b))
    if not np.isfinite(proj) or proj <= 1e-12:
        return "Predicted basis has no overlap with observed audio."
    alpha = max(1e-6, proj / denomA)
    aGrouped, colMap = _groupColumnsByPhysicalPlayer(A, activeInsts)
    gGroup, errBefore, errAfter, maxDev = _solveRelativeGains(aGrouped * alpha, b, bNorm, scfg)
    return np.array([gGroup[gIdx] for gIdx in colMap], dtype=np.float64), errBefore, errAfter, maxDev


def _finalizeMixerFit(
    graph: CandidateNoteGraph,
    dynNotes: list[NoteEvent],
    unityGains: dict[str, float],
    instDynamics: dict[str, str],
    activeInsts: list[str],
    fitted: tuple[np.ndarray, float, float, float],
    scfg: SynthesisConfig,
    foreignInsts: list[str],
) -> tuple[CandidateNoteGraph, MixerSolution]:
    """Apply bypass gate or commit regularized relative mixer gains."""
    gRel, errBefore, errAfter, maxDev = fitted
    foreignNote = f" (ignored unmapped={foreignInsts})" if foreignInsts else ""
    if errBefore <= scfg.mixerBypassTolerance or maxDev < 0.12 or (errBefore - errAfter) < 0.015:
        return _bypassResult(
            graph, dynNotes, unityGains, instDynamics,
            f"Bypassed mixer overrides: timbre dynamics already match "
            f"(errBefore={errBefore:.3f}, errAfter={errAfter:.3f}, maxDev={maxDev:.3f}){foreignNote}.",
            errBefore, errAfter,
        )
    finalGains = {**unityGains, **{instId: round(float(gRel[j]), 4) for j, instId in enumerate(activeInsts)}}
    sol = MixerSolution(
        instrumentGains=finalGains,
        instrumentDynamics=instDynamics,
        predictedErrorBefore=round(errBefore, 5),
        predictedErrorAfter=round(errAfter, 5),
        mixerBypassed=False,
        reason=f"Applied regularized LSQ mixer balance (err {errBefore:.3f} -> {errAfter:.3f}, maxDev={maxDev:.3f}){foreignNote}.",
    )
    outGraph = graph.model_copy(update={"notes": dynNotes, "instrumentGains": finalGains, "mixerBypassed": False})
    return outGraph, sol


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
    codecWeights: np.ndarray | None = None,
    hallProfile: object | None = None,
) -> tuple[CandidateNoteGraph, MixerSolution]:
    """Two-stage Dynamics + Hall/Codec-weighted Ridge LSQ Mixer Solver."""
    ccfg, scfg = cqtCfg or CQTConfig(), synthCfg or SynthesisConfig()
    dynNotes, instDynamics = _resolveDynamics(
        graph, audio, preset, store, ccfg, dynamicRef, vObsPrecomputed=vObsPrecomputed
    )
    instIds = list(dict.fromkeys(i.id for i in preset.instruments))
    unityGains = {i: 1.0 for i in instIds}
    if _isMixerSleeping(enableLsqMixer, dynNotes, audio, store, preset, vObsPrecomputed=vObsPrecomputed):
        return _bypassResult(graph, dynNotes, unityGains, instDynamics, "LSQ multi-track mixer sleeping (GlobalController Tier 1 / solo or uncalibrated graph).")
    if store is None:
        raise ValueError("DeTailStore is required when LSQ mixer is active.")
    noteInstSet = {n.instrumentId for n in dynNotes}
    activeInsts = [i for i in instIds if i in noteInstSet]
    if len(activeInsts) < 2 or len(dict.fromkeys(_physicalPlayerKey(i) for i in activeInsts)) < 2:
        return _bypassResult(graph, dynNotes, unityGains, instDynamics, "Fewer than 2 physical instruments active.")
    fitted = _fitLsqMixerGains(
        dynNotes, activeInsts, instIds, audio, preset, store, ccfg, scfg, dynamicRef,
        vObsPrecomputed=vObsPrecomputed, codecWeights=codecWeights, hallProfile=hallProfile,
    )
    if isinstance(fitted, str):
        return _bypassResult(graph, dynNotes, unityGains, instDynamics, fitted)
    return _finalizeMixerFit(graph, dynNotes, unityGains, instDynamics, activeInsts, fitted, scfg, sorted(noteInstSet - set(instIds)))
