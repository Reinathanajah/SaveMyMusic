"""Pure-NumPy Bidirectional RoPE SwiGLU Phrase Transformer (`StyleEncoder`) & Phase-2 `E-H4`/`E-H6`/`E-H7` heads."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent
from engine.structure.BarGridSSOT import beatsPerBarForMeter, buildCanonicalBarWindows
from engine.style.RationalScoreExtractor import RationalNote, RationalScore
from engine.style.StyleMixture import (
    GenreOodDescriptor,
    StyleMixtureResult,
    computePcaResidualScore,
    computeWindowMixtureWeights,
    extractGenreOodFeatures,
    linearBayesFactorDelta,
)
from engine.style.StylePriorStore import (
    MEDIUM_VOCAB,
    METER_VOCAB,
    StylePriorBundle,
    TPC_MIN,
    TPC_NUM_CLASSES,
)

STYLE_BAR_FEATURE_DIM: int = 40
_MEDIUM_TO_IDX: dict[str, int] = {m: i for i, m in enumerate(MEDIUM_VOCAB)}


@dataclass(frozen=True, slots=True)
class StylePriorInferenceResult:
    medium: str
    totalBars: int
    barEmbeddings: np.ndarray                         # [M, dModel]
    windowEmbeddings: np.ndarray                      # [W, embedDim]
    mixture: StyleMixtureResult
    genreOod: GenreOodDescriptor
    spellingTpcBiasByBar: dict[int, dict[int, float]] # 1-based bar -> {tpc: signed LLR bias}
    cadenzaBarBias: dict[int, float]                  # 1-based bar -> signed LLR bias
    meterLogPriors: dict[tuple[int, int], float]      # (num, den) -> signed LLR bias
    pulseOctaveLogProbs: tuple[float, float, float]   # (0.5x, 1.0x, 2.0x)


def inferPresetMedium(preset: InstrumentationPreset) -> str:
    """Map an `InstrumentationPreset` to the canonical Style Prior medium vocabulary."""
    insts = preset.instruments
    fams = {i.family for i in insts}
    nInst = len(insts)
    if fams == {"keyboard"} and nInst <= 2:
        return "solo_piano"
    if fams == {"strings"} and nInst == 1:
        return "solo_bowed_string"
    if fams == {"strings"} and 2 <= nInst <= 8:
        return "chamber_strings"
    if fams <= {"woodwinds", "brass"} and nInst <= 8:
        return "chamber_winds"
    if nInst >= 8 or ("strings" in fams and bool(fams & {"woodwinds", "brass"})):
        return "full_orchestra"
    return "other_ensemble"


def mediumIndex(medium: str) -> int:
    return _MEDIUM_TO_IDX.get(medium, _MEDIUM_TO_IDX["other_ensemble"])


def _encodeSingleBarEvents(
    events: Sequence[tuple[int, float, float]],  # (midiPitch, relBeatInBar, durBeats)
    barLenBeats: float,
) -> np.ndarray:
    """Compute canonical 40-dim bar feature vector shared identically by training and online inference."""
    vec = np.zeros(STYLE_BAR_FEATURE_DIM, dtype=np.float32)
    if not events:
        return vec
    ordered = sorted(events, key=lambda x: (x[1], x[0]))
    nNotes = len(ordered)
    invN = 1.0 / float(nNotes)
    bLen = max(0.5, float(barLenBeats))

    # 0..11: Pitch-class distribution
    for p, _, _ in ordered:
        vec[int(p) % 12] += invN

    # Group simultaneous attacks into onset clusters (tol = 0.06 beat)
    clusters: list[tuple[float, list[int]]] = []
    for p, relB, _ in ordered:
        if clusters and (relB - clusters[-1][0]) <= 0.06:
            clusters[-1][1].append(int(p))
        else:
            clusters.append((relB, [int(p)]))

    # 12..23: Melodic interval histogram (10 magnitude bins + asc ratio + step ratio)
    if len(clusters) >= 2:
        topPs = [max(c[1]) for c in clusters]
        diffs = [topPs[i + 1] - topPs[i] for i in range(len(topPs) - 1)]
        invD = 1.0 / float(len(diffs))
        ascCnt = 0
        stepCnt = 0
        for dp in diffs:
            adp = abs(dp)
            if dp > 0:
                ascCnt += 1
            if 1 <= adp <= 2:
                stepCnt += 1
            if adp == 0:
                bIdx = 0
            elif adp <= 7:
                bIdx = adp
            elif adp <= 11:
                bIdx = 8
            else:
                bIdx = 9
            vec[12 + bIdx] += invD
        vec[22] = float(ascCnt) * invD
        vec[23] = float(stepCnt) * invD

    # 24..29: Register & polyphony
    pitches = [int(p) for p, _, _ in ordered]
    minP = float(min(pitches))
    maxP = float(max(pitches))
    clSizes = [len(c[1]) for c in clusters]
    vec[24] = minP / 127.0
    vec[25] = maxP / 127.0
    vec[26] = min(1.0, (maxP - minP) / 60.0)
    vec[27] = (float(sum(pitches)) * invN) / 127.0
    vec[28] = min(1.0, (float(sum(clSizes)) / float(max(1, len(clSizes)))) / 8.0)
    vec[29] = min(1.0, float(max(clSizes)) / 8.0)

    # 30..35: Rhythm & IOI dispersion
    vec[30] = min(1.0, float(nNotes) / 32.0)
    vec[31] = min(1.0, float(len(clusters)) / 24.0)
    vec[32] = min(1.0, math.log1p(float(len(clusters)) / bLen) / 2.5)
    if len(clusters) >= 3:
        iois = np.diff(np.asarray([c[0] for c in clusters], dtype=np.float64))
        pos = iois[iois > 1e-4]
        if pos.size >= 2:
            vec[33] = min(1.0, float(np.std(pos) / max(1e-4, float(np.mean(pos)))))
    fastCnt = sum(1 for _, _, d in ordered if d < 0.35)
    longCnt = sum(1 for _, _, d in ordered if d >= 1.50)
    vec[34] = float(fastCnt) * invN
    vec[35] = float(longCnt) * invN

    # 36..39: 4-quarter bar-phase accent profile
    invCl = 1.0 / float(max(1, len(clusters)))
    for relB, _ in clusters:
        qBin = min(3, max(0, int(math.floor(4.0 * (relB / bLen)))))
        vec[36 + qBin] += invCl
    return vec


def extractBarFeaturesFromRationalScore(score: RationalScore) -> np.ndarray:
    """Extract `[M, 40]` bar features directly from a lossless `RationalScore` (training path)."""
    nBars = max(1, int(score.totalMeasures))
    byBar: dict[int, list[tuple[int, float, float]]] = {}
    for n in score.notes:
        if n.isUnpitched or n.isGrace or n.midiPitch is None:
            continue
        byBar.setdefault(int(n.measureNumber), []).append(
            (int(n.midiPitch), float(n.measureOffsetQuarter), max(0.05, float(n.durationQuarter)))
        )
    barLenByNum: dict[int, float] = {}
    for (_, mNum), durQ in score.expectedMeasureDurationsQuarter.items():
        if mNum not in barLenByNum:
            barLenByNum[mNum] = max(0.5, float(durQ))
    feats = np.zeros((nBars, STYLE_BAR_FEATURE_DIM), dtype=np.float32)
    for mNum in range(1, nBars + 1):
        evs = byBar.get(mNum)
        if evs:
            feats[mNum - 1] = _encodeSingleBarEvents(evs, barLenByNum.get(mNum, 4.0))
    return feats


def extractBarFeaturesFromGraph(graph: CandidateNoteGraph) -> tuple[np.ndarray, int]:
    """Extract `[M, 40]` bar features from an online `CandidateNoteGraph` (inference path)."""
    windows = buildCanonicalBarWindows(
        beatTimesSec=graph.beatTimesSec,
        downbeatBeatIndices=graph.downbeatBeatIndices,
        timeSigNum=graph.timeSigNum,
        timeSigDen=graph.timeSigDen,
        tempoBpm=graph.tempoBpm,
        durationSec=graph.durationSec,
        leadInSec=float(graph.leadInSec),
    )
    if not windows:
        bpb = max(1.0, beatsPerBarForMeter(graph.timeSigNum, graph.timeSigDen))
        spb = 60.0 / max(20.0, float(graph.tempoBpm))
        nBars = max(1, int(math.ceil(float(graph.durationSec) / (bpb * spb))))
        barSpans = [(m, (m - 1) * bpb * spb, m * bpb * spb, bpb) for m in range(1, nBars + 1)]
    else:
        barSpans = [
            (w.measureNumber, float(w.startSec), max(float(w.startSec) + 0.05, float(w.endSec)), max(0.5, float(w.actualBeatsInBar)))
            for w in windows
        ]
    nBars = len(barSpans)
    barStarts = np.asarray([b[1] for b in barSpans], dtype=np.float64)
    byBar: dict[int, list[tuple[int, float, float]]] = {}
    for n in graph.notes:
        tOn = float(n.onsetSec)
        idx = int(np.clip(np.searchsorted(barStarts, tOn, side="right") - 1, 0, nBars - 1))
        _, bStart, bEnd, bBeats = barSpans[idx]
        bDur = max(0.05, bEnd - bStart)
        relB = max(0.0, min(bBeats, ((tOn - bStart) / bDur) * bBeats))
        durB = max(0.05, (float(n.durationSec) / bDur) * bBeats)
        byBar.setdefault(idx, []).append((int(n.midiPitch), relB, durB))
    feats = np.zeros((nBars, STYLE_BAR_FEATURE_DIM), dtype=np.float32)
    for idx in range(nBars):
        evs = byBar.get(idx)
        if evs:
            feats[idx] = _encodeSingleBarEvents(evs, barSpans[idx][3])
    return feats, nBars


def _rmsNorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))
    return (x / rms) * weight


def _silu(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return clipped / (np.float32(1.0) + np.exp(-clipped))


def _applyRope(x: np.ndarray) -> np.ndarray:
    """Apply standard rotary positional embeddings to `[T, H, D_h]` tensor."""
    seqLen, _, headDim = x.shape
    half = headDim // 2
    pos = np.arange(seqLen, dtype=np.float32)[:, None]
    freqs = np.exp(
        -math.log(10000.0) * (np.arange(half, dtype=np.float32) / float(max(1, half)))
    )[None, :]
    angles = pos * freqs  # [T, half]
    cosA = np.cos(angles)[:, None, :]
    sinA = np.sin(angles)[:, None, :]
    xEven = x[:, :, 0::2]
    xOdd = x[:, :, 1::2]
    out = np.empty_like(x)
    out[:, :, 0::2] = xEven * cosA - xOdd * sinA
    out[:, :, 1::2] = xEven * sinA + xOdd * cosA
    return out


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _logSoftmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def forwardStyleEncoderNumpy(
    barFeatures: np.ndarray,
    mediumIdx: int,
    bundle: StylePriorBundle,
) -> np.ndarray:
    """Run pure-NumPy Bidirectional RoPE SwiGLU Transformer over `[M, F] -> [M, dModel]`."""
    m = bundle.manifest
    t = bundle.tensors
    x = np.asarray(barFeatures, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != m.inputDim:
        raise ValueError(f"Expected barFeatures [M, {m.inputDim}], got {tuple(x.shape)}")
    seqLen = int(x.shape[0])
    if seqLen == 0:
        return np.zeros((0, m.dModel), dtype=np.float32)
    mIdx = max(0, min(len(MEDIUM_VOCAB) - 1, int(mediumIdx)))
    h = x @ t["in_proj.weight"].T + t["in_proj.bias"] + t["medium_emb.weight"][mIdx][None, :]

    headDim = m.dModel // m.numHeads
    invScale = np.float32(1.0 / math.sqrt(float(headDim)))
    for layerIdx in range(m.numLayers):
        p = f"layers.{layerIdx}"
        hNorm = _rmsNorm(h, t[f"{p}.norm1.weight"])
        qkv = hNorm @ t[f"{p}.qkv.weight"].T + t[f"{p}.qkv.bias"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = _applyRope(q.reshape(seqLen, m.numHeads, headDim))
        k = _applyRope(k.reshape(seqLen, m.numHeads, headDim))
        v = v.reshape(seqLen, m.numHeads, headDim)
        # Bidirectional attention [H, T, T]
        qH = np.transpose(q, (1, 0, 2))
        kH = np.transpose(k, (1, 2, 0))
        vH = np.transpose(v, (1, 0, 2))
        scores = np.matmul(qH, kH) * invScale
        attn = _softmax(scores, axis=-1)
        ctx = np.transpose(np.matmul(attn, vH), (1, 0, 2)).reshape(seqLen, m.dModel)
        h = h + (ctx @ t[f"{p}.out_proj.weight"].T + t[f"{p}.out_proj.bias"])

        hNorm2 = _rmsNorm(h, t[f"{p}.norm2.weight"])
        gate = _silu(hNorm2 @ t[f"{p}.ffn_gate.weight"].T)
        up = hNorm2 @ t[f"{p}.ffn_up.weight"].T
        h = h + ((gate * up) @ t[f"{p}.ffn_down.weight"].T)

    return _rmsNorm(h, t["final_norm.weight"])


def _buildWindowSlices(totalBars: int, windowBars: int) -> list[tuple[int, int]]:
    if totalBars <= windowBars:
        return [(0, totalBars)]
    stride = max(1, windowBars // 2)
    slices: list[tuple[int, int]] = []
    start = 0
    while start < totalBars:
        end = min(totalBars, start + windowBars)
        slices.append((start, end))
        if end >= totalBars:
            break
        start += stride
    return slices


def inferSymbolicStylePrior(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    bundle: StylePriorBundle,
) -> StylePriorInferenceResult:
    """Single forward pass of `StyleEncoder` + composite soft-simplex `StyleMixture` producing `E-H4`/`E-H6`/`E-H7` biases."""
    m = bundle.manifest
    t = bundle.tensors
    medium = inferPresetMedium(preset)
    barFeats, totalBars = extractBarFeaturesFromGraph(graph)
    zBar = forwardStyleEncoderNumpy(barFeats, mediumIndex(medium), bundle)  # [M, dModel]

    winSlices = _buildWindowSlices(totalBars, m.windowBars)
    pooled = np.stack([np.mean(zBar[a:b], axis=0) for a, b in winSlices], axis=0)  # [W, dModel]
    zWin = pooled @ t["embed_proj.weight"].T + t["embed_proj.bias"]  # [W, embedDim]

    if "ood.pca_mean" in t:
        pcaRes = computePcaResidualScore(
            zWin, t["ood.pca_mean"], t["ood.pca_basis"], float(t["ood.pca_residual_var"][0]),
        )
    else:
        pcaRes = np.zeros(len(winSlices), dtype=np.float64)

    genreOod = extractGenreOodFeatures(
        graph.notes, beatTimesSec=graph.beatTimesSec, timeSigNum=graph.timeSigNum, tempoBpm=graph.tempoBpm,
    )
    protoPriors = np.asarray([p.priorWeight for p in m.prototypes], dtype=np.float64)
    mixture = computeWindowMixtureWeights(
        zWindows=zWin,
        protoMeans=t["proto.means"],
        protoPrecs=t["proto.precisions"],
        protoPriors=protoPriors,
        oodPrior=m.oodPrior,
        tauStyle=m.tauStyle,
        etaOod=m.etaOod,
        pcaResiduals=pcaRes,
        pcaThreshold=m.oodPcaThreshold,
        betaLocal=m.globalBetaLocal,
        maxGlobalWeightEff=m.maxGlobalWeightEff,
        genreOodRisk=genreOod.oodRiskScore,
    )

    # Map each bar to its enclosing window mixture (average overlapping windows)
    kCnt = len(m.prototypes)
    barW = np.zeros((totalBars, kCnt), dtype=np.float64)
    barOod = np.zeros(totalBars, dtype=np.float64)
    barCnt = np.zeros(totalBars, dtype=np.float64)
    for wIdx, (a, b) in enumerate(winSlices):
        barW[a:b] += mixture.effectiveWindowWeights[wIdx][None, :]
        barOod[a:b] += mixture.effectiveWindowOodWeights[wIdx]
        barCnt[a:b] += 1.0
    barCntSafe = np.maximum(1.0, barCnt)
    barW /= barCntSafe[:, None]
    barOod /= barCntSafe

    # Head E-H6: per-bar TPC spelling LLR bias (encoder head + composite prototype Bayes-factor)
    spellLogProbs = _logSoftmax(zBar @ t["head_spelling.weight"].T + t["head_spelling.bias"], axis=-1)
    neutralTpcLog = np.asarray(t["neutral.tpc_log_probs"], dtype=np.float64)
    protoTpcLog = np.asarray(t["proto.tpc_log_probs"], dtype=np.float64)
    spellingByBar: dict[int, dict[int, float]] = {}
    for bIdx in range(totalBars):
        w0 = float(barOod[bIdx])
        scale = float(m.lambdaSpelling) * (1.0 - w0)
        if scale <= 1e-6:
            continue
        protoDelta = linearBayesFactorDelta(barW[bIdx], w0, protoTpcLog, neutralTpcLog, clipBound=m.llrClipBound)
        encDelta = np.clip(spellLogProbs[bIdx].astype(np.float64) - neutralTpcLog, -m.llrClipBound, m.llrClipBound)
        combined = np.clip(0.55 * encDelta + 0.45 * protoDelta, -m.llrClipBound, m.llrClipBound) * scale
        spellingByBar[bIdx + 1] = {TPC_MIN + c: float(combined[c]) for c in range(TPC_NUM_CLASSES)}

    # Head E-H4: per-bar free-cadenza LLR bias
    cadLogits = (zBar @ t["head_cadenza.weight"].T + t["head_cadenza.bias"]).reshape(-1).astype(np.float64)
    cadenzaByBar: dict[int, float] = {}
    for bIdx in range(totalBars):
        w0 = float(barOod[bIdx])
        scale = float(m.lambdaCadenza) * (1.0 - w0)
        if scale > 1e-6:
            cadenzaByBar[bIdx + 1] = float(np.clip(cadLogits[bIdx], -m.llrClipBound, m.llrClipBound) * scale)

    # Head E-H7: piece-global meter & pulse-octave prior
    zPiece = np.mean(zBar, axis=0)
    meterEncLog = _logSoftmax(zPiece @ t["head_meter.weight"].T + t["head_meter.bias"], axis=-1).astype(np.float64)
    neutralMeterLog = np.asarray(t["neutral.meter_log_probs"], dtype=np.float64)
    protoMeterLog = np.asarray(t["proto.meter_log_probs"], dtype=np.float64)
    gOod = float(mixture.globalOodWeight)
    meterScale = float(m.lambdaMeter) * (1.0 - gOod)
    protoMeterDelta = linearBayesFactorDelta(
        mixture.globalWeights, gOod, protoMeterLog, neutralMeterLog, clipBound=m.llrClipBound,
    )
    encMeterDelta = np.clip(meterEncLog - neutralMeterLog, -m.llrClipBound, m.llrClipBound)
    combMeter = np.clip(0.55 * encMeterDelta + 0.45 * protoMeterDelta, -m.llrClipBound, m.llrClipBound) * meterScale
    meterLogPriors = {METER_VOCAB[i]: float(combMeter[i]) for i in range(len(METER_VOCAB))}

    pulseLogProbs = _logSoftmax(
        zPiece @ t["head_pulse_octave.weight"].T + t["head_pulse_octave.bias"], axis=-1
    ).astype(np.float64)
    pulseTuple = (float(pulseLogProbs[0]), float(pulseLogProbs[1]), float(pulseLogProbs[2]))

    return StylePriorInferenceResult(
        medium=medium,
        totalBars=totalBars,
        barEmbeddings=zBar,
        windowEmbeddings=zWin,
        mixture=mixture,
        genreOod=genreOod,
        spellingTpcBiasByBar=spellingByBar,
        cadenzaBarBias=cadenzaByBar,
        meterLogPriors=meterLogPriors,
        pulseOctaveLogProbs=pulseTuple,
    )
