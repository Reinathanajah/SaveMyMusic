from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import librosa
import numpy as np
from scipy.ndimage import median_filter, minimum_filter1d

from engine.Config import CQTConfig, NMFConfig
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, StructureMap

if TYPE_CHECKING:  # avoids the calibration <-> spectral import cycle at runtime
    from engine.calibration.DeTailStore import DeTailStore


_MIN_CQT_SAMPLES = 131072  # >= 128 * 1024 so 7-octave CQT never underflows lowest-octave n_fft=1024
_LOGGER = logging.getLogger(__name__)


def tuningBinsToCents(tuningBins: float, binsPerOctave: int = 36) -> float:
    """Convert CQT tuning deviation (fractions of a bin at `binsPerOctave`) to cents."""
    return float(tuningBins) * (1200.0 / float(max(1, binsPerOctave)))


def tuningBinsToA4Hz(tuningBins: float, binsPerOctave: int = 36) -> float:
    """Convert CQT tuning deviation to exact concert reference frequency A4 in Hz."""
    return float(440.0 * (2.0 ** (tuningBinsToCents(tuningBins, binsPerOctave=binsPerOctave) / 1200.0)))


def _prepareMonoAudio(audio: np.ndarray, sr: int) -> np.ndarray:
    """Validate sampleRate & finiteness and downmix stereo `(2, N)` / `(N, 2)` to contiguous `float32`."""
    if sr <= 0:
        raise ValueError(f"sampleRate must be positive, got {sr}")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] <= 2:
            arr = np.mean(arr, axis=0, dtype=np.float32)
        elif arr.shape[1] <= 2:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        else:
            raise ValueError(f"Unsupported 2D audio shape {arr.shape}; expected mono or stereo")
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D/stereo audio array, got ndim={arr.ndim}")
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise ValueError("audio contains non-finite values (NaN or Inf)")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _circularMedianSemitones(semiEsts: list[float]) -> float:
    """True circular median on `[-0.5, 0.5]` semitones (`mod 1` circle) avoiding +-50c branch-cut collapse."""
    vals = np.asarray(semiEsts, dtype=np.float64)
    angles = 2.0 * math.pi * vals
    mu = math.atan2(float(np.sum(np.sin(angles))), float(np.sum(np.cos(angles)))) / (2.0 * math.pi)
    diffs = ((vals - mu + 0.5) % 1.0) - 0.5
    med = ((mu + float(np.median(diffs)) + 0.5) % 1.0) - 0.5
    return 0.5 if abs(med + 0.5) < 1e-12 and mu >= 0.0 else med


def _selectTuningSegments(yF32: np.ndarray, sr: int) -> list[np.ndarray]:
    """Select up to 4 energy-rich 10s windows, falling back to the loudest block across the full recording."""
    n, winLen = len(yF32), sr * 10
    if n <= int(sr * 14):
        return [yF32]
    maxStart = max(0, n - winLen)
    segments: list[np.ndarray] = []
    for frac in (0.15, 0.35, 0.55, 0.75):
        i0 = int(round(frac * maxStart))
        seg = yF32[i0 : min(n, i0 + winLen)]
        if len(seg) >= sr * 2 and float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) > 1e-4:
            segments.append(seg)
    if segments:
        return segments
    bestSeg, bestRms = yF32[: min(n, winLen)], 0.0
    for i0 in range(0, n, winLen):
        seg = yF32[i0 : min(n, i0 + winLen)]
        if len(seg) < sr:
            continue
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        if rms > bestRms:
            bestRms, bestSeg = rms, seg
    return [bestSeg] if bestRms > 1e-4 else []


def estimateAudioTuningBins(audio: np.ndarray, cqtCfg: CQTConfig) -> float:
    """F04 unwrapped multi-window tuning estimator with circular median on `[-50c, +50c]`."""
    sr = int(cqtCfg.sampleRate)
    yF32 = _prepareMonoAudio(audio, sr)
    if len(yF32) < sr or float(np.max(np.abs(yF32))) < 1e-4:
        return 0.0
    nFft = max(2048, 1 << int(round(math.log2(max(2048.0, 4096.0 * sr / 44100.0)))))
    semiEsts: list[float] = []
    for seg in _selectTuningSegments(yF32, sr):
        try:
            t12 = float(librosa.estimate_tuning(y=seg, sr=sr, bins_per_octave=12, n_fft=nFft, resolution=0.01))
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            _LOGGER.debug("Skipping CQT tuning estimate segment: %s", exc)
            continue
        if math.isfinite(t12):
            semiEsts.append(t12)
    if not semiEsts:
        return 0.0
    medSemi = _circularMedianSemitones(semiEsts)
    if abs(medSemi) < 0.025:
        return 0.0
    scale = float(cqtCfg.binsPerOctave) / 12.0
    return float(np.clip(medSemi * scale, -0.5 * scale, 0.5 * scale))


def computePhaseInvariantCqt(audio: np.ndarray, cqtCfg: CQTConfig, tuning: float = 0.0) -> np.ndarray:
    """Compute non-negative, phase-invariant CQT magnitude spectrogram `V [nBins, nFrames]`."""
    sr, hop = int(cqtCfg.sampleRate), int(cqtCfg.hopLength)
    if hop <= 0 or not math.isfinite(float(tuning)):
        raise ValueError(f"Invalid CQT params: hopLength={hop}, tuning={tuning}")
    y = _prepareMonoAudio(audio, sr)
    nOrig = len(y)
    expectedFrames = 1 + (nOrig // hop) if nOrig > 0 else 0
    if expectedFrames == 0:
        return np.zeros((cqtCfg.nBins, 0), dtype=np.float64)
    yIn = np.pad(y, (0, _MIN_CQT_SAMPLES - nOrig), mode="constant") if nOrig < _MIN_CQT_SAMPLES else y
    C = librosa.cqt(
        y=yIn,
        sr=sr,
        hop_length=hop,
        fmin=float(librosa.midi_to_hz(cqtCfg.fminMidi)),
        n_bins=cqtCfg.nBins,
        bins_per_octave=cqtCfg.binsPerOctave,
        tuning=float(tuning),
    )
    return np.maximum(np.abs(C[:, :expectedFrames]).astype(np.float64), 0.0)


def _validateNmfInputs(
    V: np.ndarray,
    wFixed: np.ndarray,
    cfg: NMFConfig,
    seedPriorH: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if int(cfg.nIter) <= 0:
        raise ValueError(f"nmfCfg.nIter must be positive, got {cfg.nIter}")
    vArr, wArr = np.asarray(V, dtype=np.float64), np.asarray(wFixed, dtype=np.float64)
    if vArr.ndim != 2 or wArr.ndim != 2 or vArr.shape[0] != wArr.shape[0]:
        raise ValueError(f"CQT bin/shape mismatch: V={vArr.shape}, wFixed={wArr.shape}")
    if not (bool(np.all(np.isfinite(vArr))) and bool(np.all(vArr >= 0.0))):
        raise ValueError("V must contain finite non-negative magnitudes")
    if not (bool(np.all(np.isfinite(wArr))) and bool(np.all(wArr >= 0.0))):
        raise ValueError("wFixed must contain finite non-negative magnitudes")
    if seedPriorH is not None:
        sArr = np.asarray(seedPriorH, dtype=np.float64)
        if sArr.shape != (wArr.shape[1], vArr.shape[1]) or not bool(np.all(np.isfinite(sArr))):
            raise ValueError(f"Invalid seedPriorH shape/values: expected {(wArr.shape[1], vArr.shape[1])}, got {sArr.shape}")
    return vArr, wArr


def runSupervisedNmf(
    V: np.ndarray,
    wFixed: np.ndarray,
    nmfCfg: NMFConfig | None = None,
    seedPriorH: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """BLAS KL-NMF with locked `wFixed`, active MAP `seedPriorH`, and true `||V - wFixed@H||/||V||` error."""
    cfg = nmfCfg or NMFConfig()
    eps = 1e-10
    vArr, wArr = _validateNmfInputs(V, wFixed, cfg, seedPriorH)
    F, T = vArr.shape
    K = wArr.shape[1]
    if T == 0 or K == 0:
        return np.zeros((K, T), dtype=np.float64), 0.0

    colL1 = np.sum(wArr, axis=0, keepdims=True)
    wNorm = np.where(colL1 > eps, wArr / np.maximum(colL1, eps), 0.0)
    nNoise = max(0, int(cfg.noiseBasisCols))
    if nNoise > 0:
        wNoise = np.random.default_rng(42).uniform(0.1, 1.0, size=(F, nNoise))
        wNoise /= np.maximum(np.sum(wNoise, axis=0, keepdims=True), eps)
        W = np.hstack([wNorm, wNoise])
    else:
        W = wNorm

    kTotal = W.shape[1]
    vScale = float(np.mean(vArr)) + eps
    H = np.full((kTotal, T), vScale / max(1, kTotal), dtype=np.float64)
    l1Mat = np.full((kTotal, T), float(cfg.sparsityL1), dtype=np.float64)
    if nNoise > 0:
        l1Mat[K:, :] = float(cfg.sparsityL1) * 2.5

    wColsum = np.sum(W, axis=0, keepdims=True).T
    priorFloor = np.zeros((kTotal, T), dtype=np.float64)
    if seedPriorH is not None:
        seedClip = np.clip(np.asarray(seedPriorH, dtype=np.float64), 0.0, 1.0)
        boost = max(1.0, float(cfg.seedMidiBoost))
        H[:K, :] *= 1.0 + (boost - 1.0) * seedClip
        l1Mat[:K, :] /= 1.0 + (boost - 1.0) * seedClip
        priorFloor[:K, :] = 0.05 * max(0.0, boost - 1.0) * (vScale / max(1, K)) * seedClip * (wColsum[:K, :] > eps)
    denomH = wColsum + l1Mat + eps

    for _ in range(int(cfg.nIter)):
        ratio = vArr / (W @ H + eps)
        H = (H * (W.T @ ratio) + priorFloor) / denomH
        np.maximum(H, 0.0, out=H)
        if nNoise > 0:
            ratio = vArr / (W @ H + eps)
            hNoise = H[K:, :]
            W[:, K:] *= (ratio @ hNoise.T) / (np.sum(hNoise, axis=1, keepdims=True).T + eps)
            wNSum = np.sum(W[:, K:], axis=0, keepdims=True)
            W[:, K:] = np.where(wNSum > eps, W[:, K:] / np.maximum(wNSum, eps), 1.0 / float(max(1, F)))

    vHatNotes = wNorm @ H[:K, :]
    vHatFull = W @ H
    vNorm = float(np.linalg.norm(vArr))
    notesShare = float(np.linalg.norm(vHatNotes)) / (float(np.linalg.norm(vHatFull)) + eps)
    vHatEval = vHatFull if notesShare >= 0.50 else vHatNotes
    relError = float(np.linalg.norm(vArr - vHatEval) / vNorm) if vNorm > eps else 0.0
    return H[:K, :], relError


_NON_VIBRATO_PREFIXES = ("piano", "harpsichord", "celesta", "harp", "organ", "timpani", "percussion")


def _peelHarmonicOvertones(hOut: np.ndarray, keys: list[tuple[str, int]]) -> None:
    """Order-invariant single-pass peeling of weak +12/+19/+24/+28 overtone ghosts using a pre-peel snapshot."""
    hSnap = hOut.copy()
    byPitch: dict[int, list[int]] = {}
    byInstPitch: dict[tuple[str, int], int] = {}
    for k, (instId, p) in enumerate(keys):
        byPitch.setdefault(int(p), []).append(k)
        byInstPitch[(instId, int(p))] = k

    for kHi, (instId, pHi) in enumerate(keys):
        row = hSnap[kHi, :]
        ghost = np.zeros(row.shape, dtype=bool)
        for interval in (12, 19):
            pLo = int(pHi) - interval
            if pLo in byPitch:
                loS = np.max(hSnap[byPitch[pLo], :], axis=0)
                ghost |= (loS > 0.0) & (row < 0.30 * loS)
            kSame = byInstPitch.get((instId, pLo))
            if kSame is not None:
                loSame = hSnap[kSame, :]
                ghost |= (loSame > 0.0) & (row < 0.42 * loSame)
        for interval in (24, 28):
            pLo = int(pHi) - interval
            if pLo in byPitch:
                loHi = np.max(hSnap[byPitch[pLo], :], axis=0)
                ghost |= (loHi > 0.0) & (row < 0.09 * loHi)
        hOut[kHi, ghost] = row[ghost] * 0.12


def _applyLowAnchorAndHarmonicPeeling(H: np.ndarray, V: np.ndarray, keys: list[tuple[str, int]], cqtCfg: CQTConfig, nmfCfg: NMFConfig) -> np.ndarray:
    """Bottom-up low-register f0 anchoring (weak-f0 acoustic bass safe) and single-pass harmonic ghost peeling."""
    hOut = H.copy()
    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    if nmfCfg.enableLowRegisterAnchor:
        vFrameMax = np.max(V, axis=0) + 1e-10
        for k, (_, midi) in enumerate(keys):
            if midi <= 55:
                f0 = float(librosa.midi_to_hz(midi))
                b = max(0, min(V.shape[0] - 1, int(round(cqtCfg.binsPerOctave * np.log2(f0 / fmin)))))
                localF0 = np.max(V[max(0, b - 1) : min(V.shape[0], b + 2), :], axis=0)
                floorRatio = 0.015 if midi <= 48 else 0.04
                hOut[k, localF0 < (floorRatio * vFrameMax)] *= 0.25
    if nmfCfg.enableTopDownPeeling:
        _peelHarmonicOvertones(hOut, keys)
    return hOut


def _suppressCrossInstrumentBleed(hSmooth: np.ndarray, keys: list[tuple[str, int]]) -> None:
    """Suppress weak cross-instrument same-pitch bleed (< 40% of dominant) while preserving orchestral unisons."""
    hSnap = hSmooth.copy()
    byPitch: dict[int, list[int]] = {}
    for k, (_, p) in enumerate(keys):
        byPitch.setdefault(p, []).append(k)
    for pRows in byPitch.values():
        if len(pRows) <= 1:
            continue
        domP = np.max(hSnap[pRows, :], axis=0)
        for rIdx in pRows:
            hSmooth[rIdx, (domP > 0.0) & (hSnap[rIdx, :] < 0.40 * domP)] = 0.0


def _suppressVibratoSidebands(hSmooth: np.ndarray, keys: list[tuple[str, int]]) -> None:
    """Prune weak +-1 semitone vibrato skirts (< 50% of neighbor) on vibrato-capable instruments only."""
    instPitchRow: dict[tuple[str, int], int] = {k: idx for idx, k in enumerate(keys)}
    hPreVib = hSmooth.copy()
    for k, (instId, p) in enumerate(keys):
        if instId.lower().startswith(_NON_VIBRATO_PREFIXES):
            continue
        nbrRows = [instPitchRow[(instId, p + d)] for d in (-1, 1) if (instId, p + d) in instPitchRow]
        if not nbrRows:
            continue
        nbrMax = np.max(hPreVib[nbrRows, :], axis=0)
        hSmooth[k, (nbrMax > 0.0) & (hPreVib[k, :] < 0.50 * nbrMax)] = 0.0


def _enforcePolyphonyCap(hSmooth: np.ndarray, keys: list[tuple[str, int]], cfg: NMFConfig, T: int) -> None:
    """Vectorized per-instrument polyphony cap with weak-bleed pruning for sparse/melodic voices."""
    if cfg.maxPolyphonyPerInstrument <= 0 or T <= 0:
        return
    instRows: dict[str, list[int]] = {}
    for k, (instId, _) in enumerate(keys):
        instRows.setdefault(instId, []).append(k)
    cols = np.arange(T)[None, :]
    for rows in instRows.values():
        if len(rows) > 1 and cfg.maxPolyphonyPerInstrument <= 2:
            top = np.max(hSmooth[rows, :], axis=0)
            for rIdx in rows:
                hSmooth[rIdx, (top > 0.0) & (hSmooth[rIdx, :] < 0.48 * top)] = 0.0
        dropCount = len(rows) - cfg.maxPolyphonyPerInstrument
        if dropCount <= 0:
            continue
        sub = hSmooth[rows, :]
        dropIdx = np.argpartition(sub, dropCount, axis=0)[:dropCount, :]
        sub[dropIdx, cols] = 0.0
        hSmooth[rows, :] = sub


def _backtrackAttackRamps(
    row: np.ndarray, spans: list[tuple[int, int]], threshOn: float,
    strictMonotone: bool = True, rawRow: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Backtrack confirmed onsets leftward along attack ramps without merging percussive re-strikes."""
    atkFloor = 0.25 * threshOn
    out: list[tuple[int, int]] = []
    prevEnd = 0
    for s0, s1 in spans:
        minCur = (prevEnd + 1) if (strictMonotone and prevEnd > 0) else prevEnd
        cur = s0
        while cur > minCur and float(row[cur - 1]) >= atkFloor and (not strictMonotone or prevEnd == 0 or float(row[cur - 1]) <= float(row[cur])):
            cur -= 1
        if not strictMonotone and rawRow is not None and (s1 - s0) >= 4:
            lookLo = max(minCur, cur - 14)
            hits = np.flatnonzero(rawRow[lookLo:cur] >= atkFloor)
            if hits.size > 0:
                cur = lookLo + int(hits[0])
        out.append((cur, s1))
        prevEnd = s1
    return out


def _hysteresisSpans(
    row: np.ndarray, threshOn: float, threshOff: float, T: int,
    allowValleySplit: bool = True, rawRow: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Dual-threshold hysteresis state machine with percussive valley re-onset splitting and attack backtracking."""
    spans: list[tuple[int, int]] = []
    active, startF, runPeak, dipped, prevVal = False, 0, 0.0, False, 0.0
    for t in range(T):
        val = float(row[t])
        if not active and val >= threshOn:
            active, startF, runPeak, dipped = True, t, val, False
        elif active:
            if val < threshOff:
                spans.append((startF, t))
                active = False
            elif allowValleySplit and dipped and val >= max(threshOn, 1.8 * prevVal):
                spans.append((startF, t))
                startF, runPeak, dipped = t, val, False
            else:
                runPeak = max(runPeak, val)
                if val <= 0.55 * runPeak:
                    dipped = True
        prevVal = val
    if active:
        spans.append((startF, T))
    return _backtrackAttackRamps(row, spans, threshOn, strictMonotone=allowValleySplit, rawRow=rawRow)


def _mergeMicroGaps(spans: list[tuple[int, int]], mergeFrames: int, allowZeroGap: bool = False) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    loGap = 0 if allowZeroGap else 1
    for s0, s1 in spans:
        if merged and loGap <= (s0 - merged[-1][1]) <= mergeFrames:
            merged[-1] = (merged[-1][0], s1)
        else:
            merged.append((s0, s1))
    return merged


def _spansToNoteEvents(
    row: np.ndarray, merged: list[tuple[int, int]], instId: str, midiPitch: int,
    instPeak: float, frameSec: float, minFrames: int, maxTime: float, minMean: float = 0.0,
) -> list[NoteEvent]:
    out: list[NoteEvent] = []
    if maxTime <= 0.0:
        return out
    for s0, s1 in merged:
        if (s1 - s0) < minFrames:
            continue
        onset = round(max(0.0, s0 * frameSec), 4)
        if onset >= maxTime - 1e-4:
            continue
        offset = round(min(maxTime, max(onset + frameSec, s1 * frameSec)), 4)
        if offset <= onset:
            continue
        seg = row[s0:s1]
        peakVal, meanVal = float(np.max(seg)), float(np.mean(seg))
        if minMean > 0.0 and meanVal < minMean:
            continue
        conf = float(np.clip(meanVal / (instPeak + 1e-10), 0.05, 1.0))
        vel = int(np.clip(round(45 + 75 * (peakVal / (instPeak + 1e-10))), 32, 120))
        out.append(NoteEvent(
            instrumentId=instId, midiPitch=midiPitch, onsetSec=onset, offsetSec=offset,
            velocity=vel, confidence=round(conf, 4), voice=1, source="nmf",
        ))
    return out


def _effectiveInstrumentPeaks(hSmooth: np.ndarray, keys: list[tuple[str, int]], minFrames: int) -> tuple[dict[str, float], dict[str, float]]:
    """Compute raw and spike-immune sustained p98 per-instrument peaks (zero-padded boundary)."""
    instRows: dict[str, list[int]] = {}
    for k, (instId, _) in enumerate(keys):
        instRows.setdefault(instId, []).append(k)
    win = max(2, minFrames)
    ipRaw: dict[str, float] = {}
    ipEff: dict[str, float] = {}
    for ins, rows in instRows.items():
        instMax = np.max(hSmooth[rows, :], axis=0)
        pk = float(np.max(instMax)) if instMax.size else 0.0
        ipRaw[ins] = pk
        sus = minimum_filter1d(instMax, size=win, mode="constant", cval=0.0) if instMax.size >= win else instMax
        maxSus = float(np.max(sus)) if sus.size else 0.0
        ipEff[ins] = min(pk, 2.0 * maxSus) if maxSus > 1e-8 else 0.0
    return ipRaw, ipEff


def _resolveInstMinFrames(isPerc: bool, minFrames: int, minDurSec: float, frameSec: float) -> int:
    return minFrames if (isPerc or minDurSec < 0.035) else max(minFrames, int(round(0.065 / frameSec)))


def decodeActivationsToNotes(
    H: np.ndarray, keys: list[tuple[str, int]], cqtCfg: CQTConfig,
    nmfCfg: NMFConfig | None = None, durationSec: float | None = None,
) -> list[NoteEvent]:
    """Decode continuous NMF activations `H [K, T]` into pruned, hysteresis-gated `NoteEvent`s."""
    cfg = nmfCfg or NMFConfig()
    K, T = H.shape
    if K == 0 or T == 0:
        return []
    frameSec = cqtCfg.frameDurationSec
    maxTime = durationSec if durationSec is not None else T * frameSec
    hSmooth = median_filter(H, size=(1, 5)) if T >= 5 else H.copy()
    _suppressCrossInstrumentBleed(hSmooth, keys)
    _suppressVibratoSidebands(hSmooth, keys)
    _enforcePolyphonyCap(hSmooth, keys, cfg, T)
    if float(np.max(hSmooth)) < 1e-8:
        return []
    minFrames = max(1, int(round(cfg.minNoteDurationSec / frameSec)))
    mergeFrames = max(0, int(round(cfg.mergeGapSec / frameSec)))
    _, ipEff = _effectiveInstrumentPeaks(hSmooth, keys, minFrames)
    gpEff = max(ipEff.values()) if ipEff else 0.0
    if gpEff < 1e-8:
        return []
    globalFloor = cfg.activationRelThreshold * cfg.instrumentActivityRatio * gpEff
    rawNotes: list[NoteEvent] = []
    for k, (instId, midiPitch) in enumerate(keys):
        instPeak = ipEff.get(instId, 0.0)
        if instPeak < cfg.instrumentActivityRatio * gpEff:
            continue
        threshOn = max(cfg.activationAbsFloor, globalFloor, cfg.activationRelThreshold * instPeak)
        row = hSmooth[k, :]
        if float(np.max(row)) < threshOn:
            continue
        isPerc = instId.lower().startswith(_NON_VIBRATO_PREFIXES)
        spans = _hysteresisSpans(row, threshOn, 0.40 * threshOn, T, allowValleySplit=isPerc, rawRow=None if isPerc else H[k, :])
        effMerge = mergeFrames if isPerc else max(mergeFrames, int(round(0.14 / frameSec)))
        effMinF = _resolveInstMinFrames(isPerc, minFrames, cfg.minNoteDurationSec, frameSec)
        merged = _mergeMicroGaps(spans, effMerge, allowZeroGap=not isPerc)
        rawNotes.extend(
            _spansToNoteEvents(row, merged, instId, midiPitch, instPeak, frameSec, effMinF, maxTime, minMean=0.50 * threshOn)
        )
    rawNotes.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return rawNotes


def _buildSeedPriorH(
    seedNotes: list[NoteEvent] | None, keys: list[tuple[str, int]], nFrames: int, frameSec: float,
) -> np.ndarray | None:
    if not seedNotes or nFrames <= 0:
        return None
    keyToRow = {k: idx for idx, k in enumerate(keys)}
    prior = np.zeros((len(keys), nFrames), dtype=np.float64)
    for sn in seedNotes:
        r = keyToRow.get((sn.instrumentId, sn.midiPitch))
        if r is not None:
            f0 = max(0, min(nFrames - 1, int(round(sn.onsetSec / frameSec))))
            f1 = min(nFrames, max(f0 + 1, int(round(sn.offsetSec / frameSec))))
            prior[r, f0:f1] = 1.0
    return prior


def _consistentStructureBeats(structure: StructureMap) -> list[float]:
    beats = list(structure.beatTimesSec)
    if len(beats) >= 4 and structure.globalTempoBpm > 0.0:
        dts = np.diff(np.asarray(beats, dtype=np.float64))
        pos = dts[dts > 1e-3]
        if pos.size > 0 and abs((60.0 / float(np.median(pos))) - float(structure.globalTempoBpm)) / float(structure.globalTempoBpm) > 0.04:
            return []
    return beats


def transcribeAudioNmf(
    audio: np.ndarray, structure: StructureMap, preset: InstrumentationPreset, store: DeTailStore,
    cqtCfg: CQTConfig | None = None, nmfCfg: NMFConfig | None = None, dynamic: str = "mf",
    seedNotes: list[NoteEvent] | None = None, vObsPrecomputed: np.ndarray | None = None,
) -> CandidateNoteGraph:
    """Full Stage 1 phase-invariant CQT + BLAS Supervised NMF transcription preserving StructureMap."""
    from engine.calibration.VoiceAllocator import assignDuplicateTailVoices

    ccfg, ncfg = cqtCfg or CQTConfig(), nmfCfg or NMFConfig()
    if int(ccfg.sampleRate) <= 0 or int(ccfg.hopLength) <= 0:
        raise ValueError(f"Invalid CQTConfig: sampleRate={ccfg.sampleRate}, hopLength={ccfg.hopLength}")
    wSustain, keys, _, _ = store.loadBasisMatrix(
        presetName=preset.name, instrumentIds=[i.id for i in preset.instruments], dynamic=dynamic, cqtCfg=ccfg
    )
    if vObsPrecomputed is not None:
        V = np.asarray(vObsPrecomputed, dtype=np.float64)
        if V.ndim != 2 or V.shape[0] != wSustain.shape[0] or not (bool(np.all(np.isfinite(V))) and bool(np.all(V >= 0.0))):
            raise ValueError(f"Invalid vObsPrecomputed: shape={V.shape}, expected ({wSustain.shape[0]}, T) finite >= 0")
    else:
        yMono = _prepareMonoAudio(audio, int(ccfg.sampleRate))
        V = computePhaseInvariantCqt(yMono, ccfg, tuning=estimateAudioTuningBins(yMono, ccfg))

    seedPriorH = _buildSeedPriorH(seedNotes, keys, V.shape[1], ccfg.frameDurationSec)
    hRaw, relErr = runSupervisedNmf(V, wSustain, nmfCfg=ncfg, seedPriorH=seedPriorH)
    hClean = _applyLowAnchorAndHarmonicPeeling(hRaw, V, keys, ccfg, ncfg)
    notes = decodeActivationsToNotes(hClean, keys, cqtCfg=ccfg, nmfCfg=ncfg, durationSec=structure.durationSec)
    notes = assignDuplicateTailVoices(notes, store=store, presetName=preset.name, tempoBpm=structure.globalTempoBpm)

    counts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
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
        beatTimesSec=_consistentStructureBeats(structure),
        downbeatBeatIndices=list(structure.downbeatBeatIndices),
        tempoChanges=list(structure.tempoChanges),
        regimeBoundariesSec=list(structure.regimeBoundariesSec),
        leadInSec=float(structure.leadInSec),
        notes=notes,
        nmfReconstructionError=round(relErr, 5),
        notesPerInstrument=counts,
    )
