from __future__ import annotations

import logging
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
    """Convert CQT tuning deviation (fractions of a bin at `bins_per_octave`) to cents."""
    return float(tuningBins) * (1200.0 / float(max(1, binsPerOctave)))


def tuningBinsToA4Hz(tuningBins: float, binsPerOctave: int = 36) -> float:
    """Convert CQT tuning deviation to exact concert reference frequency A4 in Hz."""
    cents = tuningBinsToCents(tuningBins, binsPerOctave=binsPerOctave)
    return float(440.0 * (2.0 ** (cents / 1200.0)))


def estimateAudioTuningBins(audio: np.ndarray, cqtCfg: CQTConfig) -> float:
    """
    F04 Multi-Window Unwrapped Concert-Pitch Tuning Estimator:
      Samples up to 4 energy-rich 10s windows across the recording using `bins_per_octave=12`
      (full +-50 cent unwrapped range, avoiding the +-16.67c wraparound bug at 36 bpo!),
      takes the robust median, applies a 2.5-cent deadzone, and returns exact tuning in
      fractions of a CQT bin at `cqt_cfg.bins_per_octave` (clamped to +-50 cents).
    """
    sr = int(cqtCfg.sampleRate)
    n = len(audio)
    if n < sr:
        return 0.0
    if float(np.max(np.abs(audio))) < 1e-4:
        return 0.0

    yF32 = audio.astype(np.float32, copy=False)
    winLen = sr * 10
    segments: list[np.ndarray] = []
    if n <= int(sr * 14):
        segments.append(yF32)
    else:
        maxStart = max(0, n - winLen)
        for frac in (0.15, 0.35, 0.55, 0.75):
            i0 = int(round(frac * maxStart))
            seg = yF32[i0 : min(n, i0 + winLen)]
            if len(seg) >= sr * 2 and float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) > 1e-4:
                segments.append(seg)
        if not segments:
            segments.append(yF32[: min(n, sr * 20)])

    semiEsts: list[float] = []
    for seg in segments:
        try:
            t12 = float(
                librosa.estimate_tuning(
                    y=seg,
                    sr=sr,
                    bins_per_octave=12,
                    n_fft=4096,
                    resolution=0.01,
                )
            )
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            _LOGGER.debug("Skipping CQT tuning estimate segment: %s", exc)
            continue
        if np.isfinite(t12):
            semiEsts.append(t12)

    if not semiEsts:
        return 0.0

    # Circular-safe median in [-0.5, 0.5) semitones (+-50 cents)
    medSemi = float(np.median(semiEsts))
    if abs(medSemi) < 0.025:  # < 2.5 cents deadzone -> canonical A4 = 440.00 Hz
        return 0.0

    scale = float(cqtCfg.binsPerOctave) / 12.0
    maxBins = 0.5 * scale  # +-50 cents expressed in CQT bins (e.g. +-1.5 bins at 36 bpo)
    return float(np.clip(medSemi * scale, -maxBins, maxBins))


def computePhaseInvariantCqt(
    audio: np.ndarray,
    cqtCfg: CQTConfig,
    tuning: float = 0.0,
) -> np.ndarray:
    """Compute non-negative, phase-invariant CQT magnitude spectrogram V [n_bins, n_frames]."""
    y = audio.astype(np.float32, copy=False)
    nOrig = len(y)
    expectedFrames = 1 + (nOrig // cqtCfg.hopLength) if nOrig > 0 else 0
    if expectedFrames == 0:
        return np.zeros((cqtCfg.nBins, 0), dtype=np.float64)

    if nOrig < _MIN_CQT_SAMPLES:
        yIn = np.pad(y, (0, _MIN_CQT_SAMPLES - nOrig), mode="constant")
    else:
        yIn = y

    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    C = librosa.cqt(
        y=yIn,
        sr=cqtCfg.sampleRate,
        hop_length=cqtCfg.hopLength,
        fmin=fmin,
        n_bins=cqtCfg.nBins,
        bins_per_octave=cqtCfg.binsPerOctave,
        tuning=float(tuning),
    )
    return np.maximum(np.abs(C[:, :expectedFrames]).astype(np.float64), 0.0)


def runSupervisedNmf(
    V: np.ndarray,
    wFixed: np.ndarray,
    nmfCfg: NMFConfig | None = None,
    seedPriorH: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    BLAS-vectorized KL-divergence Supervised NMF (V ~= W_fixed @ H_notes + W_noise @ H_noise)
    with fixed calibrated basis W_fixed and L1 sparsity regularization on H.

    Returns:
        H_notes: [K, T] non-negative activation matrix for calibrated templates
        rel_error: Frobenius relative reconstruction error ||V - V_hat||_F / ||V||_F
    """
    cfg = nmfCfg or NMFConfig()
    eps = 1e-10
    F, T = V.shape
    K = wFixed.shape[1]
    if F != wFixed.shape[0]:
        raise ValueError(f"CQT bin mismatch: V has {F} bins, W_fixed has {wFixed.shape[0]} bins")

    # Normalize each fixed basis column to unit L1 norm so activations scale consistently
    wNorm = wFixed.astype(np.float64).copy()
    colL1 = np.sum(wNorm, axis=0, keepdims=True)
    wNorm = np.where(colL1 > eps, wNorm / np.maximum(colL1, eps), 0.0)

    nNoise = max(0, int(cfg.noiseBasisCols))
    if nNoise > 0:
        rng = np.random.default_rng(42)
        wNoise = rng.uniform(0.1, 1.0, size=(F, nNoise))
        wNoise /= np.maximum(np.sum(wNoise, axis=0, keepdims=True), eps)
        W = np.hstack([wNorm, wNoise])
    else:
        W = wNorm

    kTotal = W.shape[1]
    vScale = float(np.mean(V)) + eps
    H = np.full((kTotal, T), vScale / max(1, kTotal), dtype=np.float64)

    # Optional MIDI seed prior gently boosts seeded (instrument, pitch, frame) cells
    if seedPriorH is not None and seedPriorH.shape == (K, T):
        H[:K, :] *= 1.0 + (cfg.seedMidiBoost - 1.0) * np.clip(seedPriorH, 0.0, 1.0)

    # Precompute column sums of W_fixed for KL denominator
    l1Penalty = np.full((kTotal, 1), cfg.sparsityL1, dtype=np.float64)
    if nNoise > 0:
        # Slightly stronger L1 on noise columns so musical notes are preferred over noise
        l1Penalty[K:, 0] = cfg.sparsityL1 * 2.5

    for _ in range(cfg.nIter):
        vHat = W @ H + eps
        ratio = V / vHat
        # Update H (pure BLAS dgemm: W.T @ ratio)
        wColsum = np.sum(W, axis=0, keepdims=True).T + l1Penalty + eps
        H *= (W.T @ ratio) / wColsum
        np.maximum(H, 0.0, out=H)

        # Update only free noise basis columns W_noise (keep W_fixed strictly locked)
        if nNoise > 0:
            vHat = W @ H + eps
            ratio = V / vHat
            hNoise = H[K:, :]
            hRowsum = np.sum(hNoise, axis=1, keepdims=True).T + eps
            W[:, K:] *= (ratio @ hNoise.T) / hRowsum
            wNSum = np.sum(W[:, K:], axis=0, keepdims=True)
            W[:, K:] /= np.maximum(wNSum, eps)

    vHatFinal = W @ H
    vNorm = float(np.linalg.norm(V))
    relError = float(np.linalg.norm(V - vHatFinal) / vNorm) if vNorm > eps else 0.0
    return H[:K, :], relError


def _peelHarmonicOvertones(hOut: np.ndarray, keys: list[tuple[str, int]]) -> None:
    """Suppress +12/+19 octave/fifth overtones (both cross- and same-instrument) and weak +28 bass 5th harmonics."""
    byPitch: dict[int, list[int]] = {}
    byInstPitch: dict[tuple[str, int], int] = {}
    for k, (instId, p) in enumerate(keys):
        byPitch.setdefault(int(p), []).append(k)
        byInstPitch[(instId, int(p))] = k

    for kHi, (instId, pHi) in enumerate(keys):
        for interval in (12, 19):
            pLo = int(pHi) - interval
            if pLo in byPitch:
                loS = np.max(hOut[byPitch[pLo], :], axis=0)
                hOut[kHi, (loS > 0.0) & (hOut[kHi, :] < 0.42 * loS)] *= 0.10
            kSame = byInstPitch.get((instId, pLo))
            if kSame is not None:
                loSame = hOut[kSame, :]
                hOut[kHi, (loSame > 0.0) & (hOut[kHi, :] < 0.58 * loSame)] *= 0.10
        if (int(pHi) - 28) in byPitch:
            lo5th = np.max(hOut[byPitch[int(pHi) - 28], :], axis=0)
            hOut[kHi, (lo5th > 0.0) & (hOut[kHi, :] < 0.09 * lo5th)] *= 0.10


def _applyLowAnchorAndHarmonicPeeling(
    H: np.ndarray,
    V: np.ndarray,
    keys: list[tuple[str, int]],
    cqtCfg: CQTConfig,
    nmfCfg: NMFConfig,
) -> np.ndarray:
    """Bottom-up low-register f0 anchoring and top-down harmonic overtone ghost peeling."""
    hOut = H.copy()
    K, _ = hOut.shape
    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))

    if nmfCfg.enableLowRegisterAnchor:
        vFrameMax = np.max(V, axis=0) + 1e-10
        for k, (_, midi) in enumerate(keys):
            if midi <= 55:
                f0 = float(librosa.midi_to_hz(midi))
                b = max(0, min(V.shape[0] - 1, int(round(cqtCfg.binsPerOctave * np.log2(f0 / fmin)))))
                localF0 = np.max(V[max(0, b - 1) : min(V.shape[0], b + 2), :], axis=0)
                hOut[k, localF0 < (0.04 * vFrameMax)] *= 0.25

    if nmfCfg.enableTopDownPeeling:
        _peelHarmonicOvertones(hOut, keys)
    return hOut


def _suppressCrossInstrumentBleed(hSmooth: np.ndarray, keys: list[tuple[str, int]]) -> None:
    """Cross-instrument same-pitch winner-take-most suppression (< 58% of dominant owner)."""
    byPitch: dict[int, list[int]] = {}
    for k, (_, p) in enumerate(keys):
        byPitch.setdefault(p, []).append(k)
    for pRows in byPitch.values():
        if len(pRows) <= 1:
            continue
        domP = np.max(hSmooth[pRows, :], axis=0)
        for rIdx in pRows:
            bleedMask = (domP > 0.0) & (hSmooth[rIdx, :] < 0.58 * domP)
            hSmooth[rIdx, bleedMask] = 0.0


def _suppressVibratoSidebands(hSmooth: np.ndarray, keys: list[tuple[str, int]]) -> None:
    """Intra-instrument +-1 semitone vibrato sideband suppression (phantom neighbors from +-35-cent vibrato)."""
    instPitchRow: dict[tuple[str, int], int] = {k: idx for idx, k in enumerate(keys)}
    hPreVib = hSmooth.copy()
    for k, (instId, p) in enumerate(keys):
        nbrRows = [
            instPitchRow[(instId, p + d)]
            for d in (-1, 1)
            if (instId, p + d) in instPitchRow
        ]
        if not nbrRows:
            continue
        nbrMax = np.max(hPreVib[nbrRows, :], axis=0)
        vibMask = (nbrMax > 0.0) & (hPreVib[k, :] < 0.50 * nbrMax)
        hSmooth[k, vibMask] = 0.0


def _enforcePolyphonyCap(hSmooth: np.ndarray, keys: list[tuple[str, int]], cfg: NMFConfig, T: int) -> None:
    """Enforce per-instrument polyphony cap and suppress weak secondary bleed (< 48% of primary)."""
    if cfg.maxPolyphonyPerInstrument <= 0:
        return
    instRows: dict[str, list[int]] = {}
    for k, (instId, _) in enumerate(keys):
        instRows.setdefault(instId, []).append(k)
    for rows in instRows.values():
        if len(rows) > 1:
            instFrameTop = np.max(hSmooth[rows, :], axis=0)
            for rIdx in rows:
                weakSec = (instFrameTop > 0.0) & (hSmooth[rIdx, :] < 0.48 * instFrameTop)
                hSmooth[rIdx, weakSec] = 0.0
        if len(rows) <= cfg.maxPolyphonyPerInstrument:
            continue
        order = np.argsort(hSmooth[rows, :], axis=0)
        dropCount = len(rows) - cfg.maxPolyphonyPerInstrument
        for t in range(T):
            for rPos in order[:dropCount, t]:
                hSmooth[rows[rPos], t] = 0.0


def _backtrackAttackRamps(
    row: np.ndarray,
    spans: list[tuple[int, int]],
    threshOn: float,
) -> list[tuple[int, int]]:
    """Backtrack confirmed-note onsets leftward along slow rising bow/breath attack ramps."""
    atkFloor = 0.25 * threshOn
    out: list[tuple[int, int]] = []
    prevEnd = 0
    for s0, s1 in spans:
        cur = s0
        while cur > prevEnd and float(row[cur - 1]) >= atkFloor:
            cur -= 1
        out.append((cur, s1))
        prevEnd = s1
    return out


def _hysteresisSpans(row: np.ndarray, threshOn: float, threshOff: float, T: int) -> list[tuple[int, int]]:
    """Dual-threshold hysteresis state machine with bow-attack onset backtracking."""
    spans: list[tuple[int, int]] = []
    active = False
    startF = 0
    for t in range(T):
        val = float(row[t])
        if not active and val >= threshOn:
            active = True
            startF = t
        elif active and val < threshOff:
            spans.append((startF, t))
            active = False
    if active:
        spans.append((startF, T))
    return _backtrackAttackRamps(row, spans, threshOn)


def _mergeMicroGaps(spans: list[tuple[int, int]], mergeFrames: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s0, s1 in spans:
        if merged and (s0 - merged[-1][1]) <= mergeFrames:
            merged[-1] = (merged[-1][0], s1)
        else:
            merged.append((s0, s1))
    return merged


def _spansToNoteEvents(
    row: np.ndarray,
    merged: list[tuple[int, int]],
    instId: str,
    midiPitch: int,
    instPeak: float,
    frameSec: float,
    minFrames: int,
    maxTime: float,
) -> list[NoteEvent]:
    out: list[NoteEvent] = []
    for s0, s1 in merged:
        if (s1 - s0) < minFrames:
            continue
        seg = row[s0:s1]
        peakVal = float(np.max(seg))
        meanVal = float(np.mean(seg))
        onset = max(0.0, s0 * frameSec)
        offset = min(maxTime, max(onset + frameSec, s1 * frameSec))
        conf = float(np.clip(meanVal / (instPeak + 1e-10), 0.05, 1.0))
        vel = int(np.clip(round(45 + 75 * (peakVal / (instPeak + 1e-10))), 32, 120))
        out.append(
            NoteEvent(
                instrumentId=instId,
                midiPitch=midiPitch,
                onsetSec=round(onset, 4),
                offsetSec=round(offset, 4),
                velocity=vel,
                confidence=round(conf, 4),
                voice=1,
                source="nmf",
            )
        )
    return out


def _perInstrumentPeaks(hSmooth: np.ndarray, keys: list[tuple[str, int]]) -> dict[str, float]:
    """Per-instrument peaks keep loud bass from starving quieter upper voices while tacet instruments stay gated."""
    instPeaks: dict[str, float] = {}
    for k, (instId, _) in enumerate(keys):
        pk = float(np.max(hSmooth[k, :]))
        if pk > instPeaks.get(instId, 0.0):
            instPeaks[instId] = pk
    return instPeaks


def _effectiveInstrumentPeaks(
    hSmooth: np.ndarray,
    keys: list[tuple[str, int]],
    minFrames: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute raw and transient-clamped sustained per-instrument peaks."""
    ipRaw = _perInstrumentPeaks(hSmooth, keys)
    hSus = minimum_filter1d(hSmooth, size=minFrames, axis=1, mode="nearest") if hSmooth.shape[1] >= minFrames else hSmooth
    ipSus = _perInstrumentPeaks(hSus, keys)
    ipEff = {
        ins: min(pk, 2.0 * ipSus[ins]) if ipSus.get(ins, 0.0) > 1e-8 else pk
        for ins, pk in ipRaw.items()
    }
    return ipRaw, ipEff


def decodeActivationsToNotes(
    H: np.ndarray,
    keys: list[tuple[str, int]],
    cqtCfg: CQTConfig,
    nmfCfg: NMFConfig | None = None,
    durationSec: float | None = None,
) -> list[NoteEvent]:
    """Decode continuous NMF activations H [K, T] into pruned, hysteresis-gated NoteEvents."""
    cfg = nmfCfg or NMFConfig()
    K, T = H.shape
    if K == 0 or T == 0:
        return []

    frameSec = cqtCfg.frameDurationSec
    maxTime = durationSec if durationSec is not None else T * frameSec
    hSmooth = median_filter(H, size=(1, 7)) if T >= 7 else (median_filter(H, size=(1, 3)) if T >= 3 else H.copy())

    _suppressCrossInstrumentBleed(hSmooth, keys)
    _suppressVibratoSidebands(hSmooth, keys)
    _enforcePolyphonyCap(hSmooth, keys, cfg, T)

    globalPeak = float(np.max(hSmooth))
    if globalPeak < 1e-8:
        return []

    minFrames = max(1, int(round(cfg.minNoteDurationSec / frameSec)))
    mergeFrames = max(0, int(round(cfg.mergeGapSec / frameSec)))
    ipRaw, ipEff = _effectiveInstrumentPeaks(hSmooth, keys, minFrames)
    gpEff = max(ipEff.values()) if ipEff else globalPeak
    globalFloor = cfg.activationRelThreshold * cfg.instrumentActivityRatio * gpEff

    rawNotes: list[NoteEvent] = []
    for k, (instId, midiPitch) in enumerate(keys):
        if ipRaw.get(instId, 0.0) < cfg.instrumentActivityRatio * globalPeak:
            continue
        instPeak = ipEff.get(instId, 0.0)
        threshOn = max(cfg.activationAbsFloor, globalFloor, cfg.activationRelThreshold * instPeak)
        row = hSmooth[k, :]
        if float(np.max(row)) < threshOn:
            continue
        spans = _hysteresisSpans(row, threshOn, 0.40 * threshOn, T)
        merged = _mergeMicroGaps(spans, mergeFrames)
        rawNotes.extend(_spansToNoteEvents(row, merged, instId, midiPitch, instPeak, frameSec, minFrames, maxTime))

    rawNotes.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return rawNotes


def transcribeAudioNmf(
    audio: np.ndarray,
    structure: StructureMap,
    preset: InstrumentationPreset,
    store: DeTailStore,
    cqtCfg: CQTConfig | None = None,
    nmfCfg: NMFConfig | None = None,
    dynamic: str = "mf",
    seedNotes: list[NoteEvent] | None = None,
    vObsPrecomputed: np.ndarray | None = None,
) -> CandidateNoteGraph:
    """Full Stage 1 phase-invariant CQT + BLAS Supervised NMF transcription."""
    from engine.calibration.DeTailStore import assignDuplicateTailVoices

    ccfg = cqtCfg or CQTConfig()
    ncfg = nmfCfg or NMFConfig()
    instIds = [i.id for i in preset.instruments]

    wSustain, keys, _, _ = store.loadBasisMatrix(
        presetName=preset.name,
        instrumentIds=instIds,
        dynamic=dynamic,
        cqtCfg=ccfg,
    )
    if vObsPrecomputed is not None:
        V = np.asarray(vObsPrecomputed, dtype=np.float64)
    else:
        tuning = estimateAudioTuningBins(audio, ccfg)
        V = computePhaseInvariantCqt(audio, ccfg, tuning=tuning)

    # Optional seed MIDI prior matrix
    seedPriorH: np.ndarray | None = None
    if seedNotes:
        keyToRow = {k: idx for idx, k in enumerate(keys)}
        seedPriorH = np.zeros((len(keys), V.shape[1]), dtype=np.float64)
        frameSec = ccfg.frameDurationSec
        for sn in seedNotes:
            r = keyToRow.get((sn.instrumentId, sn.midiPitch))
            if r is not None:
                f0 = max(0, int(round(sn.onsetSec / frameSec)))
                f1 = min(V.shape[1], max(f0 + 1, int(round(sn.offsetSec / frameSec))))
                seedPriorH[r, f0:f1] = 1.0

    hRaw, relErr = runSupervisedNmf(V, wSustain, nmfCfg=ncfg, seedPriorH=seedPriorH)
    hClean = _applyLowAnchorAndHarmonicPeeling(hRaw, V, keys, ccfg, ncfg)
    notes = decodeActivationsToNotes(
        hClean,
        keys,
        cqtCfg=ccfg,
        nmfCfg=ncfg,
        durationSec=structure.durationSec,
    )
    notes = assignDuplicateTailVoices(
        notes,
        store=store,
        presetName=preset.name,
        tempoBpm=structure.globalTempoBpm,
    )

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
        notes=notes,
        nmfReconstructionError=round(relErr, 5),
        notesPerInstrument=counts,
    )
