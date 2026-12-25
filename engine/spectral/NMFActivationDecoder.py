from __future__ import annotations

import librosa
import numpy as np
from scipy.ndimage import median_filter, minimum_filter1d

from engine.Config import CQTConfig, NMFConfig
from engine.Schema import NoteEvent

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


def _applyLowAnchorAndHarmonicPeeling(
    H: np.ndarray, V: np.ndarray, keys: list[tuple[str, int]], cqtCfg: CQTConfig, nmfCfg: NMFConfig,
) -> np.ndarray:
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
