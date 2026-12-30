from __future__ import annotations

import logging
import math
from typing import Literal, Sequence

import librosa
import numpy as np

from engine.Schema import NoteEvent
from engine.structure.MeterTempo import _prepareMonoFloatAudio
from engine.structure.NeuralKeyPrior import predictBarKeyPosteriors

_LOGGER = logging.getLogger(__name__)

# Temperley / Krumhansl-Schmuckler balanced major & minor key pitch-class profiles (C=0 .. B=11)
# (Temperley 1999 classical-repertoire profiles reduce the fifth-degree minor bias of raw KS profiles)
_KS_MAJOR = np.array(
    [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0],
    dtype=np.float64,
)
_KS_MINOR = np.array(
    [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0],
    dtype=np.float64,
)

_MAJOR_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_MINOR_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]

# MusicXML <fifths> for each tonic pitch class (0=C .. 11=B)
_MAJOR_FIFTHS = [0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5]
_MINOR_FIFTHS = [-3, 4, -1, -6, 1, -4, 3, -2, 5, 0, -5, 2]


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a0, b0) / denom)


def _scorePitchClassProfile(
    profile: np.ndarray,
    bassProfile: np.ndarray | None = None,
    cadencePcs: list[int] | None = None,
    neuralStateBonus: np.ndarray | None = None,
) -> tuple[str, Literal["major", "minor"], int, float]:
    prof = np.maximum(0.0, np.nan_to_num(np.asarray(profile, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    pSum = float(np.sum(prof))
    pNorm = (prof / pSum) if pSum > 1e-9 else np.zeros(12, dtype=np.float64)

    bNorm = None
    if bassProfile is not None:
        bArr = np.maximum(0.0, np.nan_to_num(np.asarray(bassProfile, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
        bSum = float(np.sum(bArr))
        if bSum > 1e-9:
            bNorm = bArr / bSum
    cadSet = set(cadencePcs or [])

    candidates: list[tuple[float, float, int, Literal["major", "minor"]]] = []
    for pc in range(12):
        rMaj = _pearson(prof, np.roll(_KS_MAJOR, pc))
        rMin = _pearson(prof, np.roll(_KS_MINOR, pc))

        bassBonus = 0.0
        if bNorm is not None:
            bassBonus += 0.35 * float(bNorm[pc]) + 0.12 * float(bNorm[(pc + 7) % 12])
        if pc in cadSet:
            bassBonus += 0.14

        m3Sym = float(np.clip(pNorm[(pc + 3) % 12] - pNorm[(pc + 4) % 12], -0.25, 0.25))
        leadToneBonus = 0.12 * min(0.25, float(pNorm[(pc + 11) % 12])) if m3Sym > 0.02 else 0.0
        sMin = rMin + bassBonus + 0.18 * m3Sym + leadToneBonus
        sMaj = rMaj + bassBonus - 0.18 * m3Sym
        if neuralStateBonus is not None:
            sMaj += float(neuralStateBonus[pc])
            sMin += float(neuralStateBonus[12 + pc])

        candidates.append((sMaj, rMaj, pc, "major"))
        candidates.append((sMin, rMin, pc, "minor"))

    candidates.sort(key=lambda item: item[0], reverse=True)
    top1, bestPearson, bestPc, bestMode = candidates[0]
    top2 = candidates[1][0]
    margin = max(0.0, top1 - top2)
    baseFit = max(0.0, min(1.0, bestPearson))
    confidence = float(baseFit * (1.0 - math.exp(-margin / 0.12))) if pSum > 1e-9 else 0.0

    if bestMode == "major":
        return _MAJOR_NAMES[bestPc], "major", _MAJOR_FIFTHS[bestPc], confidence
    return _MINOR_NAMES[bestPc], "minor", _MINOR_FIFTHS[bestPc], confidence


_BASS_INSTRUMENT_IDS = frozenset(
    {
        "piano_lh",
        "cello",
        "contrabass",
        "double_bass",
        "bassoon",
        "contrabassoon",
        "bass_clarinet",
        "trombone",
        "bass_trombone",
        "tuba",
        "euphonium",
        "timpani",
    }
)


def _validatePositiveInt(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) <= 0:
        raise ValueError(f"{name} must be a positive int, got {val!r}")
    return int(val)


def _noteKeyWeight(n: NoteEvent) -> tuple[float, float]:
    rawD = float(n.rawDurationSec) if n.rawDurationSec is not None else float(n.durationSec)
    rawV = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
    dur = max(0.05, min(2.0, rawD if math.isfinite(rawD) else 0.25))
    w = dur * (0.5 + 0.5 * (max(0, min(127, rawV)) / 127.0))
    isBass = n.midiPitch <= 55 or n.instrumentId in _BASS_INSTRUMENT_IDS
    bassW = w * (1.5 if n.midiPitch <= 48 else 1.0) if isBass else 0.0
    return w, bassW


def _collectFinalChordPool(realNotes: list[NoteEvent], maxT: float) -> list[NoteEvent]:
    finalNotes = [
        n for n in realNotes if math.isfinite(n.offsetSec) and (n.offsetSec >= maxT - 0.75 or n.onsetSec >= maxT - 1.5)
    ]
    if not finalNotes:
        return []
    subst = [n for n in finalNotes if n.durationSec >= 0.10]
    return subst or finalNotes


def _extractFinalCadencePcs(realNotes: list[NoteEvent]) -> list[int]:
    """Identify closing cadential bass pitch class by energy-weighted final chord (immune to 18s/ghost hijacks)."""
    finiteOffsets = [n.offsetSec for n in realNotes if math.isfinite(n.offsetSec)]
    if not finiteOffsets:
        return []
    maxT = max(finiteOffsets)
    pool = _collectFinalChordPool(realNotes, maxT)
    if not pool:
        return []
    pcScores = np.zeros(12, dtype=np.float64)
    for n in pool:
        w, bassW = _noteKeyWeight(n)
        endBoost = 1.6 if n.offsetSec >= maxT - 0.35 else 0.7
        pcScores[n.midiPitch % 12] += (bassW if bassW > 0.0 else 0.4 * w) * endBoost
    return [int(np.argmax(pcScores))] if float(np.max(pcScores)) > 0.0 else []


def _computeGlobalNeuralKeyBonus(realNotes: list[NoteEvent]) -> np.ndarray | None:
    if len(realNotes) < 48:
        return None
    tMin = min(float(n.onsetSec) for n in realNotes)
    tMax = max(float(n.offsetSec) for n in realNotes)
    if (tMax - tMin) < 8.0:
        return None
    winSec = 2.0
    nBins = max(4, int(math.ceil((tMax - tMin) / winSec)))
    cMat = np.zeros((nBins, 12), dtype=np.float64)
    bMat = np.zeros((nBins, 12), dtype=np.float64)
    for n in realNotes:
        bi = min(nBins - 1, max(0, int((float(n.onsetSec) - tMin) / winSec)))
        w, bw = _noteKeyWeight(n)
        cMat[bi, n.midiPitch % 12] += w
        if bw > 0.0:
            bMat[bi, n.midiPitch % 12] += bw
    pred = predictBarKeyPosteriors(cMat, bMat)
    if pred is None:
        return None
    kProbs, _, _, globLam = pred
    active = np.sum(cMat, axis=1) > 1e-6
    if not bool(np.any(active)) or globLam <= 0.0:
        return None
    meanP = np.mean(kProbs[active], axis=0)
    return float(globLam) * np.clip(np.log(np.maximum(meanP, 1e-3) * 24.0), -1.2, 3.2)


def detectKeyFromNotes(
    notes: Sequence[NoteEvent],
) -> tuple[str, Literal["major", "minor"], int, float]:
    """
    Gate 4 Symbolic Key Detector (100% immune to acoustic 3rd-harmonic overtone fifth-shift!).
    Uses unified duration- & velocity-weighted transcribed MIDI pitch-class histogram combined with
    bass-register tonic weighting, weighted final cadential root anchoring, and Key/Mod Edge TCN prior.
    """
    realNotes = [
        n
        for n in notes
        if not getattr(n, "isAdvisoryRedNote", False)
        and n.midiPitch >= 0
        and math.isfinite(n.onsetSec)
        and math.isfinite(n.offsetSec)
    ]
    if not realNotes:
        return "C", "major", 0, 0.0

    profile = np.zeros(12, dtype=np.float64)
    bassProfile = np.zeros(12, dtype=np.float64)
    for n in realNotes:
        pc = n.midiPitch % 12
        w, bassW = _noteKeyWeight(n)
        profile[pc] += w
        if bassW > 0.0:
            bassProfile[pc] += bassW

    cadencePcs = _extractFinalCadencePcs(realNotes)
    neuralBonus = _computeGlobalNeuralKeyBonus(realNotes)
    return _scorePitchClassProfile(profile, bassProfile=bassProfile, cadencePcs=cadencePcs, neuralStateBonus=neuralBonus)


def _extractBassKeyFeatures(
    mono: np.ndarray,
    srInt: int,
    hopInt: int,
) -> tuple[np.ndarray | None, list[int]]:
    if len(mono) < max(4096, hopInt * 4):
        return None, []
    try:
        cqtBass = np.abs(
            librosa.cqt(
                y=mono,
                sr=srInt,
                hop_length=hopInt,
                fmin=float(librosa.midi_to_hz(24)),
                n_bins=36,
                bins_per_octave=12,
            )
        )
        bassChroma = np.sum(cqtBass.reshape(3, 12, -1), axis=0)
        bassE = np.sum(bassChroma, axis=0)
        maxBassE = float(np.max(bassE)) if bassE.size else 0.0
        if maxBassE <= 1e-9:
            return None, []
        activeBass = bassChroma[:, bassE > max(1e-7, 0.05 * maxBassE)]
        if activeBass.shape[1] == 0:
            return None, []
        bassProf = np.mean(activeBass, axis=1).astype(np.float64)
        nTail = max(4, int(round(3.0 * srInt / hopInt)))
        tailBass = np.mean(activeBass[:, -min(activeBass.shape[1], nTail) :], axis=1)
        cadPcs = [int(np.argmax(tailBass))] if float(np.max(tailBass)) > 1e-6 else []
        return bassProf, cadPcs
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        _LOGGER.warning("Bass chromagram extraction failed (%s); falling back to full-band key profile", exc)
        return None, []


def detectKey(
    audio: np.ndarray,
    sampleRate: int,
    hopLength: int = 512,
) -> tuple[str, Literal["major", "minor"], int, float]:
    """
    Estimate musical key via energy-weighted overtone-debiased CQT chromagram + low-register bass anchor.
    Uses `norm=None` with active-frame energy gating so silent/hiss frames cannot poison the key profile.
    """
    srInt = _validatePositiveInt(sampleRate, "sampleRate")
    hopInt = _validatePositiveInt(hopLength, "hopLength")
    mono = _prepareMonoFloatAudio(audio)
    if len(mono) < max(2048, int(round(0.25 * srInt))) or float(np.max(np.abs(mono))) < 1e-6:
        return "C", "major", 0, 0.0

    chroma = librosa.feature.chroma_cqt(y=mono, sr=srInt, hop_length=hopInt, norm=None)
    frameE = np.sum(chroma, axis=0)
    maxE = float(np.max(frameE)) if frameE.size else 0.0
    if maxE <= 1e-9:
        return "C", "major", 0, 0.0
    activeMask = frameE > max(1e-7, 0.05 * maxE)
    rawProf = np.mean(chroma[:, activeMask], axis=1).astype(np.float64)
    if float(np.sum(rawProf)) < 1e-9:
        return "C", "major", 0, 0.0

    # Gentle 3rd-harmonic (+7 semitone = perfect fifth) overtone bleed subtraction
    debiased = np.maximum(0.0, rawProf - 0.12 * np.roll(rawProf, 7))
    if float(np.sum(debiased)) < 1e-9:
        debiased = rawProf

    bassProf, cadPcs = _extractBassKeyFeatures(mono, srInt, hopInt)
    return _scorePitchClassProfile(debiased, bassProfile=bassProf, cadencePcs=cadPcs)


def _buildBarChromaAndBass(
    notes: Sequence[NoteEvent],
    bts: list[float],
    useDyn: bool,
    tempoBpm: float,
    spb: float,
    bpb: float,
    nBars: int,
    downbeatBeatIndices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if nBars <= 0:
        return np.zeros((0, 12), dtype=np.float64), np.zeros((0, 12), dtype=np.float64)
    import bisect
    from engine.structure.BeatTracker import mapTimeToFractionalBeat

    dbs = sorted(int(d) for d in downbeatBeatIndices) if downbeatBeatIndices else []
    barChroma = np.zeros((nBars, 12), dtype=np.float64)
    barBass = np.zeros((nBars, 12), dtype=np.float64)
    for n in notes:
        if getattr(n, "isAdvisoryRedNote", False) or n.midiPitch < 0 or not math.isfinite(n.onsetSec):
            continue
        bp = mapTimeToFractionalBeat(n.onsetSec, bts, tempoBpm) if useDyn else max(0.0, n.onsetSec / spb)
        if not math.isfinite(bp):
            continue
        if dbs:
            bIdx = int(math.floor(max(0.0, bp + 0.045)))
            mI = bisect.bisect_right(dbs, bIdx) - (1 if dbs[0] == 0 else 0)
        else:
            mI = int(math.floor(max(0.0, bp + 0.045) / bpb))
        if mI < 0 or mI >= nBars:
            continue
        w, bassW = _noteKeyWeight(n)
        pc = n.midiPitch % 12
        barChroma[mI, pc] += w
        if bassW > 0.0:
            barBass[mI, pc] += bassW
    return barChroma, barBass


def _normBarVec(vec: np.ndarray) -> np.ndarray:
    s = float(np.sum(vec))
    return (vec / s) if s > 1e-9 else np.zeros_like(vec, dtype=np.float64)


def _resolveGlobalStateIdx(globalFifths: int, globalMode: Literal["major", "minor"]) -> int:
    """Map any fifths value (including enharmonic +-6/+-7 Gb/Cb/C#/D#m/A#m/Abm) to exact 24-state index."""
    f = int(globalFifths)
    pc = ((7 * f) if globalMode == "major" else (9 + 7 * f)) % 12
    return pc if globalMode == "major" else (12 + pc)


def _buildCircleOfFifthsTransMat(
    states: list[tuple[int, Literal["major", "minor"], int]],
    switchPenalty: float,
) -> np.ndarray:
    """Build 24x24 Circle-of-Fifths transition log-penalty matrix (favors relative/parallel/5th-adjacent keys)."""
    pen = float(switchPenalty)
    if not math.isfinite(pen) or pen < 0.0:
        raise ValueError(f"switchPenalty must be finite and >= 0, got {switchPenalty!r}")
    trans = np.zeros((24, 24), dtype=np.float64)
    for i, (pcI, mdI, fI) in enumerate(states):
        for j, (pcJ, mdJ, fJ) in enumerate(states):
            if i == j:
                continue
            diff = abs(fI - fJ) % 12
            d5 = min(diff, 12 - diff)
            if d5 == 0 and mdI != mdJ:
                dEff = 0.5
            elif pcI == pcJ and mdI != mdJ:
                dEff = 1.0
            else:
                dEff = float(max(1, d5))
            trans[i, j] = -pen * (0.25 + 0.16 * dEff)
    return trans


def _computeBarKeyEmissions(
    barChroma: np.ndarray,
    barBass: np.ndarray,
    mI: int,
    nBars: int,
    states: list[tuple[int, Literal["major", "minor"], int]],
    templates: list[np.ndarray],
    globalIdx: int,
    globalKeyPrior: float,
) -> np.ndarray:
    # Per-bar L1 normalization before 0.20/0.60/0.20 context prevents fff neighbors from overwriting pp bars
    prof = 0.60 * _normBarVec(barChroma[mI])
    bprof = 0.60 * _normBarVec(barBass[mI])
    if mI > 0:
        prof = prof + 0.20 * _normBarVec(barChroma[mI - 1])
        bprof = bprof + 0.20 * _normBarVec(barBass[mI - 1])
    if mI + 1 < nBars:
        prof = prof + 0.20 * _normBarVec(barChroma[mI + 1])
        bprof = bprof + 0.20 * _normBarVec(barBass[mI + 1])

    psum = float(np.sum(prof))
    if psum <= 1e-9:
        # Silent/tacet bar: neutral zero emission (no fake snap-back to globalIdx!)
        return np.zeros(24, dtype=np.float64)
    pn = prof / psum
    bsum = float(np.sum(bprof))
    bn = (bprof / bsum) if bsum > 1e-9 else None
    barPrior = 0.20 * float(globalKeyPrior)

    em = np.zeros(24, dtype=np.float64)
    for sIdx, (pc, md, _) in enumerate(states):
        sc = _pearson(prof, templates[sIdx])
        if bn is not None:
            sc += 0.25 * float(bn[pc]) + 0.08 * float(bn[(pc + 7) % 12])
        m3 = float(np.clip(pn[(pc + 3) % 12] - pn[(pc + 4) % 12], -0.25, 0.25))
        leadBonus = 0.08 * min(0.25, float(pn[(pc + 11) % 12])) if (md == "minor" and m3 > 0.02) else 0.0
        sc += (0.32 * m3 + leadBonus) if md == "minor" else (-0.32 * m3)
        if sIdx == globalIdx:
            sc += barPrior
        em[sIdx] = sc
    return em


def _neuralPosteriorConfidence(probs: np.ndarray) -> float:
    safe = np.maximum(probs, 1e-12)
    normH = float(-np.sum(safe * np.log(safe))) / math.log(24.0)
    return float(np.clip(1.0 - normH, 0.0, 1.0))


def _viterbiDecodeBarKeys(
    barChroma: np.ndarray,
    barBass: np.ndarray,
    nBars: int,
    states: list[tuple[int, Literal["major", "minor"], int]],
    templates: list[np.ndarray],
    globalIdx: int,
    switchPenalty: float,
    globalKeyPrior: float,
) -> list[int]:
    if nBars <= 0:
        return []
    transMat = _buildCircleOfFifthsTransMat(states, switchPenalty)
    pred = predictBarKeyPosteriors(barChroma, barBass) if nBars >= 8 else None
    kProbs = pred[0] if pred is not None else None
    mProbs = pred[1] if pred is not None else None
    locLam = float(pred[2]) if pred is not None else 0.0
    dp = np.full((nBars, 24), -1e9, dtype=np.float64)
    bptr = np.zeros((nBars, 24), dtype=np.int32)
    idxArr = np.arange(24)

    for mI in range(nBars):
        em = _computeBarKeyEmissions(
            barChroma, barBass, mI, nBars, states, templates, globalIdx, globalKeyPrior
        )
        barConf = _neuralPosteriorConfidence(kProbs[mI]) if kProbs is not None else 0.0
        if kProbs is not None and locLam > 0.0 and float(np.sum(barChroma[mI])) > 1e-9:
            em = em + (locLam * barConf) * np.clip(np.log(np.maximum(kProbs[mI], 1e-3) * 24.0), -1.2, 2.4)
        if mI == 0:
            em[globalIdx] += max(0.35, 1.2 * float(globalKeyPrior))
            dp[0] = em
        else:
            stepScale = (1.0 - 0.35 * float(mProbs[mI]) * barConf) if mProbs is not None else 1.0
            vals = dp[mI - 1][:, None] + (transMat * stepScale) + em[None, :]
            bestPrev = np.argmax(vals, axis=0)
            bptr[mI] = bestPrev
            dp[mI] = vals[bestPrev, idxArr]

    seq = [0] * nBars
    seq[-1] = int(np.argmax(dp[-1]))
    for mI in range(nBars - 2, -1, -1):
        seq[mI] = int(bptr[mI + 1, seq[mI + 1]])
    return seq


def _resolveViterbiBarCount(
    notes: Sequence[NoteEvent], bts: list[float], useDyn: bool, spb: float, bpb: float, dbs: list[int],
) -> int:
    if dbs:
        return max(1, len(dbs) + (1 if dbs[0] > 0 else 0))
    if useDyn:
        return max(1, int(math.ceil(len(bts) / bpb)))
    finiteOffsets = [n.offsetSec for n in notes if math.isfinite(n.offsetSec)]
    maxT = max(finiteOffsets, default=spb * bpb)
    return max(1, int(math.ceil((maxT / spb) / bpb)))


def detectLocalBarKeysViterbi(
    notes: Sequence[NoteEvent],
    beatTimesSec: Sequence[float] | None,
    tempoBpm: float,
    beatsPerMeasure: float = 4.0,
    globalFifths: int = 0,
    globalMode: Literal["major", "minor"] = "minor",
    switchPenalty: float = 0.72,
    globalKeyPrior: float = 0.30,
    downbeatBeatIndices: Sequence[int] | None = None,
) -> dict[int, tuple[int, Literal["major", "minor"]]]:
    """
    Sprint 7 (`F11`) Conservative 24-State Local Key / Modulation Viterbi HMM:
      Tracks genuine multi-bar tonal modulations (including Relative/Parallel Major and Circle-of-Fifths
      neighbors) while strongly resisting single-beat chromatic flicker via normalized 3-bar context
      (`0.20 / 0.60 / 0.20`), Circle-of-Fifths transition costs, and home-key anchoring.
      Returns `{1-based measureNumber: (localFifths, localMode)}` for enharmonic accidental spelling
      inside `ScoreXMLAssembler.py` without cluttering printed key signatures.
    """
    if not notes:
        return {}
    if not math.isfinite(switchPenalty) or switchPenalty < 0.0:
        raise ValueError(f"switchPenalty must be finite and >= 0, got {switchPenalty!r}")

    bts = list(beatTimesSec or [])
    useDyn = len(bts) >= 2
    spb = 60.0 / max(20.0, float(tempoBpm)) if math.isfinite(tempoBpm) else 0.6
    bpb = max(1.0, float(beatsPerMeasure)) if math.isfinite(beatsPerMeasure) else 4.0
    dbs = sorted(int(d) for d in downbeatBeatIndices) if downbeatBeatIndices else []
    nBars = _resolveViterbiBarCount(notes, bts, useDyn, spb, bpb, dbs)
    states: list[tuple[int, Literal["major", "minor"], int]] = [
        (pc, "major", _MAJOR_FIFTHS[pc]) for pc in range(12)
    ] + [
        (pc, "minor", _MINOR_FIFTHS[pc]) for pc in range(12)
    ]
    templates = [np.roll(_KS_MAJOR, pc) for pc in range(12)] + [np.roll(_KS_MINOR, pc) for pc in range(12)]
    globalIdx = _resolveGlobalStateIdx(globalFifths, globalMode)
    states[globalIdx] = (states[globalIdx][0], globalMode, int(globalFifths))

    barChroma, barBass = _buildBarChromaAndBass(notes, bts, useDyn, tempoBpm, spb, bpb, nBars, downbeatBeatIndices=dbs)
    seq = _viterbiDecodeBarKeys(
        barChroma, barBass, nBars, states, templates, globalIdx, switchPenalty, globalKeyPrior
    )
    return {mI + 1: (states[seq[mI]][2], states[seq[mI]][1]) for mI in range(nBars)}
