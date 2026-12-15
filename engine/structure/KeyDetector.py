from __future__ import annotations

import logging
from typing import Literal, Sequence

import librosa
import numpy as np

from engine.Schema import NoteEvent

_LOGGER = logging.getLogger(__name__)

# Temperley / Krumhansl-Schmuckler balanced major & minor key pitch-class profiles (C=0 .. B=11)
# (Temperley 1999 classical-repertoire profiles reduce the fifth-degree minor bias of raw KS profiles)
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.45],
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
) -> tuple[str, Literal["major", "minor"], int, float]:
    bestScore = -1e9
    bestPc = 0
    bestMode: Literal["major", "minor"] = "major"

    bNorm = None
    if bassProfile is not None and float(np.sum(bassProfile)) > 1e-9:
        bNorm = bassProfile / float(np.sum(bassProfile))
    cadSet = set(cadencePcs or [])

    for pc in range(12):
        majProf = np.roll(_KS_MAJOR, pc)
        minProf = np.roll(_KS_MINOR, pc)
        sMaj = _pearson(profile, majProf)
        sMin = _pearson(profile, minProf)

        # Bass tonic/dominant & final cadential anchor (breaks relative/dominant ties cleanly!)
        bassBonus = 0.0
        if bNorm is not None:
            bassBonus += 0.35 * float(bNorm[pc]) + 0.12 * float(bNorm[(pc + 7) % 12])
        if pc in cadSet:
            bassBonus += 0.14

        # Check raised leading-tone presence for harmonic minor vs natural minor vs major
        # In minor key `pc`, raised 7th (pc+11) + minor 3rd (pc+3) strongly confirms minor tonic `pc`!
        pNorm = profile / max(1e-9, float(np.sum(profile)))
        minor3rdVsMaj = float(pNorm[(pc + 3) % 12] - pNorm[(pc + 4) % 12])
        sMin += bassBonus + 0.18 * max(-0.2, minor3rdVsMaj)
        sMaj += bassBonus - 0.18 * max(-0.2, minor3rdVsMaj)

        if sMaj > bestScore:
            bestScore = sMaj
            bestPc = pc
            bestMode = "major"
        if sMin > bestScore:
            bestScore = sMin
            bestPc = pc
            bestMode = "minor"

    if bestMode == "major":
        return _MAJOR_NAMES[bestPc], "major", _MAJOR_FIFTHS[bestPc], max(0.0, min(1.0, bestScore))
    return _MINOR_NAMES[bestPc], "minor", _MINOR_FIFTHS[bestPc], max(0.0, min(1.0, bestScore))


def detectKeyFromNotes(
    notes: Sequence[NoteEvent],
) -> tuple[str, Literal["major", "minor"], int, float]:
    """
    Gate 4 Symbolic Key Detector (100% immune to acoustic 3rd-harmonic overtone fifth-shift!).
    Uses duration- & velocity-weighted transcribed MIDI pitch-class histogram combined with
    bass-register tonic weighting and final cadential root anchoring.
    """
    if not notes:
        return "C", "major", 0, 0.0

    profile = np.zeros(12, dtype=np.float64)
    bassProfile = np.zeros(12, dtype=np.float64)

    for n in notes:
        pc = n.midiPitch % 12
        dur = max(0.05, min(2.0, n.durationSec))
        w = dur * (0.5 + 0.5 * (n.velocity / 127.0))
        profile[pc] += w
        if n.midiPitch <= 55 or n.instrumentId in {"piano_lh", "cello", "contrabass", "bassoon", "tuba"}:
            bassProfile[pc] += w * (1.5 if n.midiPitch <= 48 else 1.0)

    # Identify final cadential bass pitch class (lowest strong pitch in the final 4% / last 3s of the piece)
    maxT = max(n.offsetSec for n in notes)
    tailCut = max(0.0, maxT - max(2.5, 0.03 * maxT))
    tailNotes = [n for n in notes if n.onsetSec >= tailCut or n.offsetSec >= maxT - 1.0]
    cadencePcs: list[int] = []
    if tailNotes:
        lowestTail = min(tailNotes, key=lambda x: x.midiPitch)
        cadencePcs.append(lowestTail.midiPitch % 12)

    return _scorePitchClassProfile(profile, bassProfile=bassProfile, cadencePcs=cadencePcs)


def detectKey(
    audio: np.ndarray,
    sampleRate: int,
    hopLength: int = 512,
) -> tuple[str, Literal["major", "minor"], int, float]:
    """
    Estimate musical key via overtone-debiased CQT chromagram + low-register bass anchor.
    Subtracts mild 3rd-harmonic (+7 semitone) acoustic overtone bleed from upper chroma
    and weights the sub-250 Hz bass chromagram so minor keys do not shift +1 fifth!
    """
    if len(audio) < 1024 or float(np.max(np.abs(audio))) < 1e-6:
        return "C", "major", 0, 0.0

    y = audio.astype(np.float32, copy=False)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sampleRate, hop_length=hopLength)
    rawProf = np.mean(chroma, axis=1).astype(np.float64)
    if float(np.sum(rawProf)) < 1e-9:
        return "C", "major", 0, 0.0

    # Mild 3rd-harmonic (+7 semitone = perfect fifth) overtone bleed subtraction
    debiased = np.maximum(0.0, rawProf - 0.18 * np.roll(rawProf, 7))
    if float(np.sum(debiased)) < 1e-9:
        debiased = rawProf

    # Extract bass-register chromagram (C1..C4, 3 octaves) for tonic & final cadence anchor
    try:
        cqtBass = np.abs(
            librosa.cqt(
                y=y,
                sr=sampleRate,
                hop_length=hopLength,
                fmin=float(librosa.midi_to_hz(24)),
                n_bins=36,
                bins_per_octave=12,
            )
        )
        bassChroma = np.sum(cqtBass.reshape(3, 12, -1), axis=0)
        bassProf = np.mean(bassChroma, axis=1).astype(np.float64)
        # Final 3s cadential bass peak
        nTail = max(4, int(round(3.0 * sampleRate / hopLength)))
        tailBass = np.mean(bassChroma[:, -min(bassChroma.shape[1], nTail) :], axis=1)
        cadPcs = [int(np.argmax(tailBass))] if float(np.max(tailBass)) > 1e-6 else []
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        _LOGGER.warning("Bass chromagram extraction failed (%s); falling back to full-band key profile", exc)
        bassProf = None
        cadPcs = []

    return _scorePitchClassProfile(debiased, bassProfile=bassProf, cadencePcs=cadPcs)


_BASS_INSTRUMENT_IDS = {"piano_lh", "cello", "contrabass", "bassoon", "tuba"}


def _buildBarChromaAndBass(
    notes: Sequence[NoteEvent],
    bts: list[float],
    useDyn: bool,
    tempoBpm: float,
    spb: float,
    bpb: float,
    nBars: int,
) -> tuple[np.ndarray, np.ndarray]:
    import math
    from engine.structure.BeatTracker import mapTimeToFractionalBeat

    barChroma = np.zeros((nBars, 12), dtype=np.float64)
    barBass = np.zeros((nBars, 12), dtype=np.float64)
    for n in notes:
        bp = (
            mapTimeToFractionalBeat(n.onsetSec, bts, tempoBpm)
            if useDyn
            else max(0.0, n.onsetSec / spb)
        )
        mI = min(nBars - 1, max(0, int(math.floor(max(0.0, bp + 0.045) / bpb))))
        rawD = float(n.rawDurationSec) if n.rawDurationSec is not None else float(n.durationSec)
        rawV = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
        w = max(0.05, min(1.5, rawD)) * (0.5 + 0.5 * (rawV / 127.0))
        pc = n.midiPitch % 12
        barChroma[mI, pc] += w
        if n.midiPitch <= 55 or n.instrumentId in _BASS_INSTRUMENT_IDS:
            barBass[mI, pc] += w * (1.5 if n.midiPitch <= 48 else 1.0)
    return barChroma, barBass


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
    prof = 0.60 * barChroma[mI]
    bprof = 0.60 * barBass[mI]
    if mI > 0:
        prof = prof + 0.20 * barChroma[mI - 1]
        bprof = bprof + 0.20 * barBass[mI - 1]
    if mI + 1 < nBars:
        prof = prof + 0.20 * barChroma[mI + 1]
        bprof = bprof + 0.20 * barBass[mI + 1]

    psum = float(np.sum(prof))
    bsum = float(np.sum(bprof))
    pn = (prof / psum) if psum > 1e-9 else None
    bn = (bprof / bsum) if bsum > 1e-9 else None

    em = np.zeros(24, dtype=np.float64)
    for sIdx, (pc, md, _) in enumerate(states):
        sc = _pearson(prof, templates[sIdx]) if psum > 1e-9 else 0.0
        if bn is not None:
            sc += 0.25 * float(bn[pc]) + 0.08 * float(bn[(pc + 7) % 12])
        if pn is not None:
            m3 = float(pn[(pc + 3) % 12] - pn[(pc + 4) % 12])
            sc += (0.12 * max(-0.2, m3)) if md == "minor" else (-0.12 * max(-0.2, m3))
        if sIdx == globalIdx:
            sc += globalKeyPrior
        em[sIdx] = sc
    return em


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
    dp = np.full((nBars, 24), -1e9, dtype=np.float64)
    bptr = np.zeros((nBars, 24), dtype=np.int32)
    idxArr = np.arange(24)

    for mI in range(nBars):
        em = _computeBarKeyEmissions(
            barChroma, barBass, mI, nBars, states, templates, globalIdx, globalKeyPrior
        )
        if mI == 0:
            dp[0] = em
        else:
            for s in range(24):
                trVec = np.where(idxArr == s, 0.0, -switchPenalty)
                vals = dp[mI - 1] + trVec + em[s]
                bpS = int(np.argmax(vals))
                dp[mI, s] = vals[bpS]
                bptr[mI, s] = bpS

    seq = [0] * nBars
    seq[-1] = int(np.argmax(dp[-1]))
    for mI in range(nBars - 2, -1, -1):
        seq[mI] = int(bptr[mI + 1, seq[mI + 1]])
    return seq


def detectLocalBarKeysViterbi(
    notes: Sequence[NoteEvent],
    beatTimesSec: Sequence[float] | None,
    tempoBpm: float,
    beatsPerMeasure: float = 4.0,
    globalFifths: int = 0,
    globalMode: Literal["major", "minor"] = "minor",
    switchPenalty: float = 0.72,
    globalKeyPrior: float = 0.30,
) -> dict[int, tuple[int, Literal["major", "minor"]]]:
    """
    Sprint 7 (`F11`) Conservative 24-State Local Key / Modulation Viterbi HMM:
      Tracks genuine multi-bar tonal modulations (e.g. A minor -> E minor -> Eb major / F minor)
      while strongly resisting single-beat chromatic flicker via a 3-bar harmonic context window
      (`0.20 / 0.60 / 0.20`), circle-of-fifths anchor, and high modulation hysteresis.
      Returns `{1-based measure_number: (local_fifths, local_mode)}` for textbook enharmonic
      accidental spelling inside `musicxml_writer.py` without cluttering printed key signatures.
    """
    if not notes:
        return {}

    import math

    bts = list(beatTimesSec or [])
    useDyn = len(bts) >= 2
    spb = 60.0 / max(20.0, float(tempoBpm))
    bpb = max(1.0, float(beatsPerMeasure))

    if useDyn:
        nBars = max(1, int(math.ceil(len(bts) / bpb)))
    else:
        maxT = max((n.offsetSec for n in notes), default=spb * bpb)
        nBars = max(1, int(math.ceil((maxT / spb) / bpb)))

    states: list[tuple[int, Literal["major", "minor"], int]] = [
        (pc, "major", _MAJOR_FIFTHS[pc]) for pc in range(12)
    ] + [
        (pc, "minor", _MINOR_FIFTHS[pc]) for pc in range(12)
    ]
    templates = [np.roll(_KS_MAJOR, pc) for pc in range(12)] + [np.roll(_KS_MINOR, pc) for pc in range(12)]
    globalIdx = next(
        (i for i, (_, md, fth) in enumerate(states) if md == globalMode and fth == globalFifths),
        0,
    )

    barChroma, barBass = _buildBarChromaAndBass(notes, bts, useDyn, tempoBpm, spb, bpb, nBars)
    seq = _viterbiDecodeBarKeys(
        barChroma, barBass, nBars, states, templates, globalIdx, switchPenalty, globalKeyPrior
    )
    return {mI + 1: (states[seq[mI]][2], states[seq[mI]][1]) for mI in range(nBars)}
