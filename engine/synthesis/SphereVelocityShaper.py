from __future__ import annotations

import math

import numpy as np

from engine.Schema import CandidateNoteGraph, NoteEvent

_DYN_NAMES: tuple[str, ...] = ("pp", "p", "mp", "mf", "f", "ff")


def _beatRmsEnvelope(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    sampleRate: int,
    nBeats: int,
    tailDt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Beat-level live audio RMS envelope (dB) and beat start times."""
    bts = graph.beatTimesSec
    beatRmsVals: list[float] = []
    beatSpans: list[tuple[float, float]] = []
    for k in range(nBeats):
        if k == 0 and (not bts or bts[0] < 0.05):
            t0 = 0.0
        elif k < len(bts):
            t0 = float(bts[k])
        else:
            t0 = beatSpans[-1][1] if beatSpans else 0.0
        t1 = float(bts[k + 1]) if (k + 1) < len(bts) else min(graph.durationSec, t0 + tailDt)
        t1 = max(t0 + 0.06, t1)
        beatSpans.append((t0, t1))
        s0 = max(0, min(len(audio) - 1, int(round(t0 * sampleRate))))
        s1 = max(s0 + 1, min(len(audio), int(round(t1 * sampleRate))))
        seg = audio[s0:s1]
        rmsB = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if len(seg) else 1e-5
        beatRmsVals.append(max(1e-5, rmsB))
    beatRmsDb = 20.0 * np.log10(np.maximum(np.asarray(beatRmsVals, dtype=np.float64), 1e-5))
    beatStarts = np.array([s[0] for s in beatSpans], dtype=np.float64) if beatSpans else np.array([0.0])
    return beatRmsDb, beatStarts


def _topVoiceFlags(notes: list[NoteEvent]) -> list[bool]:
    """Flag the top-pitch melodic voice inside simultaneous clusters (<= 32 ms) for cantabile voicing."""
    orderedIdx = sorted(range(len(notes)), key=lambda i: (notes[i].onsetSec, -notes[i].midiPitch))
    isTopVoice = [False] * len(notes)
    clStart = 0
    while clStart < len(orderedIdx):
        tRef = notes[orderedIdx[clStart]].onsetSec
        clEnd = clStart + 1
        while clEnd < len(orderedIdx) and (notes[orderedIdx[clEnd]].onsetSec - tRef) <= 0.032:
            clEnd += 1
        bestI = max(orderedIdx[clStart:clEnd], key=lambda idx_n: notes[idx_n].midiPitch)
        isTopVoice[bestI] = True
        clStart = clEnd
    return isTopVoice


def _barDynamicLabels(
    rmsDbArr: np.ndarray,
    rmsP10: float,
    dynRangeDb: float,
    nBars: int,
) -> list[str]:
    """Smooth bar-level acoustic loudness with 3-bar hysteresis for CLEAN printed dynamic markings."""
    barNormArr = np.clip((rmsDbArr - rmsP10) / dynRangeDb, 0.0, 1.0)
    labels: list[str] = []
    curDynRank = 3  # mf
    for mI in range(nBars):
        # Detect sharp dramatic contrast (e.g. Lento -> Allegro subito ff!) without lag
        rawE = float(barNormArr[mI])
        prevE = float(barNormArr[max(0, mI - 1)])
        if abs(rawE - prevE) >= 0.35:
            smE = rawE
        else:
            smE = float(np.median(barNormArr[max(0, mI - 1) : min(nBars, mI + 2)]))
        tgtRank = int(np.clip(math.floor(smE * 6.0), 0, 5))
        # Require >= 1 rank step AND hold >= 2 bars unless dramatic jump >= 2 ranks (subito!)
        if mI == 0 or abs(tgtRank - curDynRank) >= 2:
            curDynRank = tgtRank
        elif tgtRank != curDynRank and mI >= 2 and labels[-1] == labels[-2]:
            curDynRank = tgtRank
        labels.append(_DYN_NAMES[curDynRank])
    return labels


def _voicingDelta(n: NoteEvent, isTop: bool, isTwoHandPiano: bool) -> float:
    """Concert Piano Cantabile Voicing (RH melody sings cleanly above LH inner accompaniment!)."""
    if isTwoHandPiano:
        if n.instrumentId == "piano_rh":
            return 8.0 if isTop else 3.0
        if n.instrumentId == "piano_lh":
            # Keep deep structural bass roots warm/resonant, trim muddy mid-register chord doubling
            return -1.0 if n.midiPitch <= 45 else -6.0
        return 0.0
    return 4.0 if isTop else 0.0


def shapeNoteVelocities(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    sampleRate: int,
    barPhiByIdx: list[float],
    rmsDbArr: np.ndarray,
    rmsP10: float,
    dynRangeDb: float,
    nBars: int,
    nBeats: int,
    beatsPerBar: int,
    tailDt: float,
) -> list[NoteEvent]:
    """
    True Live-Audio Sphere Emotional Shaping:
      - 58% Beat-level live acoustic loudness curve (`norm_e in [0..1]` -> target `44..122`!)
      - 42% Neural micro-touch z-score preservation (`+-16` around beat target)
      - Sphere equatorial phase phrasing swell (`+5 * sin(phi)` into climax peaks!)
      - Concert piano voicing lift: RH top melody `+7..+10`, LH inner chords `-5`
    """
    beatRmsDb, beatStarts = _beatRmsEnvelope(graph, audio, sampleRate, nBeats, tailDt)
    bP06 = float(np.percentile(beatRmsDb, 6))
    bSpan = max(3.0, float(np.percentile(beatRmsDb, 95)) - bP06)

    isTopVoice = _topVoiceFlags(graph.notes)
    rawVels = np.array([n.velocity for n in graph.notes], dtype=np.float64) if graph.notes else np.array([80.0])
    vMed = float(np.median(rawVels))
    vStd = max(6.0, float(np.std(rawVels)))
    isTwoHandPiano = any(n.instrumentId == "piano_rh" for n in graph.notes) and any(
        n.instrumentId == "piano_lh" for n in graph.notes
    )
    barDynLabels = _barDynamicLabels(rmsDbArr, rmsP10, dynRangeDb, nBars)

    calibratedNotes: list[NoteEvent] = []
    for idxN, n in enumerate(graph.notes):
        kBeat = int(np.searchsorted(beatStarts, n.onsetSec, side="right")) - 1
        kBeat = max(0, min(len(beatRmsDb) - 1, kBeat))
        mIdx = max(0, min(len(barPhiByIdx) - 1, kBeat // beatsPerBar))

        normE = float(np.clip((beatRmsDb[kBeat] - bP06) / bSpan, 0.0, 1.0))
        # Nonlinear S-curve expansion so quiet Lento truly whispers (~46) and stormy climaxes truly roar (~122)!
        acousticTarget = 44.0 + 78.0 * (normE**0.88)
        # Preserve human note-to-note micro-touch relative to piece median
        microDelta = 11.0 * float(np.clip((float(n.velocity) - vMed) / vStd, -2.2, 2.2))
        # Sphere equatorial phrasing arc swell (+5 into rising phrase peak, -3 on tapering cadence)
        phiDelta = 5.0 * math.sin(barPhiByIdx[mIdx])
        voicingDelta = _voicingDelta(n, isTopVoice[idxN], isTwoHandPiano)

        vFinal = int(round(acousticTarget + microDelta + phiDelta + voicingDelta))
        # Clear soft floor (38 = unmistakable pp without MuseSounds felt-mumbling) & crisp fff cap (126)
        vFinal = max(38, min(126, vFinal))
        calibratedNotes.append(n.model_copy(update={"velocity": vFinal, "dynamic": barDynLabels[mIdx]}))
    return calibratedNotes
