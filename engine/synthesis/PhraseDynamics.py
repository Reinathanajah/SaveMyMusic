from __future__ import annotations

import librosa
import numpy as np

from engine.Schema import InstrumentationPreset, NoteEvent
from engine.structure.BarGridSSOT import resolveBeatStepForMeter
from engine.structure.BeatTracker import mapTimeToFractionalBeat

_DYN_LEVELS: tuple[str, ...] = ("pp", "p", "mp", "mf", "f", "ff")
_RMS_HOP = 512


def _makeBarIndexFn(
    beatTimesSec: list[float] | None,
    tempoBpm: float,
    timeSigNum: int,
    timeSigDen: int,
):
    """Return `t_sec -> 0-based bar index` using BarGridSSOT beat step."""
    bts = list(beatTimesSec or ())
    useDynBeats = len(bts) >= 2
    spb = 60.0 / max(20.0, float(tempoBpm))
    stepBeats = resolveBeatStepForMeter(timeSigNum, timeSigDen, bts, spb, None)

    def _noteBarIdx(tSec: float) -> int:
        b = mapTimeToFractionalBeat(tSec, bts, tempoBpm) if useDynBeats else max(0.0, tSec / spb)
        return max(0, int(b // stepBeats))

    return _noteBarIdx


def _globalRmsDb(audio: np.ndarray) -> tuple[bool, np.ndarray, float]:
    """Global recording RMS dB envelope (2048 window, 512 hop) plus its p95 active reference."""
    hasAudio = len(audio) >= 2048 and float(np.max(np.abs(audio))) > 1e-6
    if not hasAudio:
        return False, np.zeros(1, dtype=np.float64), 0.0
    rms = librosa.feature.rms(y=audio.astype(np.float32, copy=False), frame_length=2048, hop_length=_RMS_HOP)[0].astype(
        np.float64
    )
    rmsDb = 20.0 * np.log10(np.maximum(rms, 1e-7))
    activeDb = rmsDb[rms > 1e-4]
    refPeakDb = float(np.percentile(activeDb, 95)) if len(activeDb) >= 8 else float(np.max(rmsDb))
    return True, rmsDb, refPeakDb


def _barRawRank(
    bNotes: list[NoteEvent],
    rmsDb: np.ndarray,
    refPeakDb: float,
    hasAudio: bool,
    hasVelRange: bool,
    sampleRate: int,
) -> float:
    """Raw loudness rank [0..5] of one bar from audio RMS blended with MIDI velocity."""
    if hasAudio:
        t0 = min(n.onsetSec for n in bNotes)
        t1 = max(n.offsetSec for n in bNotes)
        f0 = max(0, min(len(rmsDb) - 1, int(round(t0 * sampleRate / _RMS_HOP))))
        f1 = max(f0 + 1, min(len(rmsDb), int(round(t1 * sampleRate / _RMS_HOP))))
        barDb = float(np.percentile(rmsDb[f0:f1], 75))
        relDb = barDb - refPeakDb  # <= 0 for normal frames, ~0 at p95 climax
        # Map [-25 dB .. -1 dB] -> [0.0 (pp) .. 5.0 (ff)]
        rmsRank = float(np.clip((relDb + 25.0) / 4.8, 0.0, 5.0))
    else:
        rmsRank = 3.0
    if not hasVelRange:
        return rmsRank
    bVel = float(np.percentile([n.velocity for n in bNotes], 75))
    # Map MIDI velocity [34 .. 104] -> [0.0 (pp) .. 5.0 (ff)]
    velRank = float(np.clip((bVel - 34.0) / 14.0, 0.0, 5.0))
    # Global acoustic RMS (72%) dominates over single-note key velocity (28%) so a quiet
    # single-voice intro (e.g., Winter Wind Bar 1 solo E4 at -18 dB) stays `p`/`mp`!
    return (0.72 * rmsRank + 0.28 * velRank) if hasAudio else velRank


def _smoothOpeningBars(activeBars: list[int], rawRanks: dict[int, float]) -> None:
    """Smooth initial opening bar with Bar 2 if adjacent and similar loudness (prevents Bar 1->2 flicker)."""
    if len(activeBars) >= 2 and activeBars[1] == activeBars[0] + 1:
        if abs(rawRanks[activeBars[0]] - rawRanks[activeBars[1]]) <= 1.35:
            avgOpen = 0.5 * (rawRanks[activeBars[0]] + rawRanks[activeBars[1]])
            rawRanks[activeBars[0]] = avgOpen
            rawRanks[activeBars[1]] = avgOpen


def _nextBarSupports(activeBars: list[int], rawRanks: dict[int, float], pos: int, curRank: int, target: int) -> bool:
    """True when the next active bar also moves in the same direction as the proposed change."""
    if pos + 1 >= len(activeBars):
        return False
    nxtT = int(round(rawRanks[activeBars[pos + 1]]))
    return (nxtT - curRank) * (target - curRank) > 0


def _hysteresisRanks(activeBars: list[int], rawRanks: dict[int, float]) -> dict[int, int]:
    """Phrase-level hysteresis smoothing (no per-note or every-bar dynamic ping-pong!)."""
    out: dict[int, int] = {}
    curRank: int | None = None
    lastChangeBar = -10
    for pos, bIdx in enumerate(activeBars):
        target = max(0, min(5, int(round(rawRanks[bIdx]))))
        if curRank is None:
            curRank = target
            lastChangeBar = bIdx
        else:
            delta = abs(target - curRank)
            barsSince = bIdx - lastChangeBar
            if delta >= 2 and (barsSince >= 1 or pos <= 6):
                # Subito dramatic contrast (e.g. Bar 4 `p` -> Bar 5 `f` Allegro!)
                curRank = target
                lastChangeBar = bIdx
            elif delta == 1 and barsSince >= 3 and _nextBarSupports(activeBars, rawRanks, pos, curRank, target):
                # Gradual phrase shift sustained across >= 2 bars
                curRank = target
                lastChangeBar = bIdx
        out[bIdx] = curRank
    return out


def estimatePhraseDynamics(
    notes: list[NoteEvent],
    audio: np.ndarray,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
    tempoBpm: float = 100.0,
    timeSigNum: int = 4,
    timeSigDen: int = 4,
    beatTimesSec: list[float] | None = None,
) -> tuple[list[NoteEvent], dict[str, str]]:
    """
    Gate 4 Global Phrase-Level Dynamic Estimator (pp..ff):
      - Anchors loudness strictly to the GLOBAL recording RMS dB scale (p95 peak = 0 dB)
        blended with neural MIDI velocity, so quiet `pp` intros NEVER inflate to `ff`!
      - Aggregates per measure and applies musical phrase hysteresis (immediate change on
        >= 2-rank subito jumps like Lento `p` -> Allegro `f`; >= 3-bar cooldown + 2-bar
        persistence on gradual 1-rank shifts) yielding clean ~0.2-0.8 markings/bar!
    """
    if not notes:
        return [], {i.id: "mf" for i in preset.instruments}

    noteBarIdx = _makeBarIndexFn(beatTimesSec, tempoBpm, timeSigNum, timeSigDen)
    hasAudio, rmsDb, refPeakDb = _globalRmsDb(audio)

    # Check whether note velocities carry genuine dynamic variance (e.g., Transkun / neural AMT)
    hasVelRange = float(np.std(np.array([n.velocity for n in notes], dtype=np.float64))) >= 6.0

    # Group piano RH+LH onto unified grand-staff phrase curve; keep orchestral parts separate
    instIds = {i.id for i in preset.instruments}
    isGrandPiano = len(preset.instruments) == 2 and instIds == {"piano_rh", "piano_lh"}

    def _groupKey(instId: str) -> str:
        return "piano_grand" if isGrandPiano else instId

    groupBarNotes: dict[str, dict[int, list[NoteEvent]]] = {}
    for n in notes:
        groupBarNotes.setdefault(_groupKey(n.instrumentId), {}).setdefault(noteBarIdx(n.onsetSec), []).append(n)

    groupBarDyn: dict[tuple[str, int], str] = {}
    instMedians: dict[str, list[int]] = {}
    for gk, barsDict in groupBarNotes.items():
        activeBars = sorted(barsDict.keys())
        rawRanks = {
            bIdx: _barRawRank(barsDict[bIdx], rmsDb, refPeakDb, hasAudio, hasVelRange, sampleRate)
            for bIdx in activeBars
        }
        _smoothOpeningBars(activeBars, rawRanks)
        for bIdx, rank in _hysteresisRanks(activeBars, rawRanks).items():
            groupBarDyn[(gk, bIdx)] = _DYN_LEVELS[rank]
            for n in barsDict[bIdx]:
                instMedians.setdefault(n.instrumentId, []).append(rank)

    updated = [
        n.model_copy(update={"dynamic": groupBarDyn.get((_groupKey(n.instrumentId), noteBarIdx(n.onsetSec)), "mf")})
        for n in notes
    ]
    instDynamics: dict[str, str] = {}
    for inst in preset.instruments:
        vals = instMedians.get(inst.id)
        instDynamics[inst.id] = (
            _DYN_LEVELS[max(0, min(5, int(round(float(np.median(vals))))))] if vals else "mf"
        )
    return updated, instDynamics
