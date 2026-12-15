from __future__ import annotations

import math
from dataclasses import dataclass

import librosa
import numpy as np

from engine.Config import CQTConfig
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.spectral.EigenNewton import HotSpectralDB
from engine.spectral.PedalCleaner import _debounceUnaCorda, _demudPedalsHarmonicHalfpedal  # noqa: F401


@dataclass
class DualBandInterpolationReport:
    notesInterpolated: int
    fakeStaccatosCleared: int
    legatoSlursRestored: int
    softStemsClarified: int
    pedalsBefore: int
    pedalsAfter: int
    pedalCoverageBeforePct: float
    pedalCoverageAfterPct: float


def _harmonicEnergyProfile(
    vCqt: np.ndarray,
    midiPitch: int,
    f0: int,
    f1: int,
    cqtCfg: CQTConfig,
) -> np.ndarray:
    """Extract 1D frame-by-frame harmonic energy (`0.65*H1 + 0.35*H2`) for one note in `[f0, f1)`."""
    nBins, nFrames = vCqt.shape
    a = max(0, min(nFrames - 1, f0))
    b = max(a + 1, min(nFrames, f1))
    fHz = float(librosa.midi_to_hz(midiPitch))
    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    bpo = float(cqtCfg.binsPerOctave)

    out = np.zeros(b - a, dtype=np.float64)
    for k, w in ((1, 0.65), (2, 0.35)):
        bk = int(round(bpo * math.log2(max((fHz * k) / fmin, 1e-6))))
        if 0 <= bk < nBins:
            lo = max(0, bk - 1)
            hi = min(nBins, bk + 2)
            out += w * np.max(vCqt[lo:hi, a:b], axis=0)
    return out


def _clusterChordNotes(seq: list[NoteEvent]) -> list[list[NoteEvent]]:
    """Group simultaneous chord notes (<= 16 ms) so inter-note interpolation acts on sequential events."""
    clusters: list[list[NoteEvent]] = []
    cur: list[NoteEvent] = [seq[0]]
    for item in seq[1:]:
        if item.onsetSec - cur[0].onsetSec <= 0.016:
            cur.append(item)
        else:
            clusters.append(cur)
            cur = [item]
    clusters.append(cur)
    return clusters


def _transientOnsetShift(flux: np.ndarray, fOn: int, nFrames: int, fluxP50: float, fsec: float) -> float:
    """Band 1 (Fast 1024-pt Transient): gentle sub-frame onset snap (+-1 frame) onto a crisp isolated hammer peak."""
    if not (1 <= fOn < nFrames - 1):
        return 0.0
    flW = flux[fOn - 1 : fOn + 2]
    bestK = int(np.argmax(flW))
    if bestK != 1 and flW[bestK] >= 1.35 * max(1e-6, flW[1]) and flW[bestK] >= 1.1 * fluxP50:
        return (bestK - 1) * 0.65 * fsec
    return 0.0


def _gapBridgeRatio(
    vCqt: np.ndarray,
    lead: NoteEvent,
    fOn: int,
    tOn: float,
    ioi: float | None,
    fsec: float,
    nFrames: int,
    cqtCfg: CQTConfig,
) -> float:
    """Band 2 (High-Freq 4096-pt / CQT Harmonic Sustain): dual-band bridge ratio across [n_i .. n_{i+1}]."""
    if ioi is None or not (0.06 <= ioi <= 1.60):
        return 0.0
    fEnd = max(fOn + 3, min(nFrames, int(round((tOn + ioi) / fsec))))
    hProf = _harmonicEnergyProfile(vCqt, lead.midiPitch, fOn, fEnd, cqtCfg)
    if len(hProf) < 4:
        return 0.0
    atkPeak = float(np.max(hProf[: max(2, len(hProf) // 3)])) + 1e-8
    tailMean = float(np.mean(hProf[max(1, int(0.72 * len(hProf))) :]))
    return float(np.clip(tailMean / atkPeak, 0.0, 1.5))


def _refineStaccato(
    lead: NoteEvent,
    instId: str,
    ioi: float | None,
    dpNext: int,
    gapBridgeRatio: float,
    attackSharpness: float,
    hallBias: float = 0.0,
) -> tuple[str, bool, bool]:
    """Returns `(new_articulation, slur_restored, fake_staccato_cleared)`."""
    # A genuine staccato MUST drop cleanly in Band 2 harmonic energy OR be a sharp detached bass leap!
    isTrueBassStac = (
        instId == "piano_lh" and lead.midiPitch <= 52 and dpNext >= 9 and attackSharpness >= 1.25
    )
    bridged = gapBridgeRatio >= (0.34 + hallBias) or (ioi is not None and ioi < 0.24)
    if isTrueBassStac or not bridged:
        return lead.articulation, False, False
    # Soft articulated note was NOT clipped staccato: restore smooth connection!
    if ioi is not None and 0.16 <= ioi <= 1.35 and 1 <= dpNext <= 12 and gapBridgeRatio >= (0.42 + hallBias):
        return "legato", True, True
    return "none", False, True


def _refineSoftConnection(
    lead: NoteEvent,
    ioi: float,
    dpNext: int,
    gapBridgeRatio: float,
    leadRawDur: float,
    hallBias: float = 0.0,
) -> bool:
    """Restore cantabile/melodic legato slurs where Band 2 harmonic energy bridges across the boundary."""
    minBridge = (0.42 if lead.articulation == "tenuto" else 0.38) + hallBias
    rawRatio = leadRawDur / max(0.05, ioi)
    if not (0.155 <= ioi <= 1.50 and 1 <= dpNext <= 12):
        return False
    return (gapBridgeRatio >= minBridge and rawRatio >= 0.37) or (gapBridgeRatio >= (0.48 + hallBias) and rawRatio >= 0.26)


def _refineClusterArticulation(
    lead: NoteEvent,
    instId: str,
    nxtGrp: list[NoteEvent] | None,
    ioi: float | None,
    gapBridgeRatio: float,
    attackSharpness: float,
    hallBias: float = 0.0,
) -> tuple[str, int, int]:
    """Dual-Band Articulation Refinement. Returns `(new_art, slurs_restored, fake_staccatos_cleared)`."""
    dpNext = abs(nxtGrp[0].midiPitch - lead.midiPitch) if nxtGrp is not None else 99
    leadRawDur = float(lead.rawDurationSec) if lead.rawDurationSec is not None else float(lead.durationSec)
    if lead.articulation == "staccato":
        art, slur, fake = _refineStaccato(lead, instId, ioi, dpNext, gapBridgeRatio, attackSharpness, hallBias)
        return art, int(slur), int(fake)
    if lead.articulation in ("none", "tenuto") and ioi is not None:
        if _refineSoftConnection(lead, ioi, dpNext, gapBridgeRatio, leadRawDur, hallBias):
            return "legato", 1, 0
    return lead.articulation, 0, 0


def _emitClusterNotes(
    grp: list[NoteEvent],
    onsetShift: float,
    newArt: str,
    attackSharpness: float,
) -> tuple[list[NoteEvent], int]:
    """Soft-Stem Clarity & Attack Preservation (no muffled < 38 velocity wash on melodic notes!)."""
    out: list[NoteEvent] = []
    softClarified = 0
    for idxG, note in enumerate(grp):
        newOn = max(0.0, note.onsetSec + onsetShift)
        newOff = max(newOn + 0.035, note.offsetSec + onsetShift)
        newVel = note.velocity
        # Lift soft stems with clear Band 2 presence out of MuseSounds' muffled felt zone
        if newVel < 44 and attackSharpness >= 0.55:
            newVel = max(40, min(56, int(round(44 + 0.45 * (newVel - 20)))))
            softClarified += 1
        out.append(
            note.model_copy(
                update={
                    "onsetSec": round(newOn, 4),
                    "offsetSec": round(newOff, 4),
                    "velocity": newVel,
                    "articulation": newArt if idxG == 0 else "none",
                }
            )
        )
    return out, softClarified


def _interpolateStream(
    instId: str,
    seq: list[NoteEvent],
    hotDb: HotSpectralDB,
    fluxP50: float,
    cqtCfg: CQTConfig,
    counts: dict[str, int],
    hallRt60Sec: float = 0.0,
    skipOnsetShift: bool = False,
) -> list[NoteEvent]:
    vCqt, flux, fsec = hotDb.vCqt, hotDb.transientFlux, hotDb.frameDurationSec
    nFrames = vCqt.shape[1]
    hallBias = min(0.06, 0.03 * max(0.0, float(hallRt60Sec) - 1.0))
    seq.sort(key=lambda x: (x.onsetSec, -x.midiPitch))
    clusters = _clusterChordNotes(seq)
    updated: list[NoteEvent] = []
    for i, grp in enumerate(clusters):
        lead = grp[0]  # highest sounding pitch in cluster (melodic top voice!)
        tOn = lead.onsetSec
        fOn = max(0, min(nFrames - 1, int(round(tOn / fsec))))
        onsetShift = 0.0 if skipOnsetShift else _transientOnsetShift(flux, fOn, nFrames, fluxP50, fsec)
        if onsetShift != 0.0:
            counts["interp"] += len(grp)
        nxtGrp = clusters[i + 1] if i + 1 < len(clusters) else None
        ioi = (nxtGrp[0].onsetSec - tOn) if nxtGrp is not None else None
        bridge = _gapBridgeRatio(vCqt, lead, fOn, tOn, ioi, fsec, nFrames, cqtCfg)
        attackSharpness = float(flux[fOn]) / fluxP50
        newArt, slurs, fakes = _refineClusterArticulation(
            lead, instId, nxtGrp, ioi, bridge, attackSharpness, hallBias=hallBias
        )
        counts["slur"] += slurs
        counts["fake"] += fakes
        clusterNotes, soft = _emitClusterNotes(grp, onsetShift, newArt, attackSharpness)
        counts["soft"] += soft
        updated.extend(clusterNotes)
    return updated


def applyDualBandPerNoteInterpolation(
    graph: CandidateNoteGraph,
    hotDb: HotSpectralDB,
    audio: np.ndarray,
    sampleRate: int,
    cqtCfg: CQTConfig,
    hallRt60Sec: float = 0.0,
    enablePedalDemudder: bool = True,
    skipOnsetShift: bool = False,
) -> tuple[CandidateNoteGraph, DualBandInterpolationReport]:
    """
    Dual-Band Per-Note Interpolator (Fast-Time 1024-pt Transient Band + High-Freq 4096-pt
    Harmonic Sustain Band) operating directly between neighboring note nodes `(n_{i-1}, n_i, n_{i+1})`:
      1. Sub-frame onset refinement: snaps slightly early/late AMT note attacks onto the exact
         local 1024-pt transient flux peak within +-20 ms (zero global timing drift!).
      2. Dual-Band Articulation Clarification (stops soft-stem "mumbling" & fake staccato spam):
         - Inspects Band 2 harmonic energy bridge in the exact gap `[n_i.onset .. n_{i+1}.onset]`.
         - Clears false `staccato` whenever Band 2 harmonic sustain bridges cleanly into `n_{i+1}`
           (true soft *leggiero* / *cantabile* touch!).
         - Restores singing `legato` slurs on connected melodic motion (`1 <= |dp| <= 7`) where
           Band 2 harmonic energy bridges smoothly across the inter-note boundary!
      3. Soft-Stem Clarity Floor: prevents genuine melodic/inner soft notes from being crushed
         into muffled `< 38` velocity mud while preserving true dynamic contrast.
      4. Harmonic-Change Pedal De-Mudding: prevents MuseScore's binary full-damper `<pedal>`
         from turning 90% of a dense Romantic piece into blurred wash.
    """
    if not graph.notes:
        return graph, DualBandInterpolationReport(0, 0, 0, 0, len(graph.pedals), len(graph.pedals), 0.0, 0.0)

    flux = hotDb.transientFlux
    fluxP50 = max(1e-5, float(np.median(flux[flux > 0])) if np.any(flux > 0) else 0.1)

    # Group notes into `(instrument_id, voice)` streams so we interpolate strictly along musical lines
    streams: dict[tuple[str, int], list[NoteEvent]] = {}
    for n in graph.notes:
        streams.setdefault((n.instrumentId, n.voice), []).append(n.model_copy())

    counts = {"interp": 0, "fake": 0, "slur": 0, "soft": 0}
    updatedNotes: list[NoteEvent] = []
    for (instId, _voice), seq in streams.items():
        updatedNotes.extend(
            _interpolateStream(
                instId,
                seq,
                hotDb,
                fluxP50,
                cqtCfg,
                counts,
                hallRt60Sec=hallRt60Sec,
                skipOnsetShift=skipOnsetShift,
            )
        )
    updatedNotes.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))

    # 4. RT60-Aware 1:1 Sustain Pedal Consolidator & Sub-Bass Clarity Cleaner (Tier-gated!)
    durEff = max(1.0, graph.durationSec)
    covBefore = sum(p.endSec - p.startSec for p in graph.pedals if p.pedalType == "sustain") / durEff * 100.0
    if enablePedalDemudder and graph.pedals:
        cleanedPedals = _demudPedalsHarmonicHalfpedal(
            pedals=graph.pedals,
            notes=updatedNotes,
            audio=audio,
            sampleRate=sampleRate,
            durationSec=durEff,
            hallRt60Sec=hallRt60Sec,
        )
    else:
        cleanedPedals = list(graph.pedals)
    covAfter = sum(p.endSec - p.startSec for p in cleanedPedals if p.pedalType == "sustain") / durEff * 100.0

    report = DualBandInterpolationReport(
        notesInterpolated=counts["interp"],
        fakeStaccatosCleared=counts["fake"],
        legatoSlursRestored=counts["slur"],
        softStemsClarified=counts["soft"],
        pedalsBefore=len(graph.pedals),
        pedalsAfter=len(cleanedPedals),
        pedalCoverageBeforePct=round(covBefore, 1),
        pedalCoverageAfterPct=round(covAfter, 1),
    )
    return graph.model_copy(update={"notes": updatedNotes, "pedals": cleanedPedals}), report
