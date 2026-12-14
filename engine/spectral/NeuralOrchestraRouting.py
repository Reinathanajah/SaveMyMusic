"""Family/tessitura preset routing for YourMT3+ notes (fixes B3 Piano routing & B15 range/dynamic/duration)."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from engine.Schema import InstrumentSpec, InstrumentationPreset, NoteEvent
from engine.spectral.PianoHandSplitter import _velocityToInitialDynamic

if TYPE_CHECKING:
    from engine.spectral.NeuralOrchestra import RawMT3Note

_TESSITURA_CENTERS: dict[str, float] = {
    "contrabass": 37.0,
    "cello": 49.0,
    "viola": 60.0,
    "violin": 74.0,
    "tuba": 38.0,
    "trombone": 50.0,
    "horn": 60.0,
    "trumpet": 71.0,
    "bassoon": 46.0,
    "clarinet": 62.0,
    "oboe": 69.0,
    "flute": 79.0,
    "timpani": 47.0,
}


def confidenceFromLogProb(tokenLogProb: float | None) -> float:
    """Convert calibrated onset `tokenLogProb` (`512**-0.5` scaled) to bounded `[0.05, 0.999]` confidence."""
    if tokenLogProb is None:
        return 0.5
    prob = math.exp(max(-20.0, min(0.0, float(tokenLogProb))))
    return round(float(np.clip(prob, 0.05, 0.999)), 4)


def _gmFixedFamily(gmProg: int) -> str | None:
    if gmProg == 47:
        return "percussion"
    if 56 <= gmProg <= 63:
        return "brass"
    if 64 <= gmProg <= 79:
        return "woodwinds"
    if 24 <= gmProg <= 51:
        return "strings"
    return None


def _gmLoudClimaxFamily(gmProg: int, midiPitch: int, velocity: int, hasPercussion: bool) -> str | None:
    if 16 <= gmProg <= 23 and velocity >= 82:
        return "woodwinds" if midiPitch >= 78 else "brass"
    if 80 <= gmProg <= 95 and velocity >= 82:
        return "woodwinds" if midiPitch >= 79 else "brass"
    if 0 <= gmProg <= 15 and velocity >= 88:
        if hasPercussion and midiPitch <= 48:
            return "percussion"
        if midiPitch >= 75:
            return "woodwinds"
        if midiPitch >= 50:
            return "brass"
    return None


def _gmToTargetFamily(
    gmProg: int,
    midiPitch: int,
    velocity: int,
    hasPiano: bool,
    hasPercussion: bool,
    pianoFamily: str = "keyboard",
) -> str:
    """
    Map YourMT3+ `MT3_FULL_PLUS` / GM program (0..127) cleanly onto SaveMyMusic orchestral families.
    Fixes B3: when `hasPiano=True`, Piano (`GM 0..7`) routes directly to `pianoFamily` (`"keyboard"`),
    never falling through to `"strings"`.
    """
    if hasPiano and 0 <= gmProg <= 7:
        return pianoFamily
    fixed = _gmFixedFamily(gmProg)
    if fixed is not None:
        return fixed
    if not hasPiano:
        climax = _gmLoudClimaxFamily(gmProg, midiPitch, velocity, hasPercussion)
        if climax is not None:
            return climax
    return "strings"


def _ifPlayable(specById: dict[str, InstrumentSpec], instId: str, pitch: int) -> InstrumentSpec | None:
    spec = specById.get(instId)
    if spec is not None and spec.midiMin <= pitch <= spec.midiMax:
        return spec
    return None


def _specialGmChoice(
    rn: "RawMT3Note",
    quietSection: bool,
    specById: dict[str, InstrumentSpec],
    gmExactMap: dict[int, InstrumentSpec],
) -> InstrumentSpec | None:
    """Special orchestral realism rules strictly respecting playable `[midiMin, midiMax]` bounds."""
    p = rn.midiPitch
    if rn.gmProgram in (56, 59, 61) and quietSection and p <= 69:
        horn = _ifPlayable(specById, "horn", p)
        if horn is not None:
            return horn
    if 64 <= rn.gmProgram <= 71 and p <= 56:
        bsn = _ifPlayable(specById, "bassoon", p)
        if bsn is not None:
            return bsn
    if rn.gmProgram in (72, 73, 74, 75) and p >= 60:
        fl = _ifPlayable(specById, "flute", p)
        if fl is not None:
            return fl
    cand = gmExactMap.get(rn.gmProgram)
    if cand is not None and cand.midiMin <= p <= cand.midiMax:
        return cand
    return None


def _registerStratifiedChoice(
    p: int,
    specsLowToHigh: list[InstrumentSpec],
    usedPitchInst: set[tuple[str, int]],
) -> InstrumentSpec | None:
    """
    Register-stratified assignment within playable `[midiMin, midiMax]` bounds ONLY.
    Fixes B15: returns `None` when no instrument in the family can play `p` (zero octave-folding!).
    """
    inRange = [s for s in specsLowToHigh if s.midiMin <= p <= s.midiMax]
    if not inRange:
        return None
    if len(inRange) == 1:
        return inRange[0]
    usedIds = {instId for instId, _ in usedPitchInst}

    def _tessituraCost(s: InstrumentSpec) -> float:
        c = _TESSITURA_CENTERS.get(s.id, 0.5 * (s.midiMin + s.midiMax))
        cost = abs(float(p) - c)
        return cost + 5.5 if s.id in usedIds else cost

    return min(inRange, key=_tessituraCost)


def _assignFamilyClusterToSpecs(
    cluster: list["RawMT3Note"],
    familySpecs: list[InstrumentSpec],
    gmExactMap: dict[int, InstrumentSpec],
    quietSection: bool = False,
) -> list[tuple["RawMT3Note", InstrumentSpec]]:
    """Assign simultaneous notes onto playable `InstrumentSpec`s without octave-folding or pitch duplication."""
    if not familySpecs:
        return []
    specsLowToHigh = sorted(familySpecs, key=lambda s: (s.midiMin + s.midiMax, s.midiMin))
    specById = {s.id: s for s in specsLowToHigh}
    out: list[tuple[RawMT3Note, InstrumentSpec]] = []
    usedPitchInst: set[tuple[str, int]] = set()

    for rn in sorted(cluster, key=lambda x: x.midiPitch):
        chosen = _specialGmChoice(rn, quietSection, specById, gmExactMap)
        if chosen is None or not (chosen.midiMin <= rn.midiPitch <= chosen.midiMax):
            chosen = _registerStratifiedChoice(rn.midiPitch, specsLowToHigh, usedPitchInst)
        if chosen is None or (chosen.id, rn.midiPitch) in usedPitchInst:
            continue
        usedPitchInst.add((chosen.id, rn.midiPitch))
        out.append((rn, chosen))
    return out


def _findPlayableFamily(
    fam: str,
    pitch: int,
    byFamily: dict[str, list[InstrumentSpec]],
    fallbackFam: str,
) -> str | None:
    target = fam if fam in byFamily else fallbackFam
    if any(s.midiMin <= pitch <= s.midiMax for s in byFamily[target]):
        return target
    return next(
        (f for f, specs in byFamily.items() if any(s.midiMin <= pitch <= s.midiMax for s in specs)),
        None,
    )


def _bucketNotesByFamily(
    rawNotes: list["RawMT3Note"],
    preset: InstrumentationPreset,
    byFamily: dict[str, list[InstrumentSpec]],
) -> dict[str, list["RawMT3Note"]]:
    pianoInst = next((i for i in preset.instruments if i.family == "keyboard" or "piano" in i.id), None)
    hasPiano = pianoInst is not None
    pianoFamily = pianoInst.family if pianoInst is not None else "keyboard"
    hasPercussion = "percussion" in byFamily
    fallbackFam = "strings" if "strings" in byFamily else preset.instruments[0].family
    famBuckets: dict[str, list[RawMT3Note]] = {}

    for rn in rawNotes:
        fam = _gmToTargetFamily(
            rn.gmProgram,
            midiPitch=rn.midiPitch,
            velocity=rn.velocity,
            hasPiano=hasPiano,
            hasPercussion=hasPercussion,
            pianoFamily=pianoFamily,
        )
        playableFam = _findPlayableFamily(fam, rn.midiPitch, byFamily, fallbackFam)
        if playableFam is None:
            continue
        famBuckets.setdefault(playableFam, []).append(rn)
    return famBuckets


def _clusterSimultaneousOnsets(fNotes: list["RawMT3Note"]) -> list[list["RawMT3Note"]]:
    """Cluster simultaneous onsets within 40 ms (anchored to the first onset of each cluster)."""
    fNotes.sort(key=lambda x: (x.onsetSec, x.midiPitch))
    clusters: list[list[RawMT3Note]] = []
    cur = [fNotes[0]]
    t0 = fNotes[0].onsetSec
    for rn in fNotes[1:]:
        if rn.onsetSec - t0 <= 0.040:
            cur.append(rn)
        else:
            clusters.append(cur)
            cur = [rn]
            t0 = rn.onsetSec
    clusters.append(cur)
    return clusters


def _resolveRawConfidence(rn: "RawMT3Note") -> float:
    if rn.confidence is not None:
        return float(np.clip(rn.confidence, 0.05, 0.999))
    if rn.tokenLogProb is not None:
        return confidenceFromLogProb(rn.tokenLogProb)
    return 0.5


def _routeFamilyNotes(
    fNotes: list["RawMT3Note"],
    fSpecs: list[InstrumentSpec],
    gmExactMap: dict[int, InstrumentSpec],
) -> list[NoteEvent]:
    routed: list[NoteEvent] = []
    for cl in _clusterSimultaneousOnsets(fNotes):
        quietSec = float(np.mean([x.velocity for x in cl])) < 58.0
        for rn, spec in _assignFamilyClusterToSpecs(cl, fSpecs, gmExactMap, quietSection=quietSec):
            offsetSec = max(rn.onsetSec + 0.025, rn.offsetSec)
            routed.append(
                NoteEvent(
                    instrumentId=spec.id,
                    midiPitch=rn.midiPitch,
                    onsetSec=rn.onsetSec,
                    offsetSec=offsetSec,
                    velocity=rn.velocity,
                    rawDurationSec=round(offsetSec - rn.onsetSec, 4),
                    confidence=_resolveRawConfidence(rn),
                    voice=1,
                    dynamic=_velocityToInitialDynamic(rn.velocity),
                    articulation="none",
                    source="neural_orchestra",
                )
            )
    return routed


def _pruneMicroBleed(routed: list[NoteEvent], preset: InstrumentationPreset) -> list[NoteEvent]:
    """Drop isolated stray <=2-note brass/percussion micro-bleed on pieces > 30s."""
    durSpan = max((n.offsetSec for n in routed), default=0.0)
    if durSpan <= 30.0:
        return routed
    counts: dict[str, int] = {}
    maxDurs: dict[str, float] = {}
    for n in routed:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
        maxDurs[n.instrumentId] = max(maxDurs.get(n.instrumentId, 0.0), n.durationSec)
    specMap = {i.id: i for i in preset.instruments}
    return [
        n
        for n in routed
        if not (
            counts.get(n.instrumentId, 0) <= 2
            and maxDurs.get(n.instrumentId, 0.0) < 1.2
            and specMap[n.instrumentId].family in ("brass", "percussion")
        )
    ]


def _dedupeOverlappingNotes(routed: list[NoteEvent]) -> list[NoteEvent]:
    """Deduplicate identical `(instrumentId, midiPitch)` within 40 ms while syncing `rawDurationSec` (B15)."""
    routed.sort(key=lambda n: (n.instrumentId, n.midiPitch, n.onsetSec))
    deduped: list[NoteEvent] = []
    for n in routed:
        prev = deduped[-1] if deduped else None
        if (
            prev is not None
            and prev.instrumentId == n.instrumentId
            and prev.midiPitch == n.midiPitch
            and abs(n.onsetSec - prev.onsetSec) <= 0.040
        ):
            newOffset = max(prev.offsetSec, n.offsetSec)
            newVel = max(prev.velocity, n.velocity)
            newConf = max(prev.confidence, n.confidence)
            deduped[-1] = prev.model_copy(
                update={
                    "offsetSec": newOffset,
                    "rawDurationSec": round(newOffset - prev.onsetSec, 4),
                    "velocity": newVel,
                    "rawVelocity": max(prev.rawVelocity or prev.velocity, n.rawVelocity or n.velocity),
                    "dynamic": _velocityToInitialDynamic(newVel),
                    "confidence": newConf,
                }
            )
            continue
        deduped.append(n)
    deduped.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return deduped


def mapYourmt3ToOrchestraPreset(
    rawNotes: list["RawMT3Note"],
    preset: InstrumentationPreset,
) -> list[NoteEvent]:
    """
    Route raw multi-track YourMT3+ notes into `preset` instruments with:
      - Family-aware GM routing (incl. B3 Piano Concerto -> `"keyboard"`)
      - Strict playable range enforcement without octave-folding (B15)
      - Velocity-derived dynamics, calibrated `tokenLogProb` confidence, and synced `rawDurationSec` (B15)
    """
    if not rawNotes or not preset.instruments:
        return []

    byFamily: dict[str, list[InstrumentSpec]] = {}
    gmExactMap: dict[int, InstrumentSpec] = {}
    for inst in preset.instruments:
        byFamily.setdefault(inst.family, []).append(inst)
        gmExactMap.setdefault(max(0, inst.midiProgram - 1), inst)

    famBuckets = _bucketNotesByFamily(rawNotes, preset, byFamily)
    routed: list[NoteEvent] = []
    for fam, fNotes in famBuckets.items():
        routed.extend(_routeFamilyNotes(fNotes, byFamily[fam], gmExactMap))

    return _dedupeOverlappingNotes(_pruneMicroBleed(routed, preset))
