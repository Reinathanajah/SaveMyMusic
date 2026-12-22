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


_FAMILY_FALLBACK_ORDER: dict[str, int] = {
    "strings": 0,
    "woodwinds": 1,
    "brass": 2,
    "keyboard": 3,
    "percussion": 4,
}


def confidenceFromLogProb(tokenLogProb: float | None) -> float:
    """Convert calibrated onset `tokenLogProb` (`512**-0.5` scaled) to bounded `[0.05, 0.999]` confidence."""
    if tokenLogProb is None:
        return 0.5
    lp = float(tokenLogProb)
    if not math.isfinite(lp):
        return 0.5
    prob = math.exp(max(-20.0, min(0.0, lp)))
    return round(float(np.clip(prob, 0.05, 0.999)), 4)


def _gmFixedFamily(gmProg: int) -> str | None:
    if gmProg == 47 or 8 <= gmProg <= 15 or 112 <= gmProg <= 119:
        return "percussion"
    if 16 <= gmProg <= 23:
        return "keyboard"
    if 52 <= gmProg <= 55:
        return "woodwinds"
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
        return "woodwinds" if midiPitch >= 75 else "brass"
    return None


def _gmToTargetFamily(
    gmProg: int,
    midiPitch: int,
    velocity: int,
    hasPiano: bool,
    hasPercussion: bool,
    pianoFamily: str = "keyboard",
) -> str:
    """Map YourMT3+ / GM program (0..127) cleanly onto SaveMyMusic orchestral families."""
    if hasPiano and (0 <= gmProg <= 7 or 16 <= gmProg <= 23):
        return pianoFamily
    if not hasPiano:
        climax = _gmLoudClimaxFamily(gmProg, midiPitch, velocity, hasPercussion)
        if climax is not None:
            return climax
    fixed = _gmFixedFamily(gmProg)
    if fixed is not None:
        return fixed
    return "strings"


def _ifPlayable(specById: dict[str, InstrumentSpec], instId: str, pitch: int) -> InstrumentSpec | None:
    spec = specById.get(instId)
    if spec is not None and spec.midiMin <= pitch <= spec.midiMax:
        return spec
    return None


def _hasIntervalOverlap(spans: list[tuple[float, float]], onsetSec: float, offsetSec: float) -> bool:
    return any(onsetSec < off - 0.002 and offsetSec > on + 0.002 for on, off in spans)


def _selectTwinSpec(
    playable: list[InstrumentSpec],
    pitch: int,
    usedPitchInst: dict[tuple[str, int], list[tuple[float, float]]] | None,
    onsetSec: float,
    offsetSec: float,
) -> InstrumentSpec:
    """Distribute twin-GM specs (piano_rh/piano_lh split or divisi/unison twin instruments)."""
    ids = {s.id for s in playable}
    isPianoPair = "piano_rh" in ids and "piano_lh" in ids
    ordered = sorted(playable, key=lambda s: 0 if s.id == ("piano_rh" if pitch >= 60 else "piano_lh") else 1) if isPianoPair else playable
    if isPianoPair or usedPitchInst is None:
        return ordered[0]
    activeIds = {iid for (iid, _), spans in usedPitchInst.items() if _hasIntervalOverlap(spans, onsetSec, offsetSec)}
    for s in ordered:
        if s.id not in activeIds:
            return s
    for s in ordered:
        if not _hasIntervalOverlap(usedPitchInst.get((s.id, pitch), []), onsetSec, offsetSec):
            return s
    return ordered[0]


def _matchExactGmSpecs(
    gmProgram: int,
    pitch: int,
    specById: dict[str, InstrumentSpec],
    gmExactMap: dict[int, InstrumentSpec | list[InstrumentSpec]],
    usedPitchInst: dict[tuple[str, int], list[tuple[float, float]]] | None = None,
    onsetSec: float = 0.0,
    offsetSec: float = 0.05,
) -> InstrumentSpec | None:
    """Resolve exact GM match across single or twin instruments."""
    raw = gmExactMap.get(gmProgram)
    if raw is None:
        return None
    cands = [raw] if isinstance(raw, InstrumentSpec) else list(raw)
    playable = [s for s in cands if s.id in specById and s.midiMin <= pitch <= s.midiMax]
    if not playable:
        return None
    if len(playable) == 1:
        return playable[0]
    return _selectTwinSpec(playable, pitch, usedPitchInst, onsetSec, offsetSec)


def _specialGmChoice(
    rn: "RawMT3Note",
    quietSection: bool,
    specById: dict[str, InstrumentSpec],
    gmExactMap: dict[int, InstrumentSpec | list[InstrumentSpec]],
    usedPitchInst: dict[tuple[str, int], list[tuple[float, float]]] | None = None,
) -> InstrumentSpec | None:
    """Orchestral GM routing respecting exact playable matches (no Clarinet/Trumpet/Piccolo register theft)."""
    p = rn.midiPitch
    exact = _matchExactGmSpecs(rn.gmProgram, p, specById, gmExactMap, usedPitchInst, rn.onsetSec, rn.offsetSec)
    if exact is not None:
        return exact
    if rn.gmProgram in (56, 59, 61) and quietSection and p <= 69:
        horn = _ifPlayable(specById, "horn", p)
        if horn is not None:
            return horn
    if 64 <= rn.gmProgram <= 70 and p <= 56:
        bsn = _ifPlayable(specById, "bassoon", p)
        if bsn is not None:
            return bsn
    if rn.gmProgram in (73, 74, 75) and p >= 60:
        fl = _ifPlayable(specById, "flute", p)
        if fl is not None:
            return fl
    return None


def _extractOccupiedInstIds(
    usedPitchInst: set[tuple[str, int]] | dict[tuple[str, int], list[tuple[float, float]]],
    p: int,
    onsetSec: float,
    offsetSec: float,
) -> tuple[set[str], set[str]]:
    if isinstance(usedPitchInst, dict):
        busyPitchIds = {iid for (iid, mp), spans in usedPitchInst.items() if mp == p and _hasIntervalOverlap(spans, onsetSec, offsetSec)}
        usedIds = {iid for (iid, _), spans in usedPitchInst.items() if _hasIntervalOverlap(spans, onsetSec, offsetSec)}
        return busyPitchIds, usedIds
    return {iid for iid, mp in usedPitchInst if mp == p}, {iid for iid, _ in usedPitchInst}


def _registerStratifiedChoice(
    p: int,
    specsLowToHigh: list[InstrumentSpec],
    usedPitchInst: set[tuple[str, int]] | dict[tuple[str, int], list[tuple[float, float]]],
    onsetSec: float = 0.0,
    offsetSec: float = 0.05,
) -> InstrumentSpec | None:
    """Register-stratified assignment within playable bounds filtering occupied `(instId, pitch)` slots."""
    inRange = [s for s in specsLowToHigh if s.midiMin <= p <= s.midiMax]
    if not inRange:
        return None
    busyPitchIds, usedIds = _extractOccupiedInstIds(usedPitchInst, p, onsetSec, offsetSec)
    freeInRange = [s for s in inRange if s.id not in busyPitchIds] or inRange
    if len(freeInRange) == 1:
        return freeInRange[0]

    def _tessituraCost(s: InstrumentSpec) -> float:
        c = _TESSITURA_CENTERS.get(s.id, 0.5 * (s.midiMin + s.midiMax))
        cost = abs(float(p) - c)
        return cost + 5.5 if s.id in usedIds else cost

    return min(freeInRange, key=_tessituraCost)


def _rankNoteConfidence(rn: "RawMT3Note") -> float:
    if rn.confidence is not None and np.isfinite(rn.confidence):
        return float(rn.confidence)
    if rn.tokenLogProb is not None and np.isfinite(rn.tokenLogProb):
        return confidenceFromLogProb(rn.tokenLogProb)
    return 0.5


def _assignFamilyClusterToSpecs(
    cluster: list["RawMT3Note"],
    familySpecs: list[InstrumentSpec],
    gmExactMap: dict[int, InstrumentSpec | list[InstrumentSpec]],
    quietSection: bool = False,
) -> list[tuple["RawMT3Note", InstrumentSpec]]:
    """Assign simultaneous notes top-down (no voice-crossing), tie-broken by `(-conf, -dur)`, keeping <=40ms tremolo."""
    if not familySpecs:
        return []
    specsLowToHigh = sorted(familySpecs, key=lambda s: (s.midiMin + s.midiMax, s.midiMin))
    specById = {s.id: s for s in specsLowToHigh}
    out: list[tuple[RawMT3Note, InstrumentSpec]] = []
    usedPitchInst: dict[tuple[str, int], list[tuple[float, float]]] = {}

    ordered = sorted(
        cluster,
        key=lambda x: (-x.midiPitch, -_rankNoteConfidence(x), -(x.offsetSec - x.onsetSec), -x.velocity, x.onsetSec),
    )
    for rn in ordered:
        chosen = _specialGmChoice(rn, quietSection, specById, gmExactMap, usedPitchInst)
        if chosen is None or not (chosen.midiMin <= rn.midiPitch <= chosen.midiMax):
            chosen = _registerStratifiedChoice(rn.midiPitch, specsLowToHigh, usedPitchInst, rn.onsetSec, rn.offsetSec)
        if chosen is None:
            continue
        spans = usedPitchInst.setdefault((chosen.id, rn.midiPitch), [])
        if _hasIntervalOverlap(spans, rn.onsetSec, rn.offsetSec):
            continue
        spans.append((rn.onsetSec, rn.offsetSec))
        out.append((rn, chosen))
    return out


def _findPlayableFamily(
    fam: str,
    pitch: int,
    byFamily: dict[str, list[InstrumentSpec]],
    fallbackFam: str,
) -> str | None:
    """Deterministic family selection independent of JSON dict insertion order."""
    target = fam if fam in byFamily else fallbackFam
    if target in byFamily and any(s.midiMin <= pitch <= s.midiMax for s in byFamily[target]):
        return target
    playableFams = [f for f, specs in byFamily.items() if any(s.midiMin <= pitch <= s.midiMax for s in specs)]
    if not playableFams:
        return None
    return min(playableFams, key=lambda f: (0 if f == fallbackFam else 1, _FAMILY_FALLBACK_ORDER.get(f, 99), f))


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
    """Cluster simultaneous onsets within 40 ms without mutating caller input (safe on empty list)."""
    if not fNotes:
        return []
    ordered = sorted(fNotes, key=lambda x: (x.onsetSec, x.midiPitch))
    clusters: list[list[RawMT3Note]] = []
    cur = [ordered[0]]
    t0 = ordered[0].onsetSec
    for rn in ordered[1:]:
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
        val = float(rn.confidence)
        return float(np.clip(val, 0.05, 0.999)) if math.isfinite(val) else 0.5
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
    """Drop isolated stray <=2-note brass/percussion micro-bleed on >30s pieces while protecting ff climaxes."""
    if not routed:
        return []
    durSpan = max(n.offsetSec for n in routed) - min(n.onsetSec for n in routed)
    if durSpan <= 30.0:
        return list(routed)
    counts: dict[str, int] = {}
    maxDurs: dict[str, float] = {}
    maxVels: dict[str, int] = {}
    maxConfs: dict[str, float] = {}
    for n in routed:
        iid = n.instrumentId
        counts[iid] = counts.get(iid, 0) + 1
        maxDurs[iid] = max(maxDurs.get(iid, 0.0), n.durationSec)
        maxVels[iid] = max(maxVels.get(iid, 0), n.velocity)
        maxConfs[iid] = max(maxConfs.get(iid, 0.0), n.confidence)
    specMap = {i.id: i for i in preset.instruments}
    kept: list[NoteEvent] = []
    for n in routed:
        spec = specMap.get(n.instrumentId)
        if spec is None or spec.family not in ("brass", "percussion"):
            kept.append(n)
            continue
        isClimax = maxVels.get(n.instrumentId, 0) >= 105 and maxConfs.get(n.instrumentId, 0.0) >= 0.90
        if counts.get(n.instrumentId, 0) <= 2 and maxDurs.get(n.instrumentId, 0.0) < 1.2 and not isClimax:
            continue
        kept.append(n)
    return kept


def _dedupeOverlappingNotes(routed: list[NoteEvent]) -> list[NoteEvent]:
    """Deduplicate identical `(instrumentId, midiPitch)` within 40 ms without mutating caller input (B15)."""
    if not routed:
        return []
    ordered = sorted(routed, key=lambda n: (n.instrumentId, n.midiPitch, n.onsetSec))
    deduped: list[NoteEvent] = []
    for n in ordered:
        prev = deduped[-1] if deduped else None
        if (
            prev is not None
            and prev.instrumentId == n.instrumentId
            and prev.midiPitch == n.midiPitch
            and abs(n.onsetSec - prev.onsetSec) <= 0.040
            and n.onsetSec < prev.offsetSec - 0.002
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
    return sorted(deduped, key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))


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
    gmExactMap: dict[int, list[InstrumentSpec]] = {}
    for inst in preset.instruments:
        byFamily.setdefault(inst.family, []).append(inst)
        gmExactMap.setdefault(max(0, inst.midiProgram - 1), []).append(inst)

    famBuckets = _bucketNotesByFamily(rawNotes, preset, byFamily)
    routed: list[NoteEvent] = []
    for fam, fNotes in famBuckets.items():
        routed.extend(_routeFamilyNotes(fNotes, byFamily[fam], gmExactMap))

    return _pruneMicroBleed(_dedupeOverlappingNotes(routed), preset)
