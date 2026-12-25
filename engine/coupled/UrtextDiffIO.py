from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, OctaveShiftEvent
from engine.SchemaBase import toPascalStem  # noqa: F401
from engine.structure.BarGridSSOT import CanonicalBarWindow

if TYPE_CHECKING:
    from engine.coupled.UrtextIdiomPriors import UrtextArbitrationResult

_FORK_LIST_FIELDS: tuple[str, ...] = (
    "notes", "quantizedSlots", "octaveShifts", "residualBars", "hairpins", "tempoCurves", "tempoChanges",
    "beatTimesSec", "downbeatBeatIndices", "regimeBoundariesSec", "expressions", "pedals", "formMarkers",
    "beatTemposBpm", "beatPlaybackDynamics",
)
_FORK_DICT_FIELDS: tuple[str, ...] = ("notesPerInstrument", "instrumentGains", "populisPreferredGrids", "populisMotifAnchors", "barLocalKeys")
_FORK_DEEP_FIELDS: tuple[str, ...] = ("hallProfile", "sphereProfile", "globalControllerReport", "featureRoutingPlan")


def _shallowForkGraph(src: CandidateNoteGraph, **overrides: Any) -> CandidateNoteGraph:
    """Copy-on-Write Track-B fork with zero mutable container aliasing against Track A."""
    base: dict[str, Any] = {f: list(getattr(src, f)) for f in _FORK_LIST_FIELDS if f not in overrides}
    base.update({f: dict(getattr(src, f)) for f in _FORK_DICT_FIELDS if f not in overrides})
    for f in _FORK_DEEP_FIELDS:
        if f not in overrides:
            base[f] = copy.deepcopy(val) if (val := getattr(src, f)) is not None else None
    base.update(overrides)
    return src.model_copy(update=base)


@dataclass(frozen=True)
class UrtextTrackBuildOutput:
    """Result of building Track B (`Urtext`) from frozen pre-quantization Track A."""
    graphB: CandidateNoteGraph
    arbitration: "UrtextArbitrationResult"
    diffPayload: dict[str, Any]
    totalMeasuresA: int
    elapsedMs: float
    tailElapsedMs: float = 0.0


def _canonicalizeJson(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _canonicalizeJson(obj[k]) for k in sorted(obj.keys())}
    return [_canonicalizeJson(v) for v in obj] if isinstance(obj, list) else obj


def _canonicalizeBeliefLedger(beliefLedger: dict[str, Any] | None) -> dict[str, Any]:
    canon = _canonicalizeJson(
        dict(beliefLedger or {"schema_version": "1.0", "status": "abstained", "accepted_count": 0, "entries": []})
    )
    if isinstance(canon.get("entries"), list):
        canon["entries"] = sorted(
            canon["entries"], key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False)
        )
    return canon


def buildDeterministicUrtextDiff(
    stem: str,
    trackANoteCount: int,
    trackBNoteCount: int,
    totalMeasuresA: int,
    arb: "UrtextArbitrationResult",
    *,
    beliefLedger: dict[str, Any] | None = None,
    redNotes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build byte-deterministic `<PascalStem>UrtextDiff.json` payload (ZERO UUID or timestamps)."""
    orderedEdits = sorted(arb.edits, key=lambda e: (e.measure, e.onsetSec, e.droppedPitch, e.action))
    orderedRed = sorted(
        (_canonicalizeJson(dict(r)) for r in (redNotes or ())),
        key=lambda r: (
            int(r.get("measure", 0)),
            int(r.get("beat", 0)),
            int(r.get("slot", 0)),
            str(r.get("instrument", "")),
            int(r.get("voice", 1)),
            int(r.get("pitch", 0)),
            int(r.get("start_div", 0)),
            int(r.get("end_div", 0)),
        ),
    )
    return _canonicalizeJson({
        "schema_version": "1.0", "piece_stem": toPascalStem(stem), "archetype": arb.archetype, "mode": arb.mode, "applied": bool(arb.applied),
        "idiom_priors": arb.idiomPriors.model_dump(), "piece_cluster_rate": round(float(arb.pieceClusterRate), 5),
        "track_a_note_count": int(trackANoteCount), "track_b_note_count": int(trackBNoteCount), "total_measures": int(totalMeasuresA),
        "edits_applied": len(orderedEdits), "edits": [e.model_dump() for e in orderedEdits], "red_notes_applied": len(orderedRed),
        "red_notes": orderedRed, "belief_ledger": _canonicalizeBeliefLedger(beliefLedger),
    })


def writeUrtextDiffJson(outPath: Path, payload: dict[str, Any]) -> Path:
    """Persist deterministic Urtext diff JSON with stable key ordering and trailing newline."""
    outPath.parent.mkdir(parents=True, exist_ok=True)
    outPath.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return outPath


def _countNotesByInstrument(finalNotes: list[NoteEvent], preset: InstrumentationPreset) -> dict[str, int]:
    counts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
    for n in finalNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return counts


def _overlapsAnySpan(startSec: float, endSec: float, spans: list[tuple[float, float]]) -> bool:
    return any(startSec < hi - 1e-4 and endSec > lo + 1e-4 for lo, hi in spans)


def _overlapsSameShift(shift: OctaveShiftEvent, others: list[OctaveShiftEvent]) -> bool:
    return any(
        f.instrumentId == shift.instrumentId
        and f.shiftType == shift.shiftType
        and shift.startSec < f.endSec - 1e-4
        and shift.endSec > f.startSec + 1e-4
        for f in others
    )


def _mergeDirtyOctaveShifts(
    origShifts: list[OctaveShiftEvent],
    freshShifts: list[OctaveShiftEvent],
    windows: list[CanonicalBarWindow],
    dirtyMeasures: set[int],
) -> list[OctaveShiftEvent]:
    dirtySpans = [(w.startSec, w.endSec) for w in windows if w.measureNumber in dirtyMeasures]
    if not dirtySpans:
        return list(origShifts)
    keptFresh = [s for s in freshShifts if _overlapsAnySpan(s.startSec, s.endSec, dirtySpans)]
    merged = [
        s for s in origShifts
        if (not _overlapsAnySpan(s.startSec, s.endSec, dirtySpans)) and (not _overlapsSameShift(s, keptFresh))
    ] + keptFresh
    merged.sort(key=lambda s: (s.instrumentId, s.startSec, s.endSec, s.shiftType))
    return merged
