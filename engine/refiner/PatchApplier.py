from __future__ import annotations

from typing import TYPE_CHECKING, Any

from engine.Schema import (
    CandidateNoteGraph,
    ExpressionEvent,
    InstrumentationPreset,
    InstrumentSpec,
    NoteEvent,
    ResidualBar,
)

if TYPE_CHECKING:
    from engine.dna.DNASolver import SongDNAProfile
    from engine.refiner.Prompts import (
        DeleteNotePatch,
        ExpressionTextPatch,
        InpaintNotePatch,
        PairedSwapPatch,
        RangeFixPatch,
        RefinerApplyReport,
        SymbolicPatchSet,
    )


def _isValidRangeFix(
    fix: RangeFixPatch,
    instMap: dict[str, InstrumentSpec],
    notes: list[NoteEvent],
) -> bool:
    spec = instMap.get(fix.instrumentId)
    if spec is None or not (0 <= fix.noteIndex < len(notes)):
        return False
    if notes[fix.noteIndex].instrumentId != fix.instrumentId:
        return False
    return spec.midiMin <= fix.newMidiPitch <= spec.midiMax


def _isDnaProtectedRangeFix(
    curNote: NoteEvent,
    spec: InstrumentSpec,
    graph: CandidateNoteGraph,
    songDna: SongDNAProfile | None,
) -> bool:
    if songDna is None:
        return False
    from engine.dna.DNABridge import isProtectedNoteOvercorrection

    return isProtectedNoteOvercorrection(
        noteOnsetSec=curNote.onsetSec,
        oldMidiPitch=curNote.midiPitch,
        allowedMin=spec.midiMin,
        allowedMax=spec.midiMax,
        tempoBpm=graph.tempoBpm,
        timeSigNum=graph.timeSigNum,
        timeSigDen=graph.timeSigDen,
        dna=songDna,
        beatTimesSec=graph.beatTimesSec,
    )


def _applyRangeFixes(
    graph: CandidateNoteGraph,
    notes: list[NoteEvent],
    instMap: dict[str, InstrumentSpec],
    rangeFixes: list[RangeFixPatch],
    songDna: SongDNAProfile | None,
    eigenAnomalies: dict[str, Any] | None,
    report: RefinerApplyReport,
) -> None:
    """Apply playable range fixes while enforcing DNA + Viterbi-spine pitch locks."""
    for fix in rangeFixes:
        if not _isValidRangeFix(fix, instMap, notes):
            report.rejectedPatches += 1
            continue
        spec = instMap[fix.instrumentId]
        curNote = notes[fix.noteIndex]
        if _isDnaProtectedRangeFix(curNote, spec, graph, songDna):
            report.rejectedPatches += 1
            report.dnaOvercorrectionsBlocked += 1
            continue
        # Non-destructive Viterbi spine lock when DNA or EigenNewton pitch-swap allowlists are active:
        # already-playable notes must not be silently transposed via RangeFixPatch.
        if (songDna is not None or eigenAnomalies is not None) and (
            spec.midiMin <= curNote.midiPitch <= spec.midiMax
        ):
            report.rejectedPatches += 1
            report.dnaOvercorrectionsBlocked += 1
            continue
        notes[fix.noteIndex].midiPitch = fix.newMidiPitch
        notes[fix.noteIndex].source = "refiner"
        report.rangeFixesApplied += 1


def _extractAllowedSwaps(eigenAnomalies: dict[str, Any] | None) -> set[tuple[int, int, int]]:
    allowedSwaps: set[tuple[int, int, int]] = set()
    if not eigenAnomalies or not isinstance(eigenAnomalies.get("paired_swap_candidates"), list):
        return allowedSwaps
    requiredKeys = {"note_index", "from_pitch", "to_pitch"}
    for sw in eigenAnomalies["paired_swap_candidates"]:
        if isinstance(sw, dict) and requiredKeys <= set(sw.keys()):
            allowedSwaps.add((int(sw["note_index"]), int(sw["from_pitch"]), int(sw["to_pitch"])))
    return allowedSwaps


def _isValidPairedSwap(
    sp: PairedSwapPatch,
    instMap: dict[str, InstrumentSpec],
    allowedSwaps: set[tuple[int, int, int]],
    notes: list[NoteEvent],
) -> bool:
    spec = instMap.get(sp.instrumentId)
    if spec is None or (sp.noteIndex, sp.oldMidiPitch, sp.newMidiPitch) not in allowedSwaps:
        return False
    if not (0 <= sp.noteIndex < len(notes)):
        return False
    curNote = notes[sp.noteIndex]
    if curNote.instrumentId != sp.instrumentId or curNote.midiPitch != sp.oldMidiPitch:
        return False
    return spec.midiMin <= sp.newMidiPitch <= spec.midiMax


def _applyPairedSwapFixes(
    notes: list[NoteEvent],
    instMap: dict[str, InstrumentSpec],
    pairedSwapFixes: list[PairedSwapPatch],
    eigenAnomalies: dict[str, Any] | None,
    report: RefinerApplyReport,
) -> None:
    """Apply surgical eigen-verified +-1 semitone / +-12 octave swaps from strict allowlist."""
    if not pairedSwapFixes:
        return
    allowedSwaps = _extractAllowedSwaps(eigenAnomalies)
    for sp in pairedSwapFixes:
        if not _isValidPairedSwap(sp, instMap, allowedSwaps, notes):
            report.rejectedPatches += 1
            continue
        notes[sp.noteIndex].midiPitch = sp.newMidiPitch
        notes[sp.noteIndex].source = "refiner"
        report.pairedSwapsApplied += 1


def _extractAllowedMissing(eigenAnomalies: dict[str, Any] | None) -> list[tuple[int, int, float]]:
    allowedMissing: list[tuple[int, int, float]] = []
    if not eigenAnomalies or not isinstance(eigenAnomalies.get("missing_note_candidates"), list):
        return allowedMissing
    for mc in eigenAnomalies["missing_note_candidates"]:
        if not isinstance(mc, dict) or "midi" not in mc:
            continue
        if ("measure" in mc or "bar" in mc) and ("onset_sec" in mc or "onset" in mc):
            mVal = int(mc.get("measure", mc.get("bar", 1)))
            tVal = float(mc.get("onset_sec", mc.get("onset", 0.0)))
            allowedMissing.append((mVal, int(mc["midi"]), tVal))
    return allowedMissing


def _isValidInpaintBounds(
    inp: InpaintNotePatch,
    spec: InstrumentSpec | None,
    bar: ResidualBar | None,
) -> bool:
    if spec is None or bar is None:
        return False
    if not (spec.midiMin <= inp.midiPitch <= spec.midiMax):
        return False
    if inp.offsetSec <= inp.onsetSec + 0.04:
        return False
    return bar.startSec - 0.15 <= inp.onsetSec <= bar.endSec + 0.05


def _isInpaintEigenBacked(
    inp: InpaintNotePatch,
    allowedMissing: list[tuple[int, int, float]],
) -> bool:
    return any(
        bM == inp.measureNumber
        and pM == inp.midiPitch
        and abs(tM - inp.onsetSec) <= 0.35
        for bM, pM, tM in allowedMissing
    )


def _isDuplicateSimultaneousNote(inp: InpaintNotePatch, notes: list[NoteEvent]) -> bool:
    pianoPair = {"piano_rh", "piano_lh"}
    sameGroup = pianoPair if inp.instrumentId in pianoPair else {inp.instrumentId}
    return any(
        n.instrumentId in sameGroup
        and n.midiPitch == inp.midiPitch
        and (min(n.offsetSec, inp.offsetSec) - max(n.onsetSec, inp.onsetSec)) > 0.03
        for n in notes
    )


def _applyInpaintedNotes(
    graph: CandidateNoteGraph,
    notes: list[NoteEvent],
    instMap: dict[str, InstrumentSpec],
    flaggedByMeasure: dict[int, ResidualBar],
    inpaintedNotes: list[InpaintNotePatch],
    eigenAnomalies: dict[str, Any] | None,
    report: RefinerApplyReport,
) -> None:
    """Apply masked-tutti inpainting strictly inside flagged high-residual bars."""
    allowedMissing = _extractAllowedMissing(eigenAnomalies)
    for inp in inpaintedNotes:
        spec = instMap.get(inp.instrumentId)
        bar = flaggedByMeasure.get(inp.measureNumber)
        if not _isValidInpaintBounds(inp, spec, bar):
            report.rejectedPatches += 1
            continue
        assert bar is not None
        # When eigen_anomalies is provided, ALWAYS require inpainted notes to match a physical surplus
        # candidate (prevents ungrounded LLM hallucinations even when missing_note_candidates is empty!)
        if eigenAnomalies is not None and not _isInpaintEigenBacked(inp, allowedMissing):
            report.rejectedPatches += 1
            continue
        # Reject duplicate simultaneous identical pitch (including cross-hand piano RH/LH duplicates!)
        if _isDuplicateSimultaneousNote(inp, notes):
            report.rejectedPatches += 1
            continue

        clampedOn = round(max(0.0, inp.onsetSec), 4)
        clampedOff = round(min(max(graph.durationSec, bar.endSec), inp.offsetSec), 4)
        if clampedOff <= clampedOn + 0.02:
            report.rejectedPatches += 1
            continue
        notes.append(
            NoteEvent(
                instrumentId=inp.instrumentId,
                midiPitch=inp.midiPitch,
                onsetSec=clampedOn,
                offsetSec=clampedOff,
                velocity=76,
                confidence=0.72,
                voice=1,
                dynamic=inp.dynamic,
                source="refiner",
            )
        )
        report.inpaintedNotesAdded += 1


def _extractAllowedSpurious(eigenAnomalies: dict[str, Any] | None) -> set[tuple[int, int]]:
    allowedSpurious: set[tuple[int, int]] = set()
    if not eigenAnomalies or not isinstance(eigenAnomalies.get("spurious_note_candidates"), list):
        return allowedSpurious
    for sc in eigenAnomalies["spurious_note_candidates"]:
        if isinstance(sc, dict) and "note_index" in sc and "midi" in sc:
            allowedSpurious.add((int(sc["note_index"]), int(sc["midi"])))
    return allowedSpurious


def _isDeletableSpurious(
    dp: DeleteNotePatch,
    allowedSpurious: set[tuple[int, int]],
    notes: list[NoteEvent],
    origNoteCount: int,
) -> bool:
    if (dp.noteIndex, dp.midiPitch) not in allowedSpurious:
        return False
    if not (0 <= dp.noteIndex < origNoteCount):
        return False
    target = notes[dp.noteIndex]
    if target.midiPitch != dp.midiPitch or target.instrumentId != dp.instrumentId:
        return False
    return target.confidence < 0.85 and (target.rawVelocity or target.velocity) < 64


def _applySpuriousDeletions(
    notes: list[NoteEvent],
    origNoteCount: int,
    deleteSpuriousNotes: list[DeleteNotePatch],
    eigenAnomalies: dict[str, Any] | None,
    report: RefinerApplyReport,
) -> list[NoteEvent]:
    """Apply surgical eigen-verified spurious ghost deletions strictly from deficit allowlist."""
    if not deleteSpuriousNotes:
        return notes
    allowedSpurious = _extractAllowedSpurious(eigenAnomalies)
    indicesToDelete: set[int] = set()
    for dp in deleteSpuriousNotes:
        if _isDeletableSpurious(dp, allowedSpurious, notes, origNoteCount):
            indicesToDelete.add(dp.noteIndex)
        else:
            report.rejectedPatches += 1
    if not indicesToDelete:
        return notes
    report.spuriousNotesDeleted = len(indicesToDelete)
    return [n for idxN, n in enumerate(notes) if idxN not in indicesToDelete]


def _applyExpressions(
    expressions: list[ExpressionEvent],
    instMap: dict[str, InstrumentSpec],
    expPatches: list[ExpressionTextPatch],
    report: RefinerApplyReport,
) -> None:
    """Attach musical expression markings with strict anti-spam dedup guard."""
    usedMeasures: set[int] = {e.measureNumber for e in expressions}
    lastBarByTxt: dict[str, int] = {}
    for e in sorted(expressions, key=lambda x: x.measureNumber):
        lastBarByTxt[e.text.strip().lower()] = e.measureNumber

    for exp in sorted(expPatches, key=lambda x: x.measureNumber):
        target = exp.instrumentId
        if target != "all" and target not in instMap:
            report.rejectedPatches += 1
            continue
        cleanTxt = exp.text.strip()
        if not cleanTxt:
            continue
        txtKey = cleanTxt.lower()
        if exp.measureNumber in usedMeasures:
            report.rejectedPatches += 1
            continue
        if txtKey in lastBarByTxt and abs(exp.measureNumber - lastBarByTxt[txtKey]) < 8:
            report.rejectedPatches += 1
            continue
        expressions.append(
            ExpressionEvent(
                instrumentId=target,
                measureNumber=exp.measureNumber,
                text=cleanTxt,
            )
        )
        usedMeasures.add(exp.measureNumber)
        lastBarByTxt[txtKey] = exp.measureNumber
        report.expressionsAdded += 1


def applySymbolicPatches(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    patchSet: SymbolicPatchSet,
    flaggedBars: list[ResidualBar] | None = None,
    songDna: SongDNAProfile | None = None,
    eigenAnomalies: dict[str, Any] | None = None,
) -> tuple[CandidateNoteGraph, RefinerApplyReport]:
    """
    Deterministically validate and apply BYOK symbolic patches to `graph`:
      - Range fixes must land strictly within the instrument's [midi_min, midi_max] and are
        blocked by the DNA guardrail if attempting to overwrite an already-playable pitch inside
        a DNA-protected chromatic/extended-harmony bar.
      - Inpainted notes must fall inside a flagged bar window, use a valid preset instrument
        and playable pitch, and avoid duplicating existing simultaneous identical pitches.
      - Expressions attach cleanly as MusicXML direction words.
    """
    from engine.refiner.Prompts import RefinerApplyReport

    instMap = {i.id: i for i in preset.instruments}
    notes = [n.model_copy() for n in graph.notes]
    expressions = [e.model_copy() for e in graph.expressions]
    report = RefinerApplyReport()

    bars = flaggedBars if flaggedBars is not None else [b for b in graph.residualBars if b.flagged]
    flaggedByMeasure = {b.measureNumber: b for b in bars}

    _applyRangeFixes(graph, notes, instMap, patchSet.rangeFixes, songDna, eigenAnomalies, report)
    _applyPairedSwapFixes(notes, instMap, patchSet.pairedSwapFixes, eigenAnomalies, report)
    _applyInpaintedNotes(
        graph, notes, instMap, flaggedByMeasure, patchSet.inpaintedNotes, eigenAnomalies, report
    )
    notes = _applySpuriousDeletions(
        notes, len(graph.notes), patchSet.deleteSpuriousNotes, eigenAnomalies, report
    )
    _applyExpressions(expressions, instMap, patchSet.expressions, report)

    notes.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))
    counts: dict[str, int] = {i.id: 0 for i in preset.instruments}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1

    updated = graph.model_copy(
        update={
            "notes": notes,
            "notesPerInstrument": counts,
            "expressions": expressions,
        }
    )
    return updated, report
