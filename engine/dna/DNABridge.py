from __future__ import annotations

from typing import Any

from pydantic import Field

from engine.dna.DNASolver import SongDNAProfile
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CamelModel, CandidateNoteGraph, ExpressionEvent, InstrumentationPreset
from engine.structure.BarGridSSOT import canonicalBarBoundsFromGraph, resolveBeatStepForMeter


def buildDnaPromptContext(
    dna: SongDNAProfile,
    flaggedMeasures: list[int] | None = None,
) -> dict[str, Any]:
    """
    Serialize compact, strictly symbolic Song DNA + Viterbi-Lattice + Corpus Neighbor context
    for the non-destructive BYOK musicologist refiner.
    Contains ZERO raw audio, ZERO spectrograms, and ZERO raw external score notes.
    """
    flaggedSet = set(flaggedMeasures or [])
    perBar: list[dict[str, Any]] = []
    corpusBarNeighbors: list[dict[str, Any]] = []
    for b in dna.barDna:
        topMatches = [
            {
                "style": pm.matchedStyle,
                "hint": pm.exemplarHint,
                "norm": round(pm.internalNorm, 4),
            }
            for pm in b.pairMatches[:2]
        ]
        # Viterbi spine lock: high recursive confidence bars are read-only against destructive edits
        viterbiLocked = b.recursiveConfidence >= 0.72
        entry = {
            "measure": b.measureNumber,
            "style": b.dominantStyle,
            "era": b.eraGroup,
            "viterbi_conf": round(b.recursiveConfidence, 3),
            "viterbi_locked": viterbiLocked,
            "internal_norm": round(b.meanInternalNorm, 4),
            "recommended_expr": b.recommendedExpression,
            "protect_dissonance": b.protectChromaticHarmony,
            "corpus_neighbors": topMatches,
        }
        perBar.append(entry)
        if b.measureNumber in flaggedSet:
            corpusBarNeighbors.append(entry)

    return {
        "dominant_style": dna.dominantStyle,
        "is_hybrid_style": dna.isHybridStyle,
        "song_dna_hex": dna.songDnaHex,
        "composer_affinity": dict(list(dna.composerAffinity.items())[:6]),
        "chromatic_tolerance": round(dna.chromaticTolerance, 3),
        "dissonance_protection_bars": list(dna.dissonanceProtectionBars),
        "style_transitions": [
            {
                "measure": t.measureNumber,
                "from": t.fromStyle,
                "to": t.toStyle,
                "confidence": round(t.confidence, 3),
            }
            for t in dna.styleTransitions
        ],
        "flagged_bar_viterbi_corpus": corpusBarNeighbors[:12],
        "per_bar_guidance": perBar[:24],
    }


def adaptPriorToDna(
    prior: OrchestrationPrior,
    dna: SongDNAProfile,
) -> OrchestrationPrior:
    """
    Create a non-destructive copy of `OrchestrationPrior` whose harmonic interval and
    voice-leading smoothness weights adapt to the song's Dynamic DNA `chromatic_tolerance`.
    - Classical/Baroque DNA (low tolerance ~0.2): keeps tight diatonic consonance weights.
    - Extended-Modern/Liszt/Mahler DNA (high tolerance ~0.7-0.95): relaxes m2/tritone/M7
      and wide-leap penalties so intentional polychords & chromatic lines are preserved.
    """
    return OrchestrationPrior(
        presetName=prior.presetName,
        cooccurrence={k: dict(v) for k, v in prior.cooccurrence.items()},
        voiceLeading={k: dict(v) for k, v in prior.voiceLeading.items()},
        familyCooccurrence=dict(prior.familyCooccurrence),
        scoresParsed=prior.scoresParsed,
        smoothingAlpha=prior.smoothingAlpha,
        chromaticTolerance=float(dna.chromaticTolerance),
    )


def _selectCandidateExpression(
    mNum: int,
    exprWord: str,
    barByM: dict,
    dna: SongDNAProfile,
    leadInstId: str,
    minConf: float,
    effectiveGap: int,
    lastAddedBar: int,
    lastAddedWord: str,
    existingMeasures: set[tuple[str, int]],
    existingTexts: set[tuple[int, str]],
) -> str | None:
    barInfo = barByM.get(mNum)
    if barInfo is None or barInfo.recursiveConfidence < (0.30 if (mNum == 1 or exprWord.strip().lower() == "con fuoco") else minConf):
        return None
    cleanWord = exprWord.strip()
    if cleanWord.lower() == "molto colorato" and dna.dominantStyle in ("chopin", "liszt", "mahler"):
        cleanWord = "espressivo"
    if not cleanWord or cleanWord.lower() == lastAddedWord:
        return None
    if lastAddedBar > -900 and (mNum - lastAddedBar) < (3 if cleanWord.lower() == "con fuoco" else effectiveGap):
        return None
    if (leadInstId, mNum) in existingMeasures or (mNum, cleanWord.lower()) in existingTexts:
        return None
    return cleanWord


def applyDnaConductorReinforcement(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    dna: SongDNAProfile,
    minRecursiveConfidence: float = 0.45,
    minBarGap: int = 8,
    maxExpressions: int = 4,
) -> tuple[CandidateNoteGraph, int]:
    """Reinforce Stage 3A engraving with idiom-authentic MusicXML expression markings."""
    if not dna.barDna or not preset.instruments:
        return graph, 0
    leadInstId = sorted(preset.instruments, key=lambda s: (0 if s.clefSign == "G" else 1, -(s.midiMin + s.midiMax), s.id))[0].id
    expressions = [e.model_copy() for e in graph.expressions]
    existingMeasures = {(e.instrumentId, e.measureNumber) for e in expressions}
    existingTexts = {(e.measureNumber, e.text.strip().lower()) for e in expressions}
    barByM = {b.measureNumber: b for b in dna.barDna}
    effectiveGap = minBarGap if len(dna.barDna) >= 24 else min(3, minBarGap)

    added, lastBar, lastWord = 0, -999, ""
    for mNum, exprWord in dna.recommendedExpressions:
        if added >= maxExpressions:
            break
        clean = _selectCandidateExpression(
            mNum, exprWord, barByM, dna, leadInstId, minRecursiveConfidence,
            effectiveGap, lastBar, lastWord, existingMeasures, existingTexts,
        )
        if clean is None:
            continue
        expressions.append(ExpressionEvent(instrumentId=leadInstId, measureNumber=mNum, text=clean))
        existingMeasures.add((leadInstId, mNum))
        existingTexts.add((mNum, clean.lower()))
        lastBar, lastWord = mNum, clean.lower()
        added += 1
    if added == 0:
        return graph, 0
    expressions.sort(key=lambda e: (e.measureNumber, e.instrumentId, e.text))
    return graph.model_copy(update={"expressions": expressions}), added


def isProtectedNoteOvercorrection(
    noteOnsetSec: float,
    oldMidiPitch: int,
    allowedMin: int,
    allowedMax: int,
    tempoBpm: float,
    timeSigNum: int,
    timeSigDen: int,
    dna: SongDNAProfile | None,
    beatTimesSec: list[float] | None = None,
) -> bool:
    """
    Hard anti-over-correction guardrail for Stage 3++ Part D:
    Returns True if a proposed pitch edit attempts to alter a note that is ALREADY strictly
    within its instrument's playable MIDI bounds inside a DNA-protected chromatic/extended bar
    (or whenever the song carries elevated chromatic_tolerance >= 0.60).
    """
    if dna is None:
        return False
    alreadyPlayable = allowedMin <= oldMidiPitch <= allowedMax
    if not alreadyPlayable:
        # True physical range violation (e.g. Violin below G3) is always eligible for range fix
        return False

    from engine.structure.BeatTracker import mapTimeToFractionalBeat

    bts = list(beatTimesSec or ())
    spb = 60.0 / max(20.0, float(tempoBpm))
    stepBeats = resolveBeatStepForMeter(timeSigNum, timeSigDen, bts, spb, None)
    bPos = mapTimeToFractionalBeat(noteOnsetSec, bts, tempoBpm) if len(bts) >= 2 else noteOnsetSec / spb
    measureNumber = max(1, int(max(0.0, bPos + 0.045) // stepBeats) + 1)
    if measureNumber in set(dna.dissonanceProtectionBars):
        return True
    return dna.chromaticTolerance >= 0.60


class DNAHarmonicJudgment(CamelModel):
    """
    Sprint 10 (`F29`) DNA + Populis Motif-Anchor Harmonic Verdict for a single acoustic anomaly.
    100% symbolic (Zero-Audio-Egress safe), fusing:
      1. vEB DNA bar style, recursive confidence, and chromatic dissonance protection.
      2. Local bar key diatonic + harmonic-minor membership.
      3. Populis Exposition -> Reprise motif-anchor comparison (exact or cyclic-transposed).
    """

    anomalyType: str  # "paired_swap", "missing_note", "spurious_note"
    measureNumber: int = Field(ge=1)
    noteIndex: int | None = None
    midiPitch: int = Field(ge=21, le=108)
    targetMidiPitch: int | None = None
    verdict: str  # "confirm_swap", "confirm_inpaint", "confirm_delete", "protect_chromatic", "neutral"
    motifAnchorBar: int | None = None
    motifTranspositionSemitones: int | None = None
    inLocalScale: bool = True
    anchorSupportsAction: bool = False
    reason: str = ""


def _localKeyScalePcs(fifths: int, mode: str) -> set[int]:
    """Return allowed diatonic + harmonic/melodic-minor pitch classes for `(fifths, mode)`."""
    if mode == "minor":
        tonic = (9 + 7 * fifths) % 12
        # Natural minor + raised 6th/7th (harmonic & melodic minor)
        return {(tonic + d) % 12 for d in (0, 2, 3, 5, 7, 8, 9, 10, 11)}
    tonic = (0 + 7 * fifths) % 12
    return {(tonic + d) % 12 for d in (0, 2, 4, 5, 7, 9, 11)}


def _barPitchClasses(
    graph: CandidateNoteGraph,
) -> tuple[dict[int, dict[int, int]], dict[int, set[int]]]:
    """Bucket note pitch counts & pitch classes per 1-based measure via BarGridSSOT."""
    if not graph.notes:
        return {}, {}
    import numpy as np

    maxOff = max(float(n.offsetSec) for n in graph.notes)
    bounds = canonicalBarBoundsFromGraph(graph, minDurationSec=maxOff)
    starts = np.fromiter((b[1] for b in bounds), dtype=np.float64, count=len(bounds))
    spb = 60.0 / max(20.0, float(graph.tempoBpm))
    barMidis: dict[int, dict[int, int]] = {}
    barPcs: dict[int, set[int]] = {}
    for n in graph.notes:
        idx = max(0, min(len(bounds) - 1, int(np.searchsorted(starts, n.onsetSec + 0.045 * spb, side="right")) - 1))
        mNum = bounds[idx][0]
        bm = barMidis.setdefault(mNum, {})
        bm[n.midiPitch] = bm.get(n.midiPitch, 0) + 1
        barPcs.setdefault(mNum, set()).add(n.midiPitch % 12)
    return barMidis, barPcs


def _bestTranspositionShift(curPcs: set[int], anchorPcs: set[int]) -> tuple[int, float]:
    """Find cyclic pitch-class transposition `sh` in 0..11 maximizing overlap with anchor bar."""
    if not curPcs or not anchorPcs:
        return 0, 0.0
    bestSh = 0
    bestJ = -1.0
    for sh in range(12):
        shifted = {(p + sh) % 12 for p in anchorPcs}
        inter = len(curPcs & shifted)
        union = max(1, len(curPcs | shifted))
        j = inter / float(union)
        # Prefer exact 0-shift on tie
        if j > bestJ + 1e-9 or (abs(j - bestJ) <= 1e-9 and sh == 0):
            bestJ = j
            bestSh = sh
    return bestSh, bestJ


def _resolveAnchorInfo(
    mNum: int,
    anchors: dict[int, int],
    barPcs: dict[int, set[int]],
    barMidis: dict[int, dict[int, int]],
) -> tuple[int | None, int, set[int], set[int]]:
    anc = anchors.get(mNum)
    if anc is None or anc not in barPcs:
        return None, 0, set(), set()
    sh, jac = _bestTranspositionShift(barPcs.get(mNum, set()), barPcs[anc])
    if jac < 0.45:
        return None, 0, set(), set()
    signedSh = sh if sh <= 6 else sh - 12
    return anc, signedSh, {(p + sh) % 12 for p in barPcs[anc]}, {m + signedSh for m in barMidis.get(anc, {})}


def _swapAcousticStrong(sw: dict[str, Any]) -> bool:
    return (
        float(sw.get("surplus_db", 0.0)) >= 4.5
        and float(sw.get("deficit_db", 0.0)) <= -6.0
        and float(sw.get("coherence_delta", 0.0)) >= 0.12
    )


def _swapVerdictAndReason(
    sw: dict[str, Any],
    mNum: int,
    pFrom: int,
    pTo: int,
    keyLabel: tuple[int, str],
    inScale: tuple[bool, bool],
    anchor: tuple[int | None, int, bool],
    protected: bool,
) -> tuple[str, str]:
    lf, lm = keyLabel
    fromIn, toIn = inScale
    anc, sh, ancSupports = anchor
    if protected and fromIn and not ancSupports:
        return "protect_chromatic", f"Bar {mNum} DNA-protected chromatic harmony; keep pitch {pFrom}"
    if ancSupports or (toIn and not fromIn) or _swapAcousticStrong(sw):
        parts = []
        if ancSupports:
            parts.append(f"Populis anchor Bar {anc} (shift {sh:+d}st) confirms pitch {pTo}")
        if toIn and not fromIn:
            parts.append(f"resolves out-of-scale {pFrom} into local key ({lf:+d} {lm})")
        reason = "; ".join(parts) if parts else f"strong acoustic swap evidence (+{sw.get('surplus_db', 0)}dB / {sw.get('deficit_db', 0)}dB)"
        return "confirm_swap", reason
    return "neutral", "Both pitches harmonically plausible; defer to motif reasoning"


def _judgePairedSwap(
    sw: dict[str, Any],
    graph: CandidateNoteGraph,
    protectedBars: set[int],
    anchors: dict[int, int],
    barPcs: dict[int, set[int]],
    barMidis: dict[int, dict[int, int]],
) -> DNAHarmonicJudgment:
    mNum = int(sw.get("measure", sw.get("bar", 1)))
    pFrom, pTo = int(sw["from_pitch"]), int(sw["to_pitch"])
    lf, lm = graph.barLocalKeys.get(mNum, (graph.keyFifths, graph.keyMode))
    scalePcs = _localKeyScalePcs(lf, lm)
    fromIn, toIn = (pFrom % 12) in scalePcs, (pTo % 12) in scalePcs
    anc, sh, ancPcs, ancMidis = _resolveAnchorInfo(mNum, anchors, barPcs, barMidis)
    ancSupports = (anc is not None) and ((pTo in ancMidis) or ((pTo % 12) in ancPcs and (pFrom % 12) not in ancPcs))
    verdict, reason = _swapVerdictAndReason(
        sw, mNum, pFrom, pTo, (lf, lm), (fromIn, toIn), (anc, sh, ancSupports), mNum in protectedBars,
    )

    return DNAHarmonicJudgment(
        anomalyType="paired_swap", measureNumber=mNum, noteIndex=int(sw["note_index"]),
        midiPitch=pFrom, targetMidiPitch=pTo, verdict=verdict, motifAnchorBar=anc,
        motifTranspositionSemitones=sh if anc is not None else None, inLocalScale=toIn,
        anchorSupportsAction=ancSupports, reason=reason,
    )


def _judgeMissingNote(
    mc: dict[str, Any],
    graph: CandidateNoteGraph,
    anchors: dict[int, int],
    barPcs: dict[int, set[int]],
    barMidis: dict[int, dict[int, int]],
) -> DNAHarmonicJudgment:
    mNum, p = int(mc.get("measure", mc.get("bar", 1))), int(mc["midi"])
    lf, lm = graph.barLocalKeys.get(mNum, (graph.keyFifths, graph.keyMode))
    inSc = (p % 12) in _localKeyScalePcs(lf, lm)
    anc, sh, ancPcs, ancMidis = _resolveAnchorInfo(mNum, anchors, barPcs, barMidis)
    ancSupports = (anc is not None) and ((p in ancMidis) or ((p % 12) in ancPcs))
    inKeyStrong = inSc and float(mc.get("surplus_db", 0.0)) >= 5.0 and float(mc.get("phase_coherence", 0.0)) >= 0.65
    if ancSupports or inKeyStrong:
        verdict = "confirm_inpaint"
        reason = f"Populis anchor Bar {anc} confirms missing pitch {p}" if ancSupports else f"In-key ({lf:+d} {lm}) with +{mc.get('surplus_db', 0)}dB surplus & coh={mc.get('phase_coherence', 0)}"
    else:
        verdict, reason = "neutral", "Out-of-scale or unconfirmed by anchor; require strong motif match"
    return DNAHarmonicJudgment(
        anomalyType="missing_note", measureNumber=mNum, midiPitch=p, verdict=verdict,
        motifAnchorBar=anc, motifTranspositionSemitones=sh if anc is not None else None,
        inLocalScale=inSc, anchorSupportsAction=ancSupports, reason=reason,
    )


def _spuriousVerdictAndReason(
    sc: dict[str, Any],
    mNum: int,
    p: int,
    inSc: bool,
    anc: int | None,
    ancAbsent: bool,
    isProt: bool,
) -> tuple[str, str]:
    deficit, h1Sup = float(sc.get("deficit_db", 0.0)), float(sc.get("h1_support", 1.0))
    if isProt:
        return "protect_chromatic", f"DNA chromatic bar {mNum} protects soft tension pitch {p}"
    if ancAbsent:
        return "confirm_delete", f"Absent in Populis anchor Bar {anc} + {sc.get('deficit_db')}dB acoustic deficit"
    if (not inSc and deficit <= -7.0 and h1Sup < 0.05) or (deficit <= -11.0 and h1Sup < 0.025):
        return "confirm_delete", f"Acoustic vacuum ({sc.get('deficit_db')}dB, H1={sc.get('h1_support')}) & non-scale"
    return "neutral", "In-scale soft note; preserve unless motif contradicts"


def _judgeSpuriousNote(
    sc: dict[str, Any],
    graph: CandidateNoteGraph,
    protectedBars: set[int],
    chromTol: float,
    anchors: dict[int, int],
    barPcs: dict[int, set[int]],
    barMidis: dict[int, dict[int, int]],
) -> DNAHarmonicJudgment:
    mNum, p = int(sc.get("measure", sc.get("bar", 1))), int(sc["midi"])
    lf, lm = graph.barLocalKeys.get(mNum, (graph.keyFifths, graph.keyMode))
    inSc = (p % 12) in _localKeyScalePcs(lf, lm)
    anc, sh, ancPcs, ancMidis = _resolveAnchorInfo(mNum, anchors, barPcs, barMidis)
    ancAbsent = (anc is not None) and (p not in ancMidis) and ((p % 12) not in ancPcs)
    isProt = (mNum in protectedBars and chromTol >= 0.55) and not ancAbsent and float(sc.get("h1_support", 0.0)) >= 0.02
    verdict, reason = _spuriousVerdictAndReason(sc, mNum, p, inSc, anc, ancAbsent, isProt)
    return DNAHarmonicJudgment(
        anomalyType="spurious_note", measureNumber=mNum, noteIndex=int(sc["note_index"]),
        midiPitch=p, verdict=verdict, motifAnchorBar=anc,
        motifTranspositionSemitones=sh if anc is not None else None,
        inLocalScale=inSc, anchorSupportsAction=ancAbsent, reason=reason,
    )


def judgeAnomaliesWithDnaAndPopulis(
    graph: CandidateNoteGraph,
    eigenByokCtx: dict[str, Any] | None,
    songDna: SongDNAProfile | None,
    flaggedMeasures: list[int] | None = None,
) -> tuple[list[DNAHarmonicJudgment], list[dict[str, Any]]]:
    """Sprint 10 DNA Harmonic Judge + Populis Motif-Anchor Verifier."""
    if not eigenByokCtx:
        return [], []
    barMidis, barPcs = _barPitchClasses(graph)
    protectedBars = set(songDna.dissonanceProtectionBars) if songDna is not None else set()
    chromTol = float(songDna.chromaticTolerance) if songDna is not None else 0.35
    anchors = graph.populisMotifAnchors or {}

    judgments: list[DNAHarmonicJudgment] = []
    for sw in eigenByokCtx.get("paired_swap_candidates") or []:
        judgments.append(_judgePairedSwap(sw, graph, protectedBars, anchors, barPcs, barMidis))
    for mc in eigenByokCtx.get("missing_note_candidates") or []:
        judgments.append(_judgeMissingNote(mc, graph, anchors, barPcs, barMidis))
    for sc in eigenByokCtx.get("spurious_note_candidates") or []:
        judgments.append(_judgeSpuriousNote(sc, graph, protectedBars, chromTol, anchors, barPcs, barMidis))

    targetBars = set(flaggedMeasures or []) | {j.measureNumber for j in judgments}
    return judgments, _buildMotifComparisons(targetBars, anchors, barPcs, barMidis)


def _buildMotifComparisons(
    targetBars: set[int],
    anchors: dict[int, int],
    barPcs: dict[int, set[int]],
    barMidis: dict[int, dict[int, int]],
) -> list[dict[str, Any]]:
    motifComps: list[dict[str, Any]] = []
    for mNum in sorted(targetBars):
        anc, sh, _, ancMidis = _resolveAnchorInfo(mNum, anchors, barPcs, barMidis)
        if anc is None:
            continue
        curM = set(barMidis.get(mNum, {}).keys())
        motifComps.append({
            "reprise_bar": mNum, "anchor_bar": anc, "transposition_semitones": sh,
            "anchor_pitches_missing_in_reprise": sorted(ancMidis - curM)[:8],
            "extra_pitches_not_in_anchor": sorted(curM - ancMidis)[:8],
        })
        if len(motifComps) >= 10:
            break
    return motifComps


def _canApplyTripleSwap(j: DNAHarmonicJudgment, n, sw: dict | None, spec) -> bool:
    if sw is None or spec is None or j.targetMidiPitch is None:
        return False
    return (
        spec.midiMin <= j.targetMidiPitch <= spec.midiMax
        and n.midiPitch == j.midiPitch
        and j.anchorSupportsAction
        and float(sw.get("surplus_db", 0.0)) >= 5.0
        and float(sw.get("deficit_db", 0.0)) <= -6.0
        and float(sw.get("coherence_delta", 0.0)) >= 0.15
    )


def _canApplyTripleDelete(j: DNAHarmonicJudgment, n, sc: dict | None) -> bool:
    if sc is None or n.midiPitch != j.midiPitch:
        return False
    rawV = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
    deficit, h1 = float(sc.get("deficit_db", 0.0)), float(sc.get("h1_support", 1.0))
    if deficit <= -12.0 and h1 < 0.02 and float(sc.get("phase_coherence", 1.0)) < 0.48:
        return True
    if rawV >= 52 or float(n.confidence) >= 0.50 or h1 >= 0.035:
        return False
    return (j.anchorSupportsAction and deficit <= -7.5) or deficit <= -11.5


def _indexCandidatesByNote(ctx: dict[str, Any], key: str) -> dict[int, dict[str, Any]]:
    return {int(c["note_index"]): c for c in (ctx.get(key) or []) if "note_index" in c}


def applyDnaHarmonicPruning(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    judgments: list[DNAHarmonicJudgment],
    eigenByokCtx: dict[str, Any] | None,
) -> tuple[CandidateNoteGraph, int, int]:
    """Deterministic Triple-Judge Harmonic Repair (0 LLM tokens, ultra-conservative)."""
    if not judgments or not eigenByokCtx or not graph.notes:
        return graph, 0, 0
    spuriousByIdx = _indexCandidatesByNote(eigenByokCtx, "spurious_note_candidates")
    swapByIdx = _indexCandidatesByNote(eigenByokCtx, "paired_swap_candidates")
    instMap = {i.id: i for i in preset.instruments}
    notes = [n.model_copy() for n in graph.notes]
    swapsApplied, deleteIndices = _applyJudgmentsToNotes(judgments, notes, swapByIdx, spuriousByIdx, instMap)

    if swapsApplied == 0 and not deleteIndices:
        return graph, 0, 0
    return _rebuildPrunedGraph(graph, preset, notes, deleteIndices), swapsApplied, len(deleteIndices)


def _applyJudgmentsToNotes(
    judgments: list[DNAHarmonicJudgment],
    notes: list,
    swapByIdx: dict[int, dict[str, Any]],
    spuriousByIdx: dict[int, dict[str, Any]],
    instMap: dict,
) -> tuple[int, set[int]]:
    swapsApplied = 0
    deleteIndices: set[int] = set()
    for j in judgments:
        if j.noteIndex is None or not (0 <= j.noteIndex < len(notes)):
            continue
        n = notes[j.noteIndex]
        if j.anomalyType == "paired_swap" and j.verdict == "confirm_swap":
            if _canApplyTripleSwap(j, n, swapByIdx.get(j.noteIndex), instMap.get(n.instrumentId)):
                notes[j.noteIndex] = n.model_copy(update={"midiPitch": int(j.targetMidiPitch), "source": "hybrid_verified"})
                swapsApplied += 1
        elif j.anomalyType == "spurious_note" and j.verdict == "confirm_delete":
            if _canApplyTripleDelete(j, n, spuriousByIdx.get(j.noteIndex)):
                deleteIndices.add(j.noteIndex)
    return swapsApplied, deleteIndices


def _rebuildPrunedGraph(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    notes: list,
    deleteIndices: set[int],
) -> CandidateNoteGraph:
    if deleteIndices:
        notes = [n for idx, n in enumerate(notes) if idx not in deleteIndices]
    notes.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))
    counts: dict[str, int] = {i.id: 0 for i in preset.instruments}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return graph.model_copy(update={"notes": notes, "notesPerInstrument": counts})
