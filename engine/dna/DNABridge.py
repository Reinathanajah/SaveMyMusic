from __future__ import annotations

import math
from typing import Any

from pydantic import Field

from engine.dna.DNASolver import SongDNAProfile
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CamelModel, CandidateNoteGraph, ExpressionEvent, InstrumentationPreset
from engine.SchemaBase import SoftDnaSummary
from engine.structure.BarGridSSOT import buildCanonicalBarWindows, canonicalBarBoundsFromGraph


def buildDnaPromptContext(
    dna: SongDNAProfile,
    flaggedMeasures: list[int] | None = None,
) -> dict[str, Any]:
    """Serialize compact, strictly symbolic Song DNA + Viterbi-Lattice + Corpus Neighbor context for BYOK."""
    flaggedSet = set(flaggedMeasures or [])
    perBar: list[dict[str, Any]] = []
    corpusBarNeighbors: list[dict[str, Any]] = []
    for b in dna.barDna:
        topMatches = [
            {"style": pm.matchedStyle, "hint": pm.exemplarHint, "norm": round(pm.internalNorm, 4)}
            for pm in b.pairMatches[:2]
        ]
        entry = {
            "measure": b.measureNumber,
            "style": b.dominantStyle,
            "era": b.eraGroup,
            "viterbi_conf": round(b.recursiveConfidence, 3),
            "viterbi_locked": b.recursiveConfidence >= 0.72,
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
        "alpha_bar": round(float(getattr(dna, "alphaBar", 1.0)), 4),
        "chromatic_tolerance": round(effectiveChromaticTolerance(dna), 3),
        "dissonance_protection_bars": list(dna.dissonanceProtectionBars),
        "style_transitions": [
            {"measure": t.measureNumber, "from": t.fromStyle, "to": t.toStyle, "confidence": round(t.confidence, 3)}
            for t in dna.styleTransitions
        ],
        "flagged_bar_viterbi_corpus": corpusBarNeighbors[:12],
        "per_bar_guidance": perBar[:24],
    }


def effectiveChromaticTolerance(dna: SongDNAProfile | SoftDnaSummary) -> float:
    effAlpha = math.tanh(float(min(1.0, max(0.0, getattr(dna, "alphaBar", 1.0)))) / 0.15)
    return round(float(min(1.0, max(0.0, 0.35 + effAlpha * (float(dna.chromaticTolerance) - 0.35)))), 4)


def chromaticProtectionScore(dna: SongDNAProfile | SoftDnaSummary | None, measureNumber: int) -> float:
    if dna is None:
        return 0.0
    if measureNumber in set(getattr(dna, "dissonanceProtectionBars", ())):
        return 1.0
    return effectiveChromaticTolerance(dna)


def adaptPriorToDna(prior: OrchestrationPrior, dna: SongDNAProfile | SoftDnaSummary) -> OrchestrationPrior:
    """Create a non-destructive copy of `OrchestrationPrior` adapted to the song's `chromaticTolerance`."""
    return OrchestrationPrior(
        presetName=prior.presetName,
        cooccurrence={k: dict(v) for k, v in prior.cooccurrence.items()},
        voiceLeading={k: dict(v) for k, v in prior.voiceLeading.items()},
        familyCooccurrence=dict(prior.familyCooccurrence),
        scoresParsed=prior.scoresParsed,
        smoothingAlpha=prior.smoothingAlpha,
        chromaticTolerance=effectiveChromaticTolerance(dna),
    )


def _selectCandidateExpression(
    mNum: int, exprWord: str, barByM: dict, dna: SongDNAProfile, leadInstId: str,
    minConf: float, effectiveGap: int, lastAddedBar: int, lastAddedWord: str,
    existingMeasures: set[tuple[str, int]], existingTexts: set[tuple[int, str]],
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
    graph: CandidateNoteGraph, preset: InstrumentationPreset, dna: SongDNAProfile,
    minRecursiveConfidence: float = 0.45, minBarGap: int = 8, maxExpressions: int = 4,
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
    noteOnsetSec: float, oldMidiPitch: int, allowedMin: int, allowedMax: int,
    tempoBpm: float, timeSigNum: int, timeSigDen: int, dna: SongDNAProfile | None,
    beatTimesSec: list[float] | None = None, downbeatBeatIndices: list[int] | None = None, leadInSec: float = 0.0,
) -> bool:
    """True if editing an already-playable note in a DNA-protected bar (aligned via BarGridSSOT)."""
    if dna is None or not (allowedMin <= oldMidiPitch <= allowedMax):
        return False
    bts = list(beatTimesSec or ())
    spb = 60.0 / max(20.0, float(tempoBpm))
    durSec = max(float(noteOnsetSec) + 2.0, float(bts[-1]) + spb if bts else 0.0, float(leadInSec) + 2.0)
    windows = buildCanonicalBarWindows(
        beatTimesSec=bts, downbeatBeatIndices=downbeatBeatIndices,
        timeSigNum=int(timeSigNum), timeSigDen=int(timeSigDen),
        tempoBpm=float(tempoBpm), durationSec=durSec, leadInSec=float(leadInSec),
    )
    measureNumber = windows[0].measureNumber
    probeSec = float(noteOnsetSec) + 0.045 * spb
    for w in windows:
        if w.startSec <= probeSec:
            measureNumber = w.measureNumber
        else:
            break
    return measureNumber in set(dna.dissonanceProtectionBars)


class DNAHarmonicJudgment(CamelModel):
    """Sprint 10 (`F29`) DNA + Populis Motif-Anchor Harmonic Verdict for a single acoustic anomaly."""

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
    bestSh, bestJ = 0, -1.0
    for sh in range(12):
        shifted = {(p + sh) % 12 for p in anchorPcs}
        j = len(curPcs & shifted) / float(max(1, len(curPcs | shifted)))
        if j > bestJ + 1e-9 or (abs(j - bestJ) <= 1e-9 and sh == 0):
            bestJ, bestSh = j, sh
    return bestSh, bestJ


def _pickBestOctaveTransposition(sh: int, curMidis: set[int], ancMidis: set[int]) -> int:
    """Choose signed semitone shift `sh + 12*k` maximizing exact MIDI overlap (supports +12 octave & +7 dominant)."""
    defaultSigned = sh if sh <= 6 else sh - 12
    if not curMidis or not ancMidis:
        return defaultSigned
    curMean = sum(curMidis) / float(len(curMidis))
    ancMean = sum(ancMidis) / float(len(ancMidis))
    bestKey: tuple[int, float, int] | None = None
    bestSh = defaultSigned
    for k in (-2, -1, 0, 1, 2):
        cand = sh + 12 * k
        overlap = len({m + cand for m in ancMidis} & curMidis)
        key = (overlap, -abs((ancMean + cand) - curMean), -abs(cand))
        if bestKey is None or key > bestKey:
            bestKey, bestSh = key, cand
    return bestSh


def _resolveAnchorInfo(
    mNum: int, anchors: dict[int, int], barPcs: dict[int, set[int]], barMidis: dict[int, dict[int, int]],
) -> tuple[int | None, int, set[int], set[int]]:
    anc = anchors.get(mNum)
    if anc is None or anc not in barPcs:
        return None, 0, set(), set()
    sh, jac = _bestTranspositionShift(barPcs.get(mNum, set()), barPcs[anc])
    if jac < 0.45:
        return None, 0, set(), set()
    ancSet = set(barMidis.get(anc, {}).keys())
    signedSh = _pickBestOctaveTransposition(sh, set(barMidis.get(mNum, {}).keys()), ancSet)
    return anc, signedSh, {(p + sh) % 12 for p in barPcs[anc]}, {m + signedSh for m in ancSet}


def _swapAcousticStrong(sw: dict[str, Any]) -> bool:
    return (
        float(sw.get("surplus_db", 0.0)) >= 4.5
        and float(sw.get("deficit_db", 0.0)) <= -6.0
        and float(sw.get("coherence_delta", 0.0)) >= 0.12
    )


def _swapVerdictAndReason(
    sw: dict[str, Any], mNum: int, pFrom: int, pTo: int,
    keyLabel: tuple[int, str], inScale: tuple[bool, bool],
    anchor: tuple[int | None, int, bool], protected: bool,
) -> tuple[str, str]:
    lf, lm = keyLabel
    fromIn, toIn = inScale
    anc, sh, ancSupports = anchor
    # Protect genuine chromatic / out-of-scale pitches (`not fromIn`) inside DNA-protected bars
    if protected and (not fromIn) and not ancSupports:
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
    sw: dict[str, Any], graph: CandidateNoteGraph, protectedBars: set[int],
    anchors: dict[int, int], barPcs: dict[int, set[int]], barMidis: dict[int, dict[int, int]],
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


def _anchorMissingSupport(
    anc: int | None, p: int, ancPcs: set[int], ancMidis: set[int], surplusDb: float, coh: float,
) -> tuple[bool, bool]:
    if anc is None:
        return False, False
    if p in ancMidis:
        return True, surplusDb >= 3.0 and coh >= 0.45
    if (p % 12) in ancPcs and surplusDb >= 4.0 and coh >= 0.55:
        return True, True
    return False, False


def _judgeMissingNote(
    mc: dict[str, Any], graph: CandidateNoteGraph, anchors: dict[int, int],
    barPcs: dict[int, set[int]], barMidis: dict[int, dict[int, int]],
) -> DNAHarmonicJudgment:
    mNum, p = int(mc.get("measure", mc.get("bar", 1))), int(mc["midi"])
    lf, lm = graph.barLocalKeys.get(mNum, (graph.keyFifths, graph.keyMode))
    inSc = (p % 12) in _localKeyScalePcs(lf, lm)
    anc, sh, ancPcs, ancMidis = _resolveAnchorInfo(mNum, anchors, barPcs, barMidis)
    surplusDb, coh = float(mc.get("surplus_db", 0.0)), float(mc.get("phase_coherence", 0.0))
    ancSupports, ancStrong = _anchorMissingSupport(anc, p, ancPcs, ancMidis, surplusDb, coh)
    inKeyStrong = inSc and surplusDb >= 5.0 and coh >= 0.65
    if ancStrong or inKeyStrong:
        verdict = "confirm_inpaint"
        reason = (
            f"Populis anchor Bar {anc} confirms missing pitch {p} (+{surplusDb}dB, coh={coh})"
            if ancStrong else f"In-key ({lf:+d} {lm}) with +{surplusDb}dB surplus & coh={coh}"
        )
    else:
        verdict, reason = "neutral", "Unconfirmed by anchor or insufficient acoustic surplus/coherence"
    return DNAHarmonicJudgment(
        anomalyType="missing_note", measureNumber=mNum, midiPitch=p, verdict=verdict,
        motifAnchorBar=anc, motifTranspositionSemitones=sh if anc is not None else None,
        inLocalScale=inSc, anchorSupportsAction=ancSupports, reason=reason,
    )


def _spuriousVerdictAndReason(
    sc: dict[str, Any], mNum: int, p: int, inSc: bool,
    anc: int | None, ancAbsent: bool, isProt: bool,
) -> tuple[str, str]:
    deficit, h1Sup = float(sc.get("deficit_db", 0.0)), float(sc.get("h1_support", 1.0))
    if isProt:
        return "protect_chromatic", f"DNA chromatic bar {mNum} protects soft tension pitch {p}"
    if ancAbsent and deficit <= -6.0 and h1Sup < 0.05:
        return "confirm_delete", f"Absent in Populis anchor Bar {anc} + {deficit}dB acoustic deficit"
    if (not inSc and deficit <= -7.0 and h1Sup < 0.05) or (deficit <= -11.0 and h1Sup < 0.025):
        suffix = " & non-scale" if not inSc else ""
        return "confirm_delete", f"Acoustic vacuum ({deficit}dB, H1={h1Sup}){suffix}"
    return "neutral", "Preserved: insufficient acoustic deficit or in-scale support"


def _judgeSpuriousNote(
    sc: dict[str, Any], graph: CandidateNoteGraph, protectedBars: set[int],
    anchors: dict[int, int], barPcs: dict[int, set[int]], barMidis: dict[int, dict[int, int]],
) -> DNAHarmonicJudgment:
    mNum, p = int(sc.get("measure", sc.get("bar", 1))), int(sc["midi"])
    lf, lm = graph.barLocalKeys.get(mNum, (graph.keyFifths, graph.keyMode))
    inSc = (p % 12) in _localKeyScalePcs(lf, lm)
    anc, sh, ancPcs, ancMidis = _resolveAnchorInfo(mNum, anchors, barPcs, barMidis)
    ancAbsent = (anc is not None) and (p not in ancMidis) and ((p % 12) not in ancPcs)
    isProt = (mNum in protectedBars) and not ancAbsent and float(sc.get("h1_support", 0.0)) >= 0.02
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
    anchors = graph.populisMotifAnchors or {}

    judgments: list[DNAHarmonicJudgment] = []
    for sw in eigenByokCtx.get("paired_swap_candidates") or []:
        judgments.append(_judgePairedSwap(sw, graph, protectedBars, anchors, barPcs, barMidis))
    for mc in eigenByokCtx.get("missing_note_candidates") or []:
        judgments.append(_judgeMissingNote(mc, graph, anchors, barPcs, barMidis))
    for sc in eigenByokCtx.get("spurious_note_candidates") or []:
        judgments.append(_judgeSpuriousNote(sc, graph, protectedBars, anchors, barPcs, barMidis))

    targetBars = set(flaggedMeasures or []) | {j.measureNumber for j in judgments}
    return judgments, _buildMotifComparisons(targetBars, anchors, barPcs, barMidis)


def _buildMotifComparisons(
    targetBars: set[int], anchors: dict[int, int],
    barPcs: dict[int, set[int]], barMidis: dict[int, dict[int, int]],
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


def _isB7LoudVacuumGhost(deficit: float, h1: float, sc: dict[str, Any]) -> bool:
    cohRaw = sc.get("phase_coherence")
    return deficit <= -12.0 and h1 < 0.02 and cohRaw is not None and float(cohRaw) < 0.48


def _canApplyTripleDelete(j: DNAHarmonicJudgment, n, sc: dict | None, isProt: bool = False) -> bool:
    if sc is None or n.midiPitch != j.midiPitch or isProt or j.verdict == "protect_chromatic":
        return False
    rawV = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
    deficit, h1 = float(sc.get("deficit_db", 0.0)), float(sc.get("h1_support", 1.0))
    if _isB7LoudVacuumGhost(deficit, h1, sc):
        return True
    if rawV >= 52 or float(n.confidence) >= 0.50 or h1 >= 0.035:
        return False
    return (j.anchorSupportsAction and deficit <= -7.5) or deficit <= -11.5


def _indexCandidatesByNote(ctx: dict[str, Any], key: str) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for c in ctx.get(key) or []:
        if "note_index" in c:
            idx = int(c["note_index"])
            if idx not in out:
                out[idx] = c
    return out


def _hasSimultaneousUnison(notes: list, skipIdx: int, instId: str, targetPitch: int, onsetSec: float) -> bool:
    return any(
        idx != skipIdx and o.instrumentId == instId and o.midiPitch == targetPitch and abs(o.onsetSec - onsetSec) <= 0.045
        for idx, o in enumerate(notes)
    )


def _applySwapJudgments(
    judgments: list[DNAHarmonicJudgment], notes: list, swapByIdx: dict[int, dict[str, Any]], instMap: dict,
) -> set[int]:
    swappedIndices: set[int] = set()
    for j in judgments:
        if j.anomalyType != "paired_swap" or j.verdict != "confirm_swap":
            continue
        if j.noteIndex is None or not (0 <= j.noteIndex < len(notes)) or j.noteIndex in swappedIndices:
            continue
        n = notes[j.noteIndex]
        if _canApplyTripleSwap(j, n, swapByIdx.get(j.noteIndex), instMap.get(n.instrumentId)):
            tgt = int(j.targetMidiPitch)  # type: ignore[arg-type]
            if not _hasSimultaneousUnison(notes, j.noteIndex, n.instrumentId, tgt, n.onsetSec):
                notes[j.noteIndex] = n.model_copy(update={"midiPitch": tgt, "source": "hybrid_verified"})
                swappedIndices.add(j.noteIndex)
    return swappedIndices


def _applyDeleteJudgments(
    judgments: list[DNAHarmonicJudgment], notes: list, spuriousByIdx: dict[int, dict[str, Any]], swappedIndices: set[int],
) -> set[int]:
    deleteIndices: set[int] = set()
    for j in judgments:
        if j.anomalyType != "spurious_note" or j.verdict != "confirm_delete":
            continue
        if j.noteIndex is None or not (0 <= j.noteIndex < len(notes)) or j.noteIndex in swappedIndices:
            continue
        if _canApplyTripleDelete(j, notes[j.noteIndex], spuriousByIdx.get(j.noteIndex)):
            deleteIndices.add(j.noteIndex)
    return deleteIndices


def applyDnaHarmonicPruning(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    judgments: list[DNAHarmonicJudgment],
    eigenByokCtx: dict[str, Any] | None,
) -> tuple[CandidateNoteGraph, int, int]:
    """Deterministic Triple-Judge Harmonic Repair (0 LLM tokens, ultra-conservative, swap-before-delete)."""
    if not judgments or not eigenByokCtx or not graph.notes:
        return graph, 0, 0
    spuriousByIdx = _indexCandidatesByNote(eigenByokCtx, "spurious_note_candidates")
    swapByIdx = _indexCandidatesByNote(eigenByokCtx, "paired_swap_candidates")
    instMap = {i.id: i for i in preset.instruments}
    notes = [n.model_copy() for n in graph.notes]
    swappedIndices = _applySwapJudgments(judgments, notes, swapByIdx, instMap)
    deleteIndices = _applyDeleteJudgments(judgments, notes, spuriousByIdx, swappedIndices)
    if not swappedIndices and not deleteIndices:
        return graph, 0, 0
    return _rebuildPrunedGraph(graph, preset, notes, deleteIndices), len(swappedIndices), len(deleteIndices)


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
    # Invalidate stale quantizedSlots so downstream stages re-quantize from the repaired notes
    return graph.model_copy(update={"notes": notes, "notesPerInstrument": counts, "quantizedSlots": []})
