from __future__ import annotations

import ast
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np
import pytest

from engine.Config import ConductorConfig, loadPreset
from engine.conductor.ChordClusterSSOT import resolveCanonicalChordClusters, shouldMergeCanonicalPair
from engine.conductor.GridViterbiDP import selectOptimalBeatGridsDp
from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.coupled.DampedBeliefReinforcement import (
    BETA_SUM,
    KM_LAMBDA,
    MAX_BP_ITERS,
)
from engine.coupled.StateTensor import StateTensor
from engine.dna.BarNodeMatrix import (
    BarNodeStructuralGraph,
    buildBarNodeMatrix,
    computeAnchorWeights,
    extractSiblingConflictProbes,
    runTrackABarNodeBeliefPropagation,
)
from engine.dna.BitstringCodec import encodeBitstringU64, encodeMortonU24
from engine.dna.DNABridge import adaptPriorToDna, effectiveChromaticTolerance
from engine.dna.DNASolver import BarDNAResult, SongDNAProfile, summarizeSoftDna
from engine.dna.InstrumentTaxonomy import (
    CANONICAL_INSTRUMENTS,
    TOTAL_PROTOTYPE_BUDGET,
    UNPITCHED_RHYTHMIC_MASK_48,
    ProvenanceRecord,
    compileUniverseV2,
)
from engine.dna.NeuralDnaHeads import (
    DNA_H3_LIPSCHITZ_CAP,
    NeuralDnaHeads,
    extractTranspositionInvariantContour24,
    loadNeuralDnaHeads,
    verifyEmpiricalLipschitzBound,
)
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)
from engine.dna.VEBTree import RootedVebHierarchy, packNodeBlob, unpackNodeBlob
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import (
    BarNodeStructuralPriors,
    CandidateNoteGraph,
    FormMarkerEvent,
    NoteEvent,
    ResidualBar,
)
from engine.spectral.PianoHandSplitter import reassignPianoHandsOnNotes

ROOT = Path(__file__).resolve().parents[1]


def _makeBarNotes(
    barNum: int,
    pitchesRh: list[int],
    pitchesLh: list[int],
    *,
    barDur: float = 2.0,
    subdiv: int = 4,
    velocity: int = 84,
    confidence: float = 0.90,
) -> list[NoteEvent]:
    t0 = (barNum - 1) * barDur
    step = barDur / float(max(1, subdiv))
    out: list[NoteEvent] = []
    for k, p in enumerate(pitchesRh):
        on = round(t0 + (k % subdiv) * step, 4)
        off = round(min(t0 + barDur - 0.01, on + 0.85 * step), 4)
        out.append(
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=int(p),
                onsetSec=on,
                offsetSec=max(on + 0.04, off),
                velocity=velocity,
                confidence=confidence,
            )
        )
    for k, p in enumerate(pitchesLh):
        on = round(t0 + (k % subdiv) * step, 4)
        off = round(min(t0 + barDur - 0.01, on + 0.90 * step), 4)
        out.append(
            NoteEvent(
                instrumentId="piano_lh",
                midiPitch=int(p),
                onsetSec=on,
                offsetSec=max(on + 0.04, off),
                velocity=max(40, velocity - 6),
                confidence=confidence,
            )
        )
    return out


def _make171BarMultiSectionGraph() -> tuple[CandidateNoteGraph, SongDNAProfile]:
    """Build a 171-bar piano score with 2-bar hyper-measures, reprises, and clean vs dirty siblings."""
    barDur = 2.0
    notes: list[NoteEvent] = []
    resBars: list[ResidualBar] = []
    barDnaList: list[BarDNAResult] = []
    motifA1 = ([72, 74, 76, 79], [48, 55, 52, 55])
    motifA2 = ([79, 77, 76, 72], [48, 52, 55, 52])
    motifB1 = ([66, 69, 73, 78, 73, 69], [42, 49, 54, 49])
    motifB2 = ([78, 76, 73, 69, 66, 69], [42, 47, 54, 47])

    for m in range(1, 172):
        if m in (21, 23, 147, 153, 157, 159):
            rh, lh = motifA1
            subdiv = 4
        elif m in (22, 24, 148, 154, 158, 160):
            rh, lh = motifA2
            subdiv = 4
        elif 61 <= m <= 112:
            rh, lh = motifB1 if (m % 2 == 1) else motifB2
            subdiv = 6
        else:
            rh, lh = motifA1 if (m % 2 == 1) else motifA2
            subdiv = 4

        isDirty = m in (24, 154)
        conf = 0.42 if isDirty else (0.96 if m in (22, 148) else 0.85)
        cqtRes = 0.72 if isDirty else (0.08 if m in (22, 148) else 0.22)
        dNorm = 0.68 if isDirty else (0.05 if m in (22, 148) else 0.18)
        notes.extend(_makeBarNotes(m, rh, lh, barDur=barDur, subdiv=subdiv, confidence=conf))
        resBars.append(
            ResidualBar(
                measureNumber=m,
                startSec=(m - 1) * barDur,
                endSec=m * barDur,
                cqtResidual=cqtRes,
                confidence=conf,
                flagged=isDirty,
            )
        )
        barDnaList.append(
            BarDNAResult(
                measureNumber=m,
                dominantStyle="mozart",
                eraGroup="classical",
                localConfidence=0.88,
                recursiveConfidence=0.90,
                meanInternalNorm=dNorm,
                stylePosteriors={"mozart": 0.90, "chopin": 0.10},
                barDnaU64=1,
                softAlpha=0.80,
            )
        )

    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=171.0 * barDur,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        notes=notes,
        residualBars=resBars,
        formMarkers=[
            FormMarkerEvent(measureNumber=61, markerType="double_barline"),
            FormMarkerEvent(measureNumber=113, markerType="double_barline"),
        ],
    )
    dna = SongDNAProfile(
        pieceId="synth_171",
        totalBarsAnalyzed=171,
        dominantStyle="mozart",
        composerAffinity={"mozart": 0.90, "chopin": 0.10},
        barDna=barDnaList,
        alphaBar=0.80,
        chromaticTolerance=0.22,
    )
    return graph, dna


def test_w4b_01_bar_node_matrix_dimensions_zero_padding_veb_and_anchor_election() -> None:
    """[W4B-01] M=171 -> Level-0 256x256 zero-padded >171, Level-1 86x86, Rooted Bar-1 vEB, clean anchor election."""
    preset = loadPreset("solo_piano")
    graph, songDna = _make171BarMultiSectionGraph()
    mat: BarNodeStructuralGraph = buildBarNodeMatrix(graph, preset, songDna=songDna)

    assert mat.totalBars == 171
    assert mat.level0Dim == 256
    assert mat.level1Dim == 86
    assert mat.level0Affinity.shape == (256, 256)
    assert mat.level1Affinity.shape == (86, 86)
    assert np.all(np.isfinite(mat.level0Affinity))
    assert np.all(np.isfinite(mat.level1Affinity))
    assert float(np.max(np.abs(mat.level0Affinity[171:, :]))) == 0.0
    assert float(np.max(np.abs(mat.level0Affinity[:, 171:]))) == 0.0
    assert np.allclose(mat.level0Affinity, mat.level0Affinity.T, atol=1e-6)
    assert np.allclose(mat.level1Affinity, mat.level1Affinity.T, atol=1e-6)

    assert float(mat.level0Affinity[21, 23]) >= 0.72
    assert float(mat.level0Affinity[147, 153]) >= 0.72
    assert float(mat.level1Affinity[10, 11]) >= 0.70
    assert float(mat.level1Affinity[78, 79]) >= 0.70
    assert float(mat.level0Affinity[21, 65]) < float(mat.level0Affinity[21, 23]) - 0.15

    veb = mat.vebTree
    assert isinstance(veb, RootedVebHierarchy)
    assert veb.universeSize == 256
    assert veb.member(1)
    roots = veb.sectionSubRoots()
    assert roots[0] == 1
    assert 61 in roots and 113 in roots
    assert veb.sectionForBar(22) == 1
    assert veb.sectionForBar(75) == 61
    assert veb.sectionForBar(150) == 113
    assert veb.successor(1) is not None and veb.successor(1) <= 61
    assert veb.predecessor(113) is not None and veb.predecessor(113) >= 61
    assert len(mat.repriseBridges) >= 1

    assert mat.anchorWeights[22] > mat.anchorWeights[24]
    assert mat.anchorWeights[148] > mat.anchorWeights[154]
    assert mat.exemplarBarByBar[24] != 24
    assert mat.exemplarBarByBar[154] != 154

    manualW = computeAnchorWeights(
        level0Affinity=mat.level0Affinity,
        totalBars=171,
        equivalenceClasses=mat.equivalenceClasses,
        barDnaNorm={22: 0.05, 24: 0.75},
        barOnsetProb={22: 0.96, 24: 0.35},
        barCqtResidual={22: 0.05, 24: 0.80},
    )
    assert manualW[22] > manualW[24] * 1.5

    node = BarFootprintNode(
        pieceId="veb_compat",
        styleLabel="mozart",
        measureNumber=1,
        instrumentId="piano_rh",
        startSec=0.0,
        endSec=2.0,
        noteCount=4,
        basis1=Basis1MelodicVector(noteDensity=0.4, pitchCenterNorm=0.6),
        basis2=Basis2OrnamentVector(dynamicLevelNorm=0.6),
        basis3=Basis3SoundVector(familyOnehot5=(0.0, 0.0, 0.0, 0.0, 1.0)),
        laplaceShard=LaplaceComplexShard(),
        bitstringU64=encodeBitstringU64(Basis1MelodicVector(), Basis2OrnamentVector(), Basis3SoundVector()),
        mortonU24=encodeMortonU24(Basis1MelodicVector(), Basis2OrnamentVector(), Basis3SoundVector()),
    )
    restored = unpackNodeBlob(packNodeBlob(node), "mozart", 1, 4, node.mortonU24, node.bitstringU64, 4)
    assert np.allclose(restored.planarVector48(), node.planarVector48(), atol=1e-5)


def test_w4b_02_dna_h3_lipschitz_bound_banach_contraction_and_latency(tmp_path: Path) -> None:
    """[W4B-02/03] DNA-H3 spectral-normed GAT satisfies L <= 0.75 < 1, converges <= 3 iters, and runs < 15 ms CPU."""
    preset = loadPreset("solo_piano")
    graph, songDna = _make171BarMultiSectionGraph()

    headsFallback = loadNeuralDnaHeads(modelPath=None)
    assert isinstance(headsFallback, NeuralDnaHeads)
    assert BETA_SUM <= 0.80 + 1e-9
    assert KM_LAMBDA == pytest.approx(0.5, abs=1e-9)
    assert MAX_BP_ITERS <= 3

    badNpz = tmp_path / "corrupt_dna.npz"
    badNpz.write_bytes(b"NOT_A_VALID_NPZ_ARCHIVE")
    with pytest.raises((ValueError, OSError)):
        loadNeuralDnaHeads(modelPath=badNpz)

    headsLive = loadNeuralDnaHeads()
    mat = buildBarNodeMatrix(graph, preset, songDna=songDna, dnaHeads=headsLive)
    lip = verifyEmpiricalLipschitzBound(headsLive, mat.level0Affinity[: mat.totalBars, : mat.totalBars], mat.barEmbeddingsZ)
    assert math.isfinite(lip) and lip <= DNA_H3_LIPSCHITZ_CAP + 1e-6
    assert DNA_H3_LIPSCHITZ_CAP <= 0.75 + 1e-9

    t0 = time.perf_counter()
    priors, probes = runTrackABarNodeBeliefPropagation(
        graph=graph,
        barMatrix=mat,
        songDna=songDna,
        dnaHeads=headsLive,
        nIters=MAX_BP_ITERS,
        dampingLambda=KM_LAMBDA,
    )
    elapsedMs = (time.perf_counter() - t0) * 1000.0
    assert elapsedMs < 15.0, f"Pure-NumPy Domain-3 propagation took {elapsedMs:.2f} ms (limit < 15.0 ms)"
    assert isinstance(priors, BarNodeStructuralPriors)
    assert priors.kmIterations <= 3
    assert priors.maxContractionRatio < 1.0
    assert priors.empiricalLipschitz <= 0.75 + 1e-6
    assert isinstance(probes, list)

    for gMap in priors.gridBiases.values():
        for val in gMap.values():
            assert math.isfinite(val) and (-0.045 - 1e-9 <= val <= 0.045 + 1e-9)
    for hBias in priors.handSymmetryBiases.values():
        assert math.isfinite(hBias) and (-2.5 - 1e-9 <= hBias <= 2.5 + 1e-9)
    for oMap in priors.ornamentBiases.values():
        for val in oMap.values():
            assert math.isfinite(val) and (-0.35 - 1e-9 <= val <= 0.35 + 1e-9)


def test_w4b_03_no_hallucination_variation_guard_and_sibling_probes(tmp_path: Path) -> None:
    """[W4B-03] Performer pitch variation in sibling bar is NEVER overwritten; missing sibling chord emits probe."""
    preset = loadPreset("solo_piano")
    barDur = 2.0
    notes: list[NoteEvent] = []
    # Bar 1: clean exemplar with 3-note RH chord on beat 1 + 8th-note melody + LH accompaniment
    notes.extend([
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=0.45, velocity=92, confidence=0.97),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.0, offsetSec=0.45, velocity=92, confidence=0.97),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.45, velocity=95, confidence=0.97),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.5, offsetSec=0.95, velocity=88, confidence=0.96),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=1.0, offsetSec=1.45, velocity=90, confidence=0.96),
        NoteEvent(instrumentId="piano_rh", midiPitch=79, onsetSec=1.5, offsetSec=1.95, velocity=92, confidence=0.96),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=0.95, velocity=82, confidence=0.96),
        NoteEvent(instrumentId="piano_lh", midiPitch=55, onsetSec=1.0, offsetSec=1.95, velocity=80, confidence=0.96),
    ])
    # Bar 2: deliberate performer pitch variation (G#5=80 instead of G5=79 on beat 4)
    notes.extend([
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=2.0, offsetSec=2.45, velocity=90, confidence=0.92),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=2.0, offsetSec=2.45, velocity=90, confidence=0.92),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=2.0, offsetSec=2.45, velocity=92, confidence=0.92),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=2.5, offsetSec=2.95, velocity=88, confidence=0.92),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=3.0, offsetSec=3.45, velocity=88, confidence=0.92),
        NoteEvent(instrumentId="piano_rh", midiPitch=80, onsetSec=3.5, offsetSec=3.95, velocity=92, confidence=0.92),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=2.0, offsetSec=2.95, velocity=80, confidence=0.92),
        NoteEvent(instrumentId="piano_lh", midiPitch=55, onsetSec=3.0, offsetSec=3.95, velocity=78, confidence=0.92),
    ])
    # Bar 3: dirty sibling missing E4/G4 inner chord tones on beat 1 (only C5=72 survived)
    notes.extend([
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=4.0, offsetSec=4.45, velocity=75, confidence=0.55),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=4.5, offsetSec=4.95, velocity=74, confidence=0.60),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=5.0, offsetSec=5.45, velocity=76, confidence=0.62),
        NoteEvent(instrumentId="piano_rh", midiPitch=79, onsetSec=5.5, offsetSec=5.95, velocity=78, confidence=0.62),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=4.0, offsetSec=4.95, velocity=70, confidence=0.58),
        NoteEvent(instrumentId="piano_lh", midiPitch=55, onsetSec=5.0, offsetSec=5.95, velocity=68, confidence=0.58),
    ])
    # Bar 4: clean repeat identical to Bar 1 so Bar 1/4 anchor strongly
    for n in list(notes[:8]):
        notes.append(n.model_copy(update={"onsetSec": round(n.onsetSec + 6.0, 4), "offsetSec": round(n.offsetSec + 6.0, 4)}))

    origPitches = [n.midiPitch for n in notes]
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=8.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        notes=notes,
        residualBars=[
            ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.06, confidence=0.97),
            ResidualBar(measureNumber=2, startSec=2.0, endSec=4.0, cqtResidual=0.14, confidence=0.92),
            ResidualBar(measureNumber=3, startSec=4.0, endSec=6.0, cqtResidual=0.65, confidence=0.55, flagged=True),
            ResidualBar(measureNumber=4, startSec=6.0, endSec=8.0, cqtResidual=0.07, confidence=0.96),
        ],
    )
    mat = buildBarNodeMatrix(graph, preset)
    with StateTensor.openRun("w4b_probe_test", scratchRoot=tmp_path) as st:
        priors, probes = runTrackABarNodeBeliefPropagation(graph=graph, barMatrix=mat, stateTensor=st)
        assert [n.midiPitch for n in graph.notes] == origPitches
        assert 80 in [n.midiPitch for n in graph.notes if 2.0 <= n.onsetSec < 4.0]
        assert st.dnaSiblingConflictProbes == probes
        assert len(probes) >= 1
        bar3Probes = [p for p in probes if int(p["measureNumber"]) == 3]
        assert len(bar3Probes) >= 1
        assert float(bar3Probes[0]["affinity"]) >= 0.78
        assert int(bar3Probes[0]["exemplarMeasure"]) in (1, 4)
        assert int(bar3Probes[0]["cardinalityDeficit"]) >= 1
        directProbes = extractSiblingConflictProbes(graph, mat)
        assert len(directProbes) == len(probes)
        assert priors.totalBars == 4


def test_w4b_04_strict_ood_neutrality_alpha_below_015() -> None:
    """[W4B-04] alphaBar < 0.15 clamps ALL external style weights byte-identical to 0.0 while keeping internal matrix active."""
    preset = loadPreset("solo_piano")
    graph, _ = _make171BarMultiSectionGraph()
    shortNotes = [n for n in graph.notes if n.onsetSec < 16.0]
    shortGraph = graph.model_copy(update={"durationSec": 16.0, "notes": shortNotes, "residualBars": graph.residualBars[:8]})

    profZero = SongDNAProfile(
        pieceId="ood_zero",
        totalBarsAnalyzed=8,
        dominantStyle="liszt",
        composerAffinity={"liszt": 0.95, "chopin": 0.05},
        alphaBar=0.0,
        chromaticTolerance=0.92,
        dissonanceProtectionBars=[1, 2, 3],
        barDna=[
            BarDNAResult(
                measureNumber=m,
                dominantStyle="liszt",
                eraGroup="romantic",
                localConfidence=0.9,
                recursiveConfidence=0.9,
                meanInternalNorm=0.5,
                stylePosteriors={"liszt": 0.9},
                barDnaU64=1,
                softAlpha=0.0,
            )
            for m in range(1, 9)
        ],
    )
    profLow = profZero.model_copy(
        update={
            "pieceId": "ood_005",
            "alphaBar": 0.05,
            "barDna": [b.model_copy(update={"softAlpha": 0.05}) for b in profZero.barDna],
        }
    )
    sumZero = summarizeSoftDna(profZero)
    sumLow = summarizeSoftDna(profLow)
    assert sumLow.model_dump_json() == sumZero.model_dump_json()
    assert sumLow.alphaBar == 0.0
    assert sumLow.styleAffinities == {}
    assert sumLow.barAlphas == {}
    assert sumLow.dominantStyle == "unknown"

    assert effectiveChromaticTolerance(profLow) == effectiveChromaticTolerance(profZero) == 0.35
    priorBase = OrchestrationPrior(presetName="solo_piano")
    assert adaptPriorToDna(priorBase, profLow).chromaticTolerance == adaptPriorToDna(priorBase, profZero).chromaticTolerance == 0.35

    matZero = buildBarNodeMatrix(shortGraph, preset, songDna=profZero)
    matLow = buildBarNodeMatrix(shortGraph, preset, songDna=profLow)
    priorsZero, _ = runTrackABarNodeBeliefPropagation(shortGraph, matZero, songDna=profZero)
    priorsLow, _ = runTrackABarNodeBeliefPropagation(shortGraph, matLow, songDna=profLow)
    assert priorsLow.externalOodClamped is True
    assert priorsZero.externalOodClamped is True
    assert priorsLow.model_dump_json() == priorsZero.model_dump_json()
    assert len(priorsLow.exemplarBarByBar) == 8


def test_w4b_05_dna_h4_transposition_tolerant_motif_matcher() -> None:
    """[W4B-05] DNA-H4 maps +5st & +7st transposed bars to high cosine similarity while separating distinct motifs."""
    heads = loadNeuralDnaHeads()
    baseRh = [60, 62, 64, 67, 65, 64, 62, 60]
    baseLh = [48, 55, 52, 55]
    nBase = _makeBarNotes(1, baseRh, baseLh, barDur=2.0, subdiv=8)
    nPlus5 = _makeBarNotes(2, [p + 5 for p in baseRh], [p + 5 for p in baseLh], barDur=2.0, subdiv=8)
    nPlus7 = _makeBarNotes(3, [p + 7 for p in baseRh], [p + 7 for p in baseLh], barDur=2.0, subdiv=8)
    nContrast = _makeBarNotes(4, [72, 61, 75, 60], [36, 48], barDur=2.0, subdiv=4)

    cBase = extractTranspositionInvariantContour24(nBase, 0.0, 2.0)
    cP5 = extractTranspositionInvariantContour24(nPlus5, 2.0, 4.0)
    cP7 = extractTranspositionInvariantContour24(nPlus7, 4.0, 6.0)
    cDiff = extractTranspositionInvariantContour24(nContrast, 6.0, 8.0)

    assert np.allclose(cBase, cP5, atol=1e-5)
    assert np.allclose(cBase, cP7, atol=1e-5)

    emb = heads.encodeMotifH4(np.stack([cBase, cP5, cP7, cDiff], axis=0))
    assert emb.shape[0] == 4
    cosP5 = float(np.dot(emb[0], emb[1]))
    cosP7 = float(np.dot(emb[0], emb[2]))
    cosDiff = float(np.dot(emb[0], emb[3]))
    assert cosP5 >= 0.95
    assert cosP7 >= 0.95
    assert cosP5 - cosDiff >= 0.25


def test_w4b_06_domain2_bounded_prior_wiring_and_zero_dna_imports() -> None:
    """[W4B-06] All 4 Domain-2 consumers apply bounded priors with fallback parity and ZERO engine.dna imports."""
    domain2Paths = (
        ROOT / "engine/conductor/GridViterbiDP.py",
        ROOT / "engine/conductor/ChordClusterSSOT.py",
        ROOT / "engine/spectral/PianoHandSplitter.py",
        ROOT / "engine/conductor/OrnamentPromoter.py",
    )
    for modPath in domain2Paths:
        tree = ast.parse(modPath.read_text(encoding="utf-8"), filename=str(modPath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("engine.dna"), f"Forbidden import {alias.name} in {modPath.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("engine.dna"), f"Forbidden import from {mod} in {modPath.name}"

    ambigNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.14, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.145, offsetSec=0.29, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=0.31, offsetSec=0.48, velocity=85),
    ]
    gNone = selectOptimalBeatGridsDp(ambigNotes, tempoBpm=120.0, totalBeats=4, cfg=ConductorConfig())
    gBiased = selectOptimalBeatGridsDp(
        ambigNotes,
        tempoBpm=120.0,
        totalBeats=4,
        cfg=ConductorConfig(),
        barNodeGridPriors={1: {"1/12": -0.50, "1/16": 0.50}},
    )
    assert len(gNone) == len(gBiased) == 4
    assert gBiased[0] == "1/12"

    pairA = (0.0, 0.35, 60)
    pairB = (0.041, 0.38, 67)
    assert shouldMergeCanonicalPair([pairA], pairB, localMedIoi=0.16, localSpb=0.5, barNodeChordCardPrior=3.0) is True
    assert shouldMergeCanonicalPair([pairA], pairB, localMedIoi=0.16, localSpb=0.5, barNodeChordCardPrior=1.0) is False
    cNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.35, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.041, offsetSec=0.38, velocity=80),
    ]
    assert len(resolveCanonicalChordClusters(cNotes, localSpb=0.5, barNodeChordCardPrior=None)) >= 1

    splitNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=53, onsetSec=0.0, offsetSec=0.45, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=0.45, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=53, onsetSec=0.5, offsetSec=0.95, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5, offsetSec=0.95, velocity=85),
    ]
    rNone = reassignPianoHandsOnNotes(splitNotes, neuralPriorWeight=0.0)
    rBiasLh = reassignPianoHandsOnNotes(
        splitNotes,
        neuralPriorWeight=0.0,
        barBounds=[(1, 0.0, 2.0)],
        barNodeHandPriors={1: (2.5, 60.0)},
    )
    assert len(rBiasLh) == len(rNone) == 4
    lhPitchesBias = sorted(n.midiPitch for n in rBiasLh if n.instrumentId == "piano_lh")
    assert 53 in lhPitchesBias

    gOrn = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        notes=_makeBarNotes(1, [72, 74, 76, 79], [48, 55, 52, 55]),
        barNodePriors=BarNodeStructuralPriors(ornamentBiases={1: {"acciaccatura": 0.25, "arpeggiate": -0.25}}),
    )
    gOrnOut, orns = promoteHigherOrderOrnaments(gOrn, ornamentPriorPath=None)
    assert len(gOrnOut.notes) == len(gOrn.notes)
    assert isinstance(orns, list)


def test_w4b_07_trainer_holdout_firewall_quota_guard_and_universe_v2(tmp_path: Path) -> None:
    """[W4B-07] TrainDnaDomain3Heads has 0 holdout leaks, all 6 Colab Pro Quota-Guard flags, and valid UniverseV2."""
    import scripts.TrainDnaDomain3Heads as trainer

    holdouts = (
        "Kissin_Chopin_Etude_Op25_No11_Winter_Wind.mid",
        "Volodos_Mozart_Turkish_March_K331.mid",
        "Yuja_Wang_Flight_of_the_Bumblebee.mid",
        "syn_asap_bach_fugue_bwv_866.musicxml",
        "syn_asap_beethoven_piano_sonatas_14_3.musicxml",
        "Beethoven_Op._27,_No._2_Moonlight_3rd.midi",
        "syn_asap_chopin_ballades_1.musicxml",
        "Chopin_Ballade_No._1_Op._23.midi",
        "syn_asap_debussy_pour_le_piano_1.musicxml",
        "Mozart_Piano_Sonatas_12-1_K.332.musicxml",
    )
    for h in holdouts:
        assert trainer.isDnaHoldoutPath(h) is True, f"Holdout leaked: {h}"
    assert trainer.isDnaHoldoutPath("Bach_WTC_Prelude_BWV_847.musicxml") is False

    parser = trainer.buildArgParser()
    args = parser.parse_args([
        "--max-compute-units", "25",
        "--unit-burn-rate", "2.0",
        "--quota-ledger", str(tmp_path / "quota_ledger.json"),
        "--max-wall-minutes", "120",
        "--stop-file", str(tmp_path / "stop.flag"),
        "--resume-checkpoint", str(tmp_path / "resume.pt"),
    ])
    assert args.max_compute_units == pytest.approx(25.0)
    assert args.unit_burn_rate == pytest.approx(2.0)
    assert Path(args.quota_ledger) == tmp_path / "quota_ledger.json"
    assert args.max_wall_minutes == pytest.approx(120.0)
    assert Path(args.stop_file) == tmp_path / "stop.flag"
    assert Path(args.resume_checkpoint) == tmp_path / "resume.pt"

    srcText = inspect.getsource(trainer)
    assert "SIGTERM" in srcText
    assert "unassign" in srcText

    assert len(CANONICAL_INSTRUMENTS) == 18
    assert TOTAL_PROTOTYPE_BUDGET == 43800
    assert float(UNPITCHED_RHYTHMIC_MASK_48[1]) == 0.0 and float(UNPITCHED_RHYTHMIC_MASK_48[0]) == 1.0

    rng = np.random.default_rng(11)
    nRec = 36
    raw48 = rng.uniform(0.05, 0.95, size=(nRec, 48)).astype(np.float32)
    u64 = np.arange(1, nRec + 1, dtype=np.uint64)
    m24 = np.arange(1, nRec + 1, dtype=np.uint32)
    recs = [
        ProvenanceRecord(
            pieceId=f"pd_piece_{i}",
            sourcePath=f"clean/pd_piece_{i}.musicxml",
            composer=f"composer_{i % 6}",
            era=("baroque", "classical", "romantic", "modern")[i % 4],
            styleLabel=("bach", "mozart", "chopin", "extended_modern")[i % 4],
            instId=(i % 18) + 1,
            deathYear=1850,
            pubYear=1860,
            isCc0=True,
            measureNumber=i + 1,
            noteCount=8,
        )
        for i in range(nRec)
    ]
    recs.append(
        ProvenanceRecord(
            pieceId="chopin_op_25_11_winter_wind",
            sourcePath="Chopin/Etudes_op_25/11/xml_score.musicxml",
            composer="chopin",
            era="romantic",
            styleLabel="chopin",
            instId=1,
            deathYear=1849,
            pubYear=1837,
        )
    )
    raw48 = np.vstack([raw48, rng.uniform(0.1, 0.9, size=(1, 48)).astype(np.float32)])
    u64 = np.append(u64, np.uint64(999))
    m24 = np.append(m24, np.uint32(999))
    compiled = compileUniverseV2(raw48, u64, m24, recs, perComposerCap=200, digest="w4b_unit_v2")
    assert compiled.rejectedHoldout == 1
    assert compiled.csrIndex.nNodes == nRec
    assert len(compiled.instCounts) == 18

    outDb = tmp_path / "universe_v2_test.smmdna"
    trainer.saveCompiledUniverseV2Sqlite(compiled, outDb)
    from engine.dna.VEBUniverse import DNAUniverseStore

    store = DNAUniverseStore(outDb)
    assert store.verifyIntegrity() is True
    manifest = store.readManifest()
    assert manifest is not None and manifest.totalNodes == nRec
    ledgerPath = tmp_path / "quota_ledger.json"
    trainer.updateQuotaLedger(ledgerPath, runId="unit_check", elapsedSec=30.0, burnRatePerHour=2.0, status="completed")
    ledger = json.loads(ledgerPath.read_text(encoding="utf-8"))
    assert ledger["totalUnitsUsed"] >= 0.0 and ledger["runs"][-1]["status"] == "completed"
