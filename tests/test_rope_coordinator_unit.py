from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from engine.Config import CQTConfig, NMFConfig, RopeTreeConfig, loadPreset
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.RopeCoordinator import (
    _beamSearchTuttiSlice,
    _computeBarBounds,
    _shiftNotesToSlice,
    _sliceObsCqt,
    computeSliceTuttiDensity,
    partitionGraphIntoRopeTree,
    runAdaptiveRefinementLoop,
)
from engine.ropetree.RopeTree import RopeTree
from engine.Schema import CandidateNoteGraph, NoteEvent, RopeSlice


def test_fx173_1_bar_grid_ssot_and_boundary_note_preservation() -> None:
    """FX173.1: _computeBarBounds delegates to BarGridSSOT (leadInSec, EOF clamp, timeSigDen<=0) & partition/shift keep boundary notes."""
    # (a) BarGridSSOT: respect leadInSec & clamp EOF & fail-loud on timeSigDen <= 0
    gLead = CandidateNoteGraph(presetName="solo_piano", durationSec=5.0, tempoBpm=120.0, leadInSec=1.0)
    bounds = _computeBarBounds(gLead)
    assert bounds[0][1] == pytest.approx(1.0) and bounds[-1][2] <= 5.0 + 1e-4

    gBadDen = CandidateNoteGraph.model_construct(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=0,
        leadInSec=0.0, beatTimesSec=[], downbeatBeatIndices=[],
    )
    with pytest.raises(ValueError):
        _computeBarBounds(gBadDen)

    # (b) partitionGraphIntoRopeTree NEVER drops pre-start/anacrusis or tail notes and never duplicates cross-boundary notes!
    preset = loadPreset("solo_piano")
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.50, offsetSec=1.20, velocity=80),  # before leadInSec=1.0!
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=4.50, offsetSec=5.50, velocity=80),  # crosses slice 0->1 boundary!
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=8.95, offsetSec=9.10, velocity=80),  # tail note at EOF
    ]
    gPart = CandidateNoteGraph(
        presetName="solo_piano", durationSec=9.0, tempoBpm=120.0, leadInSec=1.0, notes=notes,
    )
    audio = np.zeros(int(44100 * 9.0), dtype=np.float32)
    tree = partitionGraphIntoRopeTree(gPart, audio, 44100, preset, RopeTreeConfig(barsPerSlice=2))
    allAssigned = [n for s in tree.allSlices() for n in s.notes]
    assert len(allAssigned) == 3, f"Boundary/anacrusis/tail notes dropped or duplicated: {len(allAssigned)} != 3"

    # (c) _shiftNotesToSlice preserves short grace note (15ms) and synchronizes rawDurationSec when clamped at sliceEndSec
    shortGrace = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.10, offsetSec=0.115, velocity=80)
    clampedNote = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=3.50, offsetSec=5.00, velocity=80)
    shifted = _shiftNotesToSlice([shortGrace, clampedNote], sliceStartSec=2.0, sliceEndSec=6.0)
    assert len(shifted) == 2, f"Short 15ms grace note was silently dropped: {shifted}"
    clampedOut = next(n for n in shifted if n.midiPitch == 60)
    assert abs(clampedOut.offsetSec - 6.0) < 1e-4
    assert abs((clampedOut.rawDurationSec or 0.0) - 0.5) < 1e-3, f"Stale rawDurationSec after clamp: {clampedOut.rawDurationSec}"


def test_fx173_2_empty_beam_safety_prune_false_inst_and_direct_import(tmp_path: Path) -> None:
    """FX173.2: Empty beam returns [] (no IndexError), beam allows pruning false-positive instruments, & direct VoiceAllocator import."""
    # (a) Direct import check: assignDuplicateTailVoices MUST NOT be imported from DeTailStore facade
    src = Path("engine/ropetree/RopeCoordinator.py").read_text(encoding="utf-8")
    treeAst = ast.parse(src)
    for node in ast.walk(treeAst):
        if isinstance(node, ast.ImportFrom) and node.module == "engine.calibration.DeTailStore":
            importedNames = {a.name for a in node.names}
            assert "assignDuplicateTailVoices" not in importedNames, "assignDuplicateTailVoices still imported via DeTailStore facade!"

    # (b) Empty beam (baseline=[] and all candidates decode to []) MUST return [] cleanly (NO IndexError!)
    preset = loadPreset("chamber_strings")
    cqtCfg = CQTConfig()
    nmfCfg = NMFConfig()
    ropeCfg = RopeTreeConfig(beamWidth=2)
    emptySlice = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=2, startSec=0.0, endSec=2.0, depthLevel=3, notes=[])
    V = np.zeros((cqtCfg.nBins, 16), dtype=np.float64)
    wSustain = np.ones((cqtCfg.nBins, 2), dtype=np.float64)
    hClean = np.zeros((2, 16), dtype=np.float64)
    keys = [("violin", 72), ("cello", 48)]
    prior = OrchestrationPrior(presetName=preset.name)

    resEmpty = _beamSearchTuttiSlice(
        emptySlice, V, wSustain, hClean, keys, preset, None, prior, cqtCfg, nmfCfg, nmfCfg, ropeCfg, tempoBpm=120.0  # type: ignore[arg-type]
    )
    assert resEmpty == []

    # (c) Beam search MUST be able to prune a false-positive instrument (e.g. hallucinated cello removed)
    fpSlice = RopeSlice(
        sliceIndex=0, startMeasure=1, endMeasure=2, startSec=0.0, endSec=2.0, depthLevel=3,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=1.8, velocity=85),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=1.8, velocity=80),  # false positive!
        ],
    )
    wTwo = np.zeros((cqtCfg.nBins, 2), dtype=np.float64)
    wTwo[10, 0] = 1.0  # violin bin
    wTwo[20, 1] = 1.0  # cello bin
    VOnlyVln = np.zeros((cqtCfg.nBins, 16), dtype=np.float64)
    VOnlyVln[10, :] = 1.0
    hOnlyVln = np.zeros((2, 16), dtype=np.float64)
    hOnlyVln[0, :] = 1.0  # violin active
    hOnlyVln[1, :] = 0.8  # spurious activation on cello row in baseline mask

    prunedCand = [NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=1.8, velocity=85)]
    with patch("engine.ropetree.RopeCoordinator.decodeActivationsToNotes", return_value=prunedCand):
        chosen = _beamSearchTuttiSlice(
            fpSlice, VOnlyVln, wTwo, hOnlyVln, keys, preset, None, prior, cqtCfg, nmfCfg, nmfCfg, ropeCfg, tempoBpm=120.0  # type: ignore[arg-type]
        )
    assert {n.instrumentId for n in chosen} == {"violin"}, f"Beam blocked pruning false-positive cello: {chosen}"


def test_fx173_3_sort_invariant_changed_tutti_density_piano_noise_and_resval_guard() -> None:
    """FX173.3: Sort-invariant changed, solo piano & -80 dBFS noise tuttiDensity, stereo/SR guards, & resVal>=0 / NaN guard."""
    # (a) Solo piano 2 notes (1 RH + 1 LH) on silent audio MUST NOT explode to density=0.80!
    pianoPreset = loadPreset("solo_piano")
    twoNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=1.0),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=1.0),
    ]
    dPiano, _ = computeSliceTuttiDensity(twoNotes, np.zeros(44100, dtype=np.float32), 44100, pianoPreset)
    assert dPiano <= 0.45, f"Solo piano 2-note texture exploded to tutti density={dPiano}!"

    # (b) White noise floor at -80 dBFS MUST yield spectralScore=0.0 (density=0.0 with no notes!)
    rng = np.random.default_rng(7)
    noiseMinus80 = (1e-4 * rng.standard_normal(44100)).astype(np.float32)
    dNoise, _ = computeSliceTuttiDensity([], noiseMinus80, 44100, pianoPreset)
    assert dNoise == 0.0, f"-80 dBFS room noise inflated tuttiDensity={dNoise}!"

    # Stereo (N, 2) & (2, N) safe, sampleRate <= 0 raises ValueError
    stAudio = np.stack([noiseMinus80, noiseMinus80], axis=1)
    assert computeSliceTuttiDensity([], stAudio, 44100, pianoPreset)[0] == 0.0
    assert computeSliceTuttiDensity([], stAudio.T, 44100, pianoPreset)[0] == 0.0
    with pytest.raises(ValueError):
        computeSliceTuttiDensity([], noiseMinus80, 0, pianoPreset)

    # (c) runAdaptiveRefinementLoop: sort-invariant `changed`, reject NaN / negative resVal, & single fetch per iter
    chamber = loadPreset("chamber_strings")
    nA = NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=1.0, velocity=80, voice=1)
    nB = NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=1.0, velocity=80, voice=1)
    s0 = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=2, startSec=0.0, endSec=2.0, depthLevel=2, dirty=True, notes=[nB, nA])
    tree = RopeTree.fromSlices([s0], chamber)

    # Return identical notes in DIFFERENT order (VoiceAllocator order [nA, nB] vs chronological [nB, nA]) -> changed MUST be False!
    with patch("engine.ropetree.RopeCoordinator.refineDirtySlice", return_value=[nA.model_copy(), nB.model_copy()]):
        tOut, _, _ = runAdaptiveRefinementLoop(
            tree=tree, fullAudio=np.zeros(44100, dtype=np.float32), sampleRate=44100, preset=chamber,
            store=None, prior=OrchestrationPrior(presetName=chamber.name),  # type: ignore[arg-type]
            cqtCfg=CQTConfig(), nmfCfg=NMFConfig(), ropeCfg=RopeTreeConfig(maxLoopIterations=3, residualDirtyThreshold=0.30),
            residualEvalFn=lambda ds: {s.sliceIndex: 0.50 for s in ds},
        )
    assert tOut.dirtyCount == 0, "Sort-order difference caused false-positive changed=True!"

    # NaN / negative resVal from residualEvalFn MUST fail loud ValueError!
    for badRes in (float("nan"), -0.1):
        treeBad = RopeTree.fromSlices([s0], chamber)
        with pytest.raises(ValueError):
            runAdaptiveRefinementLoop(
                tree=treeBad, fullAudio=np.zeros(44100, dtype=np.float32), sampleRate=44100, preset=chamber,
                store=None, prior=OrchestrationPrior(presetName=chamber.name),  # type: ignore[arg-type]
                cqtCfg=CQTConfig(), nmfCfg=NMFConfig(), ropeCfg=RopeTreeConfig(maxLoopIterations=2),
                residualEvalFn=lambda ds, br=badRes: {s.sliceIndex: br for s in ds},
            )


def test_rf2b4_52_53_rollback_reaches_depth3_and_nan_precomputed_cqt_rejected() -> None:
    """[RF2B4-52|53] Early-stop skipped while postDirty has depthLevel < maxDepth; NaN vObsPrecomputed fails loud."""
    # RF2B4-52: slice at depthLevel=2 regresses on iter 2 -> _commitSliceResiduals keeps dirty (prevBest unchanged,
    # delta=0 < minResidualImprovement); loop MUST NOT early-stop before expanding to depthLevel=3!
    chamber = loadPreset("chamber_strings")
    nA = NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=1.0, velocity=80)
    nB = NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.0, offsetSec=1.0, velocity=80)
    nC = NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=0.0, offsetSec=1.0, velocity=80)
    s0 = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=2, startSec=0.0, endSec=2.0, depthLevel=1, dirty=True, notes=[nA])
    tree = RopeTree.fromSlices([s0], chamber, maxDepth=3)

    evalResid = iter([0.60, 0.70, 0.20])
    seenDepths: list[int] = []
    candSeq = iter([[nB], [nC]])

    def _fakeRefine(sliceObj, *args, **kwargs):
        seenDepths.append(sliceObj.depthLevel)
        return next(candSeq)

    with patch("engine.ropetree.RopeCoordinator.refineDirtySlice", side_effect=_fakeRefine):
        tOut, iters, hist = runAdaptiveRefinementLoop(
            tree=tree, fullAudio=np.zeros(44100, dtype=np.float32), sampleRate=44100, preset=chamber,
            store=None, prior=OrchestrationPrior(presetName=chamber.name),  # type: ignore[arg-type]
            cqtCfg=CQTConfig(), nmfCfg=NMFConfig(),
            ropeCfg=RopeTreeConfig(maxLoopIterations=4, residualDirtyThreshold=0.30, minResidualImprovement=0.05),
            residualEvalFn=lambda ds: {s.sliceIndex: next(evalResid) for s in ds},
        )
    assert 3 in seenDepths, f"Early-stop killed depthLevel=3 expansion after rollback: seenDepths={seenDepths}, hist={hist}"
    assert iters == 3 and tOut.dirtyCount == 0

    # RF2B4-53: _sliceObsCqt MUST reject NaN/Inf in vObsPrecomputed instead of returning poisoned CQT
    cqtCfg = CQTConfig()
    vNan = np.ones((cqtCfg.nBins, 20), dtype=np.float32)
    vNan[5, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite|finite"):
        _sliceObsCqt(np.zeros(44100, dtype=np.float32), s0, cqtCfg, vNan)

