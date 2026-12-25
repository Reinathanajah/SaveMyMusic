"""FX176 Red-to-Green unit tests for engine/ropetree/HybridRefiner.py (Audit #46/#103, zero real MS4)."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import librosa
import numpy as np
import pytest

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig, RopeTreeConfig, loadPreset
from engine.ingress.HallReverb import HallAcousticProfile
from engine.ropetree import HybridRefiner as hrMod
from engine.ropetree.HybridRefiner import (
    _barTimeBoundsFromGraph,
    _computeDtwFrameMapping,
    _cqtToChromaDs,
    _lagAlignedHallResidual,
    _selectDirtySliceProposals,
    _verifyProposalsMonotonic,
    _warpMs4SpectrogramToObs,
    _writeSliceXmlPair,
    runHybridRopetreeDnaLoop,
)
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.RopeCoordinator import _computeBarBounds
from engine.ropetree.RopeTree import RopeTree
from engine.Schema import (
    CandidateNoteGraph,
    HairpinEvent,
    InstrumentSpec,
    InstrumentationPreset,
    NoteEvent,
    PedalEvent,
    QuantizedSlot,
    ResidualBar,
    RopeSlice,
)
from engine.spectral.HotSpectralDB import HotSpectralDB, MIDI_MIN_88, N_KEYS_88


def _makeHotDb(cqtCfg: CQTConfig, nFrames: int, pitchEnergies: dict[int, tuple[float, float, float]], onsetF: int, endF: int) -> HotSpectralDB:
    nBins = cqtCfg.nBins
    fminHz = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    bpo = float(cqtCfg.binsPerOctave)
    vCqt = np.zeros((nBins, nFrames), dtype=np.float32)
    microHop, sr, fsec = 256, cqtCfg.sampleRate, cqtCfg.frameDurationSec
    microFsec = float(microHop) / float(sr)
    nMicro = max(8, int(math.ceil(nFrames * fsec / microFsec)) + 4)
    pitchMagH1 = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    pitchMagH2 = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    pitchSnrDb = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    pitchD2PhiS4 = np.full((N_KEYS_88, nMicro), math.pi / 2.0, dtype=np.float32)
    pitchAttackFlux = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    transientFlux = np.zeros(nMicro, dtype=np.float32)
    m0 = max(0, int(round((onsetF * fsec) / microFsec)))
    m1 = min(nMicro, max(m0 + 4, int(round((endF * fsec) / microFsec))))
    for p, (amp, snrDb, cohCos) in pitchEnergies.items():
        b = max(0, min(nBins - 1, int(round(bpo * math.log2(max(float(librosa.midi_to_hz(p)) / fminHz, 1e-6))))))
        vCqt[b, onsetF:endF] = float(amp)
        idx = p - MIDI_MIN_88
        if 0 <= idx < N_KEYS_88:
            pitchMagH1[idx, m0:m1] = float(amp)
            pitchSnrDb[idx, m0:m1] = float(snrDb)
            pitchD2PhiS4[idx, m0:m1] = float(math.acos(max(-1.0, min(1.0, float(cohCos)))))
    freqs = librosa.cqt_frequencies(n_bins=nBins, fmin=fminHz, bins_per_octave=cqtCfg.binsPerOctave)
    return HotSpectralDB(
        sampleRate=sr, hopLength=cqtCfg.hopLength, frameDurationSec=fsec,
        microHopLength=microHop, microFrameDurationSec=microFsec, tuningBins=0.0,
        vCqt=vCqt, cqtFreqsHz=freqs.astype(np.float32),
        pitchMagH1=pitchMagH1, pitchMagH2=pitchMagH2, pitchSnrDb=pitchSnrDb,
        pitchD2PhiS4=pitchD2PhiS4, pitchAttackFlux=pitchAttackFlux, transientFlux=transientFlux,
        binsPerOctave=cqtCfg.binsPerOctave, fminMidi=cqtCfg.fminMidi,
    )


def test_fx176_1_stale_ms4_slots_render_false_and_acoustic_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FX176.1: Revive renderMusesounds=False, keep residualBars, refresh/clear stale MS4+slots, prioritize H1."""
    piano = loadPreset("solo_piano")
    cqtCfg = CQTConfig()
    store = DeTailStore(tmp_path / "detail.sqlite")
    hall = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, tuningBins=0.0)
    prior = OrchestrationPrior(presetName=piano.name)

    # 1. renderMusesounds=False: tangled hands must ACTUALLY run (not dead code!), preserve residualBars,
    #    and invalidate stale quantizedSlots & stale outMs4Spectrograms!
    tangledNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=33, onsetSec=0.1, offsetSec=0.5, velocity=80, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=84, onsetSec=0.1, offsetSec=0.5, velocity=80, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.6, offsetSec=1.0, velocity=80, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=86, onsetSec=0.6, offsetSec=1.0, velocity=80, source="neural_piano"),
    ]
    existingRb = [ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.82, confidence=0.18, flagged=True)]
    staleSlot = QuantizedSlot(
        instrumentId="piano_rh", midiPitch=33, startDiv=0, endDiv=24, velocity=80, voice=1,
    )
    graph = CandidateNoteGraph(
        presetName=piano.name, durationSec=2.0, tempoBpm=120.0,
        notes=tangledNotes, residualBars=existingRb, quantizedSlots=[staleSlot],
    )
    audio = np.zeros(int(2.0 * cqtCfg.sampleRate), dtype=np.float32)
    ms4Specs: dict[str, np.ndarray] = {"vSynDry": np.ones((cqtCfg.nBins, 40), dtype=np.float64)}

    updGraph, resBars, rep = runHybridRopetreeDnaLoop(
        graph=graph, fullAudio=audio, sampleRate=cqtCfg.sampleRate, preset=piano,
        store=store, adaptedPrior=prior, hall=hall, cqtCfg=cqtCfg,
        ropeCfg=RopeTreeConfig(barsPerSlice=2), renderMusesounds=False,
        outMs4Spectrograms=ms4Specs,
    )
    assert rep.dirtySlicesInitial > 0 and rep.slicesImproved > 0, (
        f"renderMusesounds=False path was dead code: {rep}"
    )
    assert len(resBars) == 1 and len(updGraph.residualBars) == 1, (
        f"renderMusesounds=False wiped existing graph.residualBars: {updGraph.residualBars}"
    )
    assert updGraph.quantizedSlots == [], (
        f"Stale quantizedSlots survived Wave 7 note mutation: {updGraph.quantizedSlots}"
    )
    assert "vSynDry" not in ms4Specs, (
        f"Stale outMs4Spectrograms survived Wave 7 mutation without re-render: {list(ms4Specs)}"
    )

    # 2. Failed MS4 render (rBase == rCand == 1.0) or acoustic regression (+0.0015) MUST NOT be accepted!
    sl = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=1, startSec=0.0, endSec=2.0, cqtResidual=0.80, dirty=True, notes=tangledNotes)
    treeFail = RopeTree.fromSlices([sl], piano)
    monkeypatch.setattr(hrMod, "runMusescoreBatch", lambda jobs, **kw: [Path(w).write_bytes(b"") for _, w in jobs])
    monkeypatch.setattr(hrMod, "applyForwardCodecFile", lambda wp, *a, **kw: (np.zeros(4096, dtype=np.float32), cqtCfg.sampleRate))
    monkeypatch.setattr(hrMod, "computeHallMatchedCqtResidual", lambda *a, **kw: (1.0, 0.0, 0.0))
    impFail, keptFail, _ = _verifyProposalsMonotonic(
        treeFail, [(sl, "dna_prior_hand_resplit", tangledNotes)], graph, audio, cqtCfg.sampleRate,
        piano, hall, cqtCfg, None, None, None, "none", np.ones(cqtCfg.nBins), 0.0, list(existingRb), renderMusesounds=True,
    )
    assert impFail == 0 and keptFail == 1, f"Failed render (1.0==1.0) falsely accepted dna_prior_hand_resplit: imp={impFail}"

    # Genuine regression rCand = 0.5030 > rBase + 0.002 MUST NOT be accepted
    calls = iter([(0.5000, 1.0, 0.0), (0.5030, 1.0, 0.0)])
    monkeypatch.setattr(hrMod, "computeHallMatchedCqtResidual", lambda *a, **kw: next(calls))
    treeReg = RopeTree.fromSlices([sl], piano)
    impReg, keptReg, _ = _verifyProposalsMonotonic(
        treeReg, [(sl, "dna_prior_hand_resplit", tangledNotes)], graph, audio, cqtCfg.sampleRate,
        piano, hall, cqtCfg, None, None, None, "none", np.ones(cqtCfg.nBins), 0.0, list(existingRb), renderMusesounds=True,
    )
    assert impReg == 0 and keptReg == 1, f"Regression +0.0030 falsely accepted: imp={impReg}"

    # 3. Acoustic H1 priority in _selectDirtySliceProposals: 100x H1 spectral_paired_swap_repair MUST NOT
    #    be discarded by symbolic OrchestrationPrior.scoreNotes!
    vlnPreset = InstrumentationPreset(
        name="solo_vln",
        instruments=[
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln.", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=100,
            )
        ],
    )
    fsec = cqtCfg.frameDurationSec
    onsetF, endF = 20, 35
    # Wrong pitch A4(69) -> true pitch A3(57) is 12 semitones away (big symbolic leap from neighbors 67, 71),
    # yet audio has 100x stronger energy at A3(57)!
    hotDb = _makeHotDb(
        cqtCfg, nFrames=60,
        pitchEnergies={57: (1.00, 18.0, 0.98), 69: (0.01, 4.0, 0.20)},
        onsetF=onsetF, endF=endF,
    )
    nPrev = NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=0.0, offsetSec=0.15, velocity=85, rawVelocity=85, confidence=0.95)
    nWrong = NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=onsetF * fsec, offsetSec=endF * fsec, velocity=42, rawVelocity=42, confidence=0.55)
    nNext = NoteEvent(instrumentId="violin", midiPitch=71, onsetSec=(endF + 2) * fsec, offsetSec=(endF + 10) * fsec, velocity=85, rawVelocity=85, confidence=0.95)
    slVln = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=1, startSec=0.0, endSec=1.0, cqtResidual=0.85, dirty=True, notes=[nPrev, nWrong, nNext])
    treeVln = RopeTree.fromSlices([slVln], vlnPreset)
    _, proposals = _selectDirtySliceProposals(
        treeVln, vlnPreset, OrchestrationPrior(presetName=vlnPreset.name),
        hotDb.vCqt, cqtCfg, maxDirtySlicesToRefine=2, hotDb=hotDb,
    )
    assert any(cname == "spectral_paired_swap_repair" for _, cname, _ in proposals), (
        f"Symbolic scoreNotes vetoed 100x H1 spectral_paired_swap_repair: {[(c, len(ns)) for _, c, ns in proposals]}"
    )


def test_fx176_2_slice_xml_context_weights_and_bar_grid_ssot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FX176.2: Preserve pedals/hairpins/rubato in _writeSliceXmlPair, align weights, and match BarGridSSOT."""
    piano = loadPreset("solo_piano")
    capturedGraphs: list[CandidateNoteGraph] = []
    realWrite = hrMod.writeMusicxmlScore

    def spyWrite(graph: CandidateNoteGraph, *args, **kwargs):
        capturedGraphs.append(graph)
        return realWrite(graph, *args, **kwargs)

    monkeypatch.setattr(hrMod, "writeMusicxmlScore", spyWrite)

    # Slice [2.0, 4.0] with pedal, hairpin, rubato beatTemposBpm, and a preceding sustained note (onset 0.5 -> 2.3)
    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.5, offsetSec=2.3, velocity=80),  # prev slice tail!
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=2.2, offsetSec=2.8, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=3.0, offsetSec=3.6, velocity=82),
    ]
    graph = CandidateNoteGraph(
        presetName=piano.name, durationSec=4.0, tempoBpm=120.0,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.4, 2.9, 3.4, 4.0],
        beatTemposBpm=[120.0, 120.0, 120.0, 120.0, 150.0, 120.0, 120.0, 100.0],
        beatPlaybackDynamics=["mf", "mf", "mf", "mf", "p", "mp", "mf", "f"],
        pedals=[PedalEvent(ccNumber=64, pedalType="sustain", startSec=1.8, endSec=3.5)],
        hairpins=[HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=2.1, endSec=3.6)],
        notes=notes,
    )
    sl = RopeSlice(sliceIndex=1, startMeasure=2, endMeasure=2, startSec=2.0, endSec=4.0, notes=notes)
    _writeSliceXmlPair(sl, notes, graph, piano, None, tmp_path)
    assert len(capturedGraphs) == 2
    sgBase = capturedGraphs[0]
    assert len(sgBase.pedals) == 1 and abs(sgBase.pedals[0].startSec - 0.0) < 1e-4 and abs(sgBase.pedals[0].endSec - 1.5) < 1e-4, (
        f"_writeSliceXmlPair stripped pedals: {sgBase.pedals}"
    )
    assert len(sgBase.hairpins) == 1 and abs(sgBase.hairpins[0].startSec - 0.1) < 1e-4, (
        f"_writeSliceXmlPair stripped hairpins: {sgBase.hairpins}"
    )
    assert len(sgBase.beatTemposBpm) >= 2 and len(sgBase.beatPlaybackDynamics) >= 2, (
        f"_writeSliceXmlPair stripped rubato/dynamics: tempos={sgBase.beatTemposBpm}, dyns={sgBase.beatPlaybackDynamics}"
    )
    # Preceding slice sustained note (onset 0.5 << startSec 2.0) must NOT create a phantom re-strike at t=0.0!
    assert all(n.midiPitch != 48 for n in sgBase.notes), (
        f"Preceding slice note created phantom re-strike at t=0: {sgBase.notes}"
    )

    # BarGridSSOT consistency between HybridRefiner and RopeCoordinator (leadInSec + 7/8 meter)
    gOdd = CandidateNoteGraph(
        presetName=piano.name, durationSec=7.0, tempoBpm=120.0, timeSigNum=7, timeSigDen=8,
        leadInSec=2.0, notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=2.0, offsetSec=3.0)],
    )
    assert _barTimeBoundsFromGraph(gOdd) == _computeBarBounds(gOdd)
    # Invalid weight dimension mismatch must fail loud
    with pytest.raises(ValueError):
        _lagAlignedHallResidual(np.ones((12, 10)), np.ones((12, 10)), np.ones((12, 10)), np.ones(8))


def test_fx176_3_sakoe_chiba_dtw_guards_and_lfilter_vectorization(monkeypatch: pytest.MonkeyPatch) -> None:
    """FX176.3: Enforce Sakoe-Chiba DTW band, guard short/empty/NaN, fix missed-note lag hiding, & vectorize."""
    # 1. Sakoe-Chiba global_constraints=True & band_rad in _computeDtwFrameMapping
    seenKwargs: list[dict] = []
    realDtw = librosa.sequence.dtw

    def spyDtw(*args, **kwargs):
        seenKwargs.append(dict(kwargs))
        return realDtw(*args, **kwargs)

    monkeypatch.setattr(librosa.sequence, "dtw", spyDtw)
    vObs = np.abs(np.random.default_rng(7).normal(0.5, 0.2, size=(36, 40)))
    vDry = vObs.copy()
    obsPts, synPts = _computeDtwFrameMapping(vObs, vDry, binsPerOctave=36, stride=4)
    assert seenKwargs and seenKwargs[0].get("global_constraints") is True and "band_rad" in seenKwargs[0], (
        f"DTW missing Sakoe-Chiba global_constraints/band_rad: {seenKwargs}"
    )
    assert len(obsPts) >= 2 and len(synPts) == len(obsPts)

    # 2. Short/empty/NaN guards on _cqtToChromaDs and _warpMs4SpectrogramToObs + nearest-semitone chroma
    shortCh = _cqtToChromaDs(np.ones((36, 2), dtype=np.float64), binsPerOctave=36, stride=4)
    assert shortCh.shape == (12, 1) and np.all(np.isfinite(shortCh))
    emptyCh = _cqtToChromaDs(np.zeros((0, 0), dtype=np.float64), binsPerOctave=36, stride=4)
    assert emptyCh.shape[0] == 12 and np.all(np.isfinite(emptyCh))
    # Bin 2 at 36 bpo is +66.7 cents above A0 = -33.3 cents below A#0 -> must map to chroma 1 (A#), NOT 0 (A)!
    vBin2 = np.zeros((36, 8), dtype=np.float64)
    vBin2[2, :] = 10.0
    chBin2 = _cqtToChromaDs(vBin2, binsPerOctave=36, stride=4)
    assert int(np.argmax(chBin2[:, 0])) == 1, f"Bin 2 (-33.3c below A#0) mapped to wrong chroma: {np.argmax(chBin2[:, 0])}"

    warpedEmpty = _warpMs4SpectrogramToObs(np.zeros((36, 0)), obsPts, synPts, totalObsFrames=0, leadInFrames=0)
    assert warpedEmpty.shape == (36, 0)
    warpedLead = _warpMs4SpectrogramToObs(np.ones((36, 10)), obsPts, synPts, totalObsFrames=8, leadInFrames=12)
    assert warpedLead.shape == (36, 8) and float(np.sum(warpedLead)) > 0.0

    # 3. _lagAlignedHallResidual: missed note at frames 0..3 MUST NOT be hidden by bestLag=+6, and NaN -> 1.0 (no crash)
    vO = np.zeros((12, 30), dtype=np.float64)
    vD = np.zeros((12, 30), dtype=np.float64)
    vO[0, 0:4] = 10.0    # Huge missed note at bar start
    vO[5, 10:26] = 2.0   # Matched note shifted +6 frames
    vD[5, 4:20] = 2.0
    resMissed = _lagAlignedHallResidual(vO, vD, vD.copy(), np.ones(12), maxLagFrames=6)
    assert resMissed >= 0.50, f"bestLag=+6 hid huge missed note at frames 0..3: res={resMissed}"

    vONan = vO.copy()
    vONan[2, 10] = float("nan")
    resNan = _lagAlignedHallResidual(vONan, vD, vD.copy(), np.ones(12), maxLagFrames=6)
    assert resNan == 1.0, f"NaN in vObs was not safely reported as dirty 1.0: {resNan}"

    # 4. AST hygiene: zero np.apply_along_axis, uses lfilter, direct HotSpectralDB import (no EigenNewton facade)
    src = Path("engine/ropetree/HybridRefiner.py").read_text(encoding="utf-8")
    assert "apply_along_axis" not in src, "HybridRefiner still uses slow np.apply_along_axis!"
    assert "lfilter" in src, "HybridRefiner must use vectorized scipy.signal.lfilter!"
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "engine.spectral.EigenNewton", "HotSpectralDB still imported via EigenNewton facade!"


def test_rf2b4_57_verify_proposals_monotonic_folds_stereo_2_n_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """[RF2B4-57] _verifyProposalsMonotonic folds (2, N) stereo audio to 1D mono so obsSeg is never empty (0, N)."""
    piano = loadPreset("solo_piano")
    cqtCfg = CQTConfig()
    hall = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, tuningBins=0.0)
    sr = cqtCfg.sampleRate
    stereo2N = np.ones((2, int(4.0 * sr)), dtype=np.float32) * 0.1
    notes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=2.1, offsetSec=2.6, velocity=80)]
    graph = CandidateNoteGraph(presetName=piano.name, durationSec=4.0, tempoBpm=120.0, notes=notes)
    sl = RopeSlice(sliceIndex=1, startMeasure=2, endMeasure=2, startSec=2.0, endSec=4.0, cqtResidual=0.80, dirty=True, notes=notes)
    tree = RopeTree.fromSlices([sl], piano)
    resBars = [ResidualBar(measureNumber=2, startSec=2.0, endSec=4.0, cqtResidual=0.80, confidence=0.20, flagged=True)]

    seenObsShapes: list[tuple[int, ...]] = []
    monkeypatch.setattr(hrMod, "runMusescoreBatch", lambda jobs, **kw: [Path(w).write_bytes(b"") for _, w in jobs])
    monkeypatch.setattr(hrMod, "applyForwardCodecFile", lambda wp, *a, **kw: (np.zeros(4096, dtype=np.float32), sr))

    def _spyResidual(obsSeg, *args, **kwargs):
        seenObsShapes.append(tuple(obsSeg.shape))
        return (0.50, 1.0, 0.0) if len(seenObsShapes) == 1 else (0.30, 1.0, 0.0)

    monkeypatch.setattr(hrMod, "computeHallMatchedCqtResidual", _spyResidual)
    imp, kept, _ = _verifyProposalsMonotonic(
        tree, [(sl, "spectral_paired_swap_repair", notes)], graph, stereo2N, sr,
        piano, hall, cqtCfg, None, None, None, "none", np.ones(cqtCfg.nBins), 0.0, resBars, renderMusesounds=True,
    )
    assert imp == 1 and kept == 0
    assert seenObsShapes == [(2 * sr,), (2 * sr,)], f"Stereo (2, N) audio produced empty/unfolded obsSeg: {seenObsShapes}"


def test_ghp38_hybrid_refiner_dirty_062_dtw_fallback_and_resplit_tol(monkeypatch: pytest.MonkeyPatch) -> None:
    """[GHP-38] dirtyThreshold=0.62, unconstrained DTW fallback on ParameterError, and +0.002 resplit tolerance."""
    import inspect

    sigEval = inspect.signature(hrMod.evaluateFullGraphMusesoundsResiduals)
    assert sigEval.parameters["dirtyThreshold"].default == pytest.approx(0.62)
    assert hrMod._shouldAcceptProposal("dna_prior_hand_resplit", 0.5000, 0.5015) is True
    assert hrMod._shouldAcceptProposal("dna_prior_hand_resplit", 0.5000, 0.5030) is False
    assert hrMod._shouldAcceptProposal("dna_prior_hand_resplit", 1.0, 1.0) is False

    realDtw = librosa.sequence.dtw
    calls = {"n": 0}

    def _failFirstDtw(*args, **kwargs):
        calls["n"] += 1
        if kwargs.get("global_constraints"):
            raise librosa.ParameterError("forced sakoe-chiba failure")
        return realDtw(*args, **kwargs)

    monkeypatch.setattr(librosa.sequence, "dtw", _failFirstDtw)
    vObs = np.abs(np.random.default_rng(11).normal(0.5, 0.2, size=(36, 40)))
    obsPts, synPts = _computeDtwFrameMapping(vObs, vObs.copy(), binsPerOctave=36, stride=4)
    assert calls["n"] == 2 and len(obsPts) >= 2 and len(synPts) == len(obsPts)


