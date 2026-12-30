from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig, ConductorConfig, PROJECT_ROOT, SynthesisConfig, loadPreset
from engine.dna.CorpusCatalog import HOLD_OUT_PATTERNS, isHeldOutPath
from engine.evaluation.PolarEvaluator import (
    PolarEvaluationReport,
    evaluatePolarTranscription,
)
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import (
    CandidateNoteGraph,
    DeTailRecord,
    NoteEvent,
    PedalEvent,
    ResidualBar,
    StructureMap,
)
from engine.spectral.HotSpectralDB import (
    MICRO_HOP_LENGTH,
    buildHotSpectralDb,
    transkunFrameToWallSec,
)
from engine.spectral.NeuralPiano import PedalSpan
from engine.structure.SilenceSegmenter import segmentBySilence


def _countAstCalls(pyPath: Path, funcName: str) -> int:
    """Count real `ast.Call` invocations of `funcName` in `pyPath` (immune to comments/docstrings)."""
    tree = ast.parse(pyPath.read_text(encoding="utf-8"))
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if (isinstance(fn, ast.Name) and fn.id == funcName) or (
                isinstance(fn, ast.Attribute) and fn.attr == funcName
            ):
                count += 1
    return count


def test_s01_hygiene_license_and_holdout_guards() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "Response.txt" in gitignore.splitlines()

    lic = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "GNU GENERAL PUBLIC LICENSE" in lic and "Version 3" in lic
    notices = (PROJECT_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "Transkun" in notices and "YourMT3+" in notices and "MuseSounds" in notices

    for required in ("bwv_1007", "bwv_1011", "bwv_1004", "kodaly", "phenicx", "bach10", "don_juan"):
        assert required in HOLD_OUT_PATTERNS
        assert isHeldOutPath(f"corpus/{required}_live.flac"), f"Holdout pattern missed: {required}"
    assert not isHeldOutPath("corpus/unrelated_mozart_k545.flac")


def test_s01_manifest_zero_holdout_leak_via_is_held_out_path() -> None:
    """[RF19 / R8-10] Audit piano training manifest using SSOT isHeldOutPath() (not 4 hardcoded literals)."""
    manifestPath = PROJECT_ROOT / "data" / "training_shards" / "piano" / "manifest.json"
    if not manifestPath.exists():
        pytest.skip(f"Optional shard manifest absent at {manifestPath}")
    manifest = json.loads(manifestPath.read_text(encoding="utf-8"))
    leaked = [
        e.get("piece_id", "")
        for e in manifest.get("entries", [])
        if e.get("split") == "train"
        and any(
            isHeldOutPath(str(e.get(field, "")))
            for field in ("piece_id", "audio_path", "score_path")
            if e.get(field)
        )
    ]
    assert leaked == [], f"Holdout leak in manifest.json: {leaked}"


def test_s01_b1_pedal_una_corda_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runtime B1 check: `_runNeuralFrontend` maps CC64/66/67 to sustain/sostenuto/una_corda & drops <40ms glitches."""
    import engine.PipelineFrontend as pf

    preset = loadPreset("solo_piano")
    struct = StructureMap(
        sourcePath="b1_pedal.wav", sampleRate=44100, durationSec=6.0, globalTempoBpm=120.0, segments=[]
    )
    stubGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=6.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.2, offsetSec=1.0, velocity=80)],
        notesPerInstrument={"piano_rh": 1, "piano_lh": 0},
    )
    rawPedals = [
        PedalSpan(ccNumber=64, startSec=0.2, endSec=1.4),
        PedalSpan(ccNumber=66, startSec=1.6, endSec=2.4),
        PedalSpan(ccNumber=67, startSec=2.6, endSec=3.8),
        PedalSpan(ccNumber=64, startSec=4.0, endSec=4.01),  # < 40ms micro-glitch must be dropped
    ]

    monkeypatch.setattr(pf, "transcribeSoloPianoNeural", lambda **kwargs: (stubGraph, rawPedals))
    monkeypatch.setattr(pf, "_syncNeuralBeatsAndKeys", lambda **kwargs: (kwargs["graph"], kwargs["structure"]))

    outGraph, _, mode = pf._runNeuralFrontend(
        audio=np.zeros(4096, dtype=np.float32),
        sr=44100,
        structure=struct,
        preset=preset,
        hallProf=HallAcousticProfile(),
        soloPianoMode=True,
        seedNotes=None,
    )
    assert mode == "neural_piano_transkun"
    assert len(outGraph.pedals) == 3, f"Expected 3 valid PedalEvents (micro-glitch dropped), got {outGraph.pedals}"
    assert [(p.ccNumber, p.pedalType) for p in outGraph.pedals] == [
        (64, "sustain"),
        (66, "sostenuto"),
        (67, "una_corda"),
    ]
    assert all(isinstance(p, PedalEvent) and not hasattr(p, "instrumentId") for p in outGraph.pedals)


def test_s01_b4_detail_store_youtube_opus128_fallback(tmp_path: Path) -> None:
    store = DeTailStore(tmp_path / "b4_test.sqlite")
    nBins = CQTConfig().nBins
    vecSus264 = np.zeros(nBins, dtype=np.float32)
    vecSus264[117] = 1.0  # C4 bin on native fminMidi=21 (A0..C8, 264-bin) grid
    vecTail264 = np.zeros(nBins, dtype=np.float32)
    vecTail264[120] = 1.0  # Distinct tail spectral bin so wTail != wSus
    rec = DeTailRecord(
        instrumentId="violin",
        midiPitch=60,
        dynamic="mf@youtube_opus128",
        sampleRate=44100,
        nCqtBins=nBins,
        spectralCentroidHz=520.0,
        attackRms=0.1,
        sustainRms=0.08,
        sustainCqtNorm=1.0,
        tailCqtNorm=0.5,
        tailDecaySec=0.4,
        harmonicRatios=[1.0, 0.5],
    )
    store.upsertTemplate("full_orchestra", rec, vecSus264, vecTail264)

    # Lossy codecProfile="social_lossy_mix" must fall back cleanly to mf@youtube_opus128 (no RuntimeError!)
    mbLossy = store.loadMultiDynamicBasis("full_orchestra", ["violin"], codecProfile="social_lossy_mix")
    assert mbLossy.codecProfile == "youtube_opus128"
    wSus, keys, _, wTail = mbLossy.primaryLayer
    assert wSus.shape == (nBins, 1) and wTail.shape == (nBins, 1) and keys == [("violin", 60)]
    assert float(wSus[117, 0]) == 1.0 and float(wSus[120, 0]) == 0.0
    assert float(wTail[120, 0]) == 1.0 and float(wTail[117, 0]) == 0.0
    assert not np.allclose(wSus, wTail), "wSus and wTail must remain distinct after SQLite round-trip"

    # Lossless request also falls back cleanly if only youtube_opus128 exists
    mbNone = store.loadMultiDynamicBasis("full_orchestra", ["violin"], codecProfile="none")
    assert mbNone.codecProfile == "youtube_opus128"

    # Fail-loud invariant: stale legacy 252-bin rows must be rejected, never silently padded
    staleStore = DeTailStore(tmp_path / "stale_252.sqlite")
    vec252 = np.ones(252, dtype=np.float32)
    staleStore.upsertTemplate("legacy_preset", rec.model_copy(update={"nCqtBins": 252}), vec252, vec252)
    with pytest.raises(ValueError, match="expected 264"):
        staleStore.loadBasisMatrix("legacy_preset", ["violin"], dynamic="mf@youtube_opus128")


def test_s01_b6_cqt_config_full_88key_and_dead_code_deleted() -> None:
    ccfg = CQTConfig()
    assert ccfg.fminMidi == 21
    assert ccfg.fmaxMidi == 108
    assert not hasattr(ccfg, "nOctaves")
    assert ccfg.nBins == 264

    # Dead code / dead knobs verified removed via real AST call inspection (not fragile string .count())
    assert not (PROJECT_ROOT / "engine" / "synthesis" / "SphereVelocityShaper.py").exists()
    assert "dynamicLevels" not in SynthesisConfig.model_fields
    assert "dpComplexityPenalty" not in ConductorConfig.model_fields
    assert _countAstCalls(PROJECT_ROOT / "engine" / "Pipeline.py", "runConductorPass") == 0
    assert _countAstCalls(PROJECT_ROOT / "engine" / "coupled" / "CoupledGraphRunner.py", "runConductorPass") == 1
    assert segmentBySilence(np.zeros(100, dtype=np.float32), 44100) == [(0.0, 100 / 44100.0)]


def _assertHotDbLayout(dbSine) -> None:
    assert dbSine.microHopLength == MICRO_HOP_LENGTH == 256 and dbSine.vCqt.dtype == np.float32
    assert dbSine.pitchMagH1.dtype == np.float32 and dbSine.pitchMagH1.shape[0] == 88
    assert dbSine.pitchD2PhiS4.dtype == np.float32 and dbSine.pitchSnrDb.dtype == np.float32
    assert not hasattr(dbSine, "barCache") and not hasattr(dbSine, "stftHiMag")
    assert [dbSine.midiToCqtBin(p) for p in (21, 22, 23, 24, 108)] == [0, 3, 6, 9, 261]


def test_s01_hot_spectral_db_float32_hop256_and_fixed_a10() -> None:
    sr, durSec = 44100, 2.0
    t = np.arange(int(sr * durSec), dtype=np.float64) / sr
    ccfg = CQTConfig()

    sine = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    noise = (0.15 * np.random.default_rng(42).standard_normal(len(t))).astype(np.float32)
    dbSine, dbNoise = buildHotSpectralDb(sine, ccfg), buildHotSpectralDb(noise, ccfg)
    _assertHotDbLayout(dbSine)

    # Fixed A10: white noise rejected (< 0.25), sine passes (>= 0.90)
    cohSine, snrSine, gateSine = dbSine.pitchTonalMetrics(69, 0.3, 1.7)
    _, snrNoise, gateNoise = dbNoise.pitchTonalMetrics(69, 0.3, 1.7)
    assert cohSine >= 0.95 and snrSine >= 25.0 and gateSine == 1.0
    assert snrNoise < 6.0 and gateNoise == 0.0
    f0, f1 = int(0.3 / ccfg.frameDurationSec), int(1.7 / ccfg.frameDurationSec)
    assert dbSine.pitchPhaseCoherence(69, f0, f1) >= 0.90 and dbNoise.pitchPhaseCoherence(69, f0, f1) < 0.25


def test_s01_hot_spectral_db_vibrato_and_transkun_clock_law() -> None:
    """Verify bowed-string vibrato SNR gate & Transkun clock law under tuning drift."""
    sr, durSec = 44100, 2.0
    t = np.arange(int(sr * durSec), dtype=np.float64) / sr
    ccfg = CQTConfig()

    f0C3 = 130.81278
    instFreq = f0C3 * (2.0 ** ((25.0 * np.sin(2.0 * np.pi * 5.5 * t)) / 1200.0))
    vibAudio = (0.3 * np.sin(2.0 * np.pi * np.cumsum(instFreq) / sr)).astype(np.float32)
    dbVib = buildHotSpectralDb(vibAudio, ccfg)
    _, snrVib, gateBowed = dbVib.pitchTonalMetrics(48, 0.3, 1.7, archetype="bowed_strings")
    assert snrVib >= 10.0 and gateBowed == 1.0

    # Transkun clock law: |cents| < 6c has zero drift; |cents| >= 6c applies exact 2^(cents/1200) scaling matching NeuralPiano
    t0 = transkunFrameToWallSec(0, 345, tuningCents=5.0)
    assert abs(t0 - ((345 * 1024 - 352800) / 44100.0)) < 1e-9
    t15 = transkunFrameToWallSec(3, 120, tuningCents=15.0)
    rawSamplesSeg3 = (345 * 3 + 120) * 1024 - 352800
    assert abs(t15 - (rawSamplesSeg3 / (44100.0 * (2.0 ** (15.0 / 1200.0))))) < 1e-9
    tBaroque = transkunFrameToWallSec(3, 120, tuningCents=-100.0)
    tSharp = transkunFrameToWallSec(3, 120, tuningCents=40.0)
    assert abs(tBaroque - (rawSamplesSeg3 / (44100.0 * (2.0 ** (-100.0 / 1200.0))))) < 1e-9
    assert abs(tSharp - (rawSamplesSeg3 / (44100.0 * (2.0 ** (40.0 / 1200.0))))) < 1e-9
    assert tBaroque > (rawSamplesSeg3 / 44100.0) > tSharp


def _makePolarGtNotes() -> list[NoteEvent]:
    return [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.20, offsetSec=0.60, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.70, offsetSec=1.10, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.20, offsetSec=1.60, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=1.70, offsetSec=2.10, velocity=80),
    ]


def test_s01_polar_evaluator_zero_pc_cosine_illusion() -> None:
    assert all("cosine" not in fname.lower() for fname in PolarEvaluationReport.model_fields)
    gt = _makePolarGtNotes()
    repExact = evaluatePolarTranscription(gt, gtNotes=gt)
    assert repExact.dtw88KeyF1 == 1.0 and repExact.mirEvalOnsetF1 == 1.0
    assert repExact.mirEvalOffsetF1 == 1.0 and repExact.noteDensityRatio == 1.0

    # Missing 50% of notes: exact two-sided F1 check (P=1.0, R=0.5 => F1 = 2/3, never allows 0.0!)
    repHalf = evaluatePolarTranscription(gt[:2], gtNotes=gt)
    assert repHalf.noteDensityRatio == 0.5 and abs(repHalf.mirEvalOnsetF1 - (2.0 / 3.0)) < 1e-3
    assert 0.40 <= repHalf.dtw88KeyF1 < 0.75

    repEmpty = evaluatePolarTranscription([], gtNotes=gt)
    assert repEmpty.mirEvalOnsetF1 == 0.0 and repEmpty.dtw88KeyF1 == 0.0 and repEmpty.noteDensityRatio == 0.0


def test_s01_polar_evaluator_dtw_shift_and_acoustic_grounding() -> None:
    """Verify DTW-aligned mir_eval shift recovery and acoustic grounding against HotSpectralDB."""
    gt = _makePolarGtNotes()
    shiftedPred = [
        n.model_copy(update={"onsetSec": round(n.onsetSec + 0.12, 4), "offsetSec": round(n.offsetSec + 0.12, 4)})
        for n in gt
    ]
    repRawShift = evaluatePolarTranscription(shiftedPred, gtNotes=gt, dtwAlignForMirEval=False)
    repDtwShift = evaluatePolarTranscription(shiftedPred, gtNotes=gt, dtwAlignForMirEval=True)
    assert repRawShift.mirEvalOnsetF1 == 0.0
    assert repDtwShift.dtw88KeyF1 >= 0.90 and repDtwShift.mirEvalOnsetF1 >= 0.90

    sr = 44100
    t = np.arange(int(sr * 2.4), dtype=np.float64) / sr
    audio = np.zeros_like(t, dtype=np.float32)
    s0, s1 = int(0.2 * sr), int(1.0 * sr)
    audio[s0:s1] = (0.3 * np.sin(2.0 * np.pi * 440.0 * t[s0:s1])).astype(np.float32)
    hotDb = buildHotSpectralDb(audio, CQTConfig())

    trueNote = [NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=0.20, offsetSec=1.00, velocity=80)]
    ghostNote = [NoteEvent(instrumentId="piano_rh", midiPitch=75, onsetSec=0.20, offsetSec=1.00, velocity=80)]
    bars = [ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.18, confidence=0.9)]

    repTrue = evaluatePolarTranscription(trueNote, hotDb=hotDb, residualBars=bars)
    repGhost = evaluatePolarTranscription(ghostNote, hotDb=hotDb, residualBars=bars)
    assert repTrue.polarResidualScore is not None and repGhost.polarResidualScore is not None
    assert repTrue.polarResidualScore < repGhost.polarResidualScore - 0.30
    assert repTrue.meanBarOuterResidual == 0.18
