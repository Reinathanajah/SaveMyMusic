from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig, ConductorConfig, PROJECT_ROOT, SynthesisConfig
from engine.dna.CorpusCatalog import HOLD_OUT_PATTERNS, isHeldOutPath
from engine.evaluation.PolarEvaluator import (
    PolarEvaluationReport,
    evaluatePolarTranscription,
)
from engine.Schema import DeTailRecord, NoteEvent, PedalEvent, ResidualBar
from engine.spectral.HotSpectralDB import (
    MICRO_HOP_LENGTH,
    buildHotSpectralDb,
    transkunFrameToWallSec,
)
from engine.structure.SilenceSegmenter import segmentBySilence


def test_s01_hygiene_license_and_holdout_guards() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "Response.txt" in gitignore.splitlines()

    lic = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "GNU GENERAL PUBLIC LICENSE" in lic and "Version 3" in lic
    notices = (PROJECT_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "Transkun" in notices and "YourMT3+" in notices and "MuseSounds" in notices

    for required in ("bwv_1007", "bwv_1011", "bwv_1004", "kodaly", "phenicx", "bach10", "don_juan"):
        assert required in HOLD_OUT_PATTERNS
        assert isHeldOutPath(f"D:/corpus/{required}_live.flac")

    manifestPath = PROJECT_ROOT / "data" / "training_shards" / "piano" / "manifest.json"
    if manifestPath.exists():
        manifest = json.loads(manifestPath.read_text(encoding="utf-8"))
        leaked = [
            e["piece_id"]
            for e in manifest.get("entries", [])
            if e.get("split") == "train"
            and any(k in e.get("piece_id", "").lower() for k in ("volodos", "yuja", "bumblebee", "winter_wind"))
        ]
        assert leaked == [], f"Holdout leak in manifest.json: {leaked}"


def test_s01_b1_pedal_una_corda_mapping() -> None:
    import engine.PipelineFrontend as pf

    src = inspect.getsource(pf._runNeuralFrontend)
    assert 'pedalType="una_corda"' in src
    assert 'instrumentId="piano_lh"' not in src

    p67 = PedalEvent(ccNumber=67, pedalType="una_corda", startSec=1.0, endSec=2.5)
    p64 = PedalEvent(ccNumber=64, pedalType="sustain", startSec=3.0, endSec=4.0)
    assert p67.ccNumber == 67 and p67.pedalType == "una_corda"
    assert p64.ccNumber == 64 and p64.pedalType == "sustain"


def test_s01_b4_detail_store_youtube_opus128_fallback(tmp_path: Path) -> None:
    store = DeTailStore(tmp_path / "b4_test.sqlite")
    nBins = CQTConfig().nBins
    vec264 = np.zeros(nBins, dtype=np.float32)
    vec264[117] = 1.0  # C4 bin on native fminMidi=21 (A0..C8, 264-bin) grid
    rec = DeTailRecord(
        instrumentId="violin_1",
        midiPitch=60,
        dynamic="mf@youtube_opus128",
        sampleRate=44100,
        nCqtBins=nBins,
        spectralCentroidHz=520.0,
        attackRms=0.1,
        sustainRms=0.08,
        sustainCqtNorm=1.0,
        tailDecaySec=0.4,
        harmonicRatios=[1.0, 0.5],
    )
    store.upsertTemplate("full_orchestra", rec, vec264, vec264)

    # Lossy codecProfile="social_lossy_mix" must fall back cleanly to mf@youtube_opus128 (no RuntimeError!)
    mbLossy = store.loadMultiDynamicBasis("full_orchestra", ["violin_1"], codecProfile="social_lossy_mix")
    assert mbLossy.codecProfile == "youtube_opus128"
    wSus, keys, _, _ = mbLossy.primaryLayer
    assert wSus.shape == (nBins, 1) and keys == [("violin_1", 60)]
    assert float(wSus[117, 0]) == 1.0

    # Lossless request also falls back cleanly if only youtube_opus128 exists
    mbNone = store.loadMultiDynamicBasis("full_orchestra", ["violin_1"], codecProfile="none")
    assert mbNone.codecProfile == "youtube_opus128"

    # Fail-loud invariant: stale legacy 252-bin rows must be rejected, never silently padded
    staleStore = DeTailStore(tmp_path / "stale_252.sqlite")
    vec252 = np.ones(252, dtype=np.float32)
    staleStore.upsertTemplate("legacy_preset", rec.model_copy(update={"nCqtBins": 252}), vec252, vec252)
    with pytest.raises(ValueError, match="expected 264"):
        staleStore.loadBasisMatrix("legacy_preset", ["violin_1"], dynamic="mf@youtube_opus128")

    # Verify against real calibration.sqlite if present (strict native 264-bin)
    realDb = PROJECT_ROOT / "data" / "calibration.sqlite"
    if realDb.exists():
        realStore = DeTailStore(realDb)
        if realStore.countTemplates("full_orchestra", "mf@youtube_opus128") > 0:
            mbReal = realStore.loadMultiDynamicBasis("full_orchestra", codecProfile="social_lossy_mix")
            assert mbReal.primaryLayer[0].shape[0] == nBins


def test_s01_b6_cqt_config_full_88key_and_dead_code_deleted() -> None:
    ccfg = CQTConfig()
    assert ccfg.fminMidi == 21
    assert ccfg.fmaxMidi == 108
    assert not hasattr(ccfg, "nOctaves")
    assert ccfg.nBins == 264

    # Dead code / dead knobs verified removed
    assert not (PROJECT_ROOT / "engine" / "synthesis" / "SphereVelocityShaper.py").exists()
    assert "dynamicLevels" not in SynthesisConfig.model_fields
    assert "dpComplexityPenalty" not in ConductorConfig.model_fields
    pipeSrc = (PROJECT_ROOT / "engine" / "Pipeline.py").read_text(encoding="utf-8")
    runnerSrc = (PROJECT_ROOT / "engine" / "coupled" / "CoupledGraphRunner.py").read_text(encoding="utf-8")
    assert pipeSrc.count("runConductorPass(") == 0
    assert runnerSrc.count("runConductorPass(") == 1
    assert segmentBySilence(np.zeros(100, dtype=np.float32), 44100) == [(0.0, 100 / 44100.0)]


def test_s01_hot_spectral_db_float32_hop256_and_fixed_a10() -> None:
    sr = 44100
    durSec = 2.0
    t = np.arange(int(sr * durSec), dtype=np.float64) / sr
    ccfg = CQTConfig()

    # 1. Pure A4 (440 Hz, MIDI 69) sine vs pure white noise
    sine = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    rng = np.random.default_rng(42)
    noise = (0.15 * rng.standard_normal(len(t))).astype(np.float32)

    dbSine = buildHotSpectralDb(sine, ccfg)
    dbNoise = buildHotSpectralDb(noise, ccfg)

    assert dbSine.microHopLength == MICRO_HOP_LENGTH == 256
    assert dbSine.vCqt.dtype == np.float32
    assert dbSine.pitchMagH1.dtype == np.float32 and dbSine.pitchMagH1.shape[0] == 88
    assert dbSine.pitchD2PhiS4.dtype == np.float32 and dbSine.pitchSnrDb.dtype == np.float32
    assert not hasattr(dbSine, "barCache")
    assert not hasattr(dbSine, "stftHiMag")

    # Distinct CQT bins for A0 (21), A#0 (22), B0 (23), C1 (24), and C8 (108)
    binsLowHigh = [dbSine.midiToCqtBin(p) for p in (21, 22, 23, 24, 108)]
    assert binsLowHigh == [0, 3, 6, 9, 261]

    # Fixed A10: white noise rejected (< 0.25), sine passes (>= 0.90)
    cohSine, snrSine, gateSine = dbSine.pitchTonalMetrics(69, 0.3, 1.7)
    cohNoise, snrNoise, gateNoise = dbNoise.pitchTonalMetrics(69, 0.3, 1.7)
    assert cohSine >= 0.95 and snrSine >= 25.0 and gateSine == 1.0
    assert snrNoise < 6.0 and gateNoise == 0.0
    f0, f1 = int(0.3 / ccfg.frameDurationSec), int(1.7 / ccfg.frameDurationSec)
    assert dbSine.pitchPhaseCoherence(69, f0, f1) >= 0.90
    assert dbNoise.pitchPhaseCoherence(69, f0, f1) < 0.25

    # Bowed-string vibrato (±25c @ 5.5 Hz on C3=48): SNR gate passes even when FM lowers cohS4
    f0C3 = 130.81278
    instFreq = f0C3 * (2.0 ** ((25.0 * np.sin(2.0 * np.pi * 5.5 * t)) / 1200.0))
    vibAudio = (0.3 * np.sin(2.0 * np.pi * np.cumsum(instFreq) / sr)).astype(np.float32)
    dbVib = buildHotSpectralDb(vibAudio, ccfg)
    _, snrVib, gateBowed = dbVib.pitchTonalMetrics(48, 0.3, 1.7, archetype="bowed_strings")
    assert snrVib >= 10.0 and gateBowed == 1.0

    # Transkun clock law: |cents| <= 25c has zero drift
    t0 = transkunFrameToWallSec(0, 345, tuningCents=17.0)
    assert abs(t0 - ((345 * 1024 - 352800) / 44100.0)) < 1e-9


def test_s01_polar_evaluator_zero_pc_cosine_illusion() -> None:
    # Ensure ZERO pc_cosine illusion field exists
    for fname in PolarEvaluationReport.model_fields:
        assert "cosine" not in fname.lower()

    gt = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.20, offsetSec=0.60, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.70, offsetSec=1.10, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.20, offsetSec=1.60, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=1.70, offsetSec=2.10, velocity=80),
    ]
    # Exact match
    repExact = evaluatePolarTranscription(gt, gtNotes=gt)
    assert repExact.dtw88KeyF1 == 1.0
    assert repExact.mirEvalOnsetF1 == 1.0
    assert repExact.mirEvalOffsetF1 == 1.0
    assert repExact.noteDensityRatio == 1.0

    # Missing 50% of notes must NOT look like 0.99
    repHalf = evaluatePolarTranscription(gt[:2], gtNotes=gt)
    assert repHalf.noteDensityRatio == 0.5
    assert repHalf.mirEvalOnsetF1 < 0.70 and repHalf.dtw88KeyF1 < 0.75

    # Acoustic grounding against real sine audio + HotSpectralDB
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
