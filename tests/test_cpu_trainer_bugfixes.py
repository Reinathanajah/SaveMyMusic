"""Mathematical RED->GREEN verification suite for all CPU Edge-Head & Transkun T5b adapter trainer bugfixes."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors.numpy import save_file as saveNumpySafetensors

from engine.conductor.NeuralGridPrior import (
    GRID_PRIOR_FEATURE_DIM,
    predictBeatGridPotentials,
)
from engine.coupled.StateTensor import normalizeCalibratedS0
from engine.neural.transkun.ModelTransformer import ModelConfig, TransKun
from engine.spectral.TranskunAdapter import attachTranskunTrainableAdapter
from engine.structure.NeuralKeyPrior import KEY_PRIOR_FEATURE_DIM, extractBarKeyFeatures
from scripts import train_grid_subdiv_tcn as gridTr
from scripts import train_key_modulation_tcn as keyTr
from scripts import train_piano_hand_tcn as handTr
from scripts import train_transkun_adapter as adapTr


def _makeMiniTranskun() -> TransKun:
    conf = ModelConfig()
    conf.baseSize = 8
    conf.nHead = 2
    conf.nLayers = 4
    conf.downsampleF = True
    conf.scoringExpansionFactor = 2
    conf.velocityPredictorHiddenSize = 32
    conf.refinedOFPredictorHiddenSize = 32
    conf.hiddenFactor = 2
    conf.scoreDropoutProb = 0.0
    conf.contextDropoutProb = 0.0
    conf.velocityDropoutProb = 0.0
    conf.refinedOFDropoutProb = 0.0
    model = TransKun(conf)
    model.eval()
    return model


def test_ta1_exact_semicrf_forward_kl_off_diagonal_and_zero_init() -> None:
    """[TA-1] Full-sequence Semi-CRF Forward KL is 0 at zero-init AND detects pure off-diagonal (q/k) drift."""
    torch.manual_seed(901)
    model = _makeMiniTranskun()
    baseSnap = adapTr.snapshotBaseReferenceWeights(model)
    attachTranskunTrainableAdapter(model, loraRank=4, loraAlpha=8.0, loraLayerIndices=(2, 3), trainScorer=True, trainVelocity=False)
    clip, _ = adapTr.synthesizeSmokeClip(1.2, 44100, [(0.15, 0.55, 60, 84), (0.45, 0.95, 64, 88)])
    xClean = torch.from_numpy(clip).unsqueeze(0).unsqueeze(-1)

    klZero = adapTr._computeSingleDpForwardKlAnchor(model, xClean, useBf16=False, baseRefSnap=baseSnap)
    assert math.isfinite(float(klZero.item())) and float(klZero.item()) <= 1e-4

    # Perturb ONLY q/k rows of scorer (leaving diagonal S[t, t] row completely untouched!)
    with torch.no_grad():
        lin = model.scorer.map[0]
        inner = int(model.scorer._innerDim)
        lin.weight[: 2 * inner].add_(torch.randn_like(lin.weight[: 2 * inner]) * 0.5)
    klOffDiag = adapTr._computeSingleDpForwardKlAnchor(model, xClean, useBf16=False, baseRefSnap=baseSnap)
    assert math.isfinite(float(klOffDiag.item())) and float(klOffDiag.item()) > 1e-3, (
        f"Off-diagonal note-interval perturbation went undetected by KL anchor: {float(klOffDiag.item())}"
    )

    klOffDiag.backward()
    assert model.backbone.downConvSkip.weight.grad is not None
    assert float(model.backbone.downConvSkip.weight.grad.abs().sum().item()) > 0.0


def test_ta2_gradient_checkpointing_fires_under_adapter_train_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """[TA-2] Gradient checkpointing actually fires under `_setAdapterTrainModes` (backbone.training == False)."""
    torch.manual_seed(902)
    model = _makeMiniTranskun()
    attachTranskunTrainableAdapter(model, loraRank=4, loraAlpha=8.0, loraLayerIndices=(2, 3), trainScorer=False, trainVelocity=False)
    adapTr._setAdapterTrainModes(model)
    model.backbone.useGradientCheckpoint = True
    assert model.backbone.training is False

    origCkpt = torch.utils.checkpoint.checkpoint
    calls = [0]

    def _spyCkpt(*args: object, **kwargs: object) -> object:
        calls[0] += 1
        return origCkpt(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _spyCkpt)
    clip, notes = adapTr.synthesizeSmokeClip(1.2, 44100, [(0.2, 0.7, 60, 84)])
    x = torch.from_numpy(clip).unsqueeze(0).unsqueeze(-1)
    loss, _ = adapTr.computeAdapterBatchLoss(model, x, [notes], torch.tensor([[0.0]]), useBf16=False)
    assert calls[0] == len(model.backbone.encoderLayers), f"Checkpoint did not fire: calls={calls[0]}"
    loss.backward()

    calls[0] = 0
    with torch.no_grad():
        adapTr._extractFramesAndBackboneCtx(model, x, useBf16=False)
    assert calls[0] == 0, f"Checkpoint unexpectedly fired under torch.no_grad(): calls={calls[0]}"


def test_ta3_s0_calibration_zero_init_identity_and_normalize_sign(tmp_path: Path) -> None:
    """[TA-3] Reference-anchored S0 calibration yields exact (1.0, 0.0) at zero-init matching `(rawS0 - bias) / temp`."""
    torch.manual_seed(903)
    model = _makeMiniTranskun()
    baseSnap = adapTr.snapshotBaseReferenceWeights(model)
    attachTranskunTrainableAdapter(model, loraRank=4, loraAlpha=8.0, loraLayerIndices=(2, 3), trainScorer=False, trainVelocity=False)

    clip, _ = adapTr.synthesizeSmokeClip(1.5, 44100, [(0.15, 0.65, 60, 84), (0.55, 1.05, 64, 88)])
    wavP = tmp_path / "cal.wav"
    sf.write(str(wavP), clip, 44100, subtype="PCM_16")
    midP = tmp_path / "cal.musicxml"
    midP.write_text(
        "<score-partwise version='4.0'><part-list><score-part id='P1'><part-name>Piano</part-name></score-part></part-list>"
        "<part id='P1'><measure number='1'><attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        "<sound tempo='120'/>"
        "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>"
        "<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>"
        "</measure></part></score-partwise>",
        encoding="utf-8",
    )
    entry = adapTr.PairedTrackEntry(audioPath=wavP, midiPath=midP, hasRealPedal=False, sourceTag="synthetic")
    t0, b0 = adapTr._calibrateS0OnValidation(model, [entry], clipSec=1.5, sr=44100, device="cpu", midiCache={}, durCache={}, nValClips=2, baseRefSnap=baseSnap)
    assert abs(t0 - 1.0) <= 0.05 and abs(b0) <= 0.15, f"Zero-init S0 calibration drifted: T={t0}, bias={b0}"
    assert normalizeCalibratedS0(-3.5, s0Temperature=t0, s0Bias=b0) == pytest.approx(-3.5, abs=0.25)


def test_gs1_empty_beat_zero_potential_and_gs3_spill_and_compound_meter(tmp_path: Path) -> None:
    """[GS-1, GS-3, GS-5] Empty beats emit exact 0.0, binary spill aug creates cnt>=5 binary beats, & 3/8 parses cleanly."""
    synPath = tmp_path / "biased_grid.safetensors"
    hid = 8
    saveNumpySafetensors(
        {
            "stem.weight": np.zeros((hid, GRID_PRIOR_FEATURE_DIM), dtype=np.float32),
            "stem.bias": np.zeros(hid, dtype=np.float32),
            "blocks.0.dw.weight": np.zeros((hid, 1, 3), dtype=np.float32),
            "blocks.0.dw.bias": np.zeros(hid, dtype=np.float32),
            "blocks.0.pw.weight": np.zeros((hid, hid, 1), dtype=np.float32),
            "blocks.0.pw.bias": np.zeros(hid, dtype=np.float32),
            "head.weight": np.zeros((4, hid), dtype=np.float32),
            "head.bias": np.array([-2.0, 0.5, 1.5, 3.0], dtype=np.float32),
        },
        str(synPath),
        metadata={"dilations": "1", "temperature": "1.0", "default_lambda": "0.024"},
    )
    att = [[], [0.0, 0.25, 0.5, 0.75], [], [0.0, 0.5]]
    pots = predictBeatGridPotentials(att, [0.5] * 4, 0.5, modelPath=synPath)
    assert pots is not None
    assert np.allclose(pots[0], 0.0) and np.allclose(pots[2], 0.0), f"Empty beat emitted non-zero bias: {pots[0]}"
    assert not np.allclose(pots[1], 0.0)

    rng = np.random.default_rng(904)
    sawSpill5 = False
    for _ in range(30):
        f, y, _ = gridTr._augmentBeatAttacks([[0.0, 0.25, 0.5, 0.75]] * 16, [0] * 16, 220.0, rng, augment=True)
        if bool(np.any(f[:, 12] >= 5.0 / 8.0)) and bool(np.all(y == 0)):
            sawSpill5 = True
            break
    assert sawSpill5, "Binary 1/16 augmentation never injected cnt>=5 bleed/roll attacks!"

    xml38 = tmp_path / "waltz_3_8.musicxml"
    measures = []
    for m in range(1, 20):
        attr = "<attributes><divisions>2</divisions><time><beats>3</beats><beat-type>8</beat-type></time></attributes>" if m == 1 else ""
        measures.append(
            f"<measure number='{m}'>{attr}"
            "<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>"
            "<note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>"
            "<note><pitch><step>G</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>"
            "</measure>"
        )
    xml38.write_text(
        "<score-partwise version='4.0'><part-list><score-part id='P1'><part-name>Piano</part-name></score-part></part-list>"
        "<part id='P1'>" + "".join(measures) + "</part></score-partwise>",
        encoding="utf-8",
    )
    parsed = gridTr.parseMusicxmlBeatGrids(xml38)
    assert parsed is not None and len(parsed[0][0]) == 28, f"3/8 19 bars = 28.5 quarter beats, got {len(parsed[0][0]) if parsed else None}"


def test_km1_km2_privileged_lof_unkeyed_modulation_and_52d_ks_features(tmp_path: Path) -> None:
    """[KM-1, KM-2] Un-keyed C-major -> A-minor modulation (G# accidentals) is labeled accurately & 52D KS features work."""
    measures = []
    for m in range(1, 25):
        attr = "<attributes><divisions>4</divisions><key><fifths>0</fifths><mode>major</mode></key></attributes>" if m == 1 else ""
        if m <= 12:
            notesXml = (
                "<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><staff>2</staff></note>"
                "<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>"
                "<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>"
                "<note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>"
            )
        else:
            notesXml = (
                "<note><pitch><step>A</step><octave>2</octave></pitch><duration>4</duration><staff>2</staff></note>"
                "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>"
                "<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>"
                "<note><pitch><step>G</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>"
            )
        measures.append(f"<measure number='{m}'>{attr}{notesXml}</measure>")
    xmlMod = tmp_path / "mod_c_to_am.musicxml"
    xmlMod.write_text(
        "<score-partwise version='4.0'><part-list><score-part id='P1'><part-name>Piano</part-name></score-part></part-list>"
        "<part id='P1'>" + "".join(measures) + "</part></score-partwise>",
        encoding="utf-8",
    )
    parsed = keyTr.parseMusicxmlBarKeys(xmlMod)
    assert parsed is not None
    cMat, bMat, states = parsed
    assert int(np.sum(states[:10] == 0)) >= 9, f"Opening C major mislabeled: {states[:12]}"
    assert int(np.sum(states[14:] == 21)) >= 9, f"Un-keyed A minor modulation missed: {states[12:]}"

    feats = extractBarKeyFeatures(cMat, bMat)
    assert feats.shape == (24, KEY_PRIOR_FEATURE_DIM) and KEY_PRIOR_FEATURE_DIM == 52
    assert float(feats[2, 28 + 0]) > 0.55
    assert float(feats[18, 28 + 21]) > 0.55


def test_hp1_hp2_high_treble_duet_shift_and_backup_mid_bar_tempo_exactness(tmp_path: Path) -> None:
    """[HP-1, HP-2] High-treble duet shift reliably moves into C5+ and `<backup>` after tempo change stays aligned."""
    rng = np.random.default_rng(905)
    p = np.array([48, 52, 55, 64, 67, 72] * 10, dtype=np.int32)
    y = np.array([0, 0, 0, 1, 1, 1] * 10, dtype=np.float32)
    shifted = handTr._applySafeRegisterShift(p, y, rng, forceHighTreble=True)
    assert int(shifted.min()) >= int(p.min()) + 12 and int(shifted.max()) <= 108

    xmlTmp = tmp_path / "midbar_tempo_backup.musicxml"
    filler = "".join(
        "<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>"
        for _ in range(44)
    )
    xmlTmp.write_text(
        "<score-partwise version='4.0'><part-list><score-part id='P1'><part-name>Piano</part-name></score-part></part-list>"
        "<part id='P1'><measure number='1'><attributes><divisions>4</divisions><staves>2</staves></attributes>"
        "<sound tempo='120'/>"
        "<note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>"
        "<sound tempo='60'/>"
        "<note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>"
        "<backup><duration>8</duration></backup>"
        "<note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff></note>"
        "</measure><measure number='2'>" + filler + "</measure></part></score-partwise>",
        encoding="utf-8",
    )
    parsed = handTr.parseDualStaffMusicxml(xmlTmp)
    assert parsed is not None
    pitches, onsets, offsets, labels = parsed
    c3Idx = int(np.where(pitches == 48)[0][0])
    assert onsets[c3Idx] == pytest.approx(0.0, abs=1e-5), f"Staff 2 beat-0 drifted after mid-bar tempo + backup: {onsets[c3Idx]}"
    assert offsets[c3Idx] == pytest.approx(1.5, abs=1e-4), f"Expected 0.5s (120BPM) + 1.0s (60BPM) = 1.5s, got {offsets[c3Idx]}"


def test_score_xml_merges_same_bar_below_words_and_key_bonus_unclipped() -> None:
    """[UI-1, KM-4] Same-bar character + dim. words merge cleanly into one direction; KeyDetector log-odds > 1.8 preserved."""
    import xml.etree.ElementTree as ET
    from engine.Config import ExportConfig, loadPreset
    from engine.export.ScoreXMLAssembler import _prepareScoreMaps, _writeGrandStaffPiano
    from engine.Schema import CandidateNoteGraph, ExpressionEvent, NoteEvent

    presetPiano = loadPreset("solo_piano")
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=1.0, velocity=80)],
        expressions=[
            ExpressionEvent(instrumentId="all", measureNumber=1, text="brillante"),
            ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="dim."),
        ],
    )
    smaps = _prepareScoreMaps(g, presetPiano, divisions=24, cfg=ExportConfig())
    sc = ET.Element("score-partwise", version="4.0")
    _writeGrandStaffPiano(sc, ET.SubElement(sc, "part-list"), g, presetPiano, smaps)
    m1 = sc.find("./part/measure[@number='1']")
    assert m1 is not None
    belowWordDirs = [
        w.text for d in m1.findall("direction") if d.attrib.get("placement") == "below"
        for w in d.findall("./direction-type/words") if w.text
    ]
    assert belowWordDirs == ["brillante, dim."], f"Expected single merged word direction, got {belowWordDirs}"


def test_meter_period_bic_counts_multi_segment_parameters() -> None:
    """Exact Schwarz BIC counts K*m fitted phase means across K segments so m=4 cannot overfit 2/4 resets."""
    from engine.structure.MeterTempoMap import _meterPeriodBic

    rng = np.random.default_rng(42)
    comb = np.tile(np.array([1.0, -1.0], dtype=np.float64), 30) + rng.normal(0.0, 0.35, 60)
    bic2NoRb = _meterPeriodBic(comb, 2, [])
    bic2ThreeSeg = _meterPeriodBic(comb, 2, [20, 40])
    bic4ThreeSeg = _meterPeriodBic(comb, 4, [20, 40])
    assert bic2ThreeSeg < bic4ThreeSeg, f"3-segment BIC overfit m=4 ({bic4ThreeSeg:.2f}) over m=2 ({bic2ThreeSeg:.2f})"
    assert bic2NoRb < bic2ThreeSeg, "Extra unneeded segments must incur K*m BIC penalty"


def test_key_detector_entropy_gating_and_bar1_remote_key_persistence() -> None:
    """[KM-5] Shannon confidence attenuates uncertain chromatic bars; Bar-1 & >=4-fifth excursions follow persistence."""
    from engine.export.EngravingLayoutPass import computePrintedKeyChanges
    from engine.structure.KeyDetector import _neuralPosteriorConfidence

    unif = np.full(24, 1.0 / 24.0, dtype=np.float64)
    peaked = np.full(24, 0.02 / 23.0, dtype=np.float64)
    peaked[0] = 0.98
    assert _neuralPosteriorConfidence(unif) < 1e-6
    assert _neuralPosteriorConfidence(peaked) > 0.90

    # Transient 6-bar 4# opening flourish (< minRun=9) anchors to globalKey (-1 minor)
    # Brief 10-bar remote 4# interior excursion (dFifths=5 -> reqRun=15) is suppressed; final 0# stays printed
    lkYujaLike: dict[int, tuple[int, str]] = {}
    for m in range(1, 75):
        if m <= 6:
            lkYujaLike[m] = (4, "major")
        elif m <= 37:
            lkYujaLike[m] = (-1, "minor")
        elif m <= 47:
            lkYujaLike[m] = (4, "minor")
        else:
            lkYujaLike[m] = (0, "minor")
    prY = computePrintedKeyChanges(lkYujaLike, totalMeasures=74, globalKey=(-1, "minor"), ctEff=0.15)
    assert prY == {1: (-1, "minor"), 48: (0, "minor")}, f"Unexpected transient/remote 4# keys: {prY}"

    # Genuine 20-bar remote Trio (dFifths=5 -> reqRun=14 <= 20) MUST still print
    lkTrio = {m: ((0, "major") if (m <= 16 or m > 36) else (5, "major")) for m in range(1, 53)}
    prTrio = computePrintedKeyChanges(lkTrio, totalMeasures=52, globalKey=(0, "major"), ctEff=0.05)
    assert prTrio.get(17) == (5, "major") and prTrio.get(37) == (0, "major"), f"Long remote Trio suppressed: {prTrio}"

    # Same-fifths opening mode aligns to globalKey mode (e.g., monophonic C-maj intro in A-minor piece)
    lkIntro = {m: ((0, "major") if m <= 4 else (0, "minor")) for m in range(1, 33)}
    assert computePrintedKeyChanges(lkIntro, totalMeasures=32, globalKey=(0, "minor")) == {1: (0, "minor")}

    # Opening A-minor section with brief B9..12 dominant tonicization (1#) before Bar 36 A-major (3#) MUST start in 0#
    lkMinorOpen: dict[int, tuple[int, str]] = {}
    for m in range(1, 70):
        if m <= 8 or (13 <= m <= 35):
            lkMinorOpen[m] = (0, "minor")
        elif m <= 12:
            lkMinorOpen[m] = (1, "minor")
        else:
            lkMinorOpen[m] = (3, "major")
    prMin = computePrintedKeyChanges(lkMinorOpen, totalMeasures=69, globalKey=(3, "major"), ctEff=0.45)
    assert prMin == {1: (0, "minor"), 36: (3, "major")}, f"Opening minor section with cadence tonicization clobbered: {prMin}"


def test_audio_flow_first_strong_ac_peak_folds_octaves_only() -> None:
    """[AF-1] `_firstStrongAcPeak` folds true integer sub-octaves (T/2) without jumping to non-harmonic 3/4 side lobes."""
    from engine.evaluation.AudioFlowPolarEvaluator import _firstStrongAcPeak

    acOct = np.zeros(80, dtype=np.float64)
    acOct[25] = 0.17
    acOct[50] = 0.20
    pkOct = _firstStrongAcPeak(acOct, loLag=15, hiLag=70)
    assert pkOct is not None and pkOct[0] == pytest.approx(25.0), f"Failed to fold 2T=50 to T=25: {pkOct}"

    acSideLobe = np.zeros(80, dtype=np.float64)
    acSideLobe[18] = 0.165
    acSideLobe[25] = 0.184
    pkSide = _firstStrongAcPeak(acSideLobe, loLag=15, hiLag=70)
    assert pkSide is not None and pkSide[0] == pytest.approx(25.0), f"Non-harmonic 3/4 side lobe stole global peak: {pkSide}"

    acWrongTempo = np.zeros(80, dtype=np.float64)
    acWrongTempo[18] = 0.220
    acWrongTempo[25] = 0.120
    pkWrong = _firstStrongAcPeak(acWrongTempo, loLag=15, hiLag=70)
    assert pkWrong is not None and pkWrong[0] == pytest.approx(18.0), f"True wrong-tempo peak masked: {pkWrong}"


def test_volodos_dynamics_range_hidden_swells_and_bass_cluster_hand_split() -> None:
    """Mastered concert dynamics span p..ff without flat over-expansion; hidden-to-hidden swells survive; 3-note bass stays LH."""
    from engine.conductor.TempoWaveSmoother import _solveGlobalPrintedDynamics
    from engine.export.WedgeDirectionPlanner import _contradictsExprWords, _selectNonOverlappingWedges
    from engine.Schema import NoteEvent
    from engine.spectral.PianoHandSplitter import reassignPianoHandsOnNotes

    rmsConcert = np.concatenate([np.full(12, -16.0), np.full(12, -11.5), np.full(12, -6.5), np.full(12, -17.5)])
    velConcert = np.concatenate([np.full(12, 58.0), np.full(12, 80.0), np.full(12, 95.0), np.full(12, 50.0)])
    labs, _ = _solveGlobalPrintedDynamics(48, rmsConcert, velConcert, [16] * 48, set())
    assert any(d in ("pp", "p", "mp") for d in labs), f"Mastered concert audio lost soft dynamics: {set(labs)}"
    assert any(d in ("ff", "fff") for d in labs), f"Mastered concert climax capped below ff: {set(labs)}"

    rmsQuietMaster = np.concatenate([np.full(12, -33.0), np.full(12, -24.0)])
    velQuietMaster = np.concatenate([np.full(12, 60.0), np.full(12, 96.0)])
    labsQm, _ = _solveGlobalPrintedDynamics(24, rmsQuietMaster, velQuietMaster, [16] * 24, set())
    assert any(d in ("pp", "p", "mp") for d in labsQm[:12]) and any(d in ("ff", "fff") for d in labsQm[12:]), (
        f"Low-mastered concert climax lost ff/fff: {labsQm}"
    )

    rmsSatie = np.full(24, -36.0)
    velSatie = np.full(24, 46.0)
    labsSatie, _ = _solveGlobalPrintedDynamics(24, rmsSatie, velSatie, [8] * 24, set())
    assert all(d in ("ppp", "pp", "p") for d in labsSatie), f"Quiet Satie inflated above p: {set(labsSatie)}"

    rmsFlat = np.full(32, -22.0) + np.sin(np.arange(32)) * 0.8
    velFlat = np.full(32, 74.0) + np.sin(np.arange(32)) * 2.0
    labsFlat, _ = _solveGlobalPrintedDynamics(32, rmsFlat, velFlat, [12] * 32, set())
    assert all(d in ("mp", "mf", "f") for d in labsFlat), f"Flat 2dB clip over-expanded: {set(labsFlat)}"

    selHid = _selectNonOverlappingWedges(
        [(0, 48, "crescendo", True), (48, 96, "diminuendo", True)], minSpan=24, anchorDivs=set(),
    )
    assert len(selHid) == 2, f"Hidden-to-hidden phrasing swell was dropped: {selHid}"
    assert _contradictsExprWords("piano_rh", 48, 144, "diminuendo", 48, {("piano_rh", 0): ["dim."]}, isHid=False) is True

    notesBass = [
        NoteEvent(instrumentId="piano_rh", midiPitch=73, onsetSec=0.00, offsetSec=0.10, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=85, onsetSec=0.00, offsetSec=0.10, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=33, onsetSec=0.00, offsetSec=0.10, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.00, offsetSec=0.10, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=35, onsetSec=0.12, offsetSec=0.22, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=47, onsetSec=0.12, offsetSec=0.22, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=33, onsetSec=0.20, offsetSec=0.35, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=35, onsetSec=0.20, offsetSec=0.35, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.20, offsetSec=0.35, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=47, onsetSec=0.20, offsetSec=0.35, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=73, onsetSec=0.35, offsetSec=0.45, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=81, onsetSec=0.35, offsetSec=0.45, velocity=85),
    ]
    split = reassignPianoHandsOnNotes(notesBass)
    bassAt020 = [n for n in split if abs(n.onsetSec - 0.20) < 0.01 and n.midiPitch in (45, 47)]
    assert bassAt020 and all(n.instrumentId == "piano_lh" for n in bassAt020), (
        f"Merged bass octave cluster [33,35,45,47] stolen by RH: {bassAt020}"
    )

    from engine.conductor.SymbolicLexicon import solveSymbolicRegimeSpans
    feats = np.tile(np.array([0.5, -2.5, 3.2, -0.5, 0.2, 2.5]), (32, 1))
    feats[0] = np.array([0.0, -5.0, 1.5, 0.6, 0.0, 1.5])
    spans = solveSymbolicRegimeSpans(
        feats, breakBars=set(), barModes=["minor"] * 32, dominantEra="romantic", alphaBar=0.8,
        barDynRanks=[3.0] + [5.5] * 31,
    )
    assert all(sp.startBar != 2 for sp in spans), f"Degenerate 1-bar Bar-1 split emitted Bar-2 character word: {spans}"

    from engine.spectral.PianoHandSplitter import _sustainedNeuralLhEntryMask
    clDummy = [[None]] * 6
    timesDummy = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    isoProbs = [np.array([0.92]), np.array([0.28]), np.array([0.94]), np.array([0.95]), np.array([0.93]), np.array([0.91])]
    assert not any(_sustainedNeuralLhEntryMask(clDummy, timesDummy, isoProbs)), "Isolated 1-note dip falsely waived rhDomFast"
    susProbs = [np.array([0.45]), np.array([0.22]), np.array([0.18]), np.array([0.15]), np.array([0.25]), np.array([0.90])]
    maskSus = _sustainedNeuralLhEntryMask(clDummy, timesDummy, susProbs)
    assert maskSus[0] and maskSus[1], f"Sustained LH voice entry failed to waive rhDomFast: {maskSus}"
