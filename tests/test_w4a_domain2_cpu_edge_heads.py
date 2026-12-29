"""Fail-loud RED->GREEN verification suite for Wave 4A Domain-2 CPU Edge Heads (E-H3 v3, E-H4, E-H5)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.conductor.GridViterbiDP import extractBeatAttackGrid, selectOptimalBeatGridsDp
from engine.conductor.NeuralGridPrior import (
    DEFAULT_GRID_PRIOR_MODEL_PATH,
    GRID_PRIOR_DILATIONS,
    GRID_PRIOR_FEATURE_DIM,
    extractBeatGridFeatures,
    loadNeuralGridPrior,
    predictBeatGridPotentials,
)
from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent

BLIND_HOLDOUT_SAMPLES: tuple[str, ...] = (
    "data/blind_benchmarks/chopin_winter_wind/hidden_ground_truth.musicxml",
    "Kissin_Chopin_Op25_No11.musicxml",
    "Volodos_Turkish_March_K331.musicxml",
    "Yuja_Wang_Bumblebee.musicxml",
    "ASAP/Bach/Prelude/bwv_846/xml_score.musicxml",
    "ASAP/Bach/Fugue/bwv_866/xml_score.musicxml",
    "ASAP/Beethoven/Piano_Sonatas/14-3/xml_score.musicxml",
    "ASAP/Chopin/Ballades/1/xml_score.musicxml",
    "ASAP/Debussy/Pour_le_piano/1/xml_score.musicxml",
    "ASAP/Mozart/Piano_Sonatas/12-1/xml_score.musicxml",
)


def _mkNote(
    pitch: int,
    onset: float,
    offset: float,
    inst: str = "piano_rh",
    vel: int = 80,
    voice: int = 1,
) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        velocity=vel,
        rawVelocity=vel,
        rawDurationSec=max(0.01, offset - onset),
        confidence=0.92,
        voice=voice,
    )


def _mkGraph(
    notes: list[NoteEvent],
    *,
    tempoBpm: float = 120.0,
    timeSigNum: int = 4,
    timeSigDen: int = 4,
    durationSec: float = 8.0,
    pedals: list[PedalEvent] | None = None,
) -> CandidateNoteGraph:
    spb = 60.0 / tempoBpm
    bts = [round(k * spb, 4) for k in range(int(round(durationSec / spb)) + 1)]
    counts: dict[str, int] = {"piano_rh": 0, "piano_lh": 0}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=durationSec,
        tempoBpm=tempoBpm,
        timeSigNum=timeSigNum,
        timeSigDen=timeSigDen,
        beatTimesSec=bts,
        downbeatBeatIndices=list(range(0, len(bts), timeSigNum)),
        notes=notes,
        notesPerInstrument=counts,
        pedals=pedals or [],
    )


def test_w4a_01_eh3_grid_subdiv_v3_npz_chord_atomic_speed_and_fallback(tmp_path: Path) -> None:
    """[W4A-01] E-H3 v3 pure-NumPy .npz (<65KB, val_acc>=0.91, <5ms) syncs with ChordClusterSSOT and falls back cleanly."""
    assert DEFAULT_GRID_PRIOR_MODEL_PATH.suffix == ".npz", (
        f"Expected pure-NumPy .npz default artifact for E-H3 v3, got {DEFAULT_GRID_PRIOR_MODEL_PATH}"
    )
    assert DEFAULT_GRID_PRIOR_MODEL_PATH.is_file(), f"Missing trained E-H3 v3 artifact: {DEFAULT_GRID_PRIOR_MODEL_PATH}"
    sizeKb = DEFAULT_GRID_PRIOR_MODEL_PATH.stat().st_size / 1024.0
    assert sizeKb < 65.0, f"E-H3 v3 artifact {sizeKb:.1f} KB exceeds 65 KB budget"

    with np.load(str(DEFAULT_GRID_PRIOR_MODEL_PATH), allow_pickle=False) as z:
        valAcc = float(z["meta_val_acc"].item())
        nParams = int(z["meta_params"].item())
    assert valAcc >= 0.91, f"E-H3 v3 Val Acc {valAcc:.4f} < 0.91 target"
    assert 12000 <= nParams <= 20000, f"E-H3 v3 param count {nParams} outside ~15.2K target"

    w = loadNeuralGridPrior(DEFAULT_GRID_PRIOR_MODEL_PATH)
    assert w is not None and len(w.blocks) == len(GRID_PRIOR_DILATIONS)
    assert loadNeuralGridPrior(tmp_path / "absent_grid.npz") is None
    assert predictBeatGridPotentials([[0.0, 0.25, 0.5, 0.75]], [0.5], 0.5, modelPath=tmp_path / "absent_grid.npz") is None

    corruptPath = tmp_path / "corrupt_grid.npz"
    np.savez(str(corruptPath), **{"stem.weight": np.full((8, GRID_PRIOR_FEATURE_DIM), np.nan, dtype=np.float32)})
    with pytest.raises(ValueError):
        loadNeuralGridPrior(corruptPath)

    att200 = [[0.0, 0.25, 0.50, 0.75] for _ in range(200)]
    durs200 = [0.5] * 200
    _ = predictBeatGridPotentials(att200, durs200, 0.5, weights=w)
    t0 = time.perf_counter()
    pots = predictBeatGridPotentials(att200, durs200, 0.5, weights=w)
    elapsedMs = (time.perf_counter() - t0) * 1000.0
    assert pots is not None and pots.shape == (200, 4) and bool(np.all(np.isfinite(pots)))
    assert float(pots.min()) >= -0.0361 and float(pots.max()) <= 0.0521
    assert elapsedMs < 5.0, f"E-H3 v3 inference too slow: {elapsedMs:.2f} ms >= 5.0 ms"

    spb = 60.0 / 132.0
    bts = [k * spb for k in range(17)]
    rolledNotes: list[NoteEvent] = []
    for bi in range(16):
        for k in range(4):
            tBase = (bi + 0.25 * k) * spb
            for j, p in enumerate((60, 64, 67)):
                rolledNotes.append(_mkNote(p, tBase + j * 0.011, tBase + j * 0.011 + 0.09))
    extracted = extractBeatAttackGrid(rolledNotes, tempoBpm=132.0, totalBeats=16, beatTimesSec=bts)
    assert all(len(a) == 4 for a in extracted), f"ChordClusterSSOT failed to collapse rolled chords: {[len(a) for a in extracted]}"
    grids = selectOptimalBeatGridsDp(rolledNotes, tempoBpm=132.0, totalBeats=16, beatTimesSec=bts)
    assert grids == ["1/16"] * 16, f"E-H3 v3 + DP misclassified rolled 16ths: {grids}"

    from scripts.TrainGridSubdivTCN import _augmentBeatNoteEvents, isTranskunHoldoutPath

    for ho in BLIND_HOLDOUT_SAMPLES:
        assert isTranskunHoldoutPath(ho), f"TrainGridSubdivTCN leaked holdout path: {ho}"
    rng = np.random.default_rng(42)
    sampleNotes = [
        (bi + 0.25 * k, 0.20, 60 + j * 4)
        for bi in range(16)
        for k in range(4)
        for j in range(3)
    ]
    augFeats, augLab, augValid = _augmentBeatNoteEvents(sampleNotes, [0] * 16, 132.0, rng, augment=True)
    assert augFeats.shape == (16, GRID_PRIOR_FEATURE_DIM) and bool(np.all(np.isfinite(augFeats)))
    assert augLab.shape == (16,) and float(np.sum(augValid)) == 16.0
    assert float(np.median(augFeats[:, 12])) <= 5.0 / 8.0


def test_w4a_02_eh4_ornament_cadenza_tcn_invariants_speed_fallback_and_wiring(tmp_path: Path) -> None:
    """[W4A-02] E-H4 pure-NumPy .npz (<80KB, ~20K params, <5ms) is gDur-immune, bounded, & has exact None fallback."""
    from engine.conductor.NeuralOrnamentPrior import (
        DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
        ORNAMENT_PRIOR_CLASSES,
        ORNAMENT_PRIOR_FEATURE_DIM,
        extractOrnamentStageFeatures,
        loadNeuralOrnamentPrior,
        predictOrnamentPosteriors,
    )
    from scripts.TrainOrnamentCadenzaTCN import isTranskunHoldoutPath as ornHoldout

    for ho in BLIND_HOLDOUT_SAMPLES:
        assert ornHoldout(ho), f"TrainOrnamentCadenzaTCN leaked holdout path: {ho}"

    assert DEFAULT_ORNAMENT_PRIOR_MODEL_PATH.suffix == ".npz"
    assert DEFAULT_ORNAMENT_PRIOR_MODEL_PATH.is_file(), f"Missing E-H4 model: {DEFAULT_ORNAMENT_PRIOR_MODEL_PATH}"
    sizeKb = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH.stat().st_size / 1024.0
    assert sizeKb < 80.0, f"E-H4 artifact {sizeKb:.1f} KB exceeds 80 KB budget"
    assert ORNAMENT_PRIOR_CLASSES == ("normal", "acciaccatura", "arp_roll", "free_cadenza")

    with np.load(str(DEFAULT_ORNAMENT_PRIOR_MODEL_PATH), allow_pickle=False) as z:
        nParams = int(z["meta_params"].item())
    assert 14000 <= nParams <= 24000, f"E-H4 param count {nParams} outside ~20K target"

    w = loadNeuralOrnamentPrior(DEFAULT_ORNAMENT_PRIOR_MODEL_PATH)
    assert w is not None
    assert loadNeuralOrnamentPrior(tmp_path / "absent_orn.npz") is None
    corruptPath = tmp_path / "corrupt_orn.npz"
    np.savez(str(corruptPath), **{"stem.weight": np.full((8, ORNAMENT_PRIOR_FEATURE_DIM), np.nan, dtype=np.float32)})
    with pytest.raises(ValueError):
        loadNeuralOrnamentPrior(corruptPath)

    spb = 0.50
    bounds = [(m + 1, m * 2.0, (m + 1) * 2.0) for m in range(50)]
    notes400 = [
        _mkNote(60 + (i % 12), round(i * 0.25, 4), round(i * 0.25 + 0.18, 4))
        for i in range(400)
    ]
    idxs400 = list(range(len(notes400)))
    stages400 = [[i] for i in idxs400]
    featsDry = extractOrnamentStageFeatures(notes400, stages400, [k * spb for k in range(201)], bounds, spb)
    notesPedaled = [n.model_copy(update={"offsetSec": n.onsetSec + 1.8}) for n in notes400]
    featsPed = extractOrnamentStageFeatures(notesPedaled, stages400, [k * spb for k in range(201)], bounds, spb)
    assert featsDry.shape == (400, ORNAMENT_PRIOR_FEATURE_DIM) and bool(np.all(np.isfinite(featsDry)))
    assert np.allclose(featsDry, featsPed, atol=0.0), "E-H4 features must be 100% invariant to pedaled gDur!"

    _ = predictOrnamentPosteriors(notes400, stages400, [k * spb for k in range(201)], bounds, spb, weights=w)
    t0 = time.perf_counter()
    probs = predictOrnamentPosteriors(notes400, stages400, [k * spb for k in range(201)], bounds, spb, weights=w)
    elapsedMs = (time.perf_counter() - t0) * 1000.0
    assert probs is not None and probs.shape == (400, 4) and bool(np.all(np.isfinite(probs)))
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)
    assert elapsedMs < 5.0, f"E-H4 inference too slow: {elapsedMs:.2f} ms >= 5.0 ms"

    graceNotes = [
        _mkNote(45, 0.0, 0.4, inst="piano_lh"),
        _mkNote(52, 2.000, 2.180, inst="piano_lh", vel=74),
        _mkNote(53, 2.032, 2.250, inst="piano_lh", vel=82),
        _mkNote(60, 0.0, 0.5, inst="piano_rh"),
        _mkNote(67, 2.500, 2.950, inst="piano_rh"),
    ]
    gGrace = _mkGraph(graceNotes, tempoBpm=120.0, durationSec=4.0)
    gNone, ornsNone = promoteHigherOrderOrnaments(gGrace, ornamentPriorPath=None)
    gMissing, ornsMissing = promoteHigherOrderOrnaments(gGrace, ornamentPriorPath=tmp_path / "absent_orn.npz")
    assert ornsNone == ornsMissing and gNone.notes == gMissing.notes, "Fallback parity broken when E-H4 .npz absent"

    gNeural, ornsNeural = promoteHigherOrderOrnaments(gGrace, ornamentPriorPath=DEFAULT_ORNAMENT_PRIOR_MODEL_PATH)
    assert [n.onsetSec for n in gNeural.notes] == [n.onsetSec for n in gGrace.notes]
    assert any(o.ornamentType == "acciaccatura" for o in ornsNeural)


def test_w4a_03_eh5_voice_allocation_tcn_invariants_kissin_b03_and_bach_fugue(tmp_path: Path) -> None:
    """[W4A-03] E-H5 pure-NumPy .npz (<80KB, ~20K params, <5ms) protects Kissin B03 and cleanly splits 2-voice fugues."""
    from engine.calibration.NeuralVoicePrior import (
        DEFAULT_VOICE_PRIOR_MODEL_PATH,
        VOICE_PRIOR_FEATURE_DIM,
        extractVoiceNoteFeatures,
        loadNeuralVoicePrior,
        predictVoiceAllocationProbs,
    )
    from scripts.TrainVoiceAllocationTCN import isTranskunHoldoutPath as voiceHoldout

    for ho in BLIND_HOLDOUT_SAMPLES:
        assert voiceHoldout(ho), f"TrainVoiceAllocationTCN leaked holdout path: {ho}"

    assert DEFAULT_VOICE_PRIOR_MODEL_PATH.suffix == ".npz"
    assert DEFAULT_VOICE_PRIOR_MODEL_PATH.is_file(), f"Missing E-H5 model: {DEFAULT_VOICE_PRIOR_MODEL_PATH}"
    sizeKb = DEFAULT_VOICE_PRIOR_MODEL_PATH.stat().st_size / 1024.0
    assert sizeKb < 80.0, f"E-H5 artifact {sizeKb:.1f} KB exceeds 80 KB budget"

    with np.load(str(DEFAULT_VOICE_PRIOR_MODEL_PATH), allow_pickle=False) as z:
        nParams = int(z["meta_params"].item())
    assert 14000 <= nParams <= 24000, f"E-H5 param count {nParams} outside ~20K target"

    w = loadNeuralVoicePrior(DEFAULT_VOICE_PRIOR_MODEL_PATH)
    assert w is not None
    assert loadNeuralVoicePrior(tmp_path / "absent_voice.npz") is None
    corruptPath = tmp_path / "corrupt_voice.npz"
    np.savez(str(corruptPath), **{"stem.weight": np.full((8, VOICE_PRIOR_FEATURE_DIM), np.nan, dtype=np.float32)})
    with pytest.raises(ValueError):
        loadNeuralVoicePrior(corruptPath)

    notes400 = [
        _mkNote(60 + (i % 12), round(i * 0.20, 4), round(i * 0.20 + 0.18, 4))
        for i in range(400)
    ]
    feats400 = extractVoiceNoteFeatures(notes400, effChordWindow=0.035, localSpb=0.5)
    assert feats400.shape == (400, VOICE_PRIOR_FEATURE_DIM) and bool(np.all(np.isfinite(feats400)))
    _ = predictVoiceAllocationProbs(notes400, effChordWindow=0.035, localSpb=0.5, weights=w)
    t0 = time.perf_counter()
    pred = predictVoiceAllocationProbs(notes400, effChordWindow=0.035, localSpb=0.5, weights=w)
    elapsedMs = (time.perf_counter() - t0) * 1000.0
    assert pred is not None
    pSplit, pV2 = pred
    assert pSplit.shape == (400,) and pV2.shape == (400,)
    assert bool(np.all(np.isfinite(pSplit))) and bool(np.all(np.isfinite(pV2)))
    assert 0.0 <= float(pSplit.min()) <= float(pSplit.max()) <= 1.0
    assert 0.0 <= float(pV2.min()) <= float(pV2.max()) <= 1.0
    assert elapsedMs < 5.0, f"E-H5 inference too slow: {elapsedMs:.2f} ms >= 5.0 ms"

    kissinB03 = [
        _mkNote(64, 0.00, 0.45, inst="piano_rh", vel=78),
        _mkNote(60, 0.00, 1.05, inst="piano_rh", vel=74),
        _mkNote(55, 0.00, 1.05, inst="piano_rh", vel=72),
        _mkNote(64, 0.95, 1.40, inst="piano_rh", vel=78),
        _mkNote(60, 0.95, 1.45, inst="piano_rh", vel=74),
        _mkNote(55, 0.95, 1.45, inst="piano_rh", vel=72),
    ]
    outNone = assignDuplicateTailVoices(kissinB03, tempoBpm=60.0, voicePriorPath=None)
    outMissing = assignDuplicateTailVoices(kissinB03, tempoBpm=60.0, voicePriorPath=tmp_path / "absent_voice.npz")
    assert outNone == outMissing, "Fallback parity broken when E-H5 .npz absent"
    outB03 = assignDuplicateTailVoices(kissinB03, tempoBpm=60.0, voicePriorPath=DEFAULT_VOICE_PRIOR_MODEL_PATH)
    assert all(n.voice == 1 for n in outB03), f"E-H5 falsely split Kissin B03 single-voice melody: {outB03}"

    bachFugueRh: list[NoteEvent] = []
    for bar in range(4):
        t0b = bar * 2.0
        bachFugueRh.append(_mkNote(76 - (bar % 2) * 2, t0b, t0b + 1.0, inst="piano_rh"))
        bachFugueRh.append(_mkNote(74 - (bar % 2) * 2, t0b + 1.0, t0b + 2.0, inst="piano_rh"))
        for k in range(8):
            tk = t0b + k * 0.25
            bachFugueRh.append(_mkNote(60 + ((k + bar) % 5), tk, tk + 0.24, inst="piano_rh"))
    outBach = assignDuplicateTailVoices(bachFugueRh, tempoBpm=120.0, voicePriorPath=DEFAULT_VOICE_PRIOR_MODEL_PATH)
    topVoices = {n.voice for n in outBach if n.midiPitch >= 72}
    altoVoices = {n.voice for n in outBach if n.midiPitch <= 65}
    assert topVoices == {1} and altoVoices == {2}, f"Bach fugue 2-voice RH failed clean V1/V2 split: top={topVoices}, alto={altoVoices}"

    volodosLh: list[NoteEvent] = []
    for bar in range(4):
        t0b = bar * 1.0
        volodosLh.append(_mkNote(44, t0b, t0b + 0.92, inst="piano_lh"))
        volodosLh.append(_mkNote(52, t0b + 0.00, t0b + 0.24, inst="piano_lh"))
        volodosLh.append(_mkNote(56, t0b + 0.25, t0b + 0.49, inst="piano_lh"))
        volodosLh.append(_mkNote(59, t0b + 0.50, t0b + 0.74, inst="piano_lh"))
        volodosLh.append(_mkNote(56, t0b + 0.75, t0b + 0.98, inst="piano_lh"))
    outVolLh = assignDuplicateTailVoices(volodosLh, tempoBpm=120.0, voicePriorPath=DEFAULT_VOICE_PRIOR_MODEL_PATH)
    bassV = {n.voice for n in outVolLh if n.midiPitch == 44}
    upperV = {n.voice for n in outVolLh if n.midiPitch >= 52}
    assert bassV == {2} and upperV == {1}, f"Volodos B57-60 style LH polyphony failed clean V1/V2 split: bass={bassV}, upper={upperV}"
