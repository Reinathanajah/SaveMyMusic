"""Unit tests for multi-family YourMT3+ Orchestra Pure-LoRA trainer & Colab subprocess safety."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from engine.coupled.YourMT3LogitController import CodecTokenLayout
from engine.neural.yourmt3.utils.task_manager import TaskManager
from scripts import TrainOrchestraAdapter as orchTrain
from scripts import TrainTranskunAdapter as transkunTrain
from scripts import TrainYourMT3Adapter as celloTrain
from scripts.TrainYourMT3Adapter import CelloNote, attachYourmt3TrainableLora, setYourmt3AdapterTrainModes
from tests.TestYourMT3Adapter import _MiniYourMT3


def test_orchestra_channel_mapping_multi_channel_tokenizer_and_family_balanced_loss() -> None:
    """Channels (5,6,7,8) encode Strings+Timpani, Brass, Reeds, Flute cleanly and backprop finite LoRA grads."""
    assert orchTrain.canonicalOrchGmAndChannel(42) == (42, 5)
    assert orchTrain.canonicalOrchGmAndChannel(47) == (47, 5)
    assert orchTrain.canonicalOrchGmAndChannel(60) == (60, 6)
    assert orchTrain.canonicalOrchGmAndChannel(71) == (71, 7)
    assert orchTrain.canonicalOrchGmAndChannel(73) == (73, 8)
    assert orchTrain.canonicalOrchGmAndChannel(0) is None

    tm = TaskManager(task_name="mc13_full_plus_256")
    layout = CodecTokenLayout.fromTaskManager(tm)
    notes = [
        CelloNote(0.10, 1.20, 50, 42),
        CelloNote(0.20, 0.70, 40, 47),
        CelloNote(0.30, 1.40, 64, 60),
        CelloNote(0.40, 1.30, 72, 71),
        CelloNote(0.50, 1.10, 79, 73),
    ]
    tokArr = orchTrain.encodeOrchestraSegmentTokens(
        notes, 0.0, orchTrain.SEGMENT_DUR_SEC, layout, activeChannels=orchTrain.ORCHESTRA_TRAIN_CHANNELS, maxTokenLen=64
    )
    assert tokArr.shape == (4, 64)
    for chPos in range(4):
        _, _, _, err = tm.detokenize(tokArr[chPos].tolist(), start_time=0.0)
        assert sum(int(v) for v in err.values()) == 0
        assert int((tokArr[chPos] != layout.padId).sum()) > 2

    mini = _MiniYourMT3()
    attachYourmt3TrainableLora(mini, loraRank=4, loraAlpha=8.0)
    setYourmt3AdapterTrainModes(mini)
    xB = torch.randn(2, 1, 256)
    yB = torch.from_numpy(np.stack([tokArr, tokArr])).long()
    loss, metrics = orchTrain.computeOrchestraChannelSlicedLoss(
        mini, xB, yB, orchTrain.ORCHESTRA_TRAIN_CHANNELS, targetFamily="all", useBf16=False
    )
    assert torch.isfinite(loss) and metrics["loss"] > 0.0
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in mini.parameters() if p.requires_grad)


def test_orchestra_corpus_holdout_firewall_and_disjoint_split(tmp_path: Path) -> None:
    """loadOrchestraCorpus fails loud on holdout pieces (URMP 01_Jupiter / phenicx) and splits clean pieces."""
    urmpBad = tmp_path / "bad_corpus" / "urmp_train" / "01_Jupiter_vn_vc"
    urmpBad.mkdir(parents=True)
    (urmpBad / "Notes_1_vn_01_Jupiter.txt").write_text("0.1 440.0 0.5\n", encoding="utf-8")
    sf.write(str(urmpBad / "AuSep_1_vn_01_Jupiter.flac"), np.zeros(16000, dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="Holdout"):
        orchTrain.loadOrchestraCorpus(tmp_path / "bad_corpus")

    cleanRoot = tmp_path / "clean_corpus"
    for idx in range(5):
        pDir = cleanRoot / "urmp_train" / f"1{idx}_CleanPiece_hn_cl_vc"
        pDir.mkdir(parents=True)
        for sIdx, code in ((1, "hn"), (2, "cl"), (3, "vc")):
            (pDir / f"Notes_{sIdx}_{code}_1{idx}.txt").write_text("0.1 440.0 0.5\n", encoding="utf-8")
            sf.write(str(pDir / f"AuSep_{sIdx}_{code}_1{idx}.flac"), np.zeros(16000, dtype=np.float32), 16000)
    corpus = orchTrain.loadOrchestraCorpus(cleanRoot)
    assert len(corpus.stemPieces) == 5 and all(len(p.stems) == 3 for p in corpus.stemPieces)
    tr, va = orchTrain.splitOrchestraTrainVal(corpus)
    assert tr.stemPieces and va.stemPieces
    assert {p.pieceId for p in tr.stemPieces}.isdisjoint({p.pieceId for p in va.stemPieces})


def test_colab_unassign_safe_outside_ipython_kernel() -> None:
    """_unassignColabRuntime must never crash with NoneType.kernel when run in subprocesses."""
    celloTrain._unassignColabRuntime()
    transkunTrain._unassignColabRuntime()


def test_parse_multi_instrument_type1_midi_isolates_same_channel_tracks(tmp_path: Path) -> None:
    """Two Type-1 MIDI tracks both using channel 0 must keep their own program_change without clobbering."""
    import mido

    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    tr0 = mido.MidiTrack([
        mido.MetaMessage("set_tempo", tempo=500000, time=0),
        mido.Message("program_change", channel=0, program=60, time=0),  # Horn
        mido.Message("note_on", channel=0, note=64, velocity=90, time=0),
        mido.Message("note_off", channel=0, note=64, velocity=0, time=480),
    ])
    tr1 = mido.MidiTrack([
        mido.Message("program_change", channel=0, program=71, time=0),  # Clarinet on same ch=0!
        mido.Message("note_on", channel=0, note=72, velocity=90, time=0),
        mido.Message("note_off", channel=0, note=72, velocity=0, time=480),
    ])
    mid.tracks.extend([tr0, tr1])
    p = tmp_path / "same_ch.mid"
    mid.save(str(p))

    parsed = orchTrain.parseMultiInstrumentMidi(p)
    byPitch = {n.midiPitch: n.gmProgram for n in parsed}
    assert byPitch == {64: 60, 72: 71}
    assert orchTrain.canonicalOrchGmAndChannel(59) == (56, 6)
    assert orchTrain.canonicalOrchGmAndChannel(65) == (64, 7)


def test_bsd_symphony_csv_parser_matching_score_and_movement_grouped_split(tmp_path: Path) -> None:
    """BSD/BSED CSV parser maps all 12 orchestral sections + Timpani, drops low matching_score & voices, and groups val by movement."""
    symDir = tmp_path / "bsd_symphony_train"
    symDir.mkdir(parents=True)
    csvBody = (
        "index;start_meas;end_meas;start_quarter;duration_quarter;time_sig;pitch;pitch_name;part;instrument;"
        "articulation;expression;dynamic;tempo_qpm;duration_sec;velocity;matching_score;start_sec;end_sec\n"
        "0;1.0;2.0;0.0;1.0;4/4;60;C4;Horn 1;French Horn;;;f;120;0.50;90;0.92;0.20;0.70\n"
        "1;1.0;2.0;0.0;1.0;4/4;40;E2;Timpani;Timpani;;;ff;120;0.40;100;0.88;0.25;0.65\n"
        "2;1.0;2.0;0.0;1.0;4/4;74;D5;Flute 1;Piccolo;;;f;120;0.50;90;0.95;0.30;0.80\n"
        "3;1.0;2.0;0.0;1.0;4/4;50;D3;Trombone 1;Tenor Trombone;;;f;120;0.50;90;0.40;0.35;0.85\n"
        "4;1.0;2.0;0.0;1.0;4/4;67;G4;Soprano;Soprano Voice;;;f;120;0.50;90;0.99;0.40;0.90\n"
    )
    for stem in (
        "Beethoven_Op021-01_Karajan1963",
        "Beethoven_Op021-01_Bernstein1963",
        "Beethoven_Op036-01_Karajan1963",
        "Beethoven_Op055-01_Walter1959",
        "Beethoven_Op067-01_Bernstein1963",
        "Beethoven_Op092-01_Klemperer1957",
    ):
        (symDir / f"{stem}.csv").write_text(csvBody, encoding="utf-8")
        sf.write(str(symDir / f"{stem}.flac"), np.zeros(16000, dtype=np.float32), 16000)

    parsed = orchTrain.parseBsdAlignedCsv(symDir / "Beethoven_Op021-01_Karajan1963.csv", minMatchingScore=0.65)
    assert {(n.gmProgram, n.midiPitch) for n in parsed} == {(60, 60), (47, 40), (73, 74)}

    corpus = orchTrain.loadOrchestraCorpus(tmp_path)
    assert len(corpus.symphonyPieces) == 6
    tr, va = orchTrain.splitOrchestraTrainVal(corpus)
    assert tr.symphonyPieces and va.symphonyPieces
    assert {p.movementKey for p in tr.symphonyPieces}.isdisjoint({p.movementKey for p in va.symphonyPieces})
