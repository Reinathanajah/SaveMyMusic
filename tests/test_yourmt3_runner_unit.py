from __future__ import annotations

import ast
import inspect
import pathlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from engine.neural.yourmt3.YourMT3Runner import (
    YourMT3NativeRunner,
    _collectChannelLogProbs,
    _extractOnsetLogProbs,
    loadYourmt3Native,
)


class _StubCodec:
    """Minimal deterministic codec mapping token ints to event objects."""

    def __init__(self, table: dict[int, tuple[str, int]]) -> None:
        self.table = table

    def decode_event_index(self, idx: int) -> SimpleNamespace:
        t, v = self.table.get(idx, ("EOS", 0))
        return SimpleNamespace(type=t, value=v)


def _makeStubRunner(batchSize: int = 4, inputFrames: int = 32767, sampleRate: int = 16000) -> YourMT3NativeRunner:
    codec = _StubCodec(
        {
            0: ("EOS", 0),
            1: ("tie", 0),
            2: ("program", 40),
            3: ("velocity", 1),
            4: ("pitch", 60),
            5: ("shift", 205),
            6: ("shift", 50),
            7: ("velocity", 2),
        }
    )

    def _detokenize(chTokens, startSecs, return_events=True):
        # Emit one synthetic NoteEvent per segment with float error counter like real event2note.py
        from engine.neural.yourmt3.utils.note_event_dataclasses import NoteEvent as Ymt3NE

        zipped = []
        segIdx = 0
        for batch in chTokens:
            for row in batch:
                t0 = startSecs[segIdx]
                evs = [
                    Ymt3NE(is_drum=False, program=40, time=t0 + 0.0, velocity=1, pitch=60),
                    Ymt3NE(is_drum=False, program=40, time=t0 + 0.05, velocity=0, pitch=60),
                ]
                zipped.append((evs, [], set(), t0))
                segIdx += 1
        return zipped, [], Counter({"Err/mock_float": 2.0})

    model = SimpleNamespace(
        audio_cfg={"sample_rate": sampleRate, "input_frames": inputFrames},
        task_manager=SimpleNamespace(
            tokenizer=SimpleNamespace(codec=codec, tps=100),
            num_decoding_channels=1,
            detokenize_list_batches=_detokenize,
        ),
    )
    return YourMT3NativeRunner(model=model, device="cpu", batchSize=batchSize)


def test_fx78_extract_onset_logprobs_finite_boundary_collision_and_cc_gate() -> None:
    """[FX78.1 / F-01] NaN logProbs rejected, missing-tie aborted, boundary ticks don't overwrite, length mismatch fails, CC<=12."""
    codec = _StubCodec(
        {
            0: ("EOS", 0),
            1: ("tie", 0),
            2: ("program", 40),
            3: ("velocity", 1),
            4: ("pitch", 60),
            5: ("shift", 205),
            6: ("shift", 10),
            7: ("velocity", 2),
        }
    )

    # 1) NaN / Inf logProb MUST NOT enter lpMap (prevents NaN -> 0.999 confidence trap!)
    toks = np.array([1, 2, 3, 4, 0], dtype=np.int64)
    lpsNan = np.array([-0.1, -0.1, -0.1, float("nan"), 0.0], dtype=np.float32)
    outNan = _extractOnsetLogProbs(toks, lpsNan, codec, startSec=0.0, tps=100)
    assert outNan == {}, f"Non-finite NaN logProb leaked into map: {outNan}"

    # 2) Shift before tie (missing-tie malformed segment) MUST return {} matching event2note.py
    toksMissingTie = np.array([6, 2, 3, 4, 0], dtype=np.int64)
    lpsValid = np.array([-0.1, -0.1, -0.1, -0.25, 0.0], dtype=np.float32)
    assert _extractOnsetLogProbs(toksMissingTie, lpsValid, codec, startSec=0.0, tps=100) == {}

    # 3) Multi-level velocity_state > 0 (e.g. velState=2) must be accepted
    toksVel2 = np.array([1, 2, 7, 4, 0], dtype=np.int64)
    outVel2 = _extractOnsetLogProbs(toksVel2, lpsValid, codec, startSec=0.0, tps=100)
    assert outVel2[(False, 40, 60, 0)][0] == pytest.approx(0.0)
    assert outVel2[(False, 40, 60, 0)][1] == pytest.approx(-0.25)

    # 4) Boundary tick collision between seg 0 (start=0.0, shift=205 -> t=2.05) & seg 1 (start=2.0479375, shift=0 -> t=2.0479375)
    #    must NOT overwrite seg 0's logProb (-0.10) with seg 1's (-0.90); mismatched lengths must raise ValueError!
    seg0Tok = np.array([[1, 2, 3, 5, 4, 0]], dtype=np.int64)  # shift=205 -> 2.05s
    seg0Lp = np.array([[-0.1, -0.1, -0.1, -0.1, -0.10, 0.0]], dtype=np.float32)
    seg1Tok = np.array([[1, 2, 3, 4, 0, 0]], dtype=np.int64)  # shift=0 -> 2.0479375s
    seg1Lp = np.array([[-0.1, -0.1, -0.1, -0.90, 0.0, 0.0]], dtype=np.float32)
    lpMap = _collectChannelLogProbs([seg0Tok, seg1Tok], [seg0Lp, seg1Lp], [0.0, 32767 / 16000.0], codec, tps=100)
    entries = lpMap[(False, 40, 60, 205)]
    assert isinstance(entries, list) and len(entries) == 2, f"Boundary collision overwrote seg0 logProb: {entries}"

    with pytest.raises(ValueError):
        _collectChannelLogProbs([seg0Tok, seg1Tok], [seg0Lp], [0.0, 2.0479375], codec, tps=100)

    # 5) AST McCabe CC(_extractOnsetLogProbs) <= 12
    src = pathlib.Path("engine/neural/yourmt3/YourMT3Runner.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    branch = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp, ast.comprehension)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_extractOnsetLogProbs":
            cc = 1 + sum(1 for x in ast.walk(node) if isinstance(x, branch)) + sum(len(x.values) - 1 for x in ast.walk(node) if isinstance(x, ast.BoolOp))
            assert cc <= 12, f"_extractOnsetLogProbs CC={cc} > 12"


def test_fx78_preprocess_stride_guards_oom_stereo_and_neg_stride() -> None:
    """[FX78.2 / F-02] Reject hopFraction<=0/NaN/>1 & sr<=0; downmix 2D stereo (2,N)/(N,2); handle audio[::-1] neg stride."""
    runner = _makeStubRunner(inputFrames=1600, sampleRate=16000)
    mono = np.linspace(-0.5, 0.5, 3200, dtype=np.float32)

    # 1) hopFraction <= 0, NaN, Inf, > 1.0, and sr <= 0 MUST raise ValueError (stop 21GB OOM bomb!)
    for badHop in (0.0, -0.5, float("nan"), float("inf"), 1.5):
        with pytest.raises(ValueError):
            runner.preprocessWithStride(mono, sr=16000, hopFraction=badHop)
    with pytest.raises(ValueError):
        runner.preprocessWithStride(mono, sr=0, hopFraction=1.0)

    # 2) Stereo 2D (2, N) and (N, 2) downmix cleanly without hstack dimension crash
    stChFirst = np.stack([mono, mono], axis=0)
    stChLast = np.stack([mono, mono], axis=1)
    f1, s1 = runner.preprocessWithStride(stChFirst, sr=16000, hopFraction=1.0)
    f2, s2 = runner.preprocessWithStride(stChLast, sr=16000, hopFraction=1.0)
    assert f1.shape == f2.shape and f1.ndim == 3 and f1.shape[1] == 1 and len(s1) == f1.shape[0]
    assert s1 == s2

    # 3) Negative-stride array audio[::-1] succeeds via np.ascontiguousarray (no torch.from_numpy ValueError!)
    fRev, sRev = runner.preprocessWithStride(mono[::-1], sr=16000, hopFraction=0.5)
    assert fRev.ndim == 3 and fRev.shape[0] == len(sRev) and fRev.shape[0] >= 3

    # 4) Empty audio returns 0 segments cleanly
    fEmpty, sEmpty = runner.preprocessWithStride(np.zeros(0, dtype=np.float32), sr=16000, hopFraction=1.0)
    assert fEmpty.shape == (0, 1, 1600) and sEmpty == []


def test_fx78_empty_leading_batch_2d_t5_batch_size_int_errcounter_and_adapter_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX78.3 / F-03, F-04, H-02, H-03, L-01] Empty leading batch, 2D t5, batchSize<=0, int errCounter, adapterPath, no dead errCounter."""
    # 1) batchSize <= 0 rejected loudly
    with pytest.raises(ValueError):
        _makeStubRunner(batchSize=0)
    with pytest.raises(ValueError):
        _makeStubRunner(batchSize=-2)

    runner = _makeStubRunner(batchSize=2, inputFrames=1600, sampleRate=16000)

    # 2) Empty leading batch (0, 0, L) followed by real batch (2, 1, L) MUST NOT silently drop all slots!
    emptyLead = np.zeros((0, 0, 6), dtype=np.int64)
    realBatch = np.array([[[1, 2, 3, 4, 0, 0]], [[1, 2, 3, 4, 0, 0]]], dtype=np.int64)
    notes, err = runner.decodeDirect([emptyLead, realBatch])
    assert len(notes) == 2
    assert all(isinstance(v, int) for v in err.values()), f"errCounter contains non-int counts: {err}"

    # 3) 2D single-channel t5 output (B, L) succeeds without IndexError
    batch2d = np.array([[1, 2, 3, 4, 0, 0], [1, 2, 3, 4, 0, 0]], dtype=np.int64)
    notes2d, err2d = runner.decodeDirect([batch2d])
    assert len(notes2d) == 2 and all(isinstance(v, int) for v in err2d.values())

    # 4) Mismatched startSecs=[] raises ValueError (not raw IndexError)
    with pytest.raises(ValueError):
        runner.decodeDirect([realBatch], startSecs=[])

    # 5) loadYourmt3Native accepts and forwards adapterPath cleanly
    sig = inspect.signature(loadYourmt3Native)
    assert "adapterPath" in sig.parameters
    ckpt = tmp_path / "dummy.ckpt"
    adapter = tmp_path / "lora.pt"
    ckpt.write_bytes(b"ckpt")
    adapter.write_bytes(b"adapter")
    fakeModel = SimpleNamespace(audio_cfg={"sample_rate": 16000, "input_frames": 1600})
    monkeypatch.setattr("engine.neural.yourmt3.YourMT3Runner.load_model_for_inference", lambda **kw: fakeModel)
    loaded = loadYourmt3Native(checkpointPath=ckpt, device="cpu", adapterPath=adapter)
    assert loaded.adapterPath == adapter

    # 6) Dead local variable `errCounter` removed from YourMT3NativeRunner.decode()
    srcDecode = inspect.getsource(YourMT3NativeRunner.decode)
    assert "errCounter" not in srcDecode, "Dead errCounter still present in YourMT3NativeRunner.decode"


def test_rf2b2_29_30_pop_best_logprob_exact_time_and_unmocked_adapter_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[RF2B2-29/30] _popBestLogProb resolves exact sub-tick curSec (-0.90) & loadYourmt3Native applies adapterPath end-to-end."""
    import torch.nn as nn
    from engine.neural.yourmt3 import inference_loader as il
    from engine.neural.yourmt3.YourMT3Runner import _popBestLogProb

    codec = _StubCodec(
        {0: ("EOS", 0), 1: ("tie", 0), 2: ("program", 40), 3: ("velocity", 1), 4: ("pitch", 60), 5: ("shift", 205)}
    )
    seg0Tok = np.array([[1, 2, 3, 5, 4, 0]], dtype=np.int64)
    seg0Lp = np.array([[-0.1, -0.1, -0.1, -0.1, -0.10, 0.0]], dtype=np.float32)
    seg1Tok = np.array([[1, 2, 3, 4, 0, 0]], dtype=np.int64)
    seg1Lp = np.array([[-0.1, -0.1, -0.1, -0.90, 0.0, 0.0]], dtype=np.float32)
    tSeg1 = 32767 / 16000.0
    lpMap = _collectChannelLogProbs([seg0Tok, seg1Tok], [seg0Lp, seg1Lp], [0.0, tSeg1], codec, tps=100)
    gotSeg1 = _popBestLogProb(lpMap, (False, 40, 60, 205), tSeg1)
    assert gotSeg1 == pytest.approx(-0.90, abs=1e-6), f"Expected seg1 lp -0.90 at t={tSeg1}, got {gotSeg1}"
    gotSeg0 = _popBestLogProb(lpMap, (False, 40, 60, 205), 2.05)
    assert gotSeg0 == pytest.approx(-0.10, abs=1e-6)

    # RF2B2-30: unmocked load_model_for_inference via loadYourmt3Native applies LoRA adapter weights
    class _MiniYmt3(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.audio_cfg = {"sample_rate": 16000, "input_frames": 1600}
            self.proj = nn.Linear(2, 2, bias=False)

    monkeypatch.setattr(il, "YourMT3", _MiniYmt3)
    monkeypatch.setattr(il, "TaskManager", lambda task_name="mt3_full_plus": SimpleNamespace(task_name=task_name))
    ckpt = tmp_path / "mini.ckpt"
    torch.save(
        {"hyper_parameters": {"audio_cfg": {"sample_rate": 16000}}, "state_dict": {"proj.weight": torch.zeros(2, 2)}},
        ckpt,
    )
    adapter = tmp_path / "mini_lora.pt"
    torch.save({"proj.lora_A": torch.ones(1, 2), "proj.lora_B": torch.full((2, 1), 0.5)}, adapter)
    runner = loadYourmt3Native(checkpointPath=ckpt, device="cpu", adapterPath=adapter)
    assert torch.allclose(runner.model.proj.weight, torch.full((2, 2), 0.5), atol=1e-6), (
        f"adapterPath was silently dropped by loadYourmt3Native: {runner.model.proj.weight}"
    )


def test_b5b_01b_codec_meta_version_hyperparam_task_and_13ch_residual(tmp_path: Path) -> None:
    """[B5B-01b] Hyperparam task resolution, CodecMetadataVersion fail-loud, no _MAX_SHIFT_TICKS=1000, 13-ch residual."""
    from engine.coupled.YourMT3LogitController import buildCodecMetadataVersion, validateCodecMetadataVersion
    from engine.ingress.CodecProfile import codecBandwidthCeilingHz
    from engine.neural.yourmt3.model.projection_layer import MultiChannelLinearProjection
    from engine.neural.yourmt3.utils.event2note import event2note_event
    from engine.neural.yourmt3.utils.note_event_dataclasses import Event
    from engine.neural.yourmt3.YourMT3Runner import resolveYourmt3TaskName
    from engine.SchemaBase import CodecMetadataVersion

    renamedCkpt = tmp_path / "bowed_v1.ckpt"
    torch.save(
        {
            "hyper_parameters": {
                "model_cfg": {
                    "decoder_type": "multi-t5",
                    "decoder": {"multi-t5": {"num_channels": 13}},
                }
            }
        },
        renamedCkpt,
    )
    assert resolveYourmt3TaskName(renamedCkpt) == "mc13_full_plus_256"

    stubCodec = SimpleNamespace(
        num_classes=596,
        event_type_range=lambda name: {
            "PAD": (0, 0), "EOS": (1, 1), "UNK": (2, 2), "shift": (3, 1503),
            "pitch": (1504, 1631), "velocity": (1632, 1633), "tie": (1634, 1634),
            "program": (1635, 1762), "drum": (1763, 1890),
        }[name],
    )
    stubCodec.num_classes = 1891
    stubTm = SimpleNamespace(
        task_name="mc13_full_plus_256",
        tokenizer=SimpleNamespace(codec=stubCodec),
        program2channel_vocab={40: {"channel": 5}, 42: {"channel": 5}},
    )
    meta = buildCodecMetadataVersion(stubTm)
    assert isinstance(meta, CodecMetadataVersion) and meta.maxShiftTicks == 1500
    badMeta = meta.model_copy(update={"programVocabHash": "deadbeef00000000"})
    with pytest.raises(ValueError):
        validateCodecMetadataVersion(meta, badMeta)

    longShiftEvs = [
        Event("tie", 0), Event("shift", 1200), Event("program", 40),
        Event("velocity", 1), Event("pitch", 60), Event("shift", 1250),
        Event("velocity", 0), Event("pitch", 60), Event("EOS", 0),
    ]
    nes, _, _, err = event2note_event(longShiftEvs, start_time=0.0)
    assert len(nes) == 2 and err.get("Err/Shift out of range", 0) == 0

    mclp = MultiChannelLinearProjection(in_ch=26, in_dim=128, out_ch=13, out_dim=256)
    baseKeys = set(mclp.state_dict().keys())
    assert baseKeys == set()
    xIn = torch.ones((1, 4, 26, 128), dtype=torch.float32)
    yBase = mclp(xIn)
    mclp.attach_channel_residual()
    with torch.no_grad():
        mclp.channel_residual.weight.fill_(0.0)
        mclp.channel_residual.bias.fill_(1.0)
    yRes = mclp(xIn)
    assert torch.allclose(yRes, yBase + 1.0, atol=1e-5)
    assert codecBandwidthCeilingHz("youtube_opus128", 44100) == pytest.approx(15000.0)
    assert codecBandwidthCeilingHz("none", 44100) == pytest.approx(22050.0)


def test_b5b_01c_16k_44k_preprocessing_parity_and_audio_float32() -> None:
    """[B5B-01c] NeuralOrchestra & YourMT3Runner share identical 16k quiet/loud scaling; slice_padded_array is float32."""
    from engine.neural.yourmt3.utils.audio import slice_padded_array
    from engine.spectral.NeuralOrchestra import _prepareYourmt3AudioAndRms

    t = np.arange(44100, dtype=np.float32) / 44100.0
    baseSine = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    runner = _makeStubRunner(inputFrames=16000, sampleRate=16000)

    for peakAmp in (0.04, 0.70):
        wav = (peakAmp * baseSine).astype(np.float32)
        yOrch, _, _ = _prepareYourmt3AudioAndRms(wav, 44100)
        featsRun, _ = runner.preprocessWithStride(wav, sr=44100, hopFraction=1.0)
        yRun = featsRun[0, 0, : len(yOrch)].numpy()
        assert yOrch.dtype == np.float32 and yRun.dtype == np.float32
        maxDiff = float(np.max(np.abs(yOrch - yRun)))
        assert maxDiff <= 1e-5, f"16k parity drift at peak={peakAmp}: maxDiff={maxDiff}"

    arr = np.ones((1, 100), dtype=np.float32)
    sliced = slice_padded_array(arr, slice_length=64, slice_hop=64, pad=True)
    assert sliced.dtype == np.float32, f"slice_padded_array promoted to {sliced.dtype}"


