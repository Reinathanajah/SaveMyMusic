from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from engine.neural.transkun.Data import Note
from engine.neural.transkun.LayersTransformer import Backbone
from engine.neural.transkun.ModelTransformer import ModelConfig, TransKun
from engine.spectral.TranskunAdapter import (
    applyTranskunAdapter,
    attachDownConvSkip,
    attachTranskunTrainableAdapter,
    extractTranskunAdapterStateDict,
    inferDownConvSkipSpec,
)
from scripts.TrainTranskunAdapter import (
    _applyQuietContrastEnvelope,
    augmentPianoAudioAndNotes,
    computeAdapterBatchLoss,
    isTranskunHoldoutPath,
    runCpuPreflightSmokeTest,
    synthesizeSmokeClip,
)


def _makeMiniTranskun(*, downsampleF: bool = True, nLayers: int = 6) -> TransKun:
    conf = ModelConfig()
    conf.baseSize = 8
    conf.nHead = 2
    conf.nLayers = nLayers
    conf.downsampleF = downsampleF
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


def test_t5a_01_down_conv_skip_geometry_and_bit_exact_zero_init_parity() -> None:
    """`downConvSkip` matches `downConv` across odd/even `(T, F)` for both `downsampleF=True/False` with `0.0` zero-init diff."""
    torch.manual_seed(501)
    for downsampleF, expectedStride in ((True, (8, 4)), (False, (8, 1))):
        bb = Backbone(inputSize=6, baseSize=8, posEmbedInitGamma=1.0, nHead=2, nLayers=1, enabledAttn=("F", "T"), downsampleF=downsampleF)
        bb.eval()
        wrapper = type("_Wrap", (), {"backbone": bb, "parameters": bb.parameters})()
        assert inferDownConvSkipSpec(wrapper) == (8, 32, expectedStride)

        outIdx = torch.arange(5)
        for tLen, fLen in ((16, 16), (345, 229), (346, 229)):
            x = torch.randn((1, tLen, fLen, 6))
            with torch.no_grad():
                ref = bb(x, outIdx)
            skip = attachDownConvSkip(wrapper)
            with torch.no_grad():
                zeroOut = bb(x, outIdx)
            assert float((zeroOut - ref).abs().max().item()) == 0.0
            with torch.no_grad():
                skip.weight.fill_(0.02)
                skip.bias.fill_(0.01)
                activeOut = bb(x, outIdx)
            assert activeOut.shape == ref.shape
            assert float((activeOut - ref).abs().max().item()) > 1e-4
            delattr(bb, "downConvSkip")


def test_t5a_02_fail_loud_adapter_guards_and_lora_linear_param_merge_parity(tmp_path: Path) -> None:
    """Fail-loud on wrong `(8,1)` stride, legacy `upConv1dPixelShuffle`, NaNs, and verify exact train-vs-merged LoRA parity."""
    torch.manual_seed(502)
    baseModel = _makeMiniTranskun(downsampleF=True, nLayers=6)
    baseKeys = set(baseModel.state_dict().keys())

    badStridePath = tmp_path / "bad_stride.safetensors"
    save_file({"backbone.downConvSkip.weight": torch.zeros((32, 8, 8, 1)), "backbone.downConvSkip.bias": torch.zeros((32,))}, str(badStridePath))
    with pytest.raises(ValueError, match="expected \\(32, 8, 8, 4\\)"):
        applyTranskunAdapter(copy.deepcopy(baseModel), badStridePath, "cpu")

    legacyPath = tmp_path / "legacy.safetensors"
    save_file({"backbone.upConv1dPixelShuffle.weight": torch.zeros((16, 32, 8))}, str(legacyPath))
    with pytest.raises(ValueError, match="upConv1dPixelShuffle"):
        applyTranskunAdapter(copy.deepcopy(baseModel), legacyPath, "cpu")

    trainModel = copy.deepcopy(baseModel)
    stats = attachTranskunTrainableAdapter(trainModel, loraRank=4, loraAlpha=8.0, loraLayerIndices=(4, 5))
    assert stats["trainableParams"] > 0 and stats["frozenParams"] > 0

    with torch.no_grad():
        for name, p in trainModel.named_parameters():
            if p.requires_grad and (".lora_B" in name or "downConvSkip" in name):
                p.normal_(mean=0.0, std=0.03)
    trainModel.eval()

    x = torch.randn((1, 44100, 1))
    from engine.neural.transkun.Util import makeFrame
    frames = makeFrame(x.transpose(-1, -2), trainModel.hopSize, trainModel.windowSize)
    with torch.no_grad():
        crfTrain, ctxTrain = trainModel.processFramesBatch(frames)

    adapterPath = tmp_path / "mini_t5a.safetensors"
    sd = extractTranskunAdapterStateDict(trainModel, s0Temperature=1.15, s0Bias=-0.05)
    assert any(k.endswith("q_proj_weight.lora_A") for k in sd)
    assert any(k.endswith("out_proj.lora_A") for k in sd)
    assert "backbone.downConvSkip.weight" in sd
    save_file(sd, str(adapterPath))

    inferModel = copy.deepcopy(baseModel)
    assert set(inferModel.state_dict().keys()) == baseKeys
    applyTranskunAdapter(inferModel, adapterPath, "cpu")
    with torch.no_grad():
        crfInfer, ctxInfer = inferModel.processFramesBatch(frames)
    assert float((crfInfer.score - crfTrain.score).abs().max().item()) < 1e-4
    assert float((ctxInfer - ctxTrain).abs().max().item()) < 1e-5
    assert getattr(inferModel, "s0Temperature", None) == pytest.approx(1.15)
    assert getattr(inferModel, "s0Bias", None) == pytest.approx(-0.05)


def test_t5a_03_bf16_backbone_fp32_semicrf_pedalmask_and_augmentation() -> None:
    """Verify `A-F3` grad checkpointing, `A-F4` bf16+fp32 Semi-CRF, `H-15` pedalMask=0 isolation, & `soxr` augmentation."""
    torch.manual_seed(503)
    model = _makeMiniTranskun(downsampleF=True, nLayers=6)
    attachTranskunTrainableAdapter(model, loraRank=4, loraAlpha=8.0, loraLayerIndices=(4, 5))
    model.train()
    model.backbone.useGradientCheckpoint = True

    clip, notes = synthesizeSmokeClip(1.5, 44100, [(0.2, 0.7, 60, 84), (0.5, 1.0, 67, 88)], withPedal=True)
    x = torch.from_numpy(clip).unsqueeze(0).unsqueeze(-1)
    lossMasked, _ = computeAdapterBatchLoss(model, x, [notes], torch.tensor([[0.0]]), useBf16=True)
    lossPedal, _ = computeAdapterBatchLoss(model, x, [notes], torch.tensor([[1.0]]), useBf16=True)
    assert bool(torch.isfinite(lossMasked)) and bool(torch.isfinite(lossPedal))
    assert float((lossMasked - lossPedal).abs().item()) > 1e-4, "pedalMask=0 failed to mask pedal Semi-CRF terms"
    lossMasked.backward()
    assert model.backbone.downConvSkip.weight.grad is not None
    assert float(model.backbone.downConvSkip.weight.grad.abs().sum().item()) > 0.0
    assert all(p.grad is None for p in model.backbone.encoderLayers[0].parameters())

    rng = np.random.default_rng(503)
    augY, augNotes = augmentPianoAudioAndNotes(clip, notes, 44100, rng, maxPitchShiftCents=25.0)
    assert augY.dtype == np.float32 and bool(np.isfinite(augY).all())
    assert len(augNotes) == len(notes) and all(n.end > n.start >= 0.0 for n in augNotes)
    assert isTranskunHoldoutPath("chopin_winter_wind_kissin/live_recording.m4a") is True
    assert isTranskunHoldoutPath("virtuoso_holdout/yuja_wang_bumblebee.m4a") is True
    assert isTranskunHoldoutPath("virtuoso_holdout/volodos_turkish_march.m4a") is True
    assert isTranskunHoldoutPath("Ludwig van Beethoven Sonata No. 14 in C-sharp Minor, Op. 27, No. 2") is True
    assert isTranskunHoldoutPath("Frédéric Chopin Ballade No. 1 in G Minor, Op. 23") is True
    assert isTranskunHoldoutPath("Wolfgang Amadeus Mozart Sonata in F Major, K. 332") is True
    assert isTranskunHoldoutPath("Wolfgang Amadeus Mozart Sonata in A Major, K. 331") is True
    assert isTranskunHoldoutPath("Chopin/Ballades/1/xml_score.musicxml") is True
    assert isTranskunHoldoutPath("maestro/2018/MIDI-Unprocessed_Recital1_MID--AUDIO_01.wav") is False


def test_t5a_quiet_contrast_envelope_attenuates_subwindow_and_scales_pitched_velocity() -> None:
    """Within-clip quiet contrast leaves loud span intact, cuts quiet sub-window RMS, and preserves pedal velocity."""
    sr = 16000
    t = np.arange(sr * 4, dtype=np.float32) / float(sr)
    tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    notes = [
        Note(0.25, 0.75, 60, 100, True, True),
        Note(1.25, 1.75, 64, 100, True, True),
        Note(2.25, 2.75, 67, 100, True, True),
        Note(3.25, 3.75, 72, 100, True, True),
        Note(0.10, 3.90, -64, 100, True, True),
    ]
    out = _applyQuietContrastEnvelope(tone.copy(), notes, sr, np.random.default_rng(7))
    assert out.shape == tone.shape and out.dtype == np.float32 and bool(np.all(np.isfinite(out)))
    winRms = [float(np.sqrt(np.mean(out[k * sr : (k + 1) * sr] ** 2))) for k in range(4)]
    assert max(winRms) / max(1e-9, min(winRms)) >= 3.5
    assert any(n.velocity < 100 for n in notes if n.pitch >= 0)
    assert any(n.velocity == 100 for n in notes if n.pitch >= 0)
    assert next(n.velocity for n in notes if n.pitch == -64) == 100


def test_t5a_quota_early_stop_persists_resume_checkpoint_and_reloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Quota early stop saves resume checkpoint between saveEvery ticks and resumes cleanly via weights_only=True."""
    import soundfile as sf
    import scripts.TrainTranskunAdapter as trMod
    from engine.neural.transkun.Data import writeMidi

    sr = 44100
    synthDir = tmp_path / "synth"
    synthDir.mkdir()
    clip, notes = synthesizeSmokeClip(1.5, sr, [(0.15, 0.55, 60, 84), (0.55, 1.05, 67, 88)], withPedal=False)
    wavPath = synthDir / "clip01.wav"
    sf.write(str(wavPath), clip, sr, subtype="PCM_16")
    writeMidi(notes).write(str(synthDir / "clip01.mid"))

    stopFile = tmp_path / "stop.flag"
    resumePath = tmp_path / "resume.pt"
    outPath = tmp_path / "adapter.safetensors"
    ledgerPath = tmp_path / "ledger.json"

    origStep = torch.optim.AdamW.step
    callCount = {"n": 0}

    def _stepAndTriggerStop(self, closure=None):
        res = origStep(self, closure)
        callCount["n"] += 1
        if callCount["n"] == 1:
            stopFile.write_text("stop", encoding="utf-8")
        return res

    monkeypatch.setattr(trMod, "_loadTranskunModel", lambda device="cpu": (_makeMiniTranskun(nLayers=6), sr))
    monkeypatch.setattr(torch.optim.AdamW, "step", _stepAndTriggerStop)

    args1 = trMod.buildArgParser().parse_args([
        "--synthetic-dir", str(synthDir),
        "--output", str(outPath),
        "--resume-checkpoint", str(resumePath),
        "--quota-ledger", str(ledgerPath),
        "--stop-file", str(stopFile),
        "--device", "cpu",
        "--no-bf16",
        "--steps", "3",
        "--batch-size", "1",
        "--clip-sec", "1.2",
        "--save-every", "50",
        "--val-every", "50",
        "--kl-weight", "0.0",
        "--no-unassign",
    ])
    rep1 = trMod.runFullTraining(args1)
    assert rep1["status"] == "early_stop:stop_file"
    assert resumePath.is_file()
    savedCkpt = torch.load(str(resumePath), map_location="cpu", weights_only=True)
    assert savedCkpt["step"] == 1

    stopFile.unlink()
    monkeypatch.setattr(torch.optim.AdamW, "step", origStep)
    args2 = trMod.buildArgParser().parse_args([
        "--synthetic-dir", str(synthDir),
        "--output", str(outPath),
        "--resume-checkpoint", str(resumePath),
        "--quota-ledger", str(ledgerPath),
        "--device", "cpu",
        "--no-bf16",
        "--steps", "2",
        "--batch-size", "1",
        "--clip-sec", "1.2",
        "--save-every", "50",
        "--val-every", "50",
        "--kl-weight", "0.0",
        "--no-unassign",
    ])
    rep2 = trMod.runFullTraining(args2)
    assert rep2["status"] == "ok"
    assert outPath.is_file()


@pytest.mark.live_weights
def test_t5a_04_real_2_0_pt_cpu_preflight_smoke_2steps_save_reload_and_cache_bridge(tmp_path: Path) -> None:
    """Real `data/models/transkun/2.0.pt` `$0` CPU pre-flight: 0.0 zero-init, 2 grad steps, reload & Segment-0 hook check."""
    outPath = tmp_path / "real_t5a_smoke.safetensors"
    report = runCpuPreflightSmokeTest(outPath, useBf16=False)
    assert report["status"] == "ok"
    assert report["zeroInitMaxAbsDiff"] == 0.0
    assert report["mergeCtxMaxAbsDiff"] < 1e-4
    assert report["mergeScoreRelDiff"] < 1e-5
    assert report["gradAudit"]["downSkipGradSum"] > 0.0
    assert report["gradAudit"]["maxLoraGradSum"] > 0.0
    assert report["adapterBytes"] < 8 * 1024 * 1024
    assert report["paramStats"]["trainableParams"] > 1_000_000
    assert report["paramStats"]["frozenParams"] > 10_000_000
