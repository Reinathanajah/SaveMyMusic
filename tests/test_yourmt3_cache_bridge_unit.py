from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from engine.Config import loadPreset
from engine.coupled.YourMT3CacheBridge import (
    _decodeEvenOddOverlapGrids,
    _mergeOverlappingStrideNotes,
    _sliceActiveEncRawLatents,
    captureTemporalMoeEntropy,
    decodeFromCachedEncRaw,
    encodeBatchWithMoeEntropy,
    transcribeYourmt3WithCache,
)
from engine.coupled.YourMT3LogitController import SlotConstraint
from engine.neural.yourmt3.YourMT3Runner import DecodedMT3Note


class _StubCodec:
    num_classes = 596
    _ranges = {
        "PAD": (0, 0),
        "EOS": (1, 1),
        "UNK": (2, 2),
        "shift": (3, 208),
        "pitch": (209, 336),
        "velocity": (337, 338),
        "tie": (339, 339),
        "program": (340, 467),
        "drum": (468, 595),
    }

    def event_type_range(self, name: str) -> tuple[int, int]:
        return self._ranges[name]


class _StubTaskManager:
    def __init__(self, numCh: int = 13) -> None:
        self.num_decoding_channels = numCh
        self.tokenizer = SimpleNamespace(codec=_StubCodec())
        self.program2channel_vocab = {
            0: {"channel": 0},
            40: {"channel": 5},
            42: {"channel": 5},
        }


class _MockYourMT3Model(nn.Module):
    """Lightweight pure-PyTorch YourMT3+ stub (zero b80_ps2 checkpoint loading)."""

    def __init__(self, *, encScale: float = 1.0, enc3d: bool = False) -> None:
        super().__init__()
        self.task_manager = _StubTaskManager(numCh=13)
        self.max_total_token_length = 32
        self.pre_decoder = [SimpleNamespace(in_ch_per_group=2)]
        self.encScale = encScale
        self.enc3d = enc3d
        self.seenEncHs: list[torch.Tensor] = []
        self.seenBiases: list[dict[tuple[int, int, int], float]] = []

    def encode_audio(self, batchAudio: torch.Tensor) -> torch.Tensor:
        bsz = int(batchAudio.shape[0])
        enc = torch.zeros((bsz, 110, 26, 128), dtype=torch.float32, device=batchAudio.device)
        for ch in range(13):
            enc[:, :, 2 * ch : 2 * (ch + 1), :] = float(ch + 1) * self.encScale
        return enc

    def project_enc_raw(self, encTensor: torch.Tensor, active_channels: Any = None) -> torch.Tensor:
        # encTensor: [B, T=110, 2*C, D=128]
        bsz, tLen, twoC, dim = encTensor.shape
        if self.enc3d:
            return encTensor[:, :, 0, :].clone()  # [B, T, D]
        nCh = twoC // 2
        return encTensor.view(bsz, tLen, nCh, 2, dim).mean(dim=3).permute(0, 2, 1, 3).contiguous()  # [B, C, T, D]

    def decode_from_enc_hs(
        self,
        enc_hs: torch.Tensor,
        logit_processor: Any = None,
        on_step_selected: Any = None,
        return_token_log_probs: bool = True,
        apply_tied_scaling: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.seenEncHs.append(enc_hs.detach().cpu().clone())
        if logit_processor is not None and hasattr(logit_processor, "__self__"):
            self.seenBiases.append(dict(logit_processor.__self__.acousticBias))
        bsz = int(enc_hs.shape[0])
        nSlots = int(enc_hs.shape[1]) if enc_hs.ndim == 4 else 1
        ids = torch.zeros((bsz, nSlots, 4), dtype=torch.long, device=enc_hs.device)
        lps = torch.full((bsz, nSlots, 4), -0.5, dtype=torch.float32, device=enc_hs.device)
        return ids, lps


class _MockRunner:
    def __init__(self, model: _MockYourMT3Model, batchSize: int = 2) -> None:
        self.model = model
        self.device = torch.device("cpu")
        self.batchSize = batchSize
        self.decodeDirectCalls: list[tuple[list[np.ndarray], list[float]]] = []

    def preprocessWithStride(self, audio16k: np.ndarray, sr: int = 16000, hopFraction: float = 1.0) -> tuple[torch.Tensor, list[float]]:
        segFrames = 32767
        hopFrames = max(1, int(round(segFrames * hopFraction)))
        starts: list[float] = []
        pos = 0
        while pos < len(audio16k) or not starts:
            starts.append(float(pos) / float(sr))
            pos += hopFrames
            if pos >= len(audio16k):
                break
        feats = torch.zeros((len(starts), 1, segFrames), dtype=torch.float32)
        return feats, starts

    def decodeDirect(
        self,
        predTokenArr: list[np.ndarray],
        startSecs: list[float],
        channelIds: list[int],
        tokenLogProbs: list[np.ndarray] | None = None,
        audioEndSec: float | None = None,
    ) -> tuple[list[DecodedMT3Note], Counter[str]]:
        self.decodeDirectCalls.append((predTokenArr, list(startSecs)))
        return [], Counter()


def test_fx150_1a_multi_batch_even_odd_overlap_no_concat_crash() -> None:
    """[FX150.1|FATAL] _decodeEvenOddOverlapGrids pads variable-L batches (solo >9.2s) instead of ValueError crash."""
    runner = _MockRunner(_MockYourMT3Model())
    # Batch 0 has L=87, Batch 1 has L=142 (simulating stop_at_eos=True across >8 segments = >9.2s solo)
    b0Tok = np.ones((8, 2, 87), dtype=np.int64)
    b1Tok = np.ones((4, 2, 142), dtype=np.int64)
    b0Lp = np.full((8, 2, 87), -0.3, dtype=np.float32)
    b1Lp = np.full((4, 2, 142), -0.4, dtype=np.float32)
    starts = [i * 1.024 for i in range(12)]

    notes, errs = _decodeEvenOddOverlapGrids(
        runner=runner,
        predTokenBatches=[b0Tok, b1Tok],
        predLpBatches=[b0Lp, b1Lp],
        startSecs=starts,
        slotChannelIds=[0, 5],
        audioEndSec=13.5,
    )
    assert isinstance(notes, list) and isinstance(errs, Counter)
    assert len(runner.decodeDirectCalls) == 2
    assert runner.decodeDirectCalls[0][0][0].shape == (6, 2, 142)
    assert runner.decodeDirectCalls[1][0][0].shape == (6, 2, 142)


def test_fx150_1b_decode_cached_channel_slot_order_and_3d_t5() -> None:
    """[FX150.1|FATAL] decodeFromCachedEncRaw reindexes when channel order/fan-out differs with same length & handles 3D t5."""
    # Case 1: Same length (2 == 2) but reversed channel order [5, 0] vs activeChannels=[0, 5]
    model = _MockYourMT3Model()
    runner = _MockRunner(model)
    enc = model.encode_audio(torch.zeros((1, 1, 32767)))
    encAct = _sliceActiveEncRawLatents(enc, [0, 5], groupSize=2).to(torch.float16).numpy()
    slotsReversed = [
        SlotConstraint(channelId=5, allowedPrograms=frozenset({40}), pitchMin=55, pitchMax=93),
        SlotConstraint(channelId=0, allowedPrograms=frozenset({0}), pitchMin=21, pitchMax=108),
    ]
    decodeFromCachedEncRaw(runner, encAct, activeChannels=[0, 5], slotConstraints=slotsReversed, useFsm=False)
    hsSeen = model.seenEncHs[-1]  # [1, 2, 110, 128]
    # Channel 5 carries value 6.0, channel 0 carries value 1.0 -> slot 0 MUST receive ~6.0 (NOT 1.0!)
    assert float(hsSeen[0, 0].mean().item()) == pytest.approx(6.0, abs=0.1), (
        f"Silent channel-slot swap: slot 0 (ch 5) received {float(hsSeen[0, 0].mean().item())} instead of 6.0"
    )
    assert float(hsSeen[0, 1].mean().item()) == pytest.approx(1.0, abs=0.1)

    # Case 2: Missing channelId in activeChannels raises ValueError (not raw KeyError)
    badSlots = [SlotConstraint(channelId=9, allowedPrograms=frozenset({40}), pitchMin=55, pitchMax=93)]
    with pytest.raises(ValueError):
        decodeFromCachedEncRaw(runner, encAct, activeChannels=[0, 5], slotConstraints=badSlots, useFsm=False)

    # Case 3: 3D non-multi-t5 encHs [B, T=110, D] must NOT slice time axis dim=1
    model3d = _MockYourMT3Model(enc3d=True)
    runner3d = _MockRunner(model3d)
    decodeFromCachedEncRaw(runner3d, encAct, activeChannels=[0, 5], slotConstraints=slotsReversed, useFsm=False)
    assert tuple(model3d.seenEncHs[-1].shape) == (1, 110, 128)


def test_fx150_2a_merge_overlapping_stride_notes_fixes_all_5_bugs() -> None:
    """[FX150.2|FATAL] Preserve ensemble unisons, kill 1.024s ghost re-attack, no -10 sentinel, preserve rapid trills."""
    # 1. Ensemble unison (Violin GM 40 + Flute GM 73 on C5) must NOT delete one instrument
    unisons = [
        DecodedMT3Note(gmProgram=40, isDrum=False, midiPitch=72, onsetSec=0.50, offsetSec=1.00, channelId=5, tokenLogProb=-0.2),
        DecodedMT3Note(gmProgram=73, isDrum=False, midiPitch=72, onsetSec=0.51, offsetSec=1.02, channelId=7, tokenLogProb=-0.3),
    ]
    mergedUni = _mergeOverlappingStrideNotes(unisons)
    assert len(mergedUni) == 2 and {n.gmProgram for n in mergedUni} == {40, 73}, (
        f"Ensemble unison instrument deleted: {mergedUni}"
    )

    # 2. Sustained note [0.40..1.80] crossing odd-grid boundary 1.024s must NOT emit duplicate ghost [1.024..1.80]
    sustained = [
        DecodedMT3Note(gmProgram=42, isDrum=False, midiPitch=48, onsetSec=0.40, offsetSec=1.80, channelId=5, tokenLogProb=-0.2),
        DecodedMT3Note(gmProgram=42, isDrum=False, midiPitch=48, onsetSec=1.024, offsetSec=1.80, channelId=5, tokenLogProb=-0.4),
    ]
    mergedSus = _mergeOverlappingStrideNotes(sustained)
    assert len(mergedSus) == 1 and abs(mergedSus[0].onsetSec - 0.40) < 1e-4, (
        f"Ghost attack at 1.024s duplicated sustained note: {mergedSus}"
    )

    # 3. None tokenLogProb must NOT fabricate sentinel -10.0 or beat a real logProb=-15.0
    sentinelPair = [
        DecodedMT3Note(gmProgram=0, isDrum=False, midiPitch=60, onsetSec=0.50, offsetSec=0.90, channelId=0, tokenLogProb=None),
        DecodedMT3Note(gmProgram=0, isDrum=False, midiPitch=60, onsetSec=0.51, offsetSec=0.92, channelId=0, tokenLogProb=-15.0),
    ]
    mergedSent = _mergeOverlappingStrideNotes(sentinelPair)
    assert len(mergedSent) == 1 and mergedSent[0].tokenLogProb == pytest.approx(-15.0, abs=1e-6), (
        f"Fabricated sentinel -10.0 instead of real -15.0: {mergedSent[0].tokenLogProb}"
    )

    # 4. Sequential rapid repeated notes (40ms apart, non-overlapping) must keep all 4 hits intact
    trill = [
        DecodedMT3Note(gmProgram=0, isDrum=False, midiPitch=64, onsetSec=k * 0.04, offsetSec=k * 0.04 + 0.035, channelId=0, tokenLogProb=-0.3)
        for k in range(4)
    ]
    mergedTrill = _mergeOverlappingStrideNotes(trill)
    assert len(mergedTrill) == 4, f"Rapid repeated notes crushed from 4 to {len(mergedTrill)}: {mergedTrill}"


def test_fx150_2b_acoustic_bias_sliced_per_2048s_segment() -> None:
    """[FX150.2|FATAL] acousticBias is sliced per 2.048s segment time rather than stamped identically onto every segment."""
    model = _MockYourMT3Model()
    runner = _MockRunner(model, batchSize=4)
    # 5.0 s audio -> 3 segments: [0.0..2.048], [2.048..4.096], [4.096..6.144]
    audio = np.zeros(int(5.0 * 16000), dtype=np.float32)
    # Global ticks (100 ticks/s): tick 50 -> Seg 0 (local 50), tick 255 -> Seg 1 (local ~50), Seg 2 -> empty!
    globalBias = {
        (0, 50, 60): 2.0,
        (0, 255, 64): 1.5,
    }
    transcribeYourmt3WithCache(
        runner=runner,
        audio16k=audio,
        sr=16000,
        preset=None,
        soloOverlapStride=False,
        activeChannelsOverride=[0],
        useFsm=True,
        acousticBias=globalBias,
    )
    assert len(model.seenBiases) == 3, f"Expected 3 per-segment bias slices, got {len(model.seenBiases)}: {model.seenBiases}"
    assert (0, 50, 60) in model.seenBiases[0] and (0, 255, 64) not in model.seenBiases[0]
    assert (0, 50, 60) not in model.seenBiases[1] and any(p == 64 for _, _, p in model.seenBiases[1])
    assert len(model.seenBiases[2]) == 0, f"Seg 0/1 bias leaked into Seg 2: {model.seenBiases[2]}"


def test_fx150_3_moe_nan_guard_solo_piano_oob_channels_and_fp16_overflow() -> None:
    """[FX150.3|FATAL] MoE hook survives None config & NaN logits; solo_piano uses 0.5 stride; OOB/fp16 overflow guarded."""
    # 1. MoE hook with config=None and NaN router logits must NOT crash or leak NaN
    class MixtralSparseMoeBlock(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            logits = torch.zeros((x.shape[0] * x.shape[1], 4), dtype=torch.float32)
            logits[0, 0] = float("nan")
            return x, logits

    class _Enc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = None  # Previously crashed AttributeError!
            self.temporal_transformer = MixtralSparseMoeBlock()

    encModel = SimpleNamespace(encoder=_Enc())
    with captureTemporalMoeEntropy(encModel) as ents:
        encModel.encoder.temporal_transformer(torch.zeros((26, 110, 8), dtype=torch.float32))
    assert len(ents) == 1 and bool(np.all(np.isfinite(ents[0]))), f"MoE entropy leaked NaN or missing: {ents}"

    # 2. solo_piano (2 instruments: piano_rh + piano_lh) MUST be detected as solo (hopFraction == 0.5)
    soloPiano = loadPreset("solo_piano")
    assert len(soloPiano.instruments) == 2
    model = _MockYourMT3Model()
    runner = _MockRunner(model)
    resSoloPiano = transcribeYourmt3WithCache(
        runner=runner, audio16k=np.zeros(16000, dtype=np.float32), sr=16000, preset=soloPiano, useFsm=False
    )
    assert resSoloPiano.hopFraction == 0.5, f"solo_piano failed isSolo check: hopFraction={resSoloPiano.hopFraction}"

    # 3. fp16 overflow (>65504) must be clamped finite (zero +/-inf) in encodeBatchWithMoeEntropy
    hugeModel = _MockYourMT3Model(encScale=100000.0)
    encFp16, _ = encodeBatchWithMoeEntropy(hugeModel, torch.zeros((1, 1, 32767)), activeChannels=[0])
    assert encFp16.dtype == np.float16 and bool(np.all(np.isfinite(encFp16))), (
        f"fp16 overflow produced non-finite values: max={np.max(np.abs(encFp16))}"
    )

    # 4. OOB / empty activeChannels must fail loud with ValueError
    with pytest.raises(ValueError):
        _sliceActiveEncRawLatents(torch.zeros((1, 110, 26, 128)), activeChannels=[], groupSize=2)
    with pytest.raises(ValueError):
        _sliceActiveEncRawLatents(torch.zeros((1, 110, 26, 128)), activeChannels=[13], groupSize=2)


def test_rf2b4_18_19_3d_enc_fsm_merged_slot_and_stereo_audio_end_seg_dur() -> None:
    """[RF2B4-18|19] 3D encHs merges multi-slots into 1 FSM constraint; stereo (2, N) audioEndSec & model.audio_cfg segDur."""
    # RF2B4-18: 3D encHs with useFsm=True and 2 slotConstraints must merge into 1 union SlotConstraint (not crash)
    seenFsmSlots: list[list[SlotConstraint]] = []

    class _Recording3dModel(_MockYourMT3Model):
        def __init__(self) -> None:
            super().__init__(enc3d=True)
            self.audio_cfg = {"input_frames": 32767, "sample_rate": 16000}

        def decode_from_enc_hs(self, enc_hs, logit_processor=None, on_step_selected=None, return_token_log_probs=True, apply_tied_scaling=True):
            if logit_processor is not None and hasattr(logit_processor, "__self__"):
                fsm = logit_processor.__self__
                seenFsmSlots.append(list(fsm.slotConstraints))
                # Verify processLogits actually accepts 3D logits (B, T=1, V) without shape mismatch
                logits3d = torch.zeros((int(enc_hs.shape[0]), 1, 596), dtype=torch.float32)
                out = logit_processor(logits3d, 0)
                assert out.shape == logits3d.shape
            return super().decode_from_enc_hs(enc_hs, logit_processor, on_step_selected, return_token_log_probs, apply_tied_scaling)

    m3d = _Recording3dModel()
    r3d = _MockRunner(m3d)
    enc = m3d.encode_audio(torch.zeros((1, 1, 32767)))
    encAct = _sliceActiveEncRawLatents(enc, [0, 5], groupSize=2).to(torch.float16).numpy()
    twoSlots = [
        SlotConstraint(channelId=0, allowedPrograms=frozenset({0}), pitchMin=21, pitchMax=108, allowDrum=False),
        SlotConstraint(channelId=5, allowedPrograms=frozenset({40, 42}), pitchMin=36, pitchMax=93, allowDrum=True),
    ]
    decodeFromCachedEncRaw(r3d, encAct, activeChannels=[0, 5], slotConstraints=twoSlots, useFsm=True)
    assert len(seenFsmSlots) == 1 and len(seenFsmSlots[0]) == 1
    merged = seenFsmSlots[0][0]
    assert merged.allowedPrograms == frozenset({0, 40, 42})
    assert merged.pitchMin == 21 and merged.pitchMax == 108 and merged.allowDrum is True

    # RF2B4-19: stereo (2, 48000) @ sr=48000 (1.0s) must pass audioEndSec=1.0 (not 2/48000!) and segDurSec from model.audio_cfg
    seenEndSecs: list[float | None] = []

    class _StereoRunner(_MockRunner):
        def preprocessWithStride(self, audio16k: np.ndarray, sr: int = 16000, hopFraction: float = 1.0):
            nSamples = audio16k.shape[1] if (audio16k.ndim == 2 and audio16k.shape[0] <= 8) else audio16k.shape[0]
            durSec = float(nSamples) / float(sr)
            # 2 segments starting at 0.0 and 2.0479375 (model.audio_cfg 32767/16000)
            starts = [0.0, 32767.0 / 16000.0] if durSec > 2.5 else [0.0]
            return torch.zeros((len(starts), 1, 32767), dtype=torch.float32), starts

        def decodeDirect(self, predTokenArr, startSecs, channelIds, tokenLogProbs=None, audioEndSec=None):
            seenEndSecs.append(audioEndSec)
            return super().decodeDirect(predTokenArr, startSecs, channelIds, tokenLogProbs, audioEndSec)

    mStereo = _MockYourMT3Model()
    mStereo.audio_cfg = {"input_frames": 32767, "sample_rate": 16000}
    rStereo = _StereoRunner(mStereo, batchSize=4)
    stereoAudio = np.zeros((2, int(3.0 * 48000)), dtype=np.float32)  # 3.0 s @ 48 kHz
    globalBias = {(0, 150, 60): 2.0}  # t = 1.50 s -> inside Seg 0 [0..2.048s] (NOT outside 32767/48000=0.68s!)
    transcribeYourmt3WithCache(
        runner=rStereo, audio16k=stereoAudio, sr=48000, preset=None,
        soloOverlapStride=False, activeChannelsOverride=[0], useFsm=True, acousticBias=globalBias,
    )
    assert len(seenEndSecs) == 1 and seenEndSecs[0] == pytest.approx(3.0, abs=1e-4), f"Wrong stereo audioEndSec: {seenEndSecs}"
    assert (0, 150, 60) in mStereo.seenBiases[0], (
        f"segDurSec wrongly used sr=48000 (0.68s) instead of model.audio_cfg (2.048s), dropping tick 150: {mStereo.seenBiases}"
    )

