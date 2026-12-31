from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mido
import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn as nn

from engine.coupled.YourMT3LogitController import CodecTokenLayout
from engine.neural.yourmt3.utils.event2note import merge_zipped_note_events_and_ties_to_notes
from engine.neural.yourmt3.utils.task_manager import TaskManager
from engine.spectral.TranskunAdapter import LoraLinear
from engine.spectral.YourMT3Adapter import (
    DEFAULT_YOURMT3_CKPT_REL,
    SOLO_CELLO_CHANNEL,
    SOLO_CELLO_GM_PROGRAM,
    SOLO_CELLO_TRAIN_CHANNELS,
    attachYourmt3TrainableLora,
    computeYourmt3ChannelSlicedLoss,
    discoverYourmt3LoraTargetNames,
    extractYourmt3AdapterStateDict,
    forwardYourmt3ChannelSlicedLogits,
    restoreYourmt3AdapterStateDict,
    setYourmt3AdapterTrainModes,
)
from scripts.TrainYourMT3Adapter import (
    SAMPLE_RATE_16K,
    SEGMENT_DUR_SEC,
    CelloCorpusSplit,
    CelloNote,
    ContinuousTrackEntry,
    IsolatedSampleEntry,
    buildColabBundle,
    detectActiveSampleBounds,
    encodeSoloCelloSegmentTokens,
    loadCelloCorpus,
    parseMidiToCelloNotes,
    parseScientificPitchName,
    parseUrmpNotesTxt,
    runCpuPreflightSmokeTest,
    splitTrainAndValCorpus,
    trimOverlappingSamePitch,
)


class _MiniAttnSelf(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)


class _MiniAttnBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.self = _MiniAttnSelf(dim)
        self.output = nn.Module()
        self.output.dense = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output.dense(self.self.query(x) + self.self.key(x) + self.self.value(x))


class _MiniT5Attn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o(self.q(x) + self.k(x) + self.v(x))


class _MiniYourMT3(nn.Module):
    """Minimal YourMT3+ structure matching exact submodule paths, tied scaling, and multi-channel contract."""

    def __init__(self, *, dModel: int = 16, dLat: int = 8, numCh: int = 13, tieEmbeddings: bool = True) -> None:
        super().__init__()
        self.task_manager = TaskManager(task_name="mc13_full_plus_256")
        self.decoder_type = "multi-t5"
        self.max_total_token_length = 64
        self.model_cfg: dict[str, Any] = {
            "tie_word_embeddings": tieEmbeddings,
            "decoder": {"multi-t5": {"d_model": dModel, "num_channels": numCh}},
        }
        self._dLat = dLat
        self._dModel = dModel
        self._numCh = numCh

        self.pre_encoder = nn.Sequential(nn.Conv2d(1, 2, kernel_size=1), nn.BatchNorm2d(2))
        encBlock = nn.Module()
        encBlock.spectral_cross_attention = _MiniAttnBlock(dLat)
        locLayer = nn.Module()
        locLayer.attention = _MiniAttnBlock(dLat)
        locLayer.moe_w1 = nn.Linear(dLat, dLat, bias=False)
        encBlock.local_transformer = nn.ModuleList([locLayer])
        tmpLayer = nn.Module()
        tmpLayer.attention = _MiniAttnBlock(dLat)
        encBlock.temporal_transformer = nn.ModuleList([tmpLayer])
        self.encoder = nn.Module()
        self.encoder.blocks = nn.ModuleList([encBlock])

        proj = nn.Module()
        proj.linear = nn.Linear(dLat * 2, dModel, bias=False)
        self.pre_decoder = nn.ModuleList([proj])

        decLayer0 = nn.Module()
        decLayer0.SelfAttention = _MiniT5Attn(dModel)
        decLayer1 = nn.Module()
        decLayer1.EncDecAttention = _MiniT5Attn(dModel)
        decLayer2 = nn.Module()
        decLayer2.DenseReluDense = nn.Linear(dModel, dModel, bias=False)
        decBlk = nn.Module()
        decBlk.layer = nn.ModuleList([decLayer0, decLayer1, decLayer2])
        decStack = nn.Module()
        decStack.block = nn.ModuleList([decBlk])
        self.decoder = nn.Module()
        self.decoder.decoder = decStack

        vocabSize = int(self.task_manager.tokenizer.codec.num_classes)
        self.embed_tokens = nn.Embedding(vocabSize, dModel)
        self.lm_head = nn.Module()
        self.lm_head.tie_word_embeddings = tieEmbeddings
        self.lm_head.d_model = dModel
        self.lm_head.lm_head = nn.Linear(dModel, vocabSize, bias=False)

        self.spectrogram = self._spec
        self.encoder.forward = self._encForward
        self.decoder.forward = self._decForward
        self.lm_head.forward = self._lmHeadForward

    def _spec(self, x: torch.Tensor) -> torch.Tensor:
        bsz = int(x.shape[0])
        meanVal = x.mean(dim=-1, keepdim=True).unsqueeze(-1)
        return meanVal.expand(bsz, 1, 4, self._dLat).contiguous()

    def _encForward(self, inputs_embeds: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz = int(inputs_embeds.shape[0])
        base = inputs_embeds.mean(dim=1).unsqueeze(2).expand(bsz, 4, self._numCh * 2, self._dLat)
        blk = self.encoder.blocks[0]
        h = blk.spectral_cross_attention(base)
        h = blk.local_transformer[0].attention(h)
        h = blk.temporal_transformer[0].attention(h)
        return {"last_hidden_state": h}

    def project_enc_raw(self, enc_raw: torch.Tensor, active_channels: list[int] | None = None) -> torch.Tensor:
        chs = active_channels if active_channels is not None else list(range(self._numCh))
        idx = [i for c in chs for i in (2 * c, 2 * c + 1)]
        slc = enc_raw.index_select(dim=2, index=torch.tensor(idx, dtype=torch.long, device=enc_raw.device))
        bsz, tLen, _, dLat = slc.shape
        grouped = slc.view(bsz, tLen, len(chs), 2 * dLat).permute(0, 2, 1, 3).contiguous()
        return self.pre_decoder[0].linear(grouped)

    def shift_right_fn(self, labels: torch.Tensor) -> torch.Tensor:
        shifted = torch.zeros_like(labels)
        shifted[..., 1:] = labels[..., :-1]
        return shifted

    def _decForward(
        self, inputs_embeds: torch.Tensor, encoder_hidden_states: torch.Tensor, return_dict: bool = False
    ) -> tuple[torch.Tensor, None]:
        blk = self.decoder.decoder.block[0]
        h = blk.layer[0].SelfAttention(inputs_embeds)
        encPool = encoder_hidden_states.mean(dim=2, keepdim=True).expand_as(h)
        h = blk.layer[1].EncDecAttention(h + encPool)
        h = blk.layer[2].DenseReluDense(h)
        return h, None

    def _lmHeadForward(self, dec_hs: torch.Tensor) -> torch.Tensor:
        if self.lm_head.tie_word_embeddings:
            dec_hs = dec_hs * (float(self.lm_head.d_model) ** -0.5)
        return self.lm_head.lm_head(dec_hs)


def test_yourmt3_lora_target_discovery_attach_extract_restore_and_modes() -> None:
    """Dynamic LoRA discovery selects ONLY Attention + pre_decoder, freezes base & BN, and enforces exact restore."""
    torch.manual_seed(101)
    model = _MiniYourMT3()
    targets = discoverYourmt3LoraTargetNames(model)
    assert len(targets) == 21
    assert "pre_decoder.0.linear" in targets
    assert all("moe_w1" not in t and "DenseReluDense" not in t and "lm_head" not in t for t in targets)

    stats = attachYourmt3TrainableLora(model, loraRank=4, loraAlpha=8.0)
    assert stats["targetLayers"] == 21
    assert stats["trainableParams"] > 0 and stats["frozenParams"] > 0
    with pytest.raises(RuntimeError, match="already attached"):
        attachYourmt3TrainableLora(model, loraRank=4, loraAlpha=8.0)

    setYourmt3AdapterTrainModes(model)
    assert model.training is False
    assert model.pre_encoder.training is False
    assert model.encoder.training is False
    assert model.decoder.training is False
    loraMods = [m for m in model.modules() if isinstance(m, LoraLinear)]
    assert len(loraMods) == 21
    assert all(m.training is True for m in loraMods)

    with torch.no_grad():
        for m in loraMods:
            m.lora_B.fill_(0.05)
    sd = extractYourmt3AdapterStateDict(model)
    assert len(sd) == 21 * 3
    assert all(k.endswith((".lora_A", ".lora_B", ".lora_alpha")) for k in sd)
    assert all(v.device.type == "cpu" and v.dtype == torch.float32 for v in sd.values())

    with torch.no_grad():
        for m in loraMods:
            m.lora_B.zero_()
    restoredCount = restoreYourmt3AdapterStateDict(model, sd)
    assert restoredCount == 21
    assert all(float(m.lora_B.abs().mean().item()) == pytest.approx(0.05) for m in loraMods)

    badPayload = dict(sd)
    badPayload.pop("pre_decoder.0.linear.lora_A")
    with pytest.raises(KeyError, match="Missing LoRA keys"):
        restoreYourmt3AdapterStateDict(model, badPayload)

    badShape = dict(sd)
    badShape["pre_decoder.0.linear.lora_A"] = torch.zeros((2, 16))
    with pytest.raises(ValueError, match="LoRA shape mismatch"):
        restoreYourmt3AdapterStateDict(model, badShape)


def test_channel_sliced_loss_weighting_and_tied_scaling_parity() -> None:
    """Channel-sliced forward replicates double tied scaling, boosts tie/velOff loss, and isolates frozen grads."""
    torch.manual_seed(102)
    model = _MiniYourMT3(dModel=16, tieEmbeddings=True)
    attachYourmt3TrainableLora(model, loraRank=4, loraAlpha=8.0)
    setYourmt3AdapterTrainModes(model)

    layout = CodecTokenLayout.fromTaskManager(model.task_manager)
    toks = encodeSoloCelloSegmentTokens(
        [CelloNote(0.0, 3.0, 48), CelloNote(0.6, 1.2, 35)],
        segStartSec=0.4,
        segDurSec=SEGMENT_DUR_SEC,
        layout=layout,
        activeChannels=SOLO_CELLO_TRAIN_CHANNELS,
        primaryChannelId=SOLO_CELLO_CHANNEL,
        maxTokenLen=64,
    )
    x = torch.randn((1, 1, 1600))
    y = torch.from_numpy(toks[np.newaxis, :, :]).long()

    logitsTied, trimmed = forwardYourmt3ChannelSlicedLogits(model, x, y, SOLO_CELLO_TRAIN_CHANNELS, useBf16=False)
    assert int(trimmed.shape[2]) < 64
    model.model_cfg["tie_word_embeddings"] = False
    model.lm_head.tie_word_embeddings = False
    logitsUntied, _ = forwardYourmt3ChannelSlicedLogits(model, x, y, SOLO_CELLO_TRAIN_CHANNELS, useBf16=False)
    assert float((logitsUntied / logitsTied.clamp_min(1e-12)).abs().median().item()) == pytest.approx(16.0, rel=1e-3)

    model.model_cfg["tie_word_embeddings"] = True
    model.lm_head.tie_word_embeddings = True
    lossBase, mBase = computeYourmt3ChannelSlicedLoss(
        model, x, y, SOLO_CELLO_TRAIN_CHANNELS, primaryChannelId=SOLO_CELLO_CHANNEL, distractorWeight=0.15, tieOffWeight=1.0
    )
    lossBoost, _ = computeYourmt3ChannelSlicedLoss(
        model, x, y, SOLO_CELLO_TRAIN_CHANNELS, primaryChannelId=SOLO_CELLO_CHANNEL, distractorWeight=0.15, tieOffWeight=3.0
    )
    assert bool(torch.isfinite(lossBase)) and bool(torch.isfinite(lossBoost))
    assert abs(float(lossBoost.item()) - float(lossBase.item())) > 1e-6
    assert mBase["trimLen"] == float(trimmed.shape[2])

    lossBoost.backward()
    assert all(p.grad is None for p in model.pre_encoder.parameters())
    assert all(p.grad is None for p in model.lm_head.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.parameters() if p.requires_grad)

    allPad = torch.full_like(y, layout.padId)
    with pytest.raises(ValueError, match="100% PAD"):
        computeYourmt3ChannelSlicedLoss(model, x, allPad, SOLO_CELLO_TRAIN_CHANNELS)


def test_segment_tokenizer_full_window_tie_pizzicato_floor_and_roundtrip() -> None:
    """Tokenizer preserves full-window-spanning ties, floors short pizzicatos >=35ms, and round-trips with 0 errors."""
    tm = TaskManager(task_name="mc13_full_plus_256")
    layout = CodecTokenLayout.fromTaskManager(tm)
    primPos = SOLO_CELLO_TRAIN_CHANNELS.index(SOLO_CELLO_CHANNEL)

    spanNotes = [CelloNote(onsetSec=0.0, offsetSec=5.0, midiPitch=50)]
    spanToks = encodeSoloCelloSegmentTokens(
        spanNotes, segStartSec=1.0, segDurSec=SEGMENT_DUR_SEC, layout=layout, activeChannels=SOLO_CELLO_TRAIN_CHANNELS
    )
    primSpan = [int(t) for t in spanToks[primPos].tolist() if int(t) != layout.padId]
    assert primSpan == [layout.progStart + SOLO_CELLO_GM_PROGRAM, layout.pitchStart + 50, layout.tieId, layout.eosId]
    for idx in range(len(SOLO_CELLO_TRAIN_CHANNELS)):
        if idx != primPos:
            distToks = [int(t) for t in spanToks[idx].tolist() if int(t) != layout.padId]
            assert distToks == [layout.tieId, layout.eosId]
    _, decTies, _, decErr = tm.detokenize(spanToks[primPos].tolist(), start_time=1.0)
    assert sum(int(v) for v in decErr.values()) == 0
    assert [(int(t.program), int(t.pitch)) for t in decTies] == [(SOLO_CELLO_GM_PROGRAM, 50)]

    mixedNotes = [
        CelloNote(onsetSec=0.10, offsetSec=2.60, midiPitch=48),
        CelloNote(onsetSec=0.60, offsetSec=1.90, midiPitch=35),
        CelloNote(onsetSec=0.66, offsetSec=1.95, midiPitch=42),
        CelloNote(onsetSec=1.10, offsetSec=1.115, midiPitch=69),
        CelloNote(onsetSec=1.30, offsetSec=1.60, midiPitch=69),
        CelloNote(onsetSec=1.50, offsetSec=1.80, midiPitch=69),
    ]
    toks = encodeSoloCelloSegmentTokens(
        mixedNotes, segStartSec=0.50, segDurSec=SEGMENT_DUR_SEC, layout=layout, activeChannels=SOLO_CELLO_TRAIN_CHANNELS
    )
    nes, ties, lastAct, err = tm.detokenize(toks[primPos].tolist(), start_time=0.50)
    assert sum(int(v) for v in err.values()) == 0
    mergedNotes, mErr = merge_zipped_note_events_and_ties_to_notes([(nes, ties, lastAct, 0.50)], end_time=0.50 + SEGMENT_DUR_SEC)
    assert sum(int(v) for v in mErr.values()) == 0
    pitches = [int(n.pitch) for n in mergedNotes]
    assert 35 in pitches and 42 in pitches and pitches.count(69) == 3
    pizzNote = next(n for n in mergedNotes if int(n.pitch) == 69 and abs(float(n.onset) - 1.10) <= 0.02)
    assert float(pizzNote.offset) - float(pizzNote.onset) >= 0.030

    trimmed = trimOverlappingSamePitch([CelloNote(0.2, 0.8, 60), CelloNote(0.5, 1.0, 60)])
    assert len(trimmed) == 2 and trimmed[0].offsetSec == pytest.approx(0.5) and trimmed[1].onsetSec == pytest.approx(0.5)


def test_corpus_parsers_pitch_names_active_bounds_and_bundle_firewall(tmp_path: Path) -> None:
    """Verify SPN parser, URMP/MIDI parsers, active bounds detector, bundle round-trip, and holdout rejection."""
    assert parseScientificPitchName("B1") == 35
    assert parseScientificPitchName("C2") == 36
    assert parseScientificPitchName("A#2") == 46
    assert parseScientificPitchName("Ab4") == 68
    assert parseScientificPitchName("G6") == 91
    with pytest.raises(ValueError, match="Unparseable pitch"):
        parseScientificPitchName("H9")

    urmpTxt = tmp_path / "Notes_1_vc_test.txt"
    urmpTxt.write_text("0.500\t61.735\t0.400\n1.000\t440.000\t0.250\n", encoding="utf-8")
    urmpNotes = parseUrmpNotesTxt(urmpTxt)
    assert [(n.midiPitch, round(n.onsetSec, 2), round(n.offsetSec, 2)) for n in urmpNotes] == [
        (35, 0.5, 0.9),
        (69, 1.0, 1.25),
    ]

    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.Message("note_on", note=48, velocity=80, channel=0, time=240))
    tr.append(mido.Message("note_on", note=36, velocity=90, channel=9, time=0))
    tr.append(mido.Message("note_off", note=48, velocity=0, channel=0, time=480))
    mid.tracks.append(tr)
    midPath = tmp_path / "sample_em.mid"
    mid.save(str(midPath))
    midNotes = parseMidiToCelloNotes(midPath)
    assert len(midNotes) == 1 and midNotes[0].midiPitch == 48 and midNotes[0].gmProgram == SOLO_CELLO_GM_PROGRAM
    assert midNotes[0].onsetSec == pytest.approx(0.25) and midNotes[0].offsetSec == pytest.approx(0.75)

    t = np.arange(SAMPLE_RATE_16K * 2, dtype=np.float32) / float(SAMPLE_RATE_16K)
    burst = np.zeros_like(t)
    burst[int(0.40 * SAMPLE_RATE_16K) : int(1.10 * SAMPLE_RATE_16K)] = 0.5 * np.sin(
        2.0 * math.pi * 220.0 * t[int(0.40 * SAMPLE_RATE_16K) : int(1.10 * SAMPLE_RATE_16K)]
    )
    a0, a1 = detectActiveSampleBounds(burst, SAMPLE_RATE_16K, isPizz=False)
    assert 0.35 <= a0 <= 0.42 and 1.05 <= a1 <= 1.15

    rawRoot = tmp_path / "raw_cello"
    (rawRoot / "musicnet_solo_cello").mkdir(parents=True)
    (rawRoot / "tinysol_cello").mkdir(parents=True)
    (rawRoot / "uiowa_cello_pizz").mkdir(parents=True)
    sf.write(str(rawRoot / "musicnet_solo_cello" / "9001.wav"), burst, SAMPLE_RATE_16K, subtype="PCM_16")
    mid.save(str(rawRoot / "musicnet_solo_cello" / "9001_em.mid"))
    sf.write(str(rawRoot / "tinysol_cello" / "Vc-ord-C2-mf-4c-N.wav"), burst, SAMPLE_RATE_16K, subtype="PCM_16")
    sf.write(str(rawRoot / "uiowa_cello_pizz" / "Cello.pizz.ff.sulC.C2.stereo.wav"), burst, SAMPLE_RATE_16K, subtype="PCM_16")

    bundleDir = tmp_path / "bundle"
    rep = buildColabBundle(rawRoot, bundleDir)
    assert rep["status"] == "ok" and rep["firewall"]["leaks"] == 0
    assert rep["musicnetCount"] == 1 and rep["arcoSampleCount"] == 1 and rep["pizzSampleCount"] == 1

    loaded = loadCelloCorpus(bundleDir)
    assert len(loaded.musicnet) == 1 and len(loaded.arcoSamples) == 1 and len(loaded.pizzSamples) == 1
    assert loaded.arcoSamples[0].midiPitch == 36 and loaded.arcoSamples[0].stringName == "C"
    assert loaded.pizzSamples[0].technique == "pizz"

    sf.write(str(rawRoot / "musicnet_solo_cello" / "2298.wav"), burst, SAMPLE_RATE_16K, subtype="PCM_16")
    mid.save(str(rawRoot / "musicnet_solo_cello" / "2298_em.mid"))
    with pytest.raises(ValueError, match="Holdout track detected"):
        buildColabBundle(rawRoot, tmp_path / "bundle_blocked")

    fullDummy = CelloCorpusSplit(
        musicnet=[ContinuousTrackEntry(f"m{i}", "musicnet", midPath, midPath, "midi", False, 10.0) for i in range(6)],
        urmp=[ContinuousTrackEntry(f"u{i}", "urmp", midPath, midPath, "urmp_notes", True, 10.0) for i in range(4)],
        arcoSamples=[IsolatedSampleEntry(f"a{i}", "tinysol", midPath, "arco", 48, "mf", "C", 0.0, 1.0) for i in range(20)],
        pizzSamples=[IsolatedSampleEntry(f"p{i}", "uiowa_pizz", midPath, "pizz", 48, "ff", "C", 0.0, 0.5) for i in range(10)],
    )
    trSplit, vaSplit = splitTrainAndValCorpus(fullDummy)
    assert set(x.trackId for x in trSplit.musicnet).isdisjoint(x.trackId for x in vaSplit.musicnet)
    assert set(x.trackId for x in trSplit.urmp).isdisjoint(x.trackId for x in vaSplit.urmp)
    assert len(vaSplit.musicnet) >= 1 and len(vaSplit.urmp) >= 1
    assert len(vaSplit.arcoSamples) >= 2 and len(vaSplit.pizzSamples) >= 1


@pytest.mark.live_weights
def test_yourmt3_solo_cello_live_weights_cpu_preflight(tmp_path: Path) -> None:
    """Real `b80_ps2/model.ckpt` `$0` CPU preflight: zero-init, BN freeze, 125-layer grad isolation, reload merge & [5] FSM."""
    ckptPath = Path(__file__).resolve().parent.parent / DEFAULT_YOURMT3_CKPT_REL
    assert ckptPath.is_file(), f"Missing real YourMT3+ checkpoint at {ckptPath}"
    outAdapter = tmp_path / "live_preflight_solo_cello.safetensors"
    rep = runCpuPreflightSmokeTest(ckptPath, outAdapter, loraRank=8, loraAlpha=16.0, useBf16=False)
    assert rep["status"] == "ok"
    assert rep["paramStats"]["targetLayers"] == 125
    assert rep["adapterKeyCount"] == 375
    assert rep["zeroInitMaxDiff"] <= 1e-5
    assert rep["mergeMaxDiff"] <= 1e-4
    assert rep["maxBnDrift"] == 0.0
    assert rep["gradBLayers"] == 125
    assert rep["gradALayers"] == 125
    assert rep["decodedActiveChannels"] == [SOLO_CELLO_CHANNEL]
