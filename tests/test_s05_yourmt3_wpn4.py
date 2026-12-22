"""S05 (WP-N4) Real-Oracle & Unit Verification: b80_ps2, 512**-0.5 parity, R2, B3, B15, FSM, fp16 cache, MoE hook."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import resample_poly
import torch

from engine.Config import loadPreset
from engine.coupled.StateTensor import StateTensor
from engine.coupled.YourMT3CacheBridge import (
    buildYourmt3CacheKey,
    captureTemporalMoeEntropy,
    decodeFromCachedEncRaw,
    transcribeYourmt3WithCache,
)
from engine.coupled.YourMT3LogitController import (
    CodecTokenLayout,
    SlotConstraint,
    TRAINED_MT3_FULL_PLUS_PROGRAMS,
    YourMT3GrammarFsmController,
    selectActiveChannelsForPreset,
)
from engine.ingress.FFmpegLoader import decodeAudio
from engine.neural.yourmt3.model.ff_layer import MixtralSparseMoeBlock
from engine.neural.yourmt3.model.t5mod_helper import task_cond_dec_generate
from engine.neural.yourmt3.utils.event2note import note_event2note
from engine.neural.yourmt3.utils.note_event_dataclasses import NoteEvent as Ymt3NoteEvent
from engine.Schema import InstrumentSpec, InstrumentationPreset, NoteEvent
from engine.spectral.NeuralOrchestra import (
    DEFAULT_YOURMT3_CKPT,
    RawMT3Note,
    _dedupeOverlappingNotes,
    _loadYourmt3Model,
    mapYourmt3ToOrchestraPreset,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRIEG_OGG = PROJECT_ROOT / "data" / "blind_benchmarks" / "grieg_mountain_king" / "live_recording.ogg"


def _loadGriegSnippet16k(startSec: float = 10.0, durSec: float = 6.0) -> np.ndarray:
    y44, sr = decodeAudio(GRIEG_OGG, sampleRate=44100)
    i0 = int(round(startSec * sr))
    i1 = int(round((startSec + durSec) * sr))
    yCut = y44[i0:i1].astype(np.float32)
    y16 = resample_poly(yCut, 160, 441).astype(np.float32)
    peak = float(np.max(np.abs(y16)))
    if peak > 1e-6:
        y16 = (y16 / peak * 0.90).astype(np.float32)
    return y16


def _buildSoloCelloPreset() -> tuple[InstrumentationPreset, InstrumentSpec]:
    celloSpec = loadPreset("chamber_strings").byId("cello")
    preset = InstrumentationPreset(
        name="solo_cello_ssot",
        description="Solo cello derived from SSOT chamber_strings preset",
        instruments=[celloSpec],
    )
    return preset, celloSpec


def test_s05_b3_piano_concerto_b15_fixes_and_immutable_cache_key(tmp_path: Path) -> None:
    """Verify Gate 0-B default, B3 grand-staff Piano Concerto routing, B15 fixes, and event2note EOF/drone."""
    assert "b80_ps2" in str(DEFAULT_YOURMT3_CKPT), f"Unexpected default ckpt: {DEFAULT_YOURMT3_CKPT}"
    assert len(TRAINED_MT3_FULL_PLUS_PROGRAMS) == 35, f"Expected 35 programs, got {len(TRAINED_MT3_FULL_PLUS_PROGRAMS)}"
    assert 101 not in TRAINED_MT3_FULL_PLUS_PROGRAMS, "Untrained GM 101 chorus must be excluded"

    # Immutable cache key (ckpt_sha256, adapter_sha256, device)
    fA = tmp_path / "m.ckpt"
    fAd = tmp_path / "ad.safetensors"
    fA.write_bytes(b"ckpt-v1")
    fAd.write_bytes(b"adapter-v1")
    k1 = buildYourmt3CacheKey(fA, "cpu", None)
    k2 = buildYourmt3CacheKey(fA, "cpu", fAd)
    fA.write_bytes(b"ckpt-v2-different")
    k3 = buildYourmt3CacheKey(fA, "cpu", None)
    assert len(k1) == 3 and k1[0] != k3[0] and k1[1] == "" and k2[1] != "", f"Cache key mismatch: {k1}, {k2}, {k3}"

    # B3: Grand-staff Piano Concerto (piano_rh + piano_lh + strings) routes GM 0..7 strictly to keyboard
    concerto = InstrumentationPreset(
        name="piano_concerto_test",
        description="Test grand-staff piano concerto",
        instruments=[
            InstrumentSpec(
                id="piano_rh", name="Piano RH", abbreviation="Pno.", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, clefSign="G", clefLine=2, midiMin=21, midiMax=108,
            ),
            InstrumentSpec(
                id="piano_lh", name="Piano LH", abbreviation="Pno.", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, clefSign="F", clefLine=4, midiMin=21, midiMax=108,
            ),
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln.", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2, midiMin=55, midiMax=93,
            ),
            InstrumentSpec(
                id="cello", name="Cello", abbreviation="Vc.", family="strings",
                musicxmlSound="strings.cello", midiProgram=43, clefSign="F", clefLine=4, midiMin=36, midiMax=72,
            ),
        ],
    )
    rawConcerto = [
        RawMT3Note(gmProgram=0, isDrum=False, midiPitch=45, onsetSec=0.1, offsetSec=0.6, velocity=84, tokenLogProb=-0.18),
        RawMT3Note(gmProgram=0, isDrum=False, midiPitch=60, onsetSec=0.1, offsetSec=0.6, velocity=96, tokenLogProb=-0.12),
        RawMT3Note(gmProgram=4, isDrum=False, midiPitch=72, onsetSec=0.1, offsetSec=0.6, velocity=48, tokenLogProb=-0.35),
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=69, onsetSec=0.2, offsetSec=0.8, velocity=64, tokenLogProb=-0.20),
    ]
    routedConcerto = mapYourmt3ToOrchestraPreset(rawConcerto, concerto)
    byKey = {(n.instrumentId, n.midiPitch): n for n in routedConcerto}
    assert ("piano_lh", 45) in byKey, f"Expected bass A2 on piano_lh, got {list(byKey.keys())}"
    assert ("piano_rh", 60) in byKey, f"Expected C4 on piano_rh, got {list(byKey.keys())}"
    assert ("piano_rh", 72) in byKey, f"Expected C5 on piano_rh, got {list(byKey.keys())}"
    assert ("violin", 69) in byKey, f"Expected A4 on violin, got {list(byKey.keys())}"
    # B15b: velocity-derived dynamics & exact calibrated confidence
    assert byKey[("piano_rh", 60)].dynamic == "f"
    assert byKey[("piano_rh", 72)].dynamic == "p"
    assert abs(byKey[("piano_rh", 60)].confidence - round(math.exp(-0.12), 4)) < 1e-4
    assert abs(byKey[("piano_rh", 72)].confidence - round(math.exp(-0.35), 4)) < 1e-4

    # B15a: Zero octave-folding on out-of-preset pitches
    chamber = loadPreset("chamber_strings")  # playable union [28..93]
    rawOut = [
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=105, onsetSec=0.1, offsetSec=0.5, velocity=80),
        RawMT3Note(gmProgram=43, isDrum=False, midiPitch=22, onsetSec=0.1, offsetSec=0.5, velocity=80),
        RawMT3Note(gmProgram=42, isDrum=False, midiPitch=48, onsetSec=0.1, offsetSec=0.5, velocity=75),
    ]
    routedChamber = mapYourmt3ToOrchestraPreset(rawOut, chamber)
    assert len(routedChamber) == 1, f"Expected 1 in-range chamber note, got {routedChamber}"
    assert routedChamber[0].midiPitch == 48 and routedChamber[0].instrumentId == "cello"

    # B15c: _dedupeOverlappingNotes syncs rawDurationSec when extending offsetSec
    dupA = NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=1.0, offsetSec=1.4, velocity=70, confidence=0.7)
    dupB = NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=1.02, offsetSec=2.1, velocity=84, confidence=0.91)
    deduped = _dedupeOverlappingNotes([dupA, dupB])
    assert len(deduped) == 1, f"Expected 1 deduped note, got {deduped}"
    assert abs(deduped[0].offsetSec - 2.1) < 1e-6
    assert abs((deduped[0].rawDurationSec or 0.0) - 1.1) < 1e-4
    assert deduped[0].confidence == 0.91

    # event2note EOF & >10s drone fix
    evEof = [Ymt3NoteEvent(is_drum=False, program=42, time=2.0, velocity=1, pitch=48)]
    notesEof, _ = note_event2note(evEof, end_time=4.5)
    assert len(notesEof) == 1 and abs(notesEof[0].offset - 4.5) < 1e-4

    evDrone = [
        Ymt3NoteEvent(is_drum=False, program=42, time=0.5, velocity=1, pitch=36),
        Ymt3NoteEvent(is_drum=False, program=42, time=12.5, velocity=0, pitch=36),
    ]
    notesDrone, _ = note_event2note(evDrone, end_time=13.0)
    assert len(notesDrone) == 1 and abs((notesDrone[0].offset - notesDrone[0].onset) - 12.0) < 1e-4


def test_s05_fsm_float16_no_overflow_and_solo_channels() -> None:
    """Fast 0-checkpoint unit test for YourMT3GrammarFsmController in float32 & float16 + SSOT soloCello range."""
    soloCello, celloSpec = _buildSoloCelloPreset()
    assert celloSpec.midiMin == 36 and celloSpec.midiMax == 72, f"Unexpected SSOT cello range: {celloSpec}"
    soloChs = selectActiveChannelsForPreset(soloCello)
    assert 5 in soloChs and 11 in soloChs, f"Solo cello missing core/vibrato channels: {soloChs}"

    layout = CodecTokenLayout(
        vocabSize=596,
        padId=0,
        eosId=1,
        unkId=2,
        shiftStart=3,
        shiftEnd=208,
        pitchStart=209,
        pitchEnd=336,
        velOffId=337,
        velOnId=338,
        tieId=339,
        progStart=340,
        progEnd=467,
        drumStart=468,
        drumEnd=595,
    )
    slot = SlotConstraint(
        channelId=5,
        allowedPrograms=frozenset({42}),
        pitchMin=celloSpec.midiMin,
        pitchMax=celloSpec.midiMax,
        allowDrum=False,
    )

    for dtype in (torch.float32, torch.float16):
        fsm = YourMT3GrammarFsmController(layout=layout, slotConstraints=[slot], batchSize=1, maxLength=32)
        rawLogits = torch.zeros((1, 1, 1, layout.vocabSize), dtype=dtype)
        rawLogits[0, 0, 0, layout.tieId] = 2.0
        masked = fsm.processLogits(rawLogits, stepIdx=0)
        assert masked.dtype == dtype, f"FSM changed logits dtype from {dtype} to {masked.dtype}"
        assert torch.isfinite(masked[0, 0, 0, layout.tieId]), f"Allowed tie token non-finite in {dtype}"
        assert int(masked.argmax(dim=-1).item()) == layout.tieId, f"FSM failed to select tie token in {dtype}"


@pytest.mark.live_weights
def test_s05_logit_scale_parity_under_1e4() -> None:
    """Mandatory S05 Exit Gate: inference `t5mod_helper` scaled logits match `YourMT3.forward()` within `< 1e-4`."""
    assert DEFAULT_YOURMT3_CKPT.exists(), f"Missing b80_ps2 checkpoint: {DEFAULT_YOURMT3_CKPT}"
    assert GRIEG_OGG.exists(), f"Missing Grieg audio: {GRIEG_OGG}"

    runner = _loadYourmt3Model(device="cpu", ckptPath=DEFAULT_YOURMT3_CKPT)
    model = runner.model
    y16 = _loadGriegSnippet16k(startSec=10.0, durSec=2.2)
    feats, _ = runner.preprocessWithStride(y16, sr=16000, hopFraction=1.0)
    xSeg = feats[:1].to("cpu")

    capturedStepLogits: list[torch.Tensor] = []
    unscaledCaptured: list[torch.Tensor] = []

    def _captureHook(logits: torch.FloatTensor, _stepIdx: int) -> torch.FloatTensor:
        capturedStepLogits.append(logits.detach().cpu().clone())
        return logits

    def _captureUnscaledHook(logits: torch.FloatTensor, _stepIdx: int) -> torch.FloatTensor:
        unscaledCaptured.append(logits.detach().cpu().clone())
        return logits

    with torch.inference_mode():
        encRaw = model.encode_audio(xSeg)
        encHs = model.project_enc_raw(encRaw)
        predIds = task_cond_dec_generate(
            decoder=model.decoder,
            decoder_type=model.decoder_type,
            embed_tokens=model.embed_tokens,
            lm_head=model.lm_head,
            encoder_hidden_states=encHs,
            shift_right_fn=model.shift_right_fn,
            max_length=12,
            stop_at_eos=False,
            logit_processor=_captureHook,
            apply_tied_scaling=True,
        )
        infLogits = torch.cat(capturedStepLogits, dim=2)
        fwdLogits = model.forward(xSeg, predIds)["logits"].detach().cpu()

        task_cond_dec_generate(
            decoder=model.decoder,
            decoder_type=model.decoder_type,
            embed_tokens=model.embed_tokens,
            lm_head=model.lm_head,
            encoder_hidden_states=encHs,
            shift_right_fn=model.shift_right_fn,
            max_length=2,
            stop_at_eos=False,
            logit_processor=_captureUnscaledHook,
            apply_tied_scaling=False,
        )

    maxAbsDiff = float((infLogits - fwdLogits).abs().max().item())
    scaleRatio = float(unscaledCaptured[0].abs().mean().item() / max(1e-9, infLogits[:, :, :1, :].abs().mean().item()))
    assert maxAbsDiff < 1e-4, f"Logit-scale parity violated: maxAbsDiff={maxAbsDiff:.6e} >= 1e-4"
    assert abs(scaleRatio - math.sqrt(512.0)) < 0.05, f"Unexpected unscaled/scaled ratio: {scaleRatio}"


def _assertOrchestraCacheAndLogProbs(
    runner: object,
    y16: np.ndarray,
    tmp_path: Path,
) -> object:
    fullOrch = loadPreset("full_orchestra")
    orchMin = min(i.midiMin for i in fullOrch.instruments)
    orchMax = max(i.midiMax for i in fullOrch.instruments)
    with StateTensor.openRun("s05_orch_test", sampleRate=16000, durationSec=6.0, scratchRoot=tmp_path) as z:
        res = transcribeYourmt3WithCache(
            runner=runner, audio16k=y16, sr=16000, preset=fullOrch, stateTensor=z, useFsm=True
        )
        assert res.hopFraction == 1.0
        assert res.moeEntropy.ndim == 2
        assert res.moeEntropy.shape[1] == 110
        assert np.all(np.isfinite(res.moeEntropy))
        assert float(res.moeEntropy.mean()) > 0.0
        assert len(z.yourmt3Segments) == res.moeEntropy.shape[0]
        cached0 = z.loadYourmt3EncRaw(0)
        assert cached0.dtype == np.float16
        assert cached0.shape == (1, 110, 2 * len(res.activeChannels), 128)
        reIds, reLps = decodeFromCachedEncRaw(runner, cached0, res.activeChannels, useFsm=True)
        assert (reIds.shape[0], reIds.shape[1]) == (1, len(res.activeChannels))
        assert reLps.shape == reIds.shape
        assert bool(np.all(np.isfinite(reLps))), "Non-finite log-probs from decodeFromCachedEncRaw"
        assert int((reIds > 2).sum().item()) > 0, "decodeFromCachedEncRaw produced only PAD/EOS/UNK tokens"

    assert res.errCounter.get("Err/Note off without note on", 0) == 0
    assert res.errCounter.get("Err/Missing tie", 0) == 0
    assert res.errCounter.get("Err/Shift out of range", 0) == 0
    assert len(res.notes) > 0
    for n in res.notes:
        if not n.isDrum:
            assert orchMin <= n.midiPitch <= orchMax, f"Out-of-preset pitch {n.midiPitch}"
            assert n.gmProgram in TRAINED_MT3_FULL_PLUS_PROGRAMS, f"Untrained GM program {n.gmProgram}"
        assert n.tokenLogProb is not None and math.isfinite(n.tokenLogProb), f"Invalid tokenLogProb: {n}"
        assert -20.0 <= n.tokenLogProb <= 0.0, f"tokenLogProb out of [-20, 0]: {n.tokenLogProb}"
    return res


@pytest.mark.live_weights
def test_s05_r2_fsm_fp16_cache_moe_hook_and_solo_stride(tmp_path: Path) -> None:
    """Verify R2 direct MT3_FULL_PLUS, zero FSM/out-of-preset ghosts, fp16 enc_raw cache, MoE hook cleanup & 50% solo stride."""
    assert DEFAULT_YOURMT3_CKPT.exists(), f"Missing b80_ps2 checkpoint: {DEFAULT_YOURMT3_CKPT}"
    assert GRIEG_OGG.exists(), f"Missing Grieg audio: {GRIEG_OGG}"

    runner = _loadYourmt3Model(device="cpu", ckptPath=DEFAULT_YOURMT3_CKPT)
    model = runner.model
    y16 = _loadGriegSnippet16k(startSec=10.0, durSec=6.0)

    # 1. Verify bit-exact channel-sliced pre_decoder projection (`0.0` diff)
    feats, _ = runner.preprocessWithStride(y16, sr=16000, hopFraction=1.0)
    with torch.inference_mode():
        encRaw = model.encode_audio(feats[:1])
        fullHs = model.project_enc_raw(encRaw)
        subset = [0, 4, 5, 11]
        slicedHs = model.project_enc_raw(encRaw, active_channels=subset)
        expectedHs = fullHs.index_select(dim=1, index=torch.tensor(subset, dtype=torch.long))
        assert float((slicedHs - expectedHs).abs().max().item()) == 0.0

    # 2. Verify full_orchestra FSM decode + fp16 cache + re-decode values + all-finite tokenLogProb
    res = _assertOrchestraCacheAndLogProbs(runner, y16, tmp_path)

    # 3. Verify 50% solo stride + ch 11 vibrato guard + zero out-of-preset ghosts on SSOT solo cello
    soloCello, celloSpec = _buildSoloCelloPreset()
    resSolo = transcribeYourmt3WithCache(
        runner=runner, audio16k=y16, sr=16000, preset=soloCello, stateTensor=None, useFsm=True
    )
    assert resSolo.hopFraction == 0.5
    assert len(resSolo.startSecs) > len(res.startSecs)
    assert resSolo.errCounter.get("Err/Note off without note on", 0) == 0
    for n in resSolo.notes:
        if not n.isDrum:
            assert celloSpec.midiMin <= n.midiPitch <= celloSpec.midiMax

    # 4. Verify MoE hook cleanup even on forced exception (`try...finally: hook.remove()`)
    temporalBlocks = [
        mod for name, mod in model.encoder.named_modules()
        if isinstance(mod, MixtralSparseMoeBlock) and "temporal_transformer" in name
    ]
    assert len(temporalBlocks) == 6
    with pytest.raises(RuntimeError, match="forced_moe_hook_error"):
        with captureTemporalMoeEntropy(model):
            assert all(len(blk._forward_hooks) == 1 for blk in temporalBlocks)
            raise RuntimeError("forced_moe_hook_error")
    assert all(len(blk._forward_hooks) == 0 for blk in temporalBlocks)
