"""S05 (WP-N4) Real-Oracle & Unit Verification: b80_ps2, 512**-0.5 parity, R2, B3, B15, FSM, fp16 cache, MoE hook."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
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
    TRAINED_MT3_FULL_PLUS_PROGRAMS,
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
    import soxr

    y44, sr = decodeAudio(GRIEG_OGG, sampleRate=44100)
    i0 = int(round(startSec * sr))
    i1 = int(round((startSec + durSec) * sr))
    yCut = y44[i0:i1].astype(np.float32)
    y16 = soxr.resample(yCut, sr, 16000).astype(np.float32)
    peak = float(np.max(np.abs(y16)))
    if peak > 1e-6:
        y16 = (y16 / peak * 0.90).astype(np.float32)
    return y16


def test_s05_b3_piano_concerto_b15_fixes_and_immutable_cache_key(tmp_path: Path) -> None:
    """Verify Gate 0-B default, B3 Piano routing, B15 (no octave-fold, dynamic, rawDurationSec), event2note EOF/drone."""
    assert "b80_ps2" in str(DEFAULT_YOURMT3_CKPT)
    assert len(TRAINED_MT3_FULL_PLUS_PROGRAMS) == 35
    assert 101 not in TRAINED_MT3_FULL_PLUS_PROGRAMS

    # Immutable cache key (ckpt_sha256, adapter_sha256, device)
    fA = tmp_path / "m.ckpt"
    fAd = tmp_path / "ad.safetensors"
    fA.write_bytes(b"ckpt-v1")
    fAd.write_bytes(b"adapter-v1")
    k1 = buildYourmt3CacheKey(fA, "cpu", None)
    k2 = buildYourmt3CacheKey(fA, "cpu", fAd)
    fA.write_bytes(b"ckpt-v2-different")
    k3 = buildYourmt3CacheKey(fA, "cpu", None)
    assert len(k1) == 3 and k1[0] != k3[0] and k1[1] == "" and k2[1] != ""

    # B3: Piano Concerto preset routes GM 0..7 strictly to keyboard (never strings!)
    concerto = InstrumentationPreset(
        name="piano_concerto_test",
        description="Test piano concerto",
        instruments=[
            InstrumentSpec(
                id="piano_rh", name="Piano RH", abbreviation="Pno.", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, clefSign="G", clefLine=2, midiMin=21, midiMax=108,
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
        RawMT3Note(gmProgram=0, isDrum=False, midiPitch=60, onsetSec=0.1, offsetSec=0.6, velocity=96, tokenLogProb=-0.12),
        RawMT3Note(gmProgram=4, isDrum=False, midiPitch=72, onsetSec=0.1, offsetSec=0.6, velocity=48, tokenLogProb=-0.35),
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=69, onsetSec=0.2, offsetSec=0.8, velocity=64, tokenLogProb=-0.20),
    ]
    routedConcerto = mapYourmt3ToOrchestraPreset(rawConcerto, concerto)
    byPitch = {n.midiPitch: n for n in routedConcerto}
    assert byPitch[60].instrumentId == "piano_rh"
    assert byPitch[72].instrumentId == "piano_rh"
    assert byPitch[69].instrumentId == "violin"
    # B15b: velocity-derived dynamics (not hardcoded "mf") & calibrated confidence (not hardcoded 0.88)
    assert byPitch[60].dynamic == "f"
    assert byPitch[72].dynamic == "p"
    assert abs(byPitch[60].confidence - round(math.exp(-0.12), 4)) < 1e-4
    assert byPitch[72].confidence != 0.88

    # B15a: Zero octave-folding on out-of-preset pitches
    chamber = loadPreset("chamber_strings")  # playable union [28..93]
    rawOut = [
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=105, onsetSec=0.1, offsetSec=0.5, velocity=80),
        RawMT3Note(gmProgram=43, isDrum=False, midiPitch=22, onsetSec=0.1, offsetSec=0.5, velocity=80),
        RawMT3Note(gmProgram=42, isDrum=False, midiPitch=48, onsetSec=0.1, offsetSec=0.5, velocity=75),
    ]
    routedChamber = mapYourmt3ToOrchestraPreset(rawOut, chamber)
    assert len(routedChamber) == 1
    assert routedChamber[0].midiPitch == 48 and routedChamber[0].instrumentId == "cello"

    # B15c: _dedupeOverlappingNotes syncs rawDurationSec when extending offsetSec
    dupA = NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=1.0, offsetSec=1.4, velocity=70, confidence=0.7)
    dupB = NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=1.02, offsetSec=2.1, velocity=84, confidence=0.91)
    deduped = _dedupeOverlappingNotes([dupA, dupB])
    assert len(deduped) == 1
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


def test_s05_logit_scale_parity_under_1e4() -> None:
    """Mandatory S05 Exit Gate: inference `t5mod_helper` scaled logits match `YourMT3.forward()` within `< 1e-4`."""
    if not DEFAULT_YOURMT3_CKPT.exists() or not GRIEG_OGG.exists():
        pytest.skip("b80_ps2 checkpoint or Grieg audio not present")

    runner = _loadYourmt3Model(device="cpu", ckptPath=DEFAULT_YOURMT3_CKPT)
    model = runner.model
    y16 = _loadGriegSnippet16k(startSec=10.0, durSec=2.2)
    feats, _ = runner.preprocessWithStride(y16, sr=16000, hopFraction=1.0)
    xSeg = feats[:1].to("cpu")

    capturedStepLogits: list[torch.Tensor] = []

    def _captureHook(logits: torch.FloatTensor, _stepIdx: int) -> torch.FloatTensor:
        capturedStepLogits.append(logits.detach().cpu().clone())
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
        # Concatenate captured step logits -> [1, 13, 12, V]
        infLogits = torch.cat(capturedStepLogits, dim=2)
        fwdLogits = model.forward(xSeg, predIds)["logits"].detach().cpu()

        # Verify unscaled logits would have been 22.63x off
        unscaledCaptured: list[torch.Tensor] = []
        task_cond_dec_generate(
            decoder=model.decoder,
            decoder_type=model.decoder_type,
            embed_tokens=model.embed_tokens,
            lm_head=model.lm_head,
            encoder_hidden_states=encHs,
            shift_right_fn=model.shift_right_fn,
            max_length=2,
            stop_at_eos=False,
            logit_processor=lambda lg, _s: (unscaledCaptured.append(lg.detach().cpu().clone()) or lg),
            apply_tied_scaling=False,
        )

    maxAbsDiff = float((infLogits - fwdLogits).abs().max().item())
    scaleRatio = float(unscaledCaptured[0].abs().mean().item() / max(1e-9, infLogits[:, :, :1, :].abs().mean().item()))
    assert maxAbsDiff < 1e-4, f"Logit-scale parity violated: maxAbsDiff={maxAbsDiff:.6e} >= 1e-4"
    assert abs(scaleRatio - math.sqrt(512.0)) < 0.05, f"Unexpected unscaled/scaled ratio: {scaleRatio}"


def test_s05_r2_fsm_fp16_cache_moe_hook_and_solo_stride() -> None:
    """Verify R2 direct MT3_FULL_PLUS, zero FSM/out-of-preset ghosts, fp16 enc_raw cache, MoE hook cleanup & 50% solo stride."""
    if not DEFAULT_YOURMT3_CKPT.exists() or not GRIEG_OGG.exists():
        pytest.skip("b80_ps2 checkpoint or Grieg audio not present")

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

    # 2. Verify full_orchestra FSM decode + R2 direct MT3_FULL_PLUS + fp16 cache + MoE H[B, 110]
    fullOrch = loadPreset("full_orchestra")
    orchMin = min(i.midiMin for i in fullOrch.instruments)
    orchMax = max(i.midiMax for i in fullOrch.instruments)
    with StateTensor.openRun("s05_orch_test", sampleRate=44100, durationSec=6.0) as z:
        res = transcribeYourmt3WithCache(
            runner=runner, audio16k=y16, sr=16000, preset=fullOrch, stateTensor=z, useFsm=True
        )
        assert res.hopFraction == 1.0
        assert res.moeEntropy.ndim == 2 and res.moeEntropy.shape[1] == 110
        assert np.all(np.isfinite(res.moeEntropy)) and float(res.moeEntropy.mean()) > 0.0
        assert len(z.yourmt3Segments) == res.moeEntropy.shape[0]
        cached0 = z.loadYourmt3EncRaw(0)
        assert cached0.dtype == np.float16
        assert cached0.shape == (1, 110, 2 * len(res.activeChannels), 128)
        # Re-decode from cached fp16 enc_raw cleanly
        reIds, reLps = decodeFromCachedEncRaw(runner, cached0, res.activeChannels, useFsm=True)
        assert reIds.shape[0] == 1 and reIds.shape[1] == len(res.activeChannels)
        assert reLps.shape == reIds.shape

    assert res.errCounter.get("Err/Note off without note on", 0) == 0
    assert res.errCounter.get("Err/Missing tie", 0) == 0
    assert res.errCounter.get("Err/Shift out of range", 0) == 0
    assert len(res.notes) > 0
    # Zero out-of-preset pitch ghosts & calibrated tokenLogProb present
    assert all(orchMin <= n.midiPitch <= orchMax for n in res.notes if not n.isDrum)
    assert all(n.gmProgram in TRAINED_MT3_FULL_PLUS_PROGRAMS for n in res.notes if not n.isDrum)
    assert any(n.tokenLogProb is not None and -20.0 <= n.tokenLogProb <= 0.0 for n in res.notes)

    # 3. Verify 50% solo stride + ch 11 vibrato guard + zero out-of-preset ghosts on solo cello preset
    soloCello = InstrumentationPreset(
        name="solo_cello_test",
        description="Solo cello range check",
        instruments=[
            InstrumentSpec(
                id="cello", name="Violoncello", abbreviation="Vc.", family="strings",
                musicxmlSound="strings.cello", midiProgram=43, clefSign="F", clefLine=4, midiMin=36, midiMax=79,
            )
        ],
    )
    assert selectActiveChannelsForPreset(soloCello) == [0, 4, 5, 7, 8, 11, 12]
    resSolo = transcribeYourmt3WithCache(
        runner=runner, audio16k=y16, sr=16000, preset=soloCello, stateTensor=None, useFsm=True
    )
    assert resSolo.hopFraction == 0.5
    assert len(resSolo.startSecs) > len(res.startSecs)
    assert resSolo.errCounter.get("Err/Note off without note on", 0) == 0
    assert all(36 <= n.midiPitch <= 79 for n in resSolo.notes if not n.isDrum)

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
