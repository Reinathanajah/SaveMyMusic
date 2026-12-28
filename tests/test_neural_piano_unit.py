from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from engine.Config import loadPreset
from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.Schema import (
    InstrumentSpec,
    InstrumentationPreset,
    SegmentStructure,
    StructureMap,
    TempoChangeEvent,
)
import engine.spectral.NeuralPiano as npMod
from engine.spectral.NeuralPiano import (
    PedalSpan,
    RawPianoNote,
    _applyTranskunAdapter,
    _rawEventToNoteOrPedal,
    isSoloPianoPreset,
    transcribePianoPhysicsMultiview,
    transcribePianoRawTranskun,
    transcribeSoloPianoNeural,
)


def _inst(instId: str, name: str, family: str, gm: int, lo: int = 21, hi: int = 108) -> InstrumentSpec:
    return InstrumentSpec(
        id=instId,
        name=name,
        abbreviation=instId[:4],
        family=family,  # type: ignore[arg-type]
        musicxmlSound=f"keyboard.{instId}",
        midiProgram=gm,
        midiMin=lo,
        midiMax=hi,
    )


def test_fx59_stereo_channels_first_downmix_no_norm_cliff_and_nan_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX59.2] Stereo (2,N) downmixes on axis=0, no +11.2 dB cliff at peak=0.25, pp not boosted, NaN rejected."""
    captured: list[torch.Tensor] = []

    monkeypatch.setattr(npMod, "_loadTranskunModel", lambda **k: (object(), 44100))

    def _fakeBridge(model, x, stateTensor=None, computeMarginals=True):
        captured.append(x.detach().cpu().clone())
        return [], []

    monkeypatch.setattr(npMod, "transcribeWithCacheAndPosteriors", _fakeBridge)

    t = np.arange(44100, dtype=np.float32) / 44100.0
    mono = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    stereoBelow = np.stack([0.249 * mono, 0.249 * mono], axis=0)  # (2, 44100) channels-first!
    stereoAbove = np.stack([0.251 * mono, 0.251 * mono], axis=0)
    ppAudio = (0.08 * mono).astype(np.float32)
    clipAudio = (1.50 * mono).astype(np.float32)

    transcribePianoRawTranskun(stereoBelow, sampleRate=44100)
    transcribePianoRawTranskun(stereoAbove, sampleRate=44100)
    transcribePianoRawTranskun(ppAudio, sampleRate=44100)
    transcribePianoRawTranskun(clipAudio, sampleRate=44100)

    assert len(captured) == 4, f"Stereo (2,44100) was silently dropped as <1024 samples (captured={len(captured)})"
    assert captured[0].shape == (44100, 1), f"Stereo (2,44100) collapsed to {tuple(captured[0].shape)}"

    pkBelow = float(captured[0].abs().max().item())
    pkAbove = float(captured[1].abs().max().item())
    jumpDb = abs(20.0 * math.log10((pkBelow + 1e-12) / (pkAbove + 1e-12)))
    assert jumpDb < 1.0, f"Normalization cliff at peak=0.25: {jumpDb:.2f} dB (below={pkBelow:.4f}, above={pkAbove:.4f})"

    pkPp = float(captured[2].abs().max().item())
    assert 0.10 <= pkPp <= 0.24, f"Pianissimo nocturne (0.08) soft-knee peak out of [0.10, 0.24]: {pkPp:.4f}"
    assert float(captured[3].abs().max().item()) <= 1.0

    badAudio = mono.copy()
    badAudio[100] = np.nan
    with pytest.raises(ValueError, match="finite"):
        transcribePianoRawTranskun(badAudio, sampleRate=44100)


def test_fx59_raw_event_nan_trap_cc66_and_model_validation() -> None:
    """[FX59.2/FX59.3] Reject NaN start/end/vel (no 0.0s/vel=127 teleport), keep CC66 sostenuto, & validate schemas."""
    evNanStart = SimpleNamespace(pitch=60, start=float("nan"), end=1.0, velocity=80)
    assert _rawEventToNoteOrPedal(evNanStart, 0.025, 8) == (None, None)

    evNanVel = SimpleNamespace(pitch=60, start=0.5, end=1.0, velocity=float("nan"))
    assert _rawEventToNoteOrPedal(evNanVel, 0.025, 8) == (None, None)

    evZeroVel = SimpleNamespace(pitch=60, start=0.5, end=1.0, velocity=0.0)
    assert _rawEventToNoteOrPedal(evZeroVel, 0.025, 1) == (None, None)

    evNanH = SimpleNamespace(pitch=60, start=0.5, end=1.0, velocity=80, pOnset=0.9, pActive=0.9, hBound=float("nan"), s0Nat=2.0)
    noteNanH, _ = _rawEventToNoteOrPedal(evNanH, 0.025, 8)
    assert noteNanH is not None and noteNanH.boundaryEntropy is None

    evSost = SimpleNamespace(pitch=-66, start=0.2, end=1.2, velocity=100)
    noteSost, pedSost = _rawEventToNoteOrPedal(evSost, 0.025, 8)
    assert noteSost is None and pedSost == PedalSpan(ccNumber=66, startSec=0.2, endSec=1.2)

    with pytest.raises(ValueError):
        RawPianoNote(midiPitch=12, onsetSec=0.0, offsetSec=0.5, velocity=80)
    with pytest.raises(ValueError):
        RawPianoNote(midiPitch=60, onsetSec=0.5, offsetSec=0.5, velocity=80)
    with pytest.raises(ValueError):
        PedalSpan(ccNumber=99, startSec=0.0, endSec=0.5)


def test_fx59_is_solo_piano_preset_rejects_non_piano_and_duets() -> None:
    """[FX59.3] Only true 1-2 staff solo piano presets return True; reject harpsichord, organ, 2-piano, & duets."""
    assert isSoloPianoPreset(loadPreset("solo_piano")) is True
    assert isSoloPianoPreset(InstrumentationPreset(name="p1", instruments=[_inst("piano", "Piano", "keyboard", 1)])) is True

    twoHarp = InstrumentationPreset(
        name="two_harpsichords",
        instruments=[
            _inst("harpsichord_1", "Harpsichord I", "keyboard", 7),
            _inst("harpsichord_2", "Harpsichord II", "keyboard", 7),
        ],
    )
    assert isSoloPianoPreset(twoHarp) is False

    duet = InstrumentationPreset(
        name="piano_violin",
        instruments=[_inst("piano", "Piano", "keyboard", 1), _inst("violin", "Violin", "strings", 41, 55, 100)],
    )
    assert isSoloPianoPreset(duet) is False

    twoPianos = InstrumentationPreset(
        name="two_pianos",
        instruments=[_inst("piano_1", "Piano I", "keyboard", 1), _inst("piano_2", "Piano II", "keyboard", 1)],
    )
    assert isSoloPianoPreset(twoPianos) is False

    organ = InstrumentationPreset(name="organ", instruments=[_inst("organ", "Pipe Organ", "keyboard", 20)])
    assert isSoloPianoPreset(organ) is False


def test_fx59_apply_transkun_adapter_lora_peft_conv_and_guards(tmp_path: Path) -> None:
    """[FX59.3] Validate LoRA shapes/finiteness/alpha/PEFT suffix/Conv1d, prevent silent overwrite, & keep KeyError."""
    class _MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(6, 4, bias=False)
            self.conv = nn.Conv1d(3, 4, kernel_size=2, bias=False)
            nn.init.zeros_(self.lin.weight)
            nn.init.zeros_(self.conv.weight)

    # 1. Zero-delta LoRA -> < 1e-5 parity
    m0 = _MiniModel()
    pZero = tmp_path / "zero.pt"
    torch.save({"lin.lora_A": torch.randn(2, 6), "lin.lora_B": torch.zeros(4, 2)}, pZero)
    _applyTranskunAdapter(m0, pZero, "cpu")
    assert float(m0.lin.weight.abs().max().item()) < 1e-5

    # 2. PEFT suffix (.lora_A.weight / .lora_B.weight) + Python float lora_alpha + Conv1d LoRA
    m1 = _MiniModel()
    pPeft = tmp_path / "peft.pt"
    A = torch.full((2, 6), 0.5)
    B = torch.full((4, 2), 0.25)
    torch.save(
        {
            "lin.lora_A.weight": A,
            "lin.lora_B.weight": B,
            "lin.lora_alpha": 4.0,  # plain Python float!
            "conv.lora_A": torch.full((2, 6), 0.1),
            "conv.lora_B": torch.full((4, 2), 0.2),
        },
        pPeft,
    )
    _applyTranskunAdapter(m1, pPeft, "cpu")
    expectedLin = (4.0 / 2.0) * (B @ A)
    assert torch.allclose(m1.lin.weight, expectedLin, atol=1e-6)
    assert float(m1.conv.weight.abs().max().item()) > 1e-4

    # 3. Conflicting LoRA + direct weight override fails loud (no silent LoRA erasure)
    pConflict = tmp_path / "conflict.pt"
    torch.save({"lin.lora_A": A, "lin.lora_B": B, "lin.weight": torch.zeros(4, 6)}, pConflict)
    with pytest.raises(ValueError, match="Conflict|override|overlap"):
        _applyTranskunAdapter(_MiniModel(), pConflict, "cpu")

    # 4. NaN LoRA fails loud
    pNan = tmp_path / "nan.pt"
    badA = A.clone()
    badA[0, 0] = float("nan")
    torch.save({"lin.lora_A": badA, "lin.lora_B": B}, pNan)
    with pytest.raises(ValueError, match="finite"):
        _applyTranskunAdapter(_MiniModel(), pNan, "cpu")

    # 5. Unknown key raises KeyError (H-11 contract)
    pBadKey = tmp_path / "badkey.pt"
    torch.save({"missing.weight": torch.zeros(2, 2)}, pBadKey)
    with pytest.raises(KeyError):
        _applyTranskunAdapter(_MiniModel(), pBadKey, "cpu")


def test_fx59_posterior_sync_multiview_adapter_and_structure_map(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """[FX59.1] Post-filter syncs StateTensor.posteriors 1:1, multiview forwards adapterPath, & StructureMap preserved."""
    monkeypatch.setattr(npMod, "_loadTranskunModel", lambda **k: (object(), 44100))

    rawEvents = [
        SimpleNamespace(pitch=60, start=0.10, end=0.50, velocity=80, pOnset=0.95, pActive=0.92, hBound=0.10, s0Nat=3.0),
        SimpleNamespace(pitch=62, start=0.11, end=0.12, velocity=80, pOnset=0.40, pActive=0.30, hBound=1.20, s0Nat=0.2),  # <25ms dropped!
        SimpleNamespace(pitch=64, start=0.20, end=0.60, velocity=3, pOnset=0.35, pActive=0.25, hBound=1.10, s0Nat=0.1),  # vel<8 dropped!
        SimpleNamespace(pitch=-64, start=0.10, end=0.80, velocity=100),
    ]
    rawPosteriors = [
        NotePosteriorRecord(midiPitch=60, onsetSec=0.10, offsetSec=0.50, acousticOffsetSec=0.50, notatedOffsetSec=0.50, pOnset=0.95, pActive=0.92, hBound=0.10, s0Nat=3.0, velocityMean=80.0),
        NotePosteriorRecord(midiPitch=62, onsetSec=0.11, offsetSec=0.12, acousticOffsetSec=0.12, notatedOffsetSec=0.12, pOnset=0.40, pActive=0.30, hBound=1.20, s0Nat=0.2, velocityMean=80.0),
        NotePosteriorRecord(midiPitch=64, onsetSec=0.20, offsetSec=0.60, acousticOffsetSec=0.60, notatedOffsetSec=0.60, pOnset=0.35, pActive=0.25, hBound=1.10, s0Nat=0.1, velocityMean=3.0),
    ]

    def _fakeBridge(model, x, stateTensor=None, computeMarginals=True):
        if stateTensor is not None:
            stateTensor.posteriors = list(rawPosteriors)
        return rawEvents, list(rawPosteriors)

    monkeypatch.setattr(npMod, "transcribeWithCacheAndPosteriors", _fakeBridge)

    y = (0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(44100, dtype=np.float32) / 44100.0)).astype(np.float32)
    with StateTensor.openRun("fx59_sync", sampleRate=44100, durationSec=1.0) as z:
        notes, peds = transcribePianoRawTranskun(y, sampleRate=44100, stateTensor=z)
        assert len(notes) == 1 and notes[0].midiPitch == 60
        assert len(z.posteriors) == 1 and z.posteriors[0].midiPitch == 60, (
            f"StateTensor.posteriors out of sync after filter: {z.posteriors}"
        )

    # Multiview forwards adapterPath & preserves posterior attributes on View 2, and handles empty precomputedViews
    assert transcribePianoPhysicsMultiview(y, precomputedViews={}) == ({}, [])
    seenAdapters: list[Path | None] = []
    dummyAdapter = tmp_path / "dummy_lora.pt"

    def _spyRaw(**kwargs):
        seenAdapters.append(kwargs.get("adapterPath"))
        return [RawPianoNote(midiPitch=60, onsetSec=0.2, offsetSec=0.6, velocity=80, confidence=0.91, pActive=0.88, boundaryEntropy=0.15, s0Nat=2.5)], []

    monkeypatch.setattr(npMod, "transcribePianoRawTranskun", _spyRaw)
    yLong = np.tile(y, 5)
    views, _ = transcribePianoPhysicsMultiview(yLong, sampleRate=44100, tuningCents=15.0, adapterPath=dummyAdapter)
    assert len(seenAdapters) == 2 and all(a == dummyAdapter for a in seenAdapters)
    assert views[2][0].confidence == pytest.approx(0.91) and views[2][0].boundaryEntropy == pytest.approx(0.15)
    monkeypatch.undo()

    # transcribeSoloPianoNeural preserves StructureMap fields & pedals
    monkeypatch.setattr(
        npMod,
        "transcribePianoRawTranskun",
        lambda **k: (
            [RawPianoNote(midiPitch=60, onsetSec=0.5, offsetSec=1.0, velocity=80, confidence=0.95)],
            [PedalSpan(ccNumber=64, startSec=0.5, endSec=1.2)],
        ),
    )
    beats = [0.5, 1.0, 1.5, 2.0]
    tCh = [TempoChangeEvent(measureNumber=2, timeSec=1.5, tempoBpm=130.0, label="Più mosso")]
    struct = StructureMap(
        sourcePath=Path("dummy.wav"),
        durationSec=2.5,
        sampleRate=44100,
        globalTempoBpm=120.0,
        beatTimesSec=beats,
        downbeatBeatIndices=[0],
        tempoChanges=tCh,
        regimeBoundariesSec=[0.5],
        leadInSec=0.5,
        segments=[SegmentStructure(segmentIndex=0, startSec=0.0, endSec=2.5, tempoBpm=120.0)],
    )
    graph, pedsOut = transcribeSoloPianoNeural(y, struct, loadPreset("solo_piano"))
    assert graph.beatTimesSec == beats
    assert graph.downbeatBeatIndices == [0]
    assert graph.tempoChanges == tCh
    assert graph.regimeBoundariesSec == [0.5]
    assert graph.leadInSec == pytest.approx(0.5)
    assert len(graph.pedals) == 1 and graph.pedals[0].pedalType == "sustain"
    assert len(pedsOut) == 1


def test_rf2b2_14_15_post_eof_2staff_clamp_and_zero_dur_posterior_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """[RF2B2-14/15] Clamp 2-staff notes & pedals to structure.durationSec and match posteriors 1:1 across 0-dur event gaps."""
    y = (0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(44100, dtype=np.float32) / 44100.0)).astype(np.float32)

    # RF2B2-14: 2-staff solo_piano + custom 2-staff must drop post-EOF notes/pedals and clamp offsetSec/endSec <= durationSec
    rawNotes = [
        RawPianoNote(midiPitch=60, onsetSec=0.40, offsetSec=1.60, velocity=80, confidence=0.92),
        RawPianoNote(midiPitch=72, onsetSec=1.30, offsetSec=1.80, velocity=80, confidence=0.91),
    ]
    rawPedals = [
        PedalSpan(ccNumber=64, startSec=0.20, endSec=1.75),
        PedalSpan(ccNumber=64, startSec=1.10, endSec=1.90),
    ]
    monkeypatch.setattr(npMod, "transcribePianoRawTranskun", lambda **k: (rawNotes, rawPedals))
    struct = StructureMap(sourcePath=Path("eof.wav"), durationSec=1.0, sampleRate=44100, globalTempoBpm=120.0, segments=[])

    gStd, _ = transcribeSoloPianoNeural(y, struct, loadPreset("solo_piano"))
    assert len(gStd.notes) == 1 and gStd.notes[0].offsetSec <= 1.0
    assert len(gStd.pedals) == 1 and gStd.pedals[0].endSec == pytest.approx(1.0)

    custom2 = InstrumentationPreset(
        name="custom_piano_2",
        instruments=[_inst("keys_lo", "Keys Left", "keyboard", 1, 21, 64), _inst("keys_hi", "Keys Right", "keyboard", 1, 55, 108)],
    )
    gCust, _ = transcribeSoloPianoNeural(y, struct, custom2)
    assert len(gCust.notes) == 1 and gCust.notes[0].offsetSec <= 1.0
    assert len(gCust.pedals) == 1 and gCust.pedals[0].endSec == pytest.approx(1.0)
    monkeypatch.undo()

    # RF2B2-15: 0-dur event with no posterior in srcPosts must NOT shift subsequent posteriors off by 1
    monkeypatch.setattr(npMod, "_loadTranskunModel", lambda **k: (object(), 44100))
    rawEvents = [
        SimpleNamespace(pitch=60, start=0.05, end=0.05, velocity=80),  # 0-dur event, absent from rawPosteriors!
        SimpleNamespace(pitch=64, start=0.20, end=0.60, velocity=82, pOnset=0.94, pActive=0.91, hBound=0.12, s0Nat=2.8),
        SimpleNamespace(pitch=67, start=0.40, end=0.80, velocity=78, pOnset=0.89, pActive=0.87, hBound=0.18, s0Nat=2.1),
    ]
    rawPosteriors = [
        NotePosteriorRecord(midiPitch=64, onsetSec=0.205, offsetSec=0.60, acousticOffsetSec=0.60, notatedOffsetSec=0.60, pOnset=0.94, pActive=0.91, hBound=0.12, s0Nat=2.8, velocityMean=82.0),
        NotePosteriorRecord(midiPitch=67, onsetSec=0.398, offsetSec=0.80, acousticOffsetSec=0.80, notatedOffsetSec=0.80, pOnset=0.89, pActive=0.87, hBound=0.18, s0Nat=2.1, velocityMean=78.0),
    ]

    def _fakeBridge(model, x, stateTensor=None, computeMarginals=True):
        if stateTensor is not None:
            stateTensor.posteriors = list(rawPosteriors)
        return rawEvents, list(rawPosteriors)

    monkeypatch.setattr(npMod, "transcribeWithCacheAndPosteriors", _fakeBridge)
    with StateTensor.openRun("rf2b2_15_sync", sampleRate=44100, durationSec=1.0) as z:
        notesOut, _ = transcribePianoRawTranskun(y, sampleRate=44100, stateTensor=z)
        assert [n.midiPitch for n in notesOut] == [64, 67]
        assert [p.midiPitch for p in z.posteriors] == [64, 67], (
            f"Posterior shifted off-by-1 across 0-dur event gap: {[p.midiPitch for p in z.posteriors]}"
        )


def test_rf4w_02_transcribe_solo_piano_returns_clamped_raw_pedals(monkeypatch: pytest.MonkeyPatch) -> None:
    """[RF4W-02 / RF2B2-14] transcribeSoloPianoNeural must also clamp returned rawPedals <= durationSec and drop post-EOF."""
    y = (0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(44100, dtype=np.float32) / 44100.0)).astype(np.float32)
    rawNotes = [RawPianoNote(midiPitch=60, onsetSec=0.20, offsetSec=0.80, velocity=80, confidence=0.92)]
    rawPedals = [
        PedalSpan(ccNumber=64, startSec=0.15, endSec=1.80),
        PedalSpan(ccNumber=64, startSec=1.10, endSec=1.95),
        PedalSpan(ccNumber=64, startSec=0.98, endSec=1.20),  # clamped span 0.02s < 0.04s -> dropped
    ]
    monkeypatch.setattr(npMod, "transcribePianoRawTranskun", lambda **k: (rawNotes, rawPedals))
    struct = StructureMap(sourcePath=Path("eof_ped.wav"), durationSec=1.0, sampleRate=44100, globalTempoBpm=120.0, segments=[])

    graph, outPedals = transcribeSoloPianoNeural(y, struct, loadPreset("solo_piano"))
    assert len(graph.pedals) == 1 and graph.pedals[0].endSec == pytest.approx(1.0)
    assert len(outPedals) == 1, f"Post-EOF or sub-40ms rawPedals leaked out: {outPedals}"
    assert outPedals[0].startSec == pytest.approx(0.15) and outPedals[0].endSec == pytest.approx(1.0)


def test_ghp30_transkun_c1_soft_knee_quiet_boost_and_hiss_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """[GHP-30] Soft-knee boost lifts pp (0.08) into [0.10, 0.24], keeps 0 dB cliff at 0.25, and never boosts hiss <0.025."""
    captured: list[torch.Tensor] = []
    monkeypatch.setattr(npMod, "_loadTranskunModel", lambda **k: (object(), 44100))
    monkeypatch.setattr(npMod, "transcribeWithCacheAndPosteriors", lambda model, x, **k: (captured.append(x.detach().cpu().clone()) or [], []))

    t = np.arange(44100, dtype=np.float32) / 44100.0
    mono = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    for amp in (0.08, 0.01, 0.249, 0.251):
        transcribePianoRawTranskun((amp * mono).astype(np.float32), sampleRate=44100)

    pkPp = float(captured[0].abs().max().item())
    pkHiss = float(captured[1].abs().max().item())
    pkBelow = float(captured[2].abs().max().item())
    pkAbove = float(captured[3].abs().max().item())
    assert 0.10 <= pkPp <= 0.24, f"pp=0.08 soft-knee peak out of [0.10, 0.24]: {pkPp:.4f}"
    assert pkHiss == pytest.approx(0.01, abs=1e-4), f"Hiss <0.025 was boosted: {pkHiss:.4f}"
    jumpDb = abs(20.0 * math.log10((pkBelow + 1e-12) / (pkAbove + 1e-12)))
    assert jumpDb < 1.0, f"Cliff at 0.25: {jumpDb:.2f} dB"


def test_b5b_01_down_conv_skip_meta_and_device_key_norm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """[T5a / B5B-01] _instantiateTranskunFromMeta loads downConvSkip (8,4) adapter, rejects legacy PixelUnshuffle, normalizes cuda->cuda:0."""
    import torch.nn as nn

    assert hasattr(npMod, "_instantiateTranskunFromMeta"), "Missing extracted _instantiateTranskunFromMeta helper"

    class _FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.upsampleProjOnly = True
            self.downConv = nn.Sequential(
                nn.ConstantPad2d((2, 1, 4, 3), value=0.0),
                nn.Conv2d(4, 8, 3, padding=1, stride=(2, 1)),
                nn.Conv2d(8, 16, 3, padding=1, stride=(2, 2)),
                nn.Conv2d(16, 16, 3, padding=1, stride=(2, 2)),
            )
            self.upConv1dSkip = nn.ConvTranspose1d(16, 16, kernel_size=8, stride=8)
            self.useGradientCheckpoint = True

    class _FakeTranskun(nn.Module):
        def __init__(self, conf=None) -> None:
            super().__init__()
            self.fs = 44100
            self.backbone = _FakeBackbone()

    fakeWeight = tmp_path / "2.0.pt"
    baseModel = _FakeTranskun()
    torch.save({"best_state_dict": baseModel.state_dict()}, fakeWeight)

    adapterPath = tmp_path / "down_skip_adapter.pt"
    torch.save(
        {
            "backbone.downConvSkip.weight": torch.full((16, 4, 8, 4), 0.125),
            "backbone.downConvSkip.bias": torch.full((16,), 0.05),
            "s0_temperature": torch.tensor(1.5),
            "s0_bias": torch.tensor(-0.25),
        },
        adapterPath,
    )

    fakeConf = tmp_path / "2.0.conf"
    fakeConf.write_text("dummy", encoding="utf-8")
    fakeMod = SimpleNamespace(TransKun=_FakeTranskun)
    monkeypatch.setattr("moduleconf.parseFromFile", lambda _p: {"Model": SimpleNamespace(module=fakeMod, config=None)})

    loaded = npMod._instantiateTranskunFromMeta(fakeConf, fakeWeight, adapterPath, "cpu")
    assert hasattr(loaded.backbone, "downConvSkip")
    assert tuple(loaded.backbone.downConvSkip.weight.shape) == (16, 4, 8, 4)
    assert torch.allclose(loaded.backbone.downConvSkip.weight, torch.full((16, 4, 8, 4), 0.125))
    assert getattr(loaded, "s0Temperature", None) == pytest.approx(1.5)
    assert getattr(loaded, "s0Bias", None) == pytest.approx(-0.25)
    assert npMod._normalizeDeviceKey("cuda") == "cuda:0"
    assert npMod._normalizeDeviceKey("cpu") == "cpu"

    legacyAdapter = tmp_path / "legacy_pix.pt"
    torch.save({"backbone.upConv1dPixelShuffle.weight": torch.zeros((4, 4, 1))}, legacyAdapter)
    with pytest.raises(ValueError, match="upConv1dPixelShuffle"):
        npMod._instantiateTranskunFromMeta(fakeConf, fakeWeight, legacyAdapter, "cpu")



