"""Unit tests for lean `NeuralOrchestra`: portable ckpt path, cache lock, stereo/NaN/soft-knee, & EOF clamp."""
from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from engine.ingress.FFmpegLoader import prepareAudio16kForYourmt3
from engine.spectral import NeuralOrchestra as no


def test_fx67_portable_default_ckpt_no_hardcoded_d_drive(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX67.1] DEFAULT_YOURMT3_CKPT must not hardcode D:/ and must honor SMM_YOURMT3_CKPT env var."""
    assert not str(no.DEFAULT_YOURMT3_CKPT).upper().startswith("D:"), (
        f"Hardcoded D:/ path still active: {no.DEFAULT_YOURMT3_CKPT}"
    )
    assert "b80_ps2" in str(no.DEFAULT_YOURMT3_CKPT)
    assert hasattr(no, "_resolveDefaultYourmt3Ckpt")
    monkeypatch.setenv("SMM_YOURMT3_CKPT", "/custom/env/model.ckpt")
    assert no._resolveDefaultYourmt3Ckpt() == Path("/custom/env/model.ckpt")


def test_fx67_cache_lock_resets_stale_key_on_error_and_forwards_adapter_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX67.2] _loadYourmt3Model uses threading.Lock, clears _CACHED_YOURMT3_KEY on failure, & forwards adapterPath."""
    assert hasattr(no, "_YOURMT3_CACHE_LOCK") and isinstance(no._YOURMT3_CACHE_LOCK, type(threading.Lock()))

    ckptA = tmp_path / "a.ckpt"
    ckptB = tmp_path / "b.ckpt"
    adapter = tmp_path / "lora.pt"
    ckptA.write_bytes(b"ckptA")
    ckptB.write_bytes(b"ckptB")
    adapter.write_bytes(b"adapter1")

    seenCalls: list[tuple[Path, str, Path | None]] = []
    shouldFail = {"flag": False}

    def fakeLoad(checkpointPath: Path, device: str = "cpu", taskName: str | None = None, batchSize: int = 8, adapterPath: Path | None = None):
        if shouldFail["flag"]:
            shouldFail["flag"] = False
            raise RuntimeError("boom")
        seenCalls.append((checkpointPath, device, adapterPath))
        return SimpleNamespace(tag=(checkpointPath, adapterPath))

    monkeypatch.setattr("engine.neural.yourmt3.YourMT3Runner.loadYourmt3Native", fakeLoad)
    monkeypatch.setattr(no, "_CACHED_YOURMT3", None)
    monkeypatch.setattr(no, "_CACHED_YOURMT3_KEY", None)

    m1 = no._loadYourmt3Model(device="cpu", ckptPath=ckptA, adapterPath=adapter)
    assert seenCalls[-1][2] == adapter, f"adapterPath was dropped: {seenCalls[-1]}"
    assert no._CACHED_YOURMT3_KEY is not None and m1 is not None

    shouldFail["flag"] = True
    with pytest.raises(RuntimeError, match="boom"):
        no._loadYourmt3Model(device="cpu", ckptPath=ckptB)
    assert no._CACHED_YOURMT3_KEY is None, "Stale _CACHED_YOURMT3_KEY survived load failure!"


def test_fx67_stereo_2xn_no_cliff_nan_rms_empty_and_eof_clamp(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX67.3] Stereo (2,N) downmixes axis=0, no +11.2dB cliff/+45dB noise boost, NaN/empty rmsDb safe, EOF clamped."""
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.249 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    stereo2N = np.stack([tone, tone], axis=0)

    y16 = prepareAudio16kForYourmt3(stereo2N, sr)
    assert y16.shape == (sr,), f"Stereo (2, N) collapsed to shape {y16.shape}!"

    yLow = prepareAudio16kForYourmt3(tone, sr)
    yHi = prepareAudio16kForYourmt3((tone / 0.249) * 0.251, sr)
    ratio = float(np.max(np.abs(yLow))) / max(1e-9, float(np.max(np.abs(yHi))))
    assert 0.90 <= ratio <= 1.10, f"Discontinuous normalization cliff at 0.25: ratio={ratio:.2f}"

    quietNoise = 0.005 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    yQuiet = prepareAudio16kForYourmt3(quietNoise, sr)
    assert float(np.max(np.abs(yQuiet))) < 0.05, f"Quiet room noise boosted wildly to {np.max(np.abs(yQuiet)):.3f}"

    nanAudio = tone.copy()
    nanAudio[100] = float("nan")
    yNan = prepareAudio16kForYourmt3(nanAudio, sr)
    assert np.all(np.isfinite(yNan))

    vEmpty = no._calibratedVelocityFromRms(0.1, 0.5, np.empty(0, dtype=np.float64), -10.0, sr)
    assert 1 <= vEmpty <= 127

    with pytest.raises(ValidationError):
        no.RawMT3Note(gmProgram=0, isDrum=False, midiPitch=60, onsetSec=1.0, offsetSec=1.0, velocity=80)

    fakeDecoded = SimpleNamespace(
        notes=[
            SimpleNamespace(gmProgram=0, isDrum=False, midiPitch=60, onsetSec=0.2, offsetSec=16.5, channelId=0, tokenLogProb=-0.1),
            SimpleNamespace(gmProgram=0, isDrum=False, midiPitch=64, onsetSec=5.0, offsetSec=8.0, channelId=0, tokenLogProb=-0.1),
            SimpleNamespace(gmProgram=0, isDrum=False, midiPitch=67, onsetSec=float("nan"), offsetSec=0.8, channelId=0, tokenLogProb=float("nan")),
        ]
    )
    monkeypatch.setattr(no, "_loadYourmt3Model", lambda **kw: SimpleNamespace())
    monkeypatch.setattr(no, "transcribeYourmt3WithCache", lambda **kw: fakeDecoded)
    out = no.transcribeOrchestraRawYourmt3(stereo2N, sampleRate=sr)
    assert len(out) == 1, f"Expected only 1 valid clamped in-bounds note, got {out}"
    assert out[0].midiPitch == 60 and out[0].offsetSec <= 1.0001


def test_ghp30_yourmt3_c1_soft_knee_quiet_boost_and_hiss_floor() -> None:
    """[GHP-30] YourMT3+ soft-knee lifts pp (0.08) into [0.10, 0.24], keeps 0 dB cliff at 0.25, and limits hiss boost."""
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    mono = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    yPp = prepareAudio16kForYourmt3(0.08 * mono, sr)
    yHiss = prepareAudio16kForYourmt3(0.001 * mono, sr)
    yBelow = prepareAudio16kForYourmt3(0.249 * mono, sr)
    yAbove = prepareAudio16kForYourmt3(0.251 * mono, sr)

    pkPp = float(np.max(np.abs(yPp)))
    pkHiss = float(np.max(np.abs(yHiss)))
    assert 0.10 <= pkPp <= 0.24, f"YourMT3+ pp=0.08 soft-knee peak out of [0.10, 0.24]: {pkPp:.4f}"
    assert pkHiss < 0.002
    jumpDb = abs(20.0 * float(np.log10((float(np.max(np.abs(yBelow))) + 1e-12) / (float(np.max(np.abs(yAbove))) + 1e-12))))
    assert jumpDb < 1.0


def test_orchestra_routing_twin_gm_voice_crossing_tremolo_and_nan_guards() -> None:
    """Twin-GM split, no voice-crossing, rapid tremolo survival, NaN confidence guard, and zero in-place sort."""
    from engine.Config import loadPreset
    from engine.Schema import InstrumentationPreset, InstrumentSpec, NoteEvent

    pianoPreset = loadPreset("solo_piano")
    rawPiano = [
        no.RawMT3Note(gmProgram=0, isDrum=False, midiPitch=36, onsetSec=0.1, offsetSec=0.6, velocity=80),
        no.RawMT3Note(gmProgram=0, isDrum=False, midiPitch=48, onsetSec=0.1, offsetSec=0.6, velocity=80),
        no.RawMT3Note(gmProgram=0, isDrum=False, midiPitch=72, onsetSec=0.1, offsetSec=0.6, velocity=80),
        no.RawMT3Note(gmProgram=0, isDrum=False, midiPitch=84, onsetSec=0.1, offsetSec=0.6, velocity=80),
    ]
    instsPiano = {n.instrumentId for n in no.mapYourmt3ToOrchestraPreset(rawPiano, pianoPreset)}
    assert "piano_rh" in instsPiano and "piano_lh" in instsPiano

    quartet = InstrumentationPreset(
        name="quartet_test",
        instruments=[
            InstrumentSpec(id="violin_1", name="Violin I", abbreviation="Vln.1", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=96),
            InstrumentSpec(id="violin_2", name="Violin II", abbreviation="Vln.2", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=96),
            InstrumentSpec(id="cello", name="Cello", abbreviation="Vc.", family="strings", musicxmlSound="strings.cello", midiProgram=43, midiMin=36, midiMax=72),
        ],
    )
    rawVln = [
        no.RawMT3Note(gmProgram=40, isDrum=False, midiPitch=67, onsetSec=0.2, offsetSec=0.8, velocity=80),
        no.RawMT3Note(gmProgram=40, isDrum=False, midiPitch=67, onsetSec=0.2, offsetSec=0.8, velocity=80),
        no.RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=0.2, offsetSec=0.8, velocity=80),
    ]
    instsVln = {n.instrumentId for n in no.mapYourmt3ToOrchestraPreset(rawVln, quartet)}
    assert "violin_1" in instsVln and "violin_2" in instsVln

    chamber = loadPreset("chamber_strings")
    familySpecs = [s for s in chamber.instruments if s.family == "strings"]
    gmMap: dict[int, list[InstrumentSpec]] = {}
    for s in familySpecs:
        gmMap.setdefault(max(0, s.midiProgram - 1), []).append(s)

    clusterCross = [
        no.RawMT3Note(gmProgram=48, isDrum=False, midiPitch=68, onsetSec=0.5, offsetSec=1.0, velocity=80),
        no.RawMT3Note(gmProgram=48, isDrum=False, midiPitch=69, onsetSec=0.5, offsetSec=1.0, velocity=80),
    ]
    byInst = {sp.id: rn.midiPitch for rn, sp in no._assignFamilyClusterToSpecs(clusterCross, familySpecs, gmMap)}  # type: ignore[arg-type]
    assert byInst.get("violin", 0) > byInst.get("viola", 999)

    ghost = no.RawMT3Note(gmProgram=41, isDrum=False, midiPitch=60, onsetSec=1.0, offsetSec=1.025, velocity=30, confidence=0.05)
    real = no.RawMT3Note(gmProgram=41, isDrum=False, midiPitch=60, onsetSec=1.0, offsetSec=3.0, velocity=110, confidence=0.98)
    assignedTie = no._assignFamilyClusterToSpecs([ghost, real], familySpecs, gmMap)  # type: ignore[arg-type]
    assert any(rn.offsetSec == 3.0 and sp.id == "viola" for rn, sp in assignedTie)

    assert no._gmToTargetFamily(11, hasPiano=False) == "percussion"
    assert no._gmToTargetFamily(19, hasPiano=True) == "keyboard"
    assert no._gmToTargetFamily(52, hasPiano=False) == "woodwinds"

    assert no.confidenceFromLogProb(float("nan")) == 0.5
    assert no.confidenceFromLogProb(float("inf")) == 0.5
    assert no.confidenceFromLogProb(float("-inf")) == 0.5
    assert no._clusterSimultaneousOnsets([]) == []

    rLate = no.RawMT3Note(gmProgram=40, isDrum=False, midiPitch=72, onsetSec=2.0, offsetSec=2.5, velocity=80)
    rEarly = no.RawMT3Note(gmProgram=40, isDrum=False, midiPitch=60, onsetSec=0.5, offsetSec=1.0, velocity=80)
    rawList = [rLate, rEarly]
    _ = no._clusterSimultaneousOnsets(rawList)
    assert rawList == [rLate, rEarly]

    nLate = NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=2.0, offsetSec=2.5, velocity=80)
    nEarly = NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.5, offsetSec=1.0, velocity=80)
    noteList = [nLate, nEarly]
    _ = no._dedupeOverlappingNotes(noteList)
    assert noteList == [nLate, nEarly]

    rawTrem = [
        no.RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=1.000, offsetSec=1.030, velocity=82, confidence=0.92),
        no.RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=1.035, offsetSec=1.065, velocity=82, confidence=0.92),
        no.RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=1.070, offsetSec=1.100, velocity=82, confidence=0.92),
        no.RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=1.105, offsetSec=1.135, velocity=82, confidence=0.92),
        no.RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=2.000, offsetSec=2.120, velocity=82, confidence=0.92),
        no.RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=2.015, offsetSec=2.130, velocity=80, confidence=0.90),
    ]
    routedTrem = no.mapYourmt3ToOrchestraPreset(rawTrem, chamber)
    assert len([n for n in routedTrem if n.onsetSec < 1.5]) == 4
    assert len([n for n in routedTrem if n.onsetSec >= 1.5]) == 1

    pianoConcerto = InstrumentationPreset(
        name="piano_concerto_test",
        instruments=[
            InstrumentSpec(id="piano_rh", name="Piano RH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, midiMin=48, midiMax=108),
            InstrumentSpec(id="piano_lh", name="Piano LH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=72),
            InstrumentSpec(id="violin", name="Violin", abbreviation="Vln.", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=100),
        ],
    )
    rawDupE4 = [
        no.RawMT3Note(gmProgram=0, isDrum=False, midiPitch=64, onsetSec=0.50, offsetSec=1.00, velocity=84, confidence=0.92),
        no.RawMT3Note(gmProgram=0, isDrum=False, midiPitch=64, onsetSec=0.51, offsetSec=1.01, velocity=80, confidence=0.88),
        no.RawMT3Note(gmProgram=0, isDrum=False, midiPitch=48, onsetSec=0.50, offsetSec=1.00, velocity=80, confidence=0.90),
    ]
    e4Notes = [n for n in no.mapYourmt3ToOrchestraPreset(rawDupE4, pianoConcerto) if n.midiPitch == 64]
    assert len(e4Notes) == 1 and e4Notes[0].instrumentId == "piano_rh"


def test_yourmt3_cache_invalidates_on_ckpt_device_mtime_and_adapter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify `_loadYourmt3Model` cache hit/miss across ckptA, ckptB, device, overwrite, and adapterPath."""
    import inspect
    from engine.neural.yourmt3.YourMT3Runner import loadYourmt3Native

    sig = inspect.signature(loadYourmt3Native)
    assert {"checkpointPath", "device", "taskName", "batchSize"} <= set(sig.parameters)

    ckptA = tmp_path / "b36_nops.ckpt"
    ckptB = tmp_path / "b80_ps2.ckpt"
    adapterFile = tmp_path / "adapter.pt"
    ckptA.write_bytes(b"a_v1")
    ckptB.write_bytes(b"b_v1")
    adapterFile.write_bytes(b"adapter_v1")

    loads: list[tuple[str, str, str | None, int, Path | None]] = []

    def fakeLoad(
        checkpointPath: Path, device: str = "cpu", taskName: str | None = None,
        batchSize: int = 8, adapterPath: Path | None = None,
    ):
        rec = (str(checkpointPath.resolve()), str(device), taskName, batchSize, adapterPath)
        loads.append(rec)
        return SimpleNamespace(tag=rec)

    monkeypatch.setattr("engine.neural.yourmt3.YourMT3Runner.loadYourmt3Native", fakeLoad)
    monkeypatch.setattr(no, "_CACHED_YOURMT3", None)
    monkeypatch.setattr(no, "_CACHED_YOURMT3_KEY", None)

    mA1 = no._loadYourmt3Model(device="cpu", ckptPath=ckptA)
    mA2 = no._loadYourmt3Model(device="cpu", ckptPath=ckptA)
    assert mA1 is mA2 and len(loads) == 1

    mB = no._loadYourmt3Model(device="cpu", ckptPath=ckptB)
    assert mB is not mA1 and len(loads) == 2

    mBDev = no._loadYourmt3Model(device="cuda", ckptPath=ckptB)
    assert mBDev is not mB and len(loads) == 3

    ckptB.write_bytes(b"b_v2_modified")
    mBUpdated = no._loadYourmt3Model(device="cuda", ckptPath=ckptB)
    assert mBUpdated is not mBDev and len(loads) == 4

    mBAdapter = no._loadYourmt3Model(device="cuda", ckptPath=ckptB, adapterPath=adapterFile)
    assert mBAdapter is not mBUpdated and len(loads) == 5


def test_cello_scordatura_max_polyphony_and_orchestra_transpositions() -> None:
    """solo_cello accepts scordatura B1 (35) & enforces maxPolyphony=4; full_orchestra sets written transpositions."""
    from engine.Config import loadPreset

    celloPreset = loadPreset("solo_cello")
    celloSpec = celloPreset.byId("cello")
    assert celloSpec.midiMin == 35 and celloSpec.midiMax == 84 and celloSpec.maxPolyphony == 4

    rawSix = [
        no.RawMT3Note(gmProgram=42, isDrum=False, midiPitch=35, onsetSec=0.2, offsetSec=1.0, velocity=100, confidence=0.95),
        no.RawMT3Note(gmProgram=42, isDrum=False, midiPitch=42, onsetSec=0.2, offsetSec=1.0, velocity=96, confidence=0.92),
        no.RawMT3Note(gmProgram=42, isDrum=False, midiPitch=50, onsetSec=0.2, offsetSec=1.0, velocity=92, confidence=0.90),
        no.RawMT3Note(gmProgram=42, isDrum=False, midiPitch=59, onsetSec=0.2, offsetSec=1.0, velocity=88, confidence=0.88),
        no.RawMT3Note(gmProgram=42, isDrum=False, midiPitch=71, onsetSec=0.2, offsetSec=0.5, velocity=50, confidence=0.40),
        no.RawMT3Note(gmProgram=42, isDrum=False, midiPitch=76, onsetSec=0.2, offsetSec=0.4, velocity=45, confidence=0.35),
    ]
    routed = no.mapYourmt3ToOrchestraPreset(rawSix, celloPreset)
    assert len(routed) == 4
    assert {n.midiPitch for n in routed} == {35, 42, 50, 59}

    orch = loadPreset("full_orchestra")
    assert orch.byId("clarinet").transposeSemitones == -2
    assert orch.byId("horn").transposeSemitones == -7
    assert orch.byId("trumpet").transposeSemitones == -2
    assert orch.byId("tuba").maxPolyphony == 1
    assert orch.byId("violin").maxPolyphony == 2
    assert orch.byId("viola").maxPolyphony == 2
    assert orch.byId("cello").maxPolyphony == 2
    assert orch.byId("contrabass").maxPolyphony == 1


def test_fix02_timpani_vs_drum_separation_and_acoustic_disambiguation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Separate pitched Timpani from unpitched Drums, preserve Ch 12 drum hits, and disambiguate foreign GM by acoustics."""
    from engine.Config import loadPreset

    assert no._gmToTargetFamily(0, hasPiano=False) is None
    assert no._gmToTargetFamily(80, hasPiano=False) is None
    assert no._gmToTargetFamily(128, hasPiano=False, isDrum=True) == "percussion"

    sym = loadPreset("symphonic_orchestra_percussion")
    rawMix = [
        no.RawMT3Note(gmProgram=47, isDrum=False, midiPitch=45, onsetSec=0.5, offsetSec=1.0, velocity=96, confidence=0.92),
        no.RawMT3Note(gmProgram=128, isDrum=True, midiPitch=36, onsetSec=0.5, offsetSec=0.54, velocity=100, confidence=0.95),
        no.RawMT3Note(gmProgram=128, isDrum=True, midiPitch=42, onsetSec=0.5, offsetSec=0.53, velocity=82, confidence=0.90),
    ]
    routedSym = no.mapYourmt3ToOrchestraPreset(rawMix, sym)
    byInst = {n.midiPitch: n.instrumentId for n in routedSym}
    assert byInst == {45: "timpani", 36: "percussion", 42: "percussion"}

    # Acoustic disambiguation of foreign GM=80: bright brass flare -> brass; odd-harmonic tone -> woodwinds
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / float(sr)
    fBrass = 440.0
    brassSig = (0.2 * np.sin(2 * np.pi * fBrass * t) + sum(0.35 * np.sin(2 * np.pi * fBrass * h * t) for h in (5, 6, 7, 8))).astype(np.float32)
    fClar = 440.0
    clarSig = (0.6 * np.sin(2 * np.pi * fClar * t) + 0.4 * np.sin(2 * np.pi * 3 * fClar * t)).astype(np.float32)
    rnForeign = no.RawMT3Note(gmProgram=80, isDrum=False, midiPitch=69, onsetSec=0.1, offsetSec=0.4, velocity=90)
    orch = loadPreset("full_orchestra")
    routedBrass = no.mapYourmt3ToOrchestraPreset([rnForeign], orch, audioMono=brassSig, sampleRate=sr)
    routedClar = no.mapYourmt3ToOrchestraPreset([rnForeign], orch, audioMono=clarSig, sampleRate=sr)
    assert routedBrass and routedBrass[0].instrumentId in {"horn", "trumpet", "trombone"}
    assert routedClar and routedClar[0].instrumentId in {"clarinet", "oboe", "flute", "bassoon"}

    # transcribeOrchestraRawYourmt3 keeps short drum hits (18ms) on solo_drums and drops them on full_orchestra
    fakeDec = SimpleNamespace(
        notes=[
            SimpleNamespace(gmProgram=128, isDrum=True, midiPitch=38, onsetSec=0.20, offsetSec=0.218, channelId=12, tokenLogProb=-0.1),
            SimpleNamespace(gmProgram=47, isDrum=False, midiPitch=45, onsetSec=0.40, offsetSec=0.70, channelId=5, tokenLogProb=-0.1),
        ]
    )
    monkeypatch.setattr(no, "_loadYourmt3Model", lambda **kw: SimpleNamespace())
    monkeypatch.setattr(no, "transcribeYourmt3WithCache", lambda **kw: fakeDec)
    tone = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    drumRaw = no.transcribeOrchestraRawYourmt3(tone, sampleRate=sr, preset=loadPreset("solo_drums"))
    orchRaw = no.transcribeOrchestraRawYourmt3(tone, sampleRate=sr, preset=orch)
    assert any(r.isDrum and r.gmProgram == 128 and r.midiPitch == 38 for r in drumRaw)
    assert all(not r.isDrum for r in orchRaw)

