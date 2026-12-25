"""FX25 contract tests for engine/ingress/CodecProfile.py L193-L274 (Audit #76)."""
from __future__ import annotations

import librosa
import numpy as np
import pytest

from engine.Config import CQTConfig
from engine.ingress.CodecProfile import computeCodecCqtWeights, computeEmpiricalCodecWeights


def test_fx25_1_no_double_application_analytical_squared() -> None:
    """FX25.1: Passing computeEmpiricalCodecWeights output into computeCodecCqtWeights must NOT square analytical curve."""
    ccfg = CQTConfig()
    # Zero cross-codec variance across M=4 identical channels on all bins -> pure empirical reliability == 1.0
    base = np.ones((4, ccfg.nBins, 2), dtype=np.float64) * 0.5
    wEmp = computeEmpiricalCodecWeights(base, ccfg, gamma=12.0)
    wAnal = computeCodecCqtWeights(ccfg, "social_lossy_mix")
    wCombined = computeCodecCqtWeights(ccfg, "social_lossy_mix", empiricalWeights=wEmp)

    # With 0 cross-codec variance, combined weight must equal wAnal (analytical^1), NOT wAnal**2!
    assert np.allclose(wCombined, wAnal, atol=1e-6), (
        f"Analytical curve was double-applied: wCombined[0]={wCombined[0]:.4f} vs wAnal[0]={wAnal[0]:.4f} (wAnal^2={wAnal[0]**2:.4f})"
    )


def test_fx25_2_smooth_hf_curve_no_12khz_cliff_and_active_piano_upper_band() -> None:
    """FX25.2 + GHP-22: Piano fundamentals (<=4.18 kHz) preserved; HF rolloff (>5.5 kHz) active and smooth across 12 kHz."""
    ccfgPiano = CQTConfig()
    wPiano = computeCodecCqtWeights(ccfgPiano, "youtube_opus128")
    assert float(np.min(wPiano)) >= 0.12 and float(np.max(wPiano)) <= 1.0
    assert float(wPiano[-1]) >= 0.99, f"Piano C8 attenuated below 5.5 kHz corner: {wPiano[-1]:.4f}"

    ccfgWide = CQTConfig(sampleRate=44100, fminMidi=21, fmaxMidi=127, binsPerOctave=36)
    freqsWide = librosa.cqt_frequencies(
        n_bins=ccfgWide.nBins,
        fmin=float(librosa.midi_to_hz(ccfgWide.fminMidi)),
        bins_per_octave=ccfgWide.binsPerOctave,
    )
    wWide = computeCodecCqtWeights(ccfgWide, "youtube_opus128")
    hiMask = freqsWide >= 6000.0
    assert np.any(hiMask) and float(np.mean(wWide[hiMask])) < 0.90, (
        f"HF lossy band (>=6 kHz) not attenuated: mean={float(np.mean(wWide[hiMask])):.4f}"
    )
    idxAround12k = np.where((freqsWide >= 11000.0) & (freqsWide <= 13000.0))[0]
    assert idxAround12k.size >= 3
    maxAdjacentDrop = float(np.max(np.abs(np.diff(wWide[idxAround12k]))))
    assert maxAdjacentDrop < 0.05, f"Discontinuous cliff around 12 kHz: max adjacent drop={maxAdjacentDrop:.4f}"

    # Invalid empiricalWeights (NaN or wrong length) and invalid codecProfile fail loud
    with pytest.raises(ValueError):
        computeCodecCqtWeights(ccfgPiano, "youtube_opus128", empiricalWeights=np.full(ccfgPiano.nBins, np.nan))
    with pytest.raises(ValueError):
        computeCodecCqtWeights(ccfgPiano, "youtube_opus128", empiricalWeights=np.ones(10))
    with pytest.raises(ValueError):
        computeCodecCqtWeights(ccfgPiano, "None")  # type: ignore[arg-type]


def test_fx25_3_empirical_weights_ddof1_2d_3d_and_fail_loud_guards() -> None:
    """FX25.3: ddof=1 for M>=2, 2D (M,F) & 3D (M,F,K) support, and fail-loud on gamma<=0, K==0, NaN, bad shape/cfg."""
    ccfg = CQTConfig()
    nBins = ccfg.nBins

    # Exact ddof=1 verification on M=2 channels: values [1.0, 3.0] -> mean=2.0, mean^2=4.0
    # ddof=1 variance = ((1-2)^2 + (3-2)^2) / 1 = 2.0 -> relVar = 2.0/4.0 = 0.5 -> w = 1 / (1 + 12*0.5) = 1/7 -> clipped 0.20
    # Use gamma=2.0 -> ddof=1: w = 1/(1 + 2*0.5) = 0.5000 vs ddof=0: var=1.0, relVar=0.25, w = 1/(1 + 2*0.25) = 0.6667!
    stack2d = np.ones((2, nBins), dtype=np.float64)
    stack2d[0, 100] = 1.0
    stack2d[1, 100] = 3.0
    w2d = computeEmpiricalCodecWeights(stack2d, ccfg, gamma=2.0)
    w3d = computeEmpiricalCodecWeights(stack2d[:, :, None], ccfg, gamma=2.0)
    assert w2d.shape == (nBins,) and np.allclose(w2d, w3d)
    assert abs(float(w2d[100]) - 0.5) < 1e-4, f"Expected ddof=1 weight 0.5000, got {w2d[100]:.4f} (ddof=0 gives 0.6667)"

    # Fail-loud guards: gamma<=0, K==0, NaN, wrong ndim, mismatched nBins, invalid cqtCfg
    with pytest.raises(ValueError):
        computeEmpiricalCodecWeights(stack2d, ccfg, gamma=0.0)
    with pytest.raises(ValueError):
        computeEmpiricalCodecWeights(stack2d, ccfg, gamma=-4.0)
    with pytest.raises(ValueError):
        computeEmpiricalCodecWeights(np.zeros((2, nBins, 0), dtype=np.float64), ccfg)
    badNan = stack2d.copy()
    badNan[0, 10] = np.nan
    with pytest.raises(ValueError):
        computeEmpiricalCodecWeights(badNan, ccfg)
    with pytest.raises(ValueError):
        computeEmpiricalCodecWeights(np.ones((nBins,), dtype=np.float64), ccfg)
    with pytest.raises(ValueError):
        computeEmpiricalCodecWeights(np.ones((2, nBins - 1), dtype=np.float64), ccfg)

    badCfg = CQTConfig.model_construct(sampleRate=0, hopLength=512, fminMidi=21, fmaxMidi=108, binsPerOctave=36)
    with pytest.raises(ValueError):
        computeCodecCqtWeights(badCfg, "youtube_opus128")
    with pytest.raises(ValueError):
        computeEmpiricalCodecWeights(stack2d, badCfg)


def test_fx26_1a_dynamic_storage_key_idempotent() -> None:
    """FX26.1a & R6-02: dynamicStorageKey idempotency (including layered @...@) & unknown suffix rejection."""
    from engine.ingress.CodecProfile import dynamicStorageKey

    assert dynamicStorageKey("mf", "none") == "mf"
    assert dynamicStorageKey("mf", "youtube_opus128") == "mf@youtube_opus128"
    assert dynamicStorageKey("mf@youtube_opus128", "youtube_opus128") == "mf@youtube_opus128"
    assert dynamicStorageKey("mf@social_lossy_mix", "social_lossy_mix") == "mf@social_lossy_mix"
    assert dynamicStorageKey("mf@youtube_opus128", "none") == "mf"
    # R6-02: multi-layered suffixes collapse cleanly; unknown suffix after '@' fails loud
    assert dynamicStorageKey("mf@youtube_opus128@youtube_opus128", "youtube_opus128") == "mf@youtube_opus128"
    assert dynamicStorageKey("mf@youtube_opus128@social_lossy_mix", "none") == "mf"
    for badDyn, badProf in (
        ("", "youtube_opus128"),
        ("   ", "none"),
        ("mf@unknown_tag", "youtube_opus128"),
        ("@youtube_opus128", "none"),
        ("mf", "invalid_codec"),
    ):
        with pytest.raises(ValueError):
            dynamicStorageKey(badDyn, badProf)  # type: ignore[arg-type]


def test_fx26_1b_resolve_effective_codec_profile() -> None:
    """FX26.1b: resolveEffectiveCodecProfile preserves Sprint 8 assertions, case/Path, explicit choices, & URLs."""
    from pathlib import Path
    from engine.ingress.CodecProfile import resolveEffectiveCodecProfile

    assert resolveEffectiveCodecProfile("piece.flac", "youtube_opus128") == "none"
    assert resolveEffectiveCodecProfile("piece.wav", "youtube_opus128") == "none"
    assert resolveEffectiveCodecProfile("live_recording.m4a", "youtube_opus128") == "social_lossy_mix"
    assert resolveEffectiveCodecProfile("live_recording.m4a", "none") == "none"

    for losslessExt in (".FLAC", ".WAV", ".AIFF"):
        assert resolveEffectiveCodecProfile(Path(f"MASTER{losslessExt}"), "youtube_opus128") == "none"
    for lossyExt in (".M4A", ".MP3", ".OGG", ".WEBM", ".OPUS"):
        assert resolveEffectiveCodecProfile(Path(f"CLIP{lossyExt}"), "youtube_opus128") == "social_lossy_mix"

    for path, prof in (("clip.m4a", "youtube_aac128"), ("clip.m4a", "tiktok_aac96"), ("clip.mp3", "repost_mp3_128")):
        assert resolveEffectiveCodecProfile(path, prof) == prof

    assert resolveEffectiveCodecProfile("master.m4a", "youtube_opus128", audioCodec="alac") == "none"
    assert resolveEffectiveCodecProfile("voice.wav", "youtube_opus128", audioCodec="adpcm_ima_wav") == "social_lossy_mix"
    assert resolveEffectiveCodecProfile("https://cdn.example/audio.MP3?v=1", "youtube_opus128") == "social_lossy_mix"


def test_fx26_2_ffmpeg_timeout_antiflag_float_wav_stereo_and_ensemble_fail_loud(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FX26.2: FLOAT/PCM_24 WAV + 2D stereo in applyForwardCodecArray, timeout & anti-'-' in _transcodeSingleChannel, fail-loud <2 channels."""
    from pathlib import Path
    import importlib
    import soundfile as sf
    cp = importlib.import_module("engine.ingress.CodecProfile")

    # (c) applyForwardCodecArray writes FLOAT or PCM_24 (not PCM_16 clipping) and handles 2D stereo (2, N) -> length N
    capturedSubtypes: list[str] = []
    realSfWrite = sf.write

    def spyWrite(file, data, samplerate, subtype=None, *args, **kwargs):
        realSfWrite(file, data, samplerate, subtype=subtype, *args, **kwargs)
        info = sf.info(str(file))
        capturedSubtypes.append(info.subtype)

    monkeypatch.setattr(cp.sf, "write", spyWrite)

    def fakeForwardFile(srcWav, codecProfile, sampleRate=44100, ffmpegPath=None, **kwargs):
        data, sr = sf.read(str(srcWav), dtype="float32")
        return np.asarray(data, dtype=np.float32), int(sr)

    monkeypatch.setattr(cp, "applyForwardCodecFile", fakeForwardFile)

    stereo2d = np.vstack([
        np.full(1024, 1.5, dtype=np.float32),
        np.full(1024, 1.5, dtype=np.float32),
    ])
    out = cp.applyForwardCodecArray(stereo2d, "youtube_opus128", sampleRate=44100)
    assert out.ndim == 1 and len(out) == 1024, f"Expected 1D length 1024 for (2,1024) stereo, got shape {out.shape}"
    assert capturedSubtypes and capturedSubtypes[0] in {"FLOAT", "PCM_24"}, (
        f"Expected FLOAT or PCM_24 temp WAV, got {capturedSubtypes}"
    )
    assert float(np.max(out)) > 1.2, f"Signal > 1.0 was hard-clipped by PCM_16: max={float(np.max(out)):.3f}"

    # (d) _transcodeSingleChannel passes timeout= and absolute anti-'-' input path
    evilWav = tmp_path / "-evil.wav"
    realSfWrite(str(evilWav), np.zeros(256, dtype=np.float32), 44100, subtype="FLOAT")
    seenCmd: list[str] = []
    seenKwargs: dict = {}

    class _FakeCompleted:
        returncode = 0
        stderr = b""

    def fakeSubprocessRun(cmd, **kwargs):
        seenCmd.extend(cmd)
        seenKwargs.update(kwargs)
        Path(cmd[-1]).write_bytes(b"ok")
        return _FakeCompleted()

    monkeypatch.setattr(cp.subprocess, "run", fakeSubprocessRun)
    monkeypatch.setattr(cp, "decodeAudio", lambda p, sampleRate=44100, ffmpegPath=None: (np.zeros(256, dtype=np.float32), sampleRate))
    # Pass relative path starting with '-' by changing cwd temporarily
    monkeypatch.chdir(tmp_path)
    cp._transcodeSingleChannel(
        Path("-evil.wav"), tmp_path, "youtube_opus128", ".webm", ("-c:a", "libopus"), 44100, Path("ffmpeg")
    )
    assert "timeout" in seenKwargs and seenKwargs["timeout"] is not None and seenKwargs["timeout"] > 0, (
        f"_transcodeSingleChannel missing positive timeout=: {seenKwargs}"
    )
    inIdx = seenCmd.index("-i") + 1
    assert not seenCmd[inIdx].startswith("-"), f"Input path vulnerable to '-' flag injection: {seenCmd[inIdx]}"

    # (e) applySocialLossyEnsembleFile must raise RuntimeError when < 2 channels succeed (3 of 4 fail)
    monkeypatch.setattr(cp, "resolveFfmpegPath", lambda p=None: Path("ffmpeg"))
    callCount = {"n": 0}

    def flakyTranscode(src, tmpDir, chId, ext, encArgs, sampleRate, ffmpeg, **kwargs):
        callCount["n"] += 1
        if callCount["n"] == 1:
            return np.zeros(256, dtype=np.float32), sampleRate
        raise RuntimeError(f"encoder {chId} failed")

    monkeypatch.setattr(cp, "_transcodeSingleChannel", flakyTranscode)
    with pytest.raises(RuntimeError, match=">= 2"):
        cp.applySocialLossyEnsembleFile(evilWav, sampleRate=44100)


def test_fx26_3_ingress_package_public_exports() -> None:
    """FX26.3: engine.ingress exports all public ingress functions including resolveEffectiveCodecProfile & lead-in/dereverb."""
    import engine.ingress as ingress

    required = {
        "resolveEffectiveCodecProfile",
        "detectAudioLeadInSec",
        "alignAudioToLeadIn",
        "applyCausalHallDereverb",
        "dynamicStorageKey",
        "applyForwardCodecFile",
        "applySocialLossyEnsembleFile",
        "applyForwardCodecArray",
        "computeCodecCqtWeights",
        "computeEmpiricalCodecWeights",
    }
    missingAttr = sorted(name for name in required if not hasattr(ingress, name))
    missingAll = sorted(name for name in required if name not in ingress.__all__)
    assert not missingAttr and not missingAll, f"Missing exports: attrs={missingAttr}, __all__={missingAll}"


def test_rf6_r5_10_no_module_shadowing_on_ingress_codec_profile() -> None:
    """[RF6/R5-10 CRITICAL] `import engine.ingress.CodecProfile as CP` must resolve to module, never Literal alias."""
    import types
    import engine.ingress as ingress
    import engine.ingress.CodecProfile as CP

    assert isinstance(CP, types.ModuleType), f"engine.ingress.CodecProfile shadowed by {type(CP)!r}"
    assert callable(CP.computeCodecCqtWeights)
    assert "CodecProfile" not in ingress.__all__
    assert "CodecProfileName" in ingress.__all__ and hasattr(ingress, "CodecProfileName")


def test_rf6_r5_11_distinct_per_codec_psychoacoustic_curves() -> None:
    """[RF6/R5-11 + GHP-22] All 5 lossy codec profiles yield distinct HF rolloff curves in [0.12, 1.0] ordered by fidelity."""
    ccfg = CQTConfig(sampleRate=44100, fminMidi=21, fmaxMidi=120, binsPerOctave=36)
    profiles = ("youtube_opus128", "youtube_aac128", "social_lossy_mix", "repost_mp3_128", "tiktok_aac96")
    curves = {p: computeCodecCqtWeights(ccfg, p) for p in profiles}
    for p, w in curves.items():
        assert float(np.min(w)) >= 0.12 and float(np.max(w)) <= 1.0, f"{p} out of [0.12, 1.0]"
    topVals = [float(curves[p][-1]) for p in profiles]
    assert all(topVals[i] > topVals[i + 1] for i in range(len(topVals) - 1)), f"Curves not strictly ordered: {dict(zip(profiles, topVals))}"


def test_rf6_r5_12_r5_13_m0_negative_none_empirical_and_ssot_min_weight() -> None:
    """[RF6/R5-12,R5-13] Reject M=0 & negative templates, validate empiricalWeights in 'none', unify MIN_CODEC_WEIGHT=0.12."""
    import engine.ingress.CodecProfile as CP
    import engine.ingress.HallReverb as HR

    ccfg = CQTConfig()
    assert CP.MIN_CODEC_WEIGHT == pytest.approx(0.12)
    assert HR.MIN_CODEC_WEIGHT == pytest.approx(0.12)

    with pytest.raises(ValueError, match="M|>= 1"):
        computeEmpiricalCodecWeights(np.zeros((0, ccfg.nBins, 2), dtype=np.float64), ccfg)
    negStack = np.ones((2, ccfg.nBins, 2), dtype=np.float64)
    negStack[0, 5, 0] = -0.1
    with pytest.raises(ValueError, match="non-negative"):
        computeEmpiricalCodecWeights(negStack, ccfg)

    with pytest.raises(ValueError, match="NaN|Inf|finite"):
        computeCodecCqtWeights(ccfg, "none", empiricalWeights=np.full(ccfg.nBins, np.nan))
    with pytest.raises(ValueError, match="shape"):
        computeCodecCqtWeights(ccfg, "none", empiricalWeights=np.ones(5))


def test_rf6_r6_01_timeout_validation_in_none_mode_and_zero_byte_transcode(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[RF6/R6-01] timeoutSec<=0/NaN fails loud in all entrypoints (even 'none'); 0-byte encoded file fails loud."""
    from pathlib import Path
    import soundfile as sf
    import engine.ingress.CodecProfile as CP

    wav = tmp_path / "in.wav"
    sf.write(str(wav), np.zeros(256, dtype=np.float32), 44100, subtype="FLOAT")
    for badTimeout in (-5.0, 0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeoutSec"):
            CP.applyForwardCodecFile(wav, "none", timeoutSec=badTimeout)
        with pytest.raises(ValueError, match="timeoutSec"):
            CP.applyForwardCodecArray(np.zeros(256, dtype=np.float32), "none", timeoutSec=badTimeout)
        with pytest.raises(ValueError, match="timeoutSec"):
            CP.applySocialLossyEnsembleFile(wav, timeoutSec=badTimeout)

    class _ZeroCompleted:
        returncode = 0
        stderr = b""

    def _fakeZeroRun(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"")  # 0-byte encoded file
        return _ZeroCompleted()

    monkeypatch.setattr(CP.subprocess, "run", _fakeZeroRun)
    with pytest.raises(RuntimeError, match="empty|failed"):
        CP._transcodeSingleChannel(
            wav, tmp_path, "youtube_opus128", ".webm", ("-c:a", "libopus"), 44100, Path("ffmpeg")
        )


def test_ghp22_lossy_corner_hz_protects_piano_c8_and_rolls_off_above_5khz() -> None:
    """[GHP-22] Lossy cornerHz restored to 4200-5500 Hz so piano C8 (4186 Hz) is preserved while >6 kHz rolls off."""
    import engine.ingress.CodecProfile as CP

    expectedCorners = {
        "youtube_opus128": 5500.0,
        "youtube_aac128": 5200.0,
        "social_lossy_mix": 5000.0,
        "repost_mp3_128": 4600.0,
        "tiktok_aac96": 4200.0,
    }
    for prof, corner in expectedCorners.items():
        assert CP._CODEC_CURVE_PARAMS[prof][0] == pytest.approx(corner)

    ccfgPiano = CQTConfig()
    wMixPiano = computeCodecCqtWeights(ccfgPiano, "social_lossy_mix")
    assert float(wMixPiano[-1]) >= 0.99, f"Piano C8 attenuated below 5 kHz corner: {wMixPiano[-1]:.4f}"

    ccfgWide = CQTConfig(sampleRate=44100, fminMidi=21, fmaxMidi=120, binsPerOctave=36)
    profiles = ("youtube_opus128", "youtube_aac128", "social_lossy_mix", "repost_mp3_128", "tiktok_aac96")
    topVals = [float(computeCodecCqtWeights(ccfgWide, p)[-1]) for p in profiles]
    assert all(topVals[i] > topVals[i + 1] for i in range(len(topVals) - 1))
