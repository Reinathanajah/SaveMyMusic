"""FX31 unit tests for midiToStepAlterOctave in engine/calibration/OracleTemplates.py (Audit #36)."""
from __future__ import annotations

import pytest

import engine.calibration.OracleTemplates as ot
from engine.calibration.OracleTemplates import midiToStepAlterOctave


def test_fx31_1a_extreme_major_minor_octave_carry() -> None:
    """FX31.1a (RF9 split): Major 6-7#/-b (E#, B#3, Cb4, Fb) & sharp minor leading tones with exact octave carry."""
    cases = [
        ((65, 6, "major", 0), ("E", 1, 4)),
        ((60, 7, "major", 0), ("B", 1, 3)),
        ((59, -6, "major", 0), ("C", -1, 4)),
        ((64, -7, "major", 0), ("F", -1, 4)),
        ((48, 7, "major", 0), ("B", 1, 2)),
        ((71, -6, "major", 0), ("C", -1, 5)),
        ((65, 3, "minor", 0), ("E", 1, 4)),
        ((60, 4, "minor", 0), ("B", 1, 3)),
        ((67, 5, "minor", 0), ("F", 2, 4)),
        ((62, 6, "minor", 0), ("C", 2, 4)),
        ((69, 7, "minor", 0), ("G", 2, 4)),
        ((65, 3, "minor", -1), ("E", 1, 4)),
        ((60, 4, "minor", -1), ("B", 1, 3)),
    ]
    for args, expected in cases:
        assert midiToStepAlterOctave(*args) == expected


def test_fx31_1b_contextual_voice_leading_spelling() -> None:
    """FX31.1b (RF9 split): Sprint 7 & Sprint 10 contextual voice-leading and local modulation spelling."""
    cases = [
        ((63, 0, "minor", -1), ("E", -1)),
        ((63, 0, "minor", 1), ("D", 1)),
        ((70, 0, "minor", -1), ("B", -1)),
        ((70, 0, "minor", 1), ("A", 1)),
        ((68, 0, "minor", -1), ("G", 1)),
        ((61, -1, "minor", -1), ("C", 1)),
        ((70, 1, "minor", 0), ("B", -1)),
        ((66, 2, "major", -1), ("F", 1)),
        ((66, -2, "minor", 0), ("F", 1)),
        ((63, -3, "major", 0), ("E", -1)),
    ]
    for args, expected in cases:
        assert midiToStepAlterOctave(*args)[:2] == expected


def test_fx31_2_validation_and_no_duplicate_1sharp_table() -> None:
    """FX31.2: Fail-loud ValueError on midi OOB, keyFifths OOB, invalid keyMode; duplicate _STEP_ALTER_1SHARP removed."""
    for badMidi in (-1, 128, 999):
        with pytest.raises(ValueError, match="midi"):
            midiToStepAlterOctave(badMidi)
    for badFifths in (-8, 8, 12, -12):
        with pytest.raises(ValueError, match="keyFifths"):
            midiToStepAlterOctave(60, keyFifths=badFifths)
    with pytest.raises(ValueError, match="keyMode"):
        midiToStepAlterOctave(60, keyFifths=0, keyMode="dorian")

    assert not hasattr(ot, "_STEP_ALTER_1SHARP"), "Duplicate _STEP_ALTER_1SHARP constant should be removed"


def _pianoSpecForTemplates():
    from engine.Schema import InstrumentSpec

    return InstrumentSpec(
        id="piano_rh", name="Grand Piano", abbreviation="Pno.", family="keyboard",
        musicxmlSound="keyboard.piano", midiProgram=1, clefSign="G", clefLine=2,
        midiMin=21, midiMax=108, transposeSemitones=0,
    )


def test_fx32_1_silent_tail_no_1e5x_amplification_tailCqtNorm_and_no_nan_short_audio() -> None:
    """FX32.1: Silent tail (1e-7) is NOT amplified 10^5x to unit norm, tailCqtNorm stored accurately, truncated/empty audio produces zero NaN."""
    import math
    import numpy as np
    from engine.Config import CQTConfig, CalibrationConfig

    ccfg = CQTConfig()
    kcfg = CalibrationConfig(probeBpm=60.0, noteDurationBeats=2, tailRestBeats=2)
    sr = ccfg.sampleRate
    inst = _pianoSpecForTemplates()

    # (a) 4s measure: 2s loud A4 sustain (0.4 amp) + 2s near-silent tail (1e-7 noise)
    rng = np.random.default_rng(7)
    t = np.arange(int(4.0 * sr), dtype=np.float64) / sr
    audio = np.zeros(len(t), dtype=np.float32)
    nSus = int(2.0 * sr)
    audio[:nSus] = (0.4 * np.sin(2.0 * np.pi * 440.0 * t[:nSus])).astype(np.float32)
    audio[nSus:] = (1e-7 * rng.standard_normal(len(t) - nSus)).astype(np.float32)

    res = ot._sliceProbeAudioIntoTemplates(inst, [69], audio, sr, ccfg, kcfg, dynKey="mf")
    rec, susUnit, tailUnit = res[69]
    assert rec.sustainCqtNorm > 0.1
    assert rec.tailCqtNorm < 1e-2, f"Expected tiny tailCqtNorm on silent tail, got {rec.tailCqtNorm}"
    assert float(np.linalg.norm(tailUnit)) < 0.05, (
        f"Silent tail (1e-7) was amplified to unit-norm {float(np.linalg.norm(tailUnit)):.4f}!"
    )

    # (b) Truncated audio (only 0.5s for 2 pitches = 8s expected) & empty audio must NOT produce NaN
    truncAudio = audio[: int(0.5 * sr)]
    for testAud in (truncAudio, np.zeros(0, dtype=np.float32)):
        resShort = ot._sliceProbeAudioIntoTemplates(inst, [60, 69], testAud, sr, ccfg, kcfg, dynKey="mf")
        for p in (60, 69):
            r, sU, tU = resShort[p]
            scalars = (r.spectralCentroidHz, r.attackRms, r.sustainRms, r.sustainCqtNorm, r.tailCqtNorm, r.tailDecaySec)
            assert all(math.isfinite(v) for v in scalars), f"NaN/Inf in DeTailRecord for pitch {p}: {scalars}"
            assert all(math.isfinite(h) for h in r.harmonicRatios)
            assert np.all(np.isfinite(sU)) and np.all(np.isfinite(tU))


def test_fx32_2_estimate_tail_decay_physics_bass_and_vectorized() -> None:
    """FX32.2 + GHP-28: _estimateTailDecaySec recovers t_10% = tau*ln(10) on mid/27.5 Hz bass & pre-peak swell."""
    import inspect
    import math
    import numpy as np

    sr = 44100
    ln10 = math.log(10.0)
    t = np.arange(int(2.0 * sr), dtype=np.float64) / sr

    for freqHz in (440.0, 27.5):
        sigFast = (0.5 * np.sin(2.0 * np.pi * freqHz * t) * np.exp(-t / 0.30)).astype(np.float32)
        sigSlow = (0.5 * np.sin(2.0 * np.pi * freqHz * t) * np.exp(-t / 1.20)).astype(np.float32)
        t10Fast = ot._estimateTailDecaySec(sigFast, sr)
        t10Slow = ot._estimateTailDecaySec(sigSlow, sr)
        assert abs(t10Fast - 0.30 * ln10) < 0.16, f"freq={freqHz}Hz t_10%(tau=0.30s) misestimated as {t10Fast:.4f}s"
        assert abs(t10Slow - 1.20 * ln10) < 0.45, f"freq={freqHz}Hz t_10%(tau=1.20s) misestimated as {t10Slow:.4f}s"

    swell = np.zeros(int(2.0 * sr), dtype=np.float32)
    nPre = int(0.10 * sr)
    tDec = np.arange(len(swell) - nPre, dtype=np.float64) / sr
    swell[nPre:] = (0.5 * np.sin(2.0 * np.pi * 440.0 * tDec) * np.exp(-tDec / 0.50)).astype(np.float32)
    t10Swell = ot._estimateTailDecaySec(swell, sr)
    assert abs(t10Swell - 0.50 * ln10) < 0.25, f"Pre-peak trigger collapsed t_10% to {t10Swell:.4f}s"

    src = inspect.getsource(ot._estimateTailDecaySec)
    assert "for i in range" not in src, "_estimateTailDecaySec still uses Python frame loop"


def test_fx32_3_cqt_guards_sr_tuning_sync_and_type_annotations() -> None:
    """FX32.3: computeCqtMagnitude rejects stereo 2D & NaN, _sliceProbeAudioIntoTemplates enforces sr==cqtCfg.sampleRate & aligns cqtFreqs with probeTuningBins, wavPath typed as Path."""
    import typing
    import numpy as np
    from pathlib import Path
    from engine.Config import CQTConfig, CalibrationConfig

    ccfg = CQTConfig()
    kcfg = CalibrationConfig()
    inst = _pianoSpecForTemplates()

    # Stereo 2D and NaN fail loud in computeCqtMagnitude
    with pytest.raises(ValueError, match="1D"):
        ot.computeCqtMagnitude(np.zeros((2, 4096), dtype=np.float32), ccfg)
    badNan = np.zeros(4096, dtype=np.float32)
    badNan[10] = np.nan
    with pytest.raises(ValueError, match="NaN|Inf|finite"):
        ot.computeCqtMagnitude(badNan, ccfg)

    # sr != cqtCfg.sampleRate fails loud
    with pytest.raises(ValueError, match="sample"):
        ot._sliceProbeAudioIntoTemplates(inst, [69], np.zeros(44100, dtype=np.float32), 48000, ccfg, kcfg, dynKey="mf")

    # cqtFreqs aligned with probeTuningBins: shifting tuning by +3 bins (+1 semitone at bpo=36) shifts measured centroid of a pure tone
    sr = ccfg.sampleRate
    t = np.arange(int(4.0 * sr), dtype=np.float64) / sr
    fA4 = 440.0
    tone = (0.4 * np.sin(2.0 * np.pi * fA4 * t)).astype(np.float32)
    r0 = ot._sliceProbeAudioIntoTemplates(inst, [69], tone, sr, ccfg, kcfg, dynKey="mf", probeTuningBins=0.0)[69][0]
    rShifted = ot._sliceProbeAudioIntoTemplates(inst, [69], tone, sr, ccfg, kcfg, dynKey="mf", probeTuningBins=1.5)[69][0]
    # Both must measure the SAME physical tone centroid (~440 Hz) because cqtFreqs tracks probeTuningBins!
    assert abs(rShifted.spectralCentroidHz - r0.spectralCentroidHz) < 12.0, (
        f"cqtFreqs not aligned with probeTuningBins: tuning=0 -> {r0.spectralCentroidHz} Hz vs tuning=1.5 -> {rShifted.spectralCentroidHz} Hz"
    )

    # Type annotations on _sliceProbeWavIntoTemplates: wavPath & ffmpegPath are NOT 'object'
    hints = typing.get_type_hints(ot._sliceProbeWavIntoTemplates)
    assert hints["wavPath"] is not object and Path in typing.get_args(hints["wavPath"]) or hints["wavPath"] is Path
    assert hints["ffmpegPath"] is not object and Path in typing.get_args(hints["ffmpegPath"])


def test_rf9_r7_01_melodic_dir_validation_and_cc_under_12() -> None:
    """[RF9/R7-01] midiToStepAlterOctave rejects bool/NaN/Inf/str melodicDir and has McCabe CC <= 12."""
    import ast
    from pathlib import Path

    for badDir in (float("nan"), float("inf"), float("-inf"), True, False, "up", 1.5):
        with pytest.raises(ValueError, match="melodicDir"):
            midiToStepAlterOctave(61, keyFifths=0, keyMode="major", melodicDir=badDir)  # type: ignore[arg-type]

    tree = ast.parse(Path(ot.__file__).read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "midiToStepAlterOctave")
    cc = 1
    for node in ast.walk(fn):
        if isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.IfExp, ast.Assert)):
            cc += 1
        elif isinstance(node, ast.BoolOp):
            cc += len(node.values) - 1
    assert cc <= 12, f"midiToStepAlterOctave CC too high: {cc} > 12"


def test_rf9_r7_02_r7_03_tail_decay_noise_floor_and_nan_guards() -> None:
    """[RF9/R7-02,R7-03] Noise floor -24 dB does not inflate tau +317.5%; tuning=NaN & 2D/NaN tail fail loud."""
    import numpy as np
    from engine.Config import CQTConfig, CalibrationConfig

    sr = 44100
    rng = np.random.default_rng(123)
    t = np.arange(int(2.0 * sr), dtype=np.float64) / sr
    # tau=0.25s -> t_10% = 0.5756s + 6% (-24 dB) broadband noise floor over 2.0s
    sigNoisy = 0.5 * np.sin(2.0 * np.pi * 440.0 * t) * np.exp(-t / 0.25) + 0.021 * rng.standard_normal(len(t))
    t10Est = ot._estimateTailDecaySec(sigNoisy.astype(np.float32), sr)
    assert 0.39 <= t10Est <= 0.78, f"Noise floor biased t_10%(tau=0.25s): got {t10Est:.4f}s"

    # R7-03: tuning=NaN/Inf, probeTuningBins=NaN, and 2D/NaN tailAudio fail loud
    ccfg = CQTConfig()
    for badTuning in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="tuning"):
            ot.computeCqtMagnitude(np.zeros(4096, dtype=np.float32), ccfg, tuning=badTuning)
        with pytest.raises(ValueError, match="probeTuningBins"):
            ot._sliceProbeAudioIntoTemplates(
                _pianoSpecForTemplates(), [60], np.zeros(44100, dtype=np.float32), sr, ccfg, CalibrationConfig(), "mf", probeTuningBins=badTuning
            )

    with pytest.raises(ValueError, match="1D"):
        ot._estimateTailDecaySec(np.zeros((2, 4096), dtype=np.float32), sr)
    badTail = np.zeros(4096, dtype=np.float32)
    badTail[10] = np.nan
    with pytest.raises(ValueError, match="NaN|Inf|finite"):
        ot._estimateTailDecaySec(badTail, sr)


def test_rf9_r7_04_r7_05_truncated_wav_warning_silent_tail_decay_and_channel_merge(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[RF9/R7-04,R7-05] Truncated WAV emits warning, silent tail sets tailDecaySec=0.0, uneven harmonicRatios & tail weighting work."""
    import logging
    import numpy as np
    from engine.Config import CQTConfig, CalibrationConfig
    from engine.Schema import DeTailRecord

    ccfg = CQTConfig()
    kcfg = CalibrationConfig(probeBpm=60.0, noteDurationBeats=2, tailRestBeats=2)
    sr = ccfg.sampleRate
    inst = _pianoSpecForTemplates()

    # R7-04: 1s audio for 3 pitches (expects 12s) emits WARNING; silent tail gets tailDecaySec == 0.0
    t1 = np.arange(sr, dtype=np.float64) / sr
    shortAudio = (0.4 * np.sin(2.0 * np.pi * 440.0 * t1)).astype(np.float32)
    with caplog.at_level(logging.WARNING, logger="engine.calibration.OracleTemplates"):
        res = ot._sliceProbeAudioIntoTemplates(inst, [60, 62, 64], shortAudio, sr, ccfg, kcfg, dynKey="mf")
    assert any("truncated" in rec.message.lower() for rec in caplog.records)
    assert res[64][0].tailCqtNorm == 0.0 and res[64][0].tailDecaySec == 0.0

    # R7-05: _averageChannelRecords guards empty recs & handles uneven harmonicRatios lengths
    with pytest.raises(ValueError, match="empty"):
        ot._averageChannelRecords("piano_rh", 60, "mf", ccfg, [])
    recA = DeTailRecord(
        instrumentId="piano_rh", midiPitch=60, dynamic="mf", sampleRate=sr, nCqtBins=ccfg.nBins,
        spectralCentroidHz=440.0, attackRms=0.2, sustainRms=0.1, sustainCqtNorm=1.0, tailCqtNorm=2.0,
        tailDecaySec=0.4, harmonicRatios=[1.0, 0.5, 0.25],
    )
    recB = recA.model_copy(update={"tailCqtNorm": 0.0, "harmonicRatios": [1.0, 0.2]})
    avg = ot._averageChannelRecords("piano_rh", 60, "mf", ccfg, [recA, recB])
    assert len(avg.harmonicRatios) == 2

    # R7-05: _mergeMultiChannelTemplates weights tail by tailCqtNorm (channel A norm=2.0 dominates silent channel B norm=0.0)
    tailA = np.zeros(ccfg.nBins, dtype=np.float32); tailA[50] = 1.0
    tailB = np.zeros(ccfg.nBins, dtype=np.float32); tailB[120] = 1.0
    susU = np.zeros(ccfg.nBins, dtype=np.float32); susU[50] = 1.0
    merged, _ = ot._mergeMultiChannelTemplates(
        inst, [60], ["chA", "chB"], [{60: (recA, susU, tailA)}, {60: (recB, susU, tailB)}], ccfg, "mf@social_lossy_mix"
    )
    _, _, mergedTail = merged[60]
    assert mergedTail[50] > 0.99 and mergedTail[120] < 1e-6


def test_ghp28_estimate_tail_decay_sec_returns_t10_minus20db_units() -> None:
    """[GHP-28] _estimateTailDecaySec outputs t_10% (-20 dB = tau * ln(10)) consistent with calibration.sqlite."""
    import math
    import numpy as np

    sr = 44100
    t = np.arange(int(2.0 * sr), dtype=np.float64) / sr
    sig = (0.5 * np.sin(2.0 * np.pi * 440.0 * t) * np.exp(-t / 0.30)).astype(np.float32)
    t10Est = ot._estimateTailDecaySec(sig, sr)
    expectedT10 = 0.30 * math.log(10.0)
    assert abs(t10Est - expectedT10) < 0.12, f"Expected t_10% ~{expectedT10:.4f}s, got {t10Est:.4f}s"
