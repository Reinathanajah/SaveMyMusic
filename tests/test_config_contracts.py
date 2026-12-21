from __future__ import annotations

import copy
from pathlib import Path

import pytest
from pydantic import ValidationError

import engine.Config as config_mod
from engine.Config import (
    CalibrationConfig,
    ConductorConfig,
    CQTConfig,
    DNAUniverseConfig,
    EngineConfig,
    ExportConfig,
    NMFConfig,
    RopeTreeConfig,
    StructureConfig,
    SynthesisConfig,
    _loadDotenv,
    loadPreset,
    resolveFfmpegPath,
    resolveFfprobePath,
    resolveMusescorePath,
)


def test_fx4_1_fast_note_and_ornament_constants_aligned() -> None:
    """[FX4.1] NMF minNoteDurationSec and Export minQuantizedBeats must not kill ornaments or 1/24 & 1/32 notes."""
    cfg = EngineConfig()
    # Must preserve appoggiaturas (<= 0.080s) and 1/32 notes even at bpmMax=180 (0.0417s).
    assert cfg.nmf.minNoteDurationSec <= cfg.synthesis.appoggiaturaMaxSec
    assert cfg.nmf.minNoteDurationSec <= (60.0 / (cfg.structure.bpmMax * 8.0))
    # Export minQuantizedBeats must preserve 1/32 (0.125 beats) and 1/24 (0.1667 beats) DP grids.
    assert cfg.export.minQuantizedBeats <= 0.125

    # Cross-config invariant: overriding NMF minNoteDurationSec above appoggiaturaMaxSec must fail loud.
    with pytest.raises(ValidationError):
        EngineConfig(
            nmf=NMFConfig(minNoteDurationSec=0.12),
            synthesis=SynthesisConfig(appoggiaturaMaxSec=0.08),
        )


def test_fx4_2_cqt_config_bounds_and_nyquist_guard() -> None:
    """[FX4.2] CQTConfig defaults must remain intact while invalid bounds, non-12 bins, and Nyquist violations fail."""
    defaultCqt = CQTConfig()
    assert defaultCqt.fminMidi == 21
    assert defaultCqt.fmaxMidi == 108
    assert defaultCqt.binsPerOctave == 36
    assert defaultCqt.nBins == 264
    assert not hasattr(config_mod, "RefinerConfig")

    with pytest.raises(ValidationError):
        CQTConfig(fminMidi=60, fmaxMidi=40)
    with pytest.raises(ValidationError):
        CQTConfig(fminMidi=60, fmaxMidi=60)
    with pytest.raises(ValidationError):
        CQTConfig(sampleRate=8000, fmaxMidi=108)  # 4186.01 Hz >= 0.49 * 8000 (3920 Hz)
    with pytest.raises(ValidationError):
        CQTConfig(binsPerOctave=10)
    with pytest.raises(ValidationError):
        CQTConfig(binsPerOctave=30)  # Not a multiple of 12
    with pytest.raises(ValidationError):
        CQTConfig(sampleRate=0)
    with pytest.raises(ValidationError):
        CQTConfig(hopLength=0)


def test_fx4_2_subconfig_boundary_and_relational_validators() -> None:
    """[FX4.2] All sub-configs must reject non-positive bounds and inverted relational thresholds."""
    with pytest.raises(ValidationError):
        CalibrationConfig(pitchStepSemitones=0)
    with pytest.raises(ValidationError):
        CalibrationConfig(probeBpm=0.0)
    with pytest.raises(ValidationError):
        NMFConfig(nIter=0)
    with pytest.raises(ValidationError):
        NMFConfig(minNoteDurationSec=0.0)
    with pytest.raises(ValidationError):
        RopeTreeConfig(barsPerSlice=0)
    with pytest.raises(ValidationError):
        RopeTreeConfig(soloDensityThreshold=0.70, tuttiDensityThreshold=0.30)
    with pytest.raises(ValidationError):
        StructureConfig(bpmMin=180.0, bpmMax=60.0)
    with pytest.raises(ValidationError):
        StructureConfig(bpmMin=60.0, bpmMax=120.0, defaultBpm=150.0)
    with pytest.raises(ValidationError):
        SynthesisConfig(staccatoRatioMax=0.95, legatoRatioMin=0.40)
    with pytest.raises(ValidationError):
        SynthesisConfig(mixerGainMin=2.5, mixerGainMax=0.5)
    with pytest.raises(ValidationError):
        ConductorConfig(hairpinMinNotes=1)
    with pytest.raises(ValidationError):
        DNAUniverseConfig(topKMatches=0)
    with pytest.raises(ValidationError):
        ExportConfig(divisionsPerQuarter=0)


def test_fx4_3_binary_resolvers_file_only_and_fail_loud(tmp_path: Path) -> None:
    """[FX4.3] Binary resolvers and loadPreset must reject directories and never silently ignore invalid explicit paths."""
    fakeDir = tmp_path / "not_a_binary_dir"
    fakeDir.mkdir()
    missingExe = tmp_path / "definitely_missing_tool_xyz.exe"

    # Directories must be rejected as executables.
    with pytest.raises(FileNotFoundError):
        resolveMusescorePath(fakeDir)
    with pytest.raises(FileNotFoundError):
        resolveFfmpegPath(fakeDir)
    with pytest.raises(FileNotFoundError):
        resolveFfprobePath(fakeDir)

    # Nonexistent explicit path must fail loud (NEVER fall back to .env / PATH).
    with pytest.raises(FileNotFoundError):
        resolveMusescorePath(missingExe)
    with pytest.raises(FileNotFoundError):
        resolveFfmpegPath(missingExe)
    with pytest.raises(FileNotFoundError):
        resolveFfprobePath(missingExe)

    # Valid explicit file works; ffprobe sibling must also be a file, not a directory.
    fakeFfmpeg = tmp_path / "ffmpeg.exe"
    fakeFfmpeg.write_bytes(b"stub")
    assert resolveFfmpegPath(fakeFfmpeg) == fakeFfmpeg
    fakeProbeDir = tmp_path / "ffprobe.exe"
    fakeProbeDir.mkdir()
    resolvedProbe = resolveFfprobePath(fakeFfmpeg)
    assert resolvedProbe != fakeProbeDir

    # loadPreset must not try to read a directory with the same name.
    with pytest.raises(FileNotFoundError):
        loadPreset(fakeDir)


def test_fx4_3_load_dotenv_quotes_comments_bom_and_crlf(tmp_path: Path) -> None:
    """[FX4.3] _loadDotenv must handle UTF-8 BOM, CRLF, export prefix, quotes, and inline comments."""
    envFile = tmp_path / ".env.test"
    raw = (
        "\ufeff"
        "FIRST_KEY=hello_world # inline comment\r\n"
        'QUOTED_HASH="C:\\Program Files\\MuseScore 4\\bin\\mscore#4.exe" # trailing comment\r\n'
        "SINGLE_QUOTED='val with # hash and \"quotes\"'\r\n"
        "export EXPORTED_KEY=plain_value\r\n"
        "# FULL_COMMENT=ignored\r\n"
    )
    envFile.write_bytes(raw.encode("utf-8"))

    parsed = _loadDotenv(envFile)
    assert parsed["FIRST_KEY"] == "hello_world"
    assert parsed["QUOTED_HASH"] == r"C:\Program Files\MuseScore 4\bin\mscore#4.exe"
    assert parsed["SINGLE_QUOTED"] == 'val with # hash and "quotes"'
    assert parsed["EXPORTED_KEY"] == "plain_value"
    assert "FULL_COMMENT" not in parsed


def test_fx4_3_codec_sync_between_calibration_and_dna() -> None:
    """[FX4.3] EngineConfig must keep calibration.youtubeCodec and dna.codecProfile synchronized."""
    defaultCfg = EngineConfig()
    assert defaultCfg.calibration.youtubeCodec == defaultCfg.dna.codecProfile

    # Setting only calibration.youtubeCodec must sync dna.codecProfile (no split-brain).
    syncedFromCal = EngineConfig(calibration=CalibrationConfig(youtubeCodec="none"))
    assert syncedFromCal.calibration.youtubeCodec == "none"
    assert syncedFromCal.dna.codecProfile == "none"

    # Setting only dna.codecProfile must sync calibration.youtubeCodec.
    syncedFromDna = EngineConfig(dna=DNAUniverseConfig(codecProfile="youtube_aac128"))
    assert syncedFromDna.calibration.youtubeCodec == "youtube_aac128"
    assert syncedFromDna.dna.codecProfile == "youtube_aac128"

    # Explicit conflicting codecs must fail loud.
    with pytest.raises(ValidationError):
        EngineConfig(
            calibration=CalibrationConfig(youtubeCodec="none"),
            dna=DNAUniverseConfig(codecProfile="youtube_aac128"),
        )


def test_rf2_r1_11_cross_config_reassignment_no_split_brain() -> None:
    """[RF2/R1-11] Reassigning calibration/dna must never leave calibration.youtubeCodec != dna.codecProfile."""
    cfg1 = EngineConfig(calibration=CalibrationConfig(youtubeCodec="none"))
    assert "codecProfile" in cfg1.dna.model_fields_set

    # Reassigning calibration to a default CalibrationConfig() must re-sync from dna ('none'), not split-brain
    cfg1.calibration = CalibrationConfig()
    assert cfg1.calibration.youtubeCodec == "none"
    assert cfg1.dna.codecProfile == "none"

    # Reassigning calibration to an explicit conflicting codec must fail loud & roll back
    with pytest.raises(ValidationError):
        cfg1.calibration = CalibrationConfig(youtubeCodec="youtube_aac128")
    assert cfg1.calibration.youtubeCodec == "none"
    assert cfg1.dna.codecProfile == "none"

    # Symmetric path: initialized via dna, reassigned via default DNAUniverseConfig()
    cfg2 = EngineConfig(dna=DNAUniverseConfig(codecProfile="youtube_aac128"))
    assert "youtubeCodec" in cfg2.calibration.model_fields_set
    cfg2.dna = DNAUniverseConfig()
    assert cfg2.calibration.youtubeCodec == "youtube_aac128"
    assert cfg2.dna.codecProfile == "youtube_aac128"

    # Else-branch safety net: un-tracked drift still fails loud on revalidation
    cfg3 = EngineConfig()
    object.__setattr__(cfg3.dna, "codecProfile", "none")
    with pytest.raises(ValidationError):
        cfg3.preset = "solo_piano"


def test_rf2_r1_12_r1_13_calibration_beats_8_dynamics_and_6_codecs() -> None:
    """[RF2/R1-12,R1-13,R6-13] noteDurationBeats/tailRestBeats in 1..4, probeDynamic 8-level, CodecProfileName 6-profile."""
    for bad in (0, 5, -1):
        with pytest.raises(ValidationError):
            CalibrationConfig(noteDurationBeats=bad)
        with pytest.raises(ValidationError):
            CalibrationConfig(tailRestBeats=bad)
    for ok in (1, 2, 3, 4):
        cal = CalibrationConfig(noteDurationBeats=ok, tailRestBeats=ok)
        assert cal.noteDurationBeats == ok and cal.tailRestBeats == ok

    # R1-12 / akar R6-13: 8-level DynamicLevel (ppp..fff)
    for dyn in ("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"):
        assert CalibrationConfig(probeDynamic=dyn).probeDynamic == dyn
    with pytest.raises(ValidationError):
        CalibrationConfig(probeDynamic="ffff")  # type: ignore[arg-type]

    # R1-13: 6 SSOT codec profiles accepted on both CalibrationConfig and DNAUniverseConfig
    for codec in ("none", "youtube_opus128", "youtube_aac128", "tiktok_aac96", "repost_mp3_128", "social_lossy_mix"):
        cfg = EngineConfig(calibration=CalibrationConfig(youtubeCodec=codec))
        assert cfg.calibration.youtubeCodec == codec and cfg.dna.codecProfile == codec
        assert DNAUniverseConfig(codecProfile=codec).codecProfile == codec


def test_rf2_r1_14_empty_ffprobe_guard_and_non_empty_preset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """[RF2/R1-14] resolveFfprobePath('')/'   ' behaves like None; EngineConfig.preset rejects empty/whitespace."""
    fakeFfmpeg = tmp_path / "ffmpeg.exe"
    fakeFfprobe = tmp_path / "ffprobe.exe"
    fakeFfmpeg.write_bytes(b"stub")
    fakeFfprobe.write_bytes(b"stub")
    monkeypatch.delenv("FFPROBE_PATH", raising=False)
    monkeypatch.setenv("FFMPEG_PATH", str(fakeFfmpeg))

    assert resolveFfprobePath("") == fakeFfprobe
    assert resolveFfprobePath("   ") == fakeFfprobe
    assert resolveFfprobePath(None) == fakeFfprobe

    for badPreset in ("", "   ", "\t"):
        with pytest.raises(ValidationError):
            EngineConfig(preset=badPreset)


def test_rf2_r1_15_dotenv_windows_trailing_backslash_and_export_tab(tmp_path: Path) -> None:
    """[RF2/R1-15] _parseDotenvValue handles Windows double/trailing backslashes & _loadDotenv handles export\\t."""
    envFile = tmp_path / ".env.win"
    raw = (
        'WIN_TRAILING_BS="C:\\Tools\\bin\\"\n'
        'WIN_TRAILING_COMMENT="C:\\Tools\\bin\\" # inline note\n'
        'WIN_DOUBLE_BS="C:\\\\Tools\\\\bin\\\\"\n'
        'ESCAPED_INNER="say \\"hello\\" now" # ok\n'
        "export\tTAB_EXPORT=tab_value\n"
        "export   MULTI_SPACE=space_value\n"
        "export_dir=keep_key_name\n"
    )
    envFile.write_text(raw, encoding="utf-8")

    parsed = _loadDotenv(envFile)
    assert parsed["WIN_TRAILING_BS"] == "C:\\Tools\\bin\\"
    assert parsed["WIN_TRAILING_COMMENT"] == "C:\\Tools\\bin\\"
    assert parsed["WIN_DOUBLE_BS"] == "C:\\Tools\\bin\\"
    assert parsed["ESCAPED_INNER"] == 'say "hello" now'
    assert parsed["TAB_EXPORT"] == "tab_value"
    assert parsed["MULTI_SPACE"] == "space_value"
    assert parsed["export_dir"] == "keep_key_name"


def test_rf2_02_in_place_subconfig_no_split_brain() -> None:
    """[RF2-02] CQTConfig is frozen against in-place drift; calibration.youtubeCodec & dna.codecProfile stay synced on in-place mutation."""
    cfg = EngineConfig()
    with pytest.raises(ValidationError):
        cfg.cqt.sampleRate = 48000  # type: ignore[misc]

    cfg.calibration.youtubeCodec = "tiktok_aac96"
    assert cfg.calibration.youtubeCodec == "tiktok_aac96"
    assert cfg.dna.codecProfile == "tiktok_aac96"

    cfg.dna.codecProfile = "none"
    assert cfg.calibration.youtubeCodec == "none"
    assert cfg.dna.codecProfile == "none"

    # Re-assigned sub-config remains linked to parent EngineConfig
    cfg.calibration = CalibrationConfig(youtubeCodec="none")
    cfg.calibration.youtubeCodec = "repost_mp3_128"
    assert cfg.dna.codecProfile == "repost_mp3_128"


def test_rf2_02_deepcopy_and_detached_subconfig_isolation() -> None:
    """[RF2-02] deepcopy/model_copy(deep=True) rebind sync to copy; detached sub-configs never mutate parent."""
    cfg = EngineConfig()
    for copied in (
        copy.deepcopy(cfg),
        cfg.model_copy(deep=True),
        cfg.model_copy(deep=True, update={"preset": "solo_piano"}),
    ):
        copied.calibration.youtubeCodec = "tiktok_aac96"
        assert copied.dna.codecProfile == "tiktok_aac96"
        assert cfg.calibration.youtubeCodec == "youtube_opus128"
        assert cfg.dna.codecProfile == "youtube_opus128"

        copied.dna.codecProfile = "repost_mp3_128"
        assert copied.calibration.youtubeCodec == "repost_mp3_128"
        assert cfg.calibration.youtubeCodec == "youtube_opus128"

    # Detached standalone deepcopy of a sub-config must not crash or mutate original parent
    calCopy = copy.deepcopy(cfg.calibration)
    calCopy.youtubeCodec = "none"
    assert cfg.dna.codecProfile == "youtube_opus128"

    # Stale detached calibration sub-config must NOT mutate cfg.dna after reassignment
    oldCal = cfg.calibration
    cfg.calibration = CalibrationConfig(youtubeCodec="none")
    assert cfg.dna.codecProfile == "none"
    oldCal.youtubeCodec = "tiktok_aac96"
    assert cfg.dna.codecProfile == "none"

    # Symmetric: stale detached dna sub-config must NOT mutate cfg.calibration after reassignment
    cfg2 = EngineConfig()
    oldDna = cfg2.dna
    cfg2.dna = DNAUniverseConfig(codecProfile="none")
    assert cfg2.calibration.youtubeCodec == "none"
    oldDna.codecProfile = "youtube_aac128"
    assert cfg2.calibration.youtubeCodec == "none"
