"""Contract tests for lean `engine.Config` sub-configs, dotenv parser, and binary resolvers."""
from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

import engine.Config as config_mod
from engine.Config import (
    PRESETS_DIR,
    CalibrationConfig,
    ConductorConfig,
    CQTConfig,
    EngineConfig,
    ExportConfig,
    StructureConfig,
    SynthesisConfig,
    _loadDotenv,
    loadPreset,
    resolveFfmpegPath,
    resolveMusescorePath,
)


def test_cqt_config_bounds_and_nyquist_guard() -> None:
    defaultCqt = CQTConfig()
    assert defaultCqt.fminMidi == 21 and defaultCqt.fmaxMidi == 108
    assert defaultCqt.binsPerOctave == 36 and defaultCqt.nBins == 264
    assert not hasattr(config_mod, "RefinerConfig")
    assert not hasattr(config_mod, "DNAUniverseConfig")
    assert not hasattr(config_mod, "NMFConfig")
    assert not hasattr(config_mod, "RopeTreeConfig")

    for badKw in (
        {"fminMidi": 60, "fmaxMidi": 40},
        {"fminMidi": 60, "fmaxMidi": 60},
        {"sampleRate": 8000, "fmaxMidi": 108},
        {"binsPerOctave": 10},
        {"binsPerOctave": 30},
        {"sampleRate": 0},
        {"hopLength": 0},
    ):
        with pytest.raises(ValidationError):
            CQTConfig(**badKw)  # type: ignore[arg-type]

    cfg = EngineConfig()
    assert cfg.export.minQuantizedBeats <= 0.125
    with pytest.raises(ValidationError):
        cfg.cqt.sampleRate = 48000  # type: ignore[misc]


def test_subconfig_boundary_and_relational_validators() -> None:
    with pytest.raises(ValidationError):
        StructureConfig(bpmMin=180.0, bpmMax=60.0)
    with pytest.raises(ValidationError):
        StructureConfig(bpmMin=60.0, bpmMax=120.0, defaultBpm=150.0)
    with pytest.raises(ValidationError):
        SynthesisConfig(staccatoRatioMax=0.95, legatoRatioMin=0.40)
    with pytest.raises(ValidationError):
        ConductorConfig(hairpinMinNotes=1)
    with pytest.raises(ValidationError):
        ExportConfig(divisionsPerQuarter=0)


def test_binary_resolvers_file_only_and_fail_loud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fakeDir = tmp_path / "not_a_binary_dir"
    fakeDir.mkdir()
    missingExe = tmp_path / "definitely_missing_tool_xyz.exe"

    for fn in (resolveMusescorePath, resolveFfmpegPath):
        with pytest.raises(FileNotFoundError):
            fn(fakeDir)
        with pytest.raises(FileNotFoundError):
            fn(missingExe)

    fakeFfmpeg = tmp_path / "ffmpeg.exe"
    fakeFfmpeg.write_bytes(b"stub")
    assert resolveFfmpegPath(fakeFfmpeg) == fakeFfmpeg
    monkeypatch.setenv("FFMPEG_PATH", str(fakeFfmpeg))
    assert resolveFfmpegPath(None) == fakeFfmpeg

    with pytest.raises(FileNotFoundError):
        loadPreset(fakeDir)
    for badPreset in ("", "   ", "\t"):
        with pytest.raises(ValidationError):
            EngineConfig(preset=badPreset)


def test_load_dotenv_quotes_comments_bom_and_win_backslash(tmp_path: Path) -> None:
    envFile = tmp_path / ".env.test"
    raw = (
        "\ufeff"
        "FIRST_KEY=hello_world # inline comment\r\n"
        'QUOTED_HASH="C:\\Program Files\\MuseScore 4\\bin\\mscore#4.exe" # trailing comment\r\n'
        "SINGLE_QUOTED='val with # hash and \"quotes\"'\r\n"
        'WIN_TRAILING_BS="C:\\Tools\\bin\\"\r\n'
        "export\tTAB_EXPORT=tab_value\r\n"
        "# FULL_COMMENT=ignored\r\n"
    )
    envFile.write_bytes(raw.encode("utf-8"))
    parsed = _loadDotenv(envFile)
    assert parsed["FIRST_KEY"] == "hello_world"
    assert parsed["QUOTED_HASH"] == r"C:\Program Files\MuseScore 4\bin\mscore#4.exe"
    assert parsed["SINGLE_QUOTED"] == 'val with # hash and "quotes"'
    assert parsed["WIN_TRAILING_BS"] == "C:\\Tools\\bin\\"
    assert parsed["TAB_EXPORT"] == "tab_value"
    assert "FULL_COMMENT" not in parsed


def test_calibration_6_codecs_and_presets_load_cleanly() -> None:
    for codec in ("none", "youtube_opus128", "youtube_aac128", "tiktok_aac96", "repost_mp3_128", "social_lossy_mix"):
        assert CalibrationConfig(youtubeCodec=codec).youtubeCodec == codec

    cello = loadPreset("solo_cello")
    assert len(cello.instruments) == 1 and cello.instruments[0].id == "cello"

    chamber = loadPreset("chamber_strings")
    orchestra = loadPreset("full_orchestra")
    piano = loadPreset("solo_piano")

    assert [i.id for i in chamber.instruments] == ["violin", "viola", "cello", "contrabass"]
    assert len(orchestra.instruments) == 13 and orchestra.byId("timpani").family == "percussion"
    assert [i.id for i in piano.instruments] == ["piano_rh", "piano_lh"]

    presetFiles = sorted(PRESETS_DIR.glob("*.json"))
    assert len(presetFiles) >= 3
    for pFile in presetFiles:
        preset = loadPreset(pFile.stem)
        ids = [inst.id for inst in preset.instruments]
        assert len(ids) == len(set(ids))
        for inst in preset.instruments:
            assert 21 <= inst.midiMin < inst.midiMax <= 108

    with pytest.raises((FileNotFoundError, KeyError, ValueError)):
        loadPreset("nonexistent_preset_xyz")
