"""Tests for Solo Strings presets (violin, viola, contrabass) and YouTube extractor firewall."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from engine.Config import loadPreset
from scripts.FetchYoutubeStrings import (
    _checkBotGate,
    buildDownloadMp4Command,
    buildExtractFlacCommand,
    importLocalStringsMedia,
)


def test_solo_strings_presets_valid_and_contrabass_transposes_octave() -> None:
    vln = loadPreset("solo_violin")
    assert vln.instruments[0].id == "violin"
    assert vln.instruments[0].clefSign == "G"
    assert vln.instruments[0].transposeSemitones == 0
    assert vln.instruments[0].maxPolyphony == 4

    vla = loadPreset("solo_viola")
    assert vla.instruments[0].id == "viola"
    assert vla.instruments[0].clefSign == "C"
    assert vla.instruments[0].clefLine == 3
    assert vla.instruments[0].transposeSemitones == 0

    cb = loadPreset("solo_contrabass")
    assert cb.instruments[0].id == "contrabass"
    assert cb.instruments[0].clefSign == "F"
    assert cb.instruments[0].clefLine == 4
    assert cb.instruments[0].midiMin == 24
    assert cb.instruments[0].transposeSemitones == -12
    assert cb.instruments[0].maxPolyphony == 3


def test_youtube_extractor_commands_and_bot_gate_fail_loud(tmp_path: Path) -> None:
    mp4Cmd = buildDownloadMp4Command(Path("yt-dlp.exe"), Path("C:/ffmpeg/bin/ffmpeg.exe"), "https://youtu.be/abc", tmp_path / "out.%(ext)s")
    assert "--merge-output-format" in mp4Cmd
    assert "mp4" in mp4Cmd

    flacCmd = buildExtractFlacCommand(Path("ffmpeg.exe"), tmp_path / "a.mp4", tmp_path / "a.flac")
    assert "-ar" in flacCmd and "16000" in flacCmd
    assert "-ac" in flacCmd and "1" in flacCmd

    with pytest.raises(RuntimeError, match="without bypass"):
        _checkBotGate("ERROR: Sign in to confirm you're not a bot.")


def test_import_local_strings_media_enforces_holdout_and_writes_16k_flac(tmp_path: Path) -> None:
    srcDir = tmp_path / "src_mp4s"
    srcDir.mkdir()
    sig = (0.2 * np.sin(2.0 * np.pi * 110.0 * np.linspace(0.0, 0.25, 4000, endpoint=False))).astype(np.float32)
    sf.write(str(srcDir / "Bottesini_Elegy_Live.wav"), sig, 16000)
    sf.write(str(srcDir / "Kodaly_Cello_Sonata_Op8.wav"), sig, 16000)

    outRoot = tmp_path / "out_strings"
    rep = importLocalStringsMedia("contrabass", srcDir, outRoot=outRoot)
    assert rep["imported"] == 1
    assert rep["blockedHoldout"] == 1
    flacs = list((outRoot / "contrabass" / "flac_16k").glob("*.flac"))
    assert len(flacs) == 1
    data, sr = sf.read(str(flacs[0]))
    assert sr == 16000 and data.ndim == 1 and len(data) > 1000
