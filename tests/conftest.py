from __future__ import annotations

import contextlib
import shutil
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests._audio_helpers import SR, SR_OPUS, synthesizeHarmonicTone

if TYPE_CHECKING:
    from engine.calibration.DeTailStore import DeTailStore
    from engine.Schema import InstrumentationPreset


def makeDuetPreset() -> InstrumentationPreset:
    """Compact 2-instrument Violin + Cello preset derived from SSOT chamber_strings.json."""
    from engine.Config import loadPreset
    from engine.Schema import InstrumentationPreset

    chamber = loadPreset("chamber_strings")
    duetInsts = [inst.model_copy() for inst in chamber.instruments if inst.id in ("violin", "cello")]
    return InstrumentationPreset(
        name="duet_violin_cello",
        description="Two-instrument chamber strings duet (Violin + Cello) derived from chamber_strings SSOT.",
        instruments=duetInsts,
    )


@pytest.fixture(scope="session")
def musescore_bin() -> Path:
    from engine.Config import resolveMusescorePath

    return resolveMusescorePath()


@pytest.fixture(scope="session")
def ffmpeg_bin() -> Path:
    from engine.Config import resolveFfmpegPath

    return resolveFfmpegPath()


@pytest.fixture(scope="session")
def duet_preset() -> InstrumentationPreset:
    return makeDuetPreset()


@pytest.fixture(scope="session")
def _calibrated_duet_db_template(
    tmp_path_factory: pytest.TempPathFactory,
    duet_preset: InstrumentationPreset,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> Path:
    """Session-cached MuseScore 4 calibration SQLite template (copied per-test for full isolation)."""
    from engine.calibration.DeTailStore import DeTailStore
    from engine.calibration.MuseScoreOracle import calibratePreset
    from engine.Config import CQTConfig, CalibrationConfig

    dbDir = tmp_path_factory.mktemp("smm_cal_db_template")
    dbPath = dbDir / "duet_calibration.sqlite"
    store = DeTailStore(dbPath)
    calCfg = CalibrationConfig(
        probeBpm=60.0,
        noteDurationBeats=2,
        tailRestBeats=2,
        pitchStepSemitones=3,
        probeDynamic="mf",
        youtubeCodec="none",
        calibrationDbPath=dbPath,
    )
    count = calibratePreset(
        preset=duet_preset,
        store=store,
        cqtCfg=CQTConfig(),
        calCfg=calCfg,
        musescorePath=musescore_bin,
        ffmpegPath=ffmpeg_bin,
    )
    expectedCount = sum(inst.midiMax - inst.midiMin + 1 for inst in duet_preset.instruments)
    assert count == expectedCount, f"Calibrated {count} templates, expected {expectedCount}"
    with contextlib.closing(sqlite3.connect(dbPath)) as conn:
        with conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    return dbPath


@pytest.fixture(scope="function")
def calibrated_duet_store(
    tmp_path: Path,
    _calibrated_duet_db_template: Path,
) -> tuple[DeTailStore, Path]:
    """Per-test isolated copy of the calibrated Violin + Cello DeTailStore (zero cross-test mutation)."""
    from engine.calibration.DeTailStore import DeTailStore

    localDb = tmp_path / "duet_calibration.sqlite"
    shutil.copy2(_calibrated_duet_db_template, localDb)
    return DeTailStore(localDb), localDb


__all__ = [
    "SR",
    "SR_OPUS",
    "makeDuetPreset",
    "synthesizeHarmonicTone",
]
