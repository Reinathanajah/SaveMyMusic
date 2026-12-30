"""Contract tests for lean `engine.Pipeline` (`runCalibration`, `runTrainPrior`, `runRecoveryStage2`)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import engine.Pipeline as pipe_mod
from engine.Config import CalibrationConfig, EngineConfig


def test_train_prior_refuses_empty_or_missing_dir_without_overwriting_sqlite(tmp_path: Path) -> None:
    dbPath = tmp_path / "prior.sqlite"
    with sqlite3.connect(str(dbPath)) as conn:
        conn.execute("CREATE TABLE orchestration_prior (id INTEGER PRIMARY KEY, sentinel TEXT)")
        conn.execute("INSERT INTO orchestration_prior (id, sentinel) VALUES (1, 'keep_me')")
        conn.commit()

    emptyDir = tmp_path / "empty_scores"
    emptyDir.mkdir()
    cfg = EngineConfig(preset="solo_piano", calibration=CalibrationConfig(calibrationDbPath=dbPath))

    with pytest.raises(ValueError):
        pipe_mod.runTrainPrior(cfg, scoresDir=emptyDir)
    with pytest.raises(FileNotFoundError):
        pipe_mod.runTrainPrior(cfg, scoresDir=tmp_path / "no_such_dir")

    with sqlite3.connect(str(dbPath)) as conn:
        assert conn.execute("SELECT sentinel FROM orchestration_prior WHERE id = 1").fetchone() == ("keep_me",)


def test_stage2_validates_missing_input_before_mkdir(tmp_path: Path) -> None:
    outDir = tmp_path / "should_not_be_created"
    cfg = EngineConfig(preset="solo_piano")
    with pytest.raises(FileNotFoundError):
        pipe_mod.runRecoveryStage2(
            inputAudio=tmp_path / "missing.wav", outDir=outDir, cfg=cfg,
            exportMscz=False,
        )
    assert not outDir.exists()
