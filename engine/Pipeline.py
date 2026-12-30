"""Public top-level entrypoints for orchestration prior training and audio-to-score recovery."""
from __future__ import annotations

from pathlib import Path

from engine.Config import REFERENCE_SCORES_DIR, EngineConfig, loadPreset
from engine.coupled.CoupledGraphRunner import runCoupled12WaveGraph
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import RecoveryResult


def runTrainPrior(
    cfg: EngineConfig,
    scoresDir: str | Path | None = None,
) -> tuple[int, Path]:
    """Fit empirical Bayesian orchestration prior from .mid/.musicxml files into SQLite."""
    preset = loadPreset(cfg.preset)
    targetDir = Path(scoresDir) if scoresDir is not None else REFERENCE_SCORES_DIR
    if not targetDir.is_dir():
        raise FileNotFoundError(f"Scores directory not found: {targetDir}")
    prior = OrchestrationPrior(presetName=preset.name)
    parsed = prior.fitFromDirectory(targetDir, preset)
    dbPath = Path(cfg.calibration.calibrationDbPath)
    if parsed == 0:
        raise ValueError(
            f"No valid .mid/.musicxml scores parsed from '{targetDir}'; "
            f"refusing to overwrite existing prior at '{dbPath}'."
        )
    prior.saveToSqlite(dbPath)
    return parsed, dbPath


def runRecoveryStage2(
    inputAudio: str | Path,
    outDir: str | Path,
    cfg: EngineConfig,
    exportMscz: bool = True,
    title: str | None = None,
    runId: str | None = None,
) -> RecoveryResult:
    """Execute the clean stateless audio-to-score recovery pipeline."""
    return runCoupled12WaveGraph(
        inputAudio=inputAudio,
        outDir=outDir,
        cfg=cfg,
        exportMscz=exportMscz,
        title=title,
        runId=runId,
    )
