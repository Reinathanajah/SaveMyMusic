from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import calibratePreset
from engine.Config import CQTConfig, CalibrationConfig, resolveFfmpegPath, resolveMusescorePath
from engine.Schema import InstrumentSpec, InstrumentationPreset


SR = 44100


def synthesizeHarmonicTone(
    midiPitch: int,
    durationSec: float,
    sr: int = SR,
    amplitude: float = 0.25,
    harmonics: tuple[float, ...] = (1.0, 0.55, 0.30, 0.18, 0.10),
    phases: tuple[float, ...] | None = None,
    attackSec: float = 0.02,
    releaseSec: float = 0.04,
) -> np.ndarray:
    """Synthesize a clean multi-harmonic pitched tone with deterministic phase control."""
    n = max(1, int(round(durationSec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((midiPitch - 69) / 12.0))
    sig = np.zeros(n, dtype=np.float64)
    for idx, amp in enumerate(harmonics, start=1):
        if f0 * idx >= 0.45 * sr:
            break
        phi = phases[idx - 1] if phases and idx - 1 < len(phases) else 0.0
        sig += amp * np.sin(2.0 * math.pi * f0 * idx * t + phi)
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-12:
        sig = (sig / peak) * amplitude

    # Smooth attack/release envelope
    env = np.ones(n, dtype=np.float64)
    atkN = min(n // 2, int(round(attackSec * sr)))
    relN = min(n // 2, int(round(releaseSec * sr)))
    if atkN > 1:
        env[:atkN] = np.linspace(0.0, 1.0, atkN)
    if relN > 1:
        env[-relN:] = np.linspace(1.0, 0.0, relN)
    return (sig * env).astype(np.float32)


def makeDuetPreset() -> InstrumentationPreset:
    """Compact 2-instrument Violin + Cello preset for fast real MuseScore 4 tests."""
    return InstrumentationPreset(
        name="duet_violin_cello",
        description="Two-instrument chamber strings duet (Violin + Cello) for Stage 1 verification.",
        instruments=[
            InstrumentSpec(
                id="violin",
                name="Violin",
                abbreviation="Vln.",
                family="strings",
                musicxmlSound="strings.violin",
                midiProgram=41,
                clefSign="G",
                clefLine=2,
                midiMin=55,
                midiMax=88,
            ),
            InstrumentSpec(
                id="cello",
                name="Violoncello",
                abbreviation="Vc.",
                family="strings",
                musicxmlSound="strings.cello",
                midiProgram=43,
                clefSign="F",
                clefLine=4,
                midiMin=36,
                midiMax=67,
            ),
        ],
    )


@pytest.fixture(scope="session")
def musescore_bin() -> Path:
    return resolveMusescorePath()


@pytest.fixture(scope="session")
def ffmpeg_bin() -> Path:
    return resolveFfmpegPath()


@pytest.fixture(scope="session")
def duet_preset() -> InstrumentationPreset:
    return makeDuetPreset()


@pytest.fixture(scope="session")
def calibrated_duet_store(
    tmp_path_factory: pytest.TempPathFactory,
    duet_preset: InstrumentationPreset,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> tuple[DeTailStore, Path]:
    """
    Real session-scoped MuseScore 4 `-j` batch calibration for Violin + Cello.
    Uses pitch_step_semitones=3 (with exact CQT shift interpolation for intermediate semitones)
    so full playable ranges are calibrated empirically in ~15 seconds.
    """
    dbDir = tmp_path_factory.mktemp("smm_cal_db")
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
    assert count == (88 - 55 + 1) + (67 - 36 + 1)
    return store, dbPath
