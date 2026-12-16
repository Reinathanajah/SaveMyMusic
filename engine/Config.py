from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Literal

from pydantic import Field

from engine.Schema import CamelModel, InstrumentationPreset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PRESETS_DIR = DATA_DIR / "instrumentation_presets"
REFERENCE_SCORES_DIR = DATA_DIR / "reference_scores"
DEFAULT_CALIBRATION_DB = DATA_DIR / "calibration.sqlite"
DEFAULT_DNA_UNIVERSE_DB = DATA_DIR / "dna_universe.smmdna"


def _loadDotenv(envPath: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not envPath.exists():
        return values
    for rawLine in envPath.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = rawLine.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def resolveMusescorePath(explicit: str | Path | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p

    envVals = _loadDotenv(PROJECT_ROOT / ".env")
    for candidateStr in (
        os.environ.get("MUSESCORE4_PATH"),
        envVals.get("MUSESCORE4_PATH"),
        shutil.which("MuseScore4"),
        shutil.which("MuseScore4.exe"),
        shutil.which("mscore4"),
        shutil.which("mscore"),
        r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe",
        r"C:\Program Files (x86)\MuseScore 4\bin\MuseScore4.exe",
        "/Applications/MuseScore 4.app/Contents/MacOS/mscore",
        "/usr/bin/mscore4",
        "/usr/bin/musescore4",
    ):
        if candidateStr:
            p = Path(candidateStr)
            if p.exists():
                return p

    raise FileNotFoundError(
        "MuseScore 4 CLI executable not found. Set MUSESCORE4_PATH in .env or pass --musescore."
    )


def resolveFfmpegPath(explicit: str | Path | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p

    envVals = _loadDotenv(PROJECT_ROOT / ".env")
    for candidateStr in (
        os.environ.get("FFMPEG_PATH"),
        envVals.get("FFMPEG_PATH"),
        shutil.which("ffmpeg"),
        shutil.which("ffmpeg.exe"),
    ):
        if candidateStr:
            resolved = shutil.which(candidateStr) if not Path(candidateStr).exists() else candidateStr
            if resolved and Path(resolved).exists():
                return Path(resolved)

    raise FileNotFoundError(
        "FFmpeg executable not found on PATH. Set FFMPEG_PATH in .env or install ffmpeg."
    )


def resolveFfprobePath(ffmpegPath: Path | None = None) -> Path | None:
    if ffmpegPath is not None:
        sibling = ffmpegPath.with_name(
            "ffprobe.exe" if ffmpegPath.suffix.lower() == ".exe" else "ffprobe"
        )
        if sibling.exists():
            return sibling
    found = shutil.which("ffprobe") or shutil.which("ffprobe.exe")
    return Path(found) if found else None


def loadPreset(presetNameOrPath: str | Path) -> InstrumentationPreset:
    candidate = Path(presetNameOrPath)
    if candidate.exists():
        raw = json.loads(candidate.read_text(encoding="utf-8"))
        return InstrumentationPreset.model_validate(raw)

    presetFile = PRESETS_DIR / f"{presetNameOrPath}.json"
    if not presetFile.exists():
        available = sorted(p.stem for p in PRESETS_DIR.glob("*.json"))
        raise FileNotFoundError(
            f"Unknown preset '{presetNameOrPath}'. Available presets: {available}"
        )
    raw = json.loads(presetFile.read_text(encoding="utf-8"))
    return InstrumentationPreset.model_validate(raw)


class CQTConfig(CamelModel):
    sampleRate: int = 44100
    hopLength: int = 512
    fminMidi: int = 21  # A0 (27.50 Hz, full 88-key piano A0..C8)
    fmaxMidi: int = 108  # C8 (4186.01 Hz)
    binsPerOctave: int = 36  # 3 bins per semitone (33.3 cent resolution)

    @property
    def nBins(self) -> int:
        spanSemitones = max(12, self.fmaxMidi - self.fminMidi + 1)
        return int(round(spanSemitones * (self.binsPerOctave / 12.0)))

    @property
    def frameDurationSec(self) -> float:
        return self.hopLength / float(self.sampleRate)


class StructureConfig(CamelModel):
    silenceMinDurationSec: float = 1.5
    silenceThresholdDbfs: float = -50.0
    minSegmentDurationSec: float = 1.0
    defaultBpm: float = 100.0
    bpmMin: float = 48.0
    bpmMax: float = 180.0
    windowOverlapHopBeats: int = 1


class CalibrationConfig(CamelModel):
    probeBpm: float = 60.0  # 1 beat = 1.0 s for crystal-clear slicing
    noteDurationBeats: int = 2  # 2.0 s sounding note
    tailRestBeats: int = 2  # 2.0 s release / de-tail decay window
    pitchStepSemitones: int = 1  # 1 = full chromatic calibration; >1 interpolates
    probeDynamic: Literal["pp", "p", "mp", "mf", "f", "ff"] = "mf"
    youtubeCodec: Literal["none", "youtube_opus128", "youtube_aac128", "social_lossy_mix"] = "youtube_opus128"
    calibrationDbPath: Path = DEFAULT_CALIBRATION_DB


class NMFConfig(CamelModel):
    nIter: int = 80
    sparsityL1: float = 0.05
    noiseBasisCols: int = 2
    activationRelThreshold: float = 0.28
    activationAbsFloor: float = 0.015
    instrumentActivityRatio: float = 0.09
    minNoteDurationSec: float = 0.10
    mergeGapSec: float = 0.08
    maxPolyphonyPerInstrument: int = 2
    enableLowRegisterAnchor: bool = True
    enableTopDownPeeling: bool = True
    seedMidiBoost: float = 2.0


class RopeTreeConfig(CamelModel):
    barsPerSlice: int = 2  # 2-4 bar breadth slices
    soloDensityThreshold: float = 0.25  # <= contracts depth to 1
    tuttiDensityThreshold: float = 0.55  # >= expands depth to 3 (family + high-res + beam)
    residualDirtyThreshold: float = 0.30  # CQT residual above which slice stays dirty
    maxLoopIterations: int = 3
    minResidualImprovement: float = 0.015
    beamWidth: int = 4
    priorWeight: float = 0.15


class SynthesisConfig(CamelModel):
    mixerRidgeLambda: float = 0.08
    mixerGainMin: float = 0.25
    mixerGainMax: float = 2.50
    mixerBypassTolerance: float = 0.12  # Bypass mixer overrides if dynamics alone match within 12%
    staccatoRatioMax: float = 0.50
    legatoRatioMin: float = 0.88
    legatoRatioMax: float = 1.18
    tenutoRatioMin: float = 0.72
    appoggiaturaMaxSec: float = 0.080
    accentVelocityMin: int = 105
    renderDirtySlices: bool = True


class ConductorConfig(CamelModel):
    timeCircleBeats: float = 4.0  # Horizontal sweep radius (in beats) for hairpins & tempo curves
    familyPromotionMinRatio: float = 0.60  # Promote outlier within same family if >=60% peers agree
    hairpinMinNotes: int = 3  # Min consecutive notes forming monotonic dynamic slope
    hairpinMinStepDelta: int = 2  # Min dynamic rank delta (e.g. p -> mf or mp -> f)
    tempoCurveMinSlope: float = 0.14  # Relative beat-duration slope threshold for rit./accel.
    dpGridSwitchPenalty: float = 0.025  # Penalize rapid switching between 1/16, 1/12, 1/32 grids
    enableConductorPass: bool = True
    enableDpQuantizer: bool = True


class RefinerConfig(CamelModel):
    enabled: bool = False
    provider: Literal["auto", "deepseek", "openai", "gemini", "anthropic", "generic", "none"] = "auto"
    model: str | None = None
    baseUrl: str | None = None
    timeoutSec: float = 120.0
    maxFlaggedBars: int = 8
    temperature: float = 0.15


class DNAUniverseConfig(CamelModel):
    universeDbPath: Path = DEFAULT_DNA_UNIVERSE_DB
    codecProfile: Literal["none", "youtube_opus128", "youtube_aac128", "social_lossy_mix"] = "youtube_opus128"
    piecesPerStyle: int = 4
    barsPerPiece: int = 16
    autoFetchExternal: bool = True
    downloadLiveAudio: bool = True
    enableDnaBridge: bool = True
    vebCandidateRadius: int = 24
    topKMatches: int = 8


class ExportConfig(CamelModel):
    divisionsPerQuarter: int = 24  # Exact integer arithmetic for 1/4, 1/8, 1/12, 1/16, 1/32
    gridSubdivision: int = 4  # 4 = 16th-note grid per quarter note
    minQuantizedBeats: float = 0.25
    enableDualUrtextOutput: bool = True  # Dual-output <PascalStem>Recovered + <PascalStem>Urtext + UrtextDiff.json
    enableRedNoteImputation: bool = True  # WP-E2 Track-B advisory red-note (#CC0000) imputation
    redNotePlayback: Literal["off", "on"] = "off"  # Default "off" injects <play>0</play> on red notes in Track B .mscz
    applyMusescoreMixerAdapter: bool = False  # LOCKED OFF until S1-S10 dry baseline passes Layer 2 Unlock Gate
    acousticStageBaseline: Literal["berlin_philharmonie", "live_matched"] = "berlin_philharmonie"
    externalVst3PluginPath: Path | None = None  # Optional separate-layer VST3 FX hook


class EngineConfig(CamelModel):
    preset: str = "chamber_strings"
    cqt: CQTConfig = Field(default_factory=CQTConfig)
    structure: StructureConfig = Field(default_factory=StructureConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    nmf: NMFConfig = Field(default_factory=NMFConfig)
    ropetree: RopeTreeConfig = Field(default_factory=RopeTreeConfig)
    synthesis: SynthesisConfig = Field(default_factory=SynthesisConfig)
    conductor: ConductorConfig = Field(default_factory=ConductorConfig)
    refiner: RefinerConfig = Field(default_factory=RefinerConfig)
    dna: DNAUniverseConfig = Field(default_factory=DNAUniverseConfig)
    export: ExportConfig = Field(
        default_factory=lambda: ExportConfig(divisionsPerQuarter=24, gridSubdivision=4)
    )
    musescorePath: Path | None = None
    ffmpegPath: Path | None = None
    transkunAdapterPath: Path | None = None
