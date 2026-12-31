"""Engine configuration schemas, binary resolvers, and instrumentation preset loader."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from engine.Schema import CamelModel, FrozenCamelModel, InstrumentationPreset, NonEmptyStr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PRESETS_DIR = DATA_DIR / "instrumentation_presets"
REFERENCE_SCORES_DIR = DATA_DIR / "reference_scores"
DEFAULT_CALIBRATION_DB = DATA_DIR / "calibration.sqlite"

CodecProfileName = Literal[
    "none",
    "youtube_opus128",
    "youtube_aac128",
    "tiktok_aac96",
    "repost_mp3_128",
    "social_lossy_mix",
]


def _loadDotenv(envPath: Path, allowedKeys: set[str] | None = None) -> dict[str, str]:
    values: dict[str, str] = {}
    if not envPath.is_file():
        return values
    try:
        text = envPath.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = envPath.read_text(encoding="cp1252", errors="replace")
    for rawLine in text.splitlines():
        line = rawLine.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^export\s+", "", line)
        if "=" not in line:
            continue
        key, rawVal = line.split("=", 1)
        cleanKey = key.strip()
        if not cleanKey or (allowedKeys is not None and cleanKey not in allowedKeys):
            continue
        val = rawVal.strip()
        if val and val[0] in ('"', "'"):
            q = val[0]
            endIdx = val.find(q, 1)
            val = val[1:endIdx] if endIdx > 0 else val[1:]
        else:
            val = re.split(r"\s+#", val, maxsplit=1)[0].rstrip()
        values[cleanKey] = val
    return values


def _loadProjectEnvKeys(allowedKeys: set[str]) -> dict[str, str]:
    merged = _loadDotenv(PROJECT_ROOT / ".env", allowedKeys=allowedKeys)
    merged.update(_loadDotenv(PROJECT_ROOT / ".env.local", allowedKeys=allowedKeys))
    return merged


def _resolveCandidateBinary(candidate: str | Path | None) -> Path | None:
    if not candidate:
        return None
    raw = str(candidate).strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p
    if p.is_dir():
        return None
    if len(p.parts) == 1:
        found = shutil.which(raw)
        if found and Path(found).is_file():
            return Path(found)
    return None


def _resolveExplicitBinary(explicit: str | Path, toolName: str) -> Path:
    resolved = _resolveCandidateBinary(explicit)
    if resolved is None:
        raise FileNotFoundError(f"Explicit {toolName} path is not an existing file: {explicit}")
    return resolved


def resolveMusescorePath(explicit: str | Path | None = None) -> Path:
    if explicit is not None and str(explicit).strip() != "":
        return _resolveExplicitBinary(explicit, "MuseScore 4")
    envVals = _loadProjectEnvKeys({"MUSESCORE4_PATH"})
    for candidateStr in (
        os.environ.get("MUSESCORE4_PATH"),
        envVals.get("MUSESCORE4_PATH"),
        "MuseScore4",
        "MuseScore4.exe",
        "mscore4",
        "mscore",
        r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe",
        r"C:\Program Files (x86)\MuseScore 4\bin\MuseScore4.exe",
        "/Applications/MuseScore 4.app/Contents/MacOS/mscore",
        "/usr/bin/mscore4",
        "/usr/bin/musescore4",
    ):
        resolved = _resolveCandidateBinary(candidateStr)
        if resolved is not None:
            return resolved
    raise FileNotFoundError(
        "MuseScore 4 CLI executable not found. Set MUSESCORE4_PATH in .env or pass --musescore."
    )


def resolveFfmpegPath(explicit: str | Path | None = None) -> Path:
    if explicit is not None and str(explicit).strip() != "":
        return _resolveExplicitBinary(explicit, "FFmpeg")
    envVals = _loadProjectEnvKeys({"FFMPEG_PATH"})
    for candidateStr in (
        os.environ.get("FFMPEG_PATH"),
        envVals.get("FFMPEG_PATH"),
        "ffmpeg",
        "ffmpeg.exe",
    ):
        resolved = _resolveCandidateBinary(candidateStr)
        if resolved is not None:
            return resolved
    raise FileNotFoundError(
        "FFmpeg executable not found on PATH. Set FFMPEG_PATH in .env or install ffmpeg."
    )


def loadPreset(presetNameOrPath: str | Path) -> InstrumentationPreset:
    candidate = Path(presetNameOrPath)
    if candidate.is_file():
        return InstrumentationPreset.model_validate(json.loads(candidate.read_text(encoding="utf-8")))
    presetFile = PRESETS_DIR / f"{presetNameOrPath}.json"
    if not presetFile.is_file():
        available = sorted(p.stem for p in PRESETS_DIR.glob("*.json"))
        raise FileNotFoundError(f"Unknown preset '{presetNameOrPath}'. Available presets: {available}")
    return InstrumentationPreset.model_validate(json.loads(presetFile.read_text(encoding="utf-8")))


class CQTConfig(FrozenCamelModel):
    sampleRate: int = Field(default=44100, gt=0)
    hopLength: int = Field(default=512, gt=0)
    fminMidi: int = Field(default=21, ge=0, le=127)
    fmaxMidi: int = Field(default=108, ge=0, le=127)
    binsPerOctave: int = Field(default=36, ge=12)

    @model_validator(mode="after")
    def _validateCqtBounds(self) -> CQTConfig:
        if self.fminMidi >= self.fmaxMidi:
            raise ValueError(f"fminMidi ({self.fminMidi}) must be < fmaxMidi ({self.fmaxMidi})")
        if self.binsPerOctave % 12 != 0:
            raise ValueError(f"binsPerOctave ({self.binsPerOctave}) must be a multiple of 12")
        fmaxHz = 440.0 * (2.0 ** ((self.fmaxMidi - 69) / 12.0))
        nyquistGuardHz = 0.49 * float(self.sampleRate)
        if fmaxHz >= nyquistGuardHz:
            raise ValueError(f"fmaxMidi={self.fmaxMidi} ({fmaxHz:.2f} Hz) violates Nyquist (< {nyquistGuardHz:.2f} Hz)")
        return self

    @property
    def nBins(self) -> int:
        return (self.fmaxMidi - self.fminMidi + 1) * (self.binsPerOctave // 12)

    @property
    def frameDurationSec(self) -> float:
        return self.hopLength / float(self.sampleRate)


class StructureConfig(CamelModel):
    defaultBpm: float = Field(default=100.0, gt=0.0)
    bpmMin: float = Field(default=48.0, gt=0.0)
    bpmMax: float = Field(default=180.0, gt=0.0)
    neuralBpmMax: float = Field(default=260.0, gt=0.0)

    @model_validator(mode="after")
    def _validateTempoRange(self) -> StructureConfig:
        if self.bpmMin >= self.bpmMax:
            raise ValueError(f"bpmMin ({self.bpmMin}) must be < bpmMax ({self.bpmMax})")
        if not (self.bpmMin <= self.defaultBpm <= self.bpmMax):
            raise ValueError(f"defaultBpm ({self.defaultBpm}) must lie within [{self.bpmMin}, {self.bpmMax}]")
        return self


class CalibrationConfig(CamelModel):
    youtubeCodec: CodecProfileName = "youtube_opus128"
    calibrationDbPath: Path = DEFAULT_CALIBRATION_DB


class SynthesisConfig(CamelModel):
    staccatoRatioMax: float = Field(default=0.50, gt=0.0)
    tenutoRatioMin: float = Field(default=0.72, gt=0.0)
    legatoRatioMin: float = Field(default=0.88, gt=0.0)
    legatoRatioMax: float = Field(default=1.18, gt=0.0)
    accentVelocityMin: int = Field(default=105, ge=1, le=127)

    @model_validator(mode="after")
    def _validateSynthesisBounds(self) -> SynthesisConfig:
        if not (self.staccatoRatioMax < self.tenutoRatioMin < self.legatoRatioMin < self.legatoRatioMax):
            raise ValueError(
                "Articulation ratios must satisfy staccatoRatioMax < tenutoRatioMin < legatoRatioMin < legatoRatioMax"
            )
        return self


class ConductorConfig(CamelModel):
    timeCircleBeats: float = Field(default=4.0, gt=0.0)
    familyPromotionMinRatio: float = Field(default=0.60, gt=0.0, le=1.0)
    hairpinMinNotes: int = Field(default=3, ge=2)
    hairpinMinStepDelta: int = Field(default=2, ge=1)
    dpGridSwitchPenalty: float = Field(default=0.025, ge=0.0)
    enableConductorPass: bool = True
    enableDpQuantizer: bool = True


class ExportConfig(CamelModel):
    divisionsPerQuarter: int = Field(default=24, ge=1)
    gridSubdivision: int = Field(default=4, ge=1)
    minQuantizedBeats: float = Field(default=0.125, gt=0.0)


class EngineConfig(CamelModel):
    preset: NonEmptyStr = "chamber_strings"
    cqt: CQTConfig = Field(default_factory=CQTConfig)
    structure: StructureConfig = Field(default_factory=StructureConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    synthesis: SynthesisConfig = Field(default_factory=SynthesisConfig)
    conductor: ConductorConfig = Field(default_factory=ConductorConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    inferenceDevice: Literal["auto", "cpu", "cuda"] = "auto"
    musescorePath: Path | None = None
    ffmpegPath: Path | None = None
    transkunAdapterPath: Path | None = None
    yourmt3AdapterPath: Path | None = None
    yourmt3AdaptersByPreset: dict[str, Path] = Field(default_factory=dict)

    def resolveYourmt3Adapter(self, presetName: str) -> Path | None:
        key = str(presetName).strip().lower()
        for k, p in self.yourmt3AdaptersByPreset.items():
            if str(k).strip().lower() == key:
                return p
        return self.yourmt3AdapterPath
