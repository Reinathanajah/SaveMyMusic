from __future__ import annotations

import json
import os
import re
import shutil
import weakref
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, PrivateAttr, model_validator

from engine.Schema import CamelModel, DynamicLevel, FrozenCamelModel, InstrumentationPreset, NonEmptyStr


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PRESETS_DIR = DATA_DIR / "instrumentation_presets"
REFERENCE_SCORES_DIR = DATA_DIR / "reference_scores"
DEFAULT_CALIBRATION_DB = DATA_DIR / "calibration.sqlite"
DEFAULT_DNA_UNIVERSE_DB = DATA_DIR / "dna_universe.smmdna"

CodecProfileName = Literal[
    "none",
    "youtube_opus128",
    "youtube_aac128",
    "tiktok_aac96",
    "repost_mp3_128",
    "social_lossy_mix",
]


def _parseDotenvValue(rawVal: str) -> str:
    val = rawVal.strip()
    if not val or val.startswith("#"):
        return ""
    if val[0] not in ('"', "'"):
        return re.split(r"\s+#", val, maxsplit=1)[0].rstrip()
    quote = val[0]
    out: list[str] = []
    i = 1
    while i < len(val):
        ch = val[i]
        if quote == '"' and ch == "\\" and i + 1 < len(val):
            nxt = val[i + 1]
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
            rest = val[i + 2 :].lstrip()
            if nxt == '"' and rest and not rest.startswith("#"):
                out.append('"')
                i += 2
                continue
        if ch == quote:
            return "".join(out)
        out.append(ch)
        i += 1
    return val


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
        mExport = re.match(r"^export\s+", line)
        if mExport and "=" in line[mExport.end() :]:
            line = line[mExport.end() :]
        if "=" not in line:
            continue
        key, rawVal = line.split("=", 1)
        cleanKey = key.strip()
        if not cleanKey or (allowedKeys is not None and cleanKey not in allowedKeys):
            continue
        values[cleanKey] = _parseDotenvValue(rawVal)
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


def resolveFfprobePath(ffmpegPath: str | Path | None = None) -> Path | None:
    hasExplicit = ffmpegPath is not None and str(ffmpegPath).strip() != ""
    if hasExplicit:
        ffp = _resolveExplicitBinary(ffmpegPath, "FFmpeg")  # type: ignore[arg-type]
        sibling = ffp.with_name("ffprobe.exe" if ffp.suffix.lower() == ".exe" else "ffprobe")
        if sibling.is_file():
            return sibling

    envVals = _loadProjectEnvKeys({"FFPROBE_PATH", "FFMPEG_PATH"})
    for candidateStr in (os.environ.get("FFPROBE_PATH"), envVals.get("FFPROBE_PATH")):
        resolved = _resolveCandidateBinary(candidateStr)
        if resolved is not None:
            return resolved

    if not hasExplicit:
        envFfmpeg = _resolveCandidateBinary(
            os.environ.get("FFMPEG_PATH") or envVals.get("FFMPEG_PATH")
        )
        if envFfmpeg is not None:
            sibling = envFfmpeg.with_name(
                "ffprobe.exe" if envFfmpeg.suffix.lower() == ".exe" else "ffprobe"
            )
            if sibling.is_file():
                return sibling

    return _resolveCandidateBinary("ffprobe") or _resolveCandidateBinary("ffprobe.exe")


def loadPreset(presetNameOrPath: str | Path) -> InstrumentationPreset:
    candidate = Path(presetNameOrPath)
    if candidate.is_file():
        raw = json.loads(candidate.read_text(encoding="utf-8"))
        return InstrumentationPreset.model_validate(raw)

    presetFile = PRESETS_DIR / f"{presetNameOrPath}.json"
    if not presetFile.is_file():
        available = sorted(p.stem for p in PRESETS_DIR.glob("*.json"))
        raise FileNotFoundError(
            f"Unknown preset '{presetNameOrPath}'. Available presets: {available}"
        )
    raw = json.loads(presetFile.read_text(encoding="utf-8"))
    return InstrumentationPreset.model_validate(raw)


class CQTConfig(FrozenCamelModel):
    sampleRate: int = Field(default=44100, gt=0)
    hopLength: int = Field(default=512, gt=0)
    fminMidi: int = Field(default=21, ge=0, le=127)  # A0 (27.50 Hz, full 88-key piano A0..C8)
    fmaxMidi: int = Field(default=108, ge=0, le=127)  # C8 (4186.01 Hz)
    binsPerOctave: int = Field(default=36, ge=12)  # 3 bins per semitone (33.3 cent resolution)

    @model_validator(mode="after")
    def _validateCqtBounds(self) -> CQTConfig:
        if self.fminMidi >= self.fmaxMidi:
            raise ValueError(
                f"fminMidi ({self.fminMidi}) must be strictly less than fmaxMidi ({self.fmaxMidi})"
            )
        if self.binsPerOctave % 12 != 0:
            raise ValueError(
                f"binsPerOctave ({self.binsPerOctave}) must be a positive multiple of 12"
            )
        fmaxHz = 440.0 * (2.0 ** ((self.fmaxMidi - 69) / 12.0))
        nyquistGuardHz = 0.49 * float(self.sampleRate)
        if fmaxHz >= nyquistGuardHz:
            raise ValueError(
                f"fmaxMidi={self.fmaxMidi} ({fmaxHz:.2f} Hz) violates Nyquist guard "
                f"(< {nyquistGuardHz:.2f} Hz at sampleRate={self.sampleRate})"
            )
        return self

    @property
    def nBins(self) -> int:
        spanSemitones = self.fmaxMidi - self.fminMidi + 1
        return spanSemitones * (self.binsPerOctave // 12)

    @property
    def frameDurationSec(self) -> float:
        return self.hopLength / float(self.sampleRate)


class StructureConfig(CamelModel):
    silenceMinDurationSec: float = Field(default=1.5, gt=0.0)
    silenceThresholdDbfs: float = Field(default=-50.0, le=0.0)
    minSegmentDurationSec: float = Field(default=1.0, gt=0.0)
    defaultBpm: float = Field(default=100.0, gt=0.0)
    bpmMin: float = Field(default=48.0, gt=0.0)
    bpmMax: float = Field(default=180.0, gt=0.0)
    neuralBpmMax: float = Field(default=260.0, gt=0.0)
    windowOverlapHopBeats: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validateTempoRange(self) -> StructureConfig:
        if self.bpmMin >= self.bpmMax:
            raise ValueError(f"bpmMin ({self.bpmMin}) must be strictly less than bpmMax ({self.bpmMax})")
        if not (self.bpmMin <= self.defaultBpm <= self.bpmMax):
            raise ValueError(
                f"defaultBpm ({self.defaultBpm}) must lie within [{self.bpmMin}, {self.bpmMax}]"
            )
        return self


class _OwnerRef:
    """Non-propagating weakref carrier so deepcopy/model_copy never aliases the original parent."""

    __slots__ = ("ref",)

    def __init__(self, owner: EngineConfig) -> None:
        self.ref = weakref.ref(owner)

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> None:
        return None


class CalibrationConfig(CamelModel):
    probeBpm: float = Field(default=60.0, gt=0.0)  # 1 beat = 1.0 s for crystal-clear slicing
    noteDurationBeats: int = Field(default=2, ge=1, le=4)  # 1..4 beats (MuseScoreOracle invariant)
    tailRestBeats: int = Field(default=2, ge=1, le=4)  # 1..4 beats release / de-tail decay window
    pitchStepSemitones: int = Field(default=1, ge=1, le=24)  # 1 = full chromatic calibration; >1 interpolates
    probeDynamic: DynamicLevel = "mf"
    youtubeCodec: CodecProfileName = "youtube_opus128"
    calibrationDbPath: Path = DEFAULT_CALIBRATION_DB
    _ownerRef: _OwnerRef | None = PrivateAttr(default=None)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "youtubeCodec" and self._ownerRef is not None:
            owner = self._ownerRef.ref()
            if owner is not None and owner.calibration is self:
                object.__setattr__(owner.dna, "codecProfile", self.youtubeCodec)
                owner.dna.model_fields_set.add("codecProfile")


class NMFConfig(CamelModel):
    nIter: int = Field(default=80, ge=1)
    sparsityL1: float = Field(default=0.05, ge=0.0)
    noiseBasisCols: int = Field(default=2, ge=0)
    activationRelThreshold: float = Field(default=0.28, gt=0.0, le=1.0)
    activationAbsFloor: float = Field(default=0.015, ge=0.0)
    instrumentActivityRatio: float = Field(default=0.09, ge=0.0, le=1.0)
    minNoteDurationSec: float = Field(default=0.04, gt=0.0)
    mergeGapSec: float = Field(default=0.08, ge=0.0)
    maxPolyphonyPerInstrument: int = Field(default=2, ge=1)
    enableLowRegisterAnchor: bool = True
    enableTopDownPeeling: bool = True
    seedMidiBoost: float = Field(default=2.0, ge=0.0)


class RopeTreeConfig(CamelModel):
    barsPerSlice: int = Field(default=2, ge=1)  # 2-4 bar breadth slices
    soloDensityThreshold: float = Field(default=0.25, ge=0.0, le=1.0)  # <= contracts depth to 1
    tuttiDensityThreshold: float = Field(default=0.55, ge=0.0, le=1.0)  # >= expands depth to 3
    residualDirtyThreshold: float = Field(default=0.30, ge=0.0, le=1.0)  # CQT residual above which slice stays dirty
    maxLoopIterations: int = Field(default=3, ge=1)
    minResidualImprovement: float = Field(default=0.015, ge=0.0)
    beamWidth: int = Field(default=4, ge=1)
    priorWeight: float = Field(default=0.15, ge=0.0)

    @model_validator(mode="after")
    def _validateDensityThresholds(self) -> RopeTreeConfig:
        if self.soloDensityThreshold >= self.tuttiDensityThreshold:
            raise ValueError(
                f"soloDensityThreshold ({self.soloDensityThreshold}) must be strictly less than "
                f"tuttiDensityThreshold ({self.tuttiDensityThreshold})"
            )
        return self


class SynthesisConfig(CamelModel):
    mixerRidgeLambda: float = Field(default=0.08, ge=0.0)
    mixerGainMin: float = Field(default=0.25, gt=0.0)
    mixerGainMax: float = Field(default=2.50, gt=0.0)
    mixerBypassTolerance: float = Field(default=0.12, ge=0.0)  # Bypass mixer overrides if dynamics match within 12%
    staccatoRatioMax: float = Field(default=0.50, gt=0.0)
    legatoRatioMin: float = Field(default=0.88, gt=0.0)
    legatoRatioMax: float = Field(default=1.18, gt=0.0)
    tenutoRatioMin: float = Field(default=0.72, gt=0.0)
    appoggiaturaMaxSec: float = Field(default=0.080, gt=0.0)
    accentVelocityMin: int = Field(default=105, ge=1, le=127)
    renderDirtySlices: bool = True

    @model_validator(mode="after")
    def _validateSynthesisBounds(self) -> SynthesisConfig:
        if self.mixerGainMin >= self.mixerGainMax:
            raise ValueError(
                f"mixerGainMin ({self.mixerGainMin}) must be strictly less than mixerGainMax ({self.mixerGainMax})"
            )
        if not (self.staccatoRatioMax < self.tenutoRatioMin < self.legatoRatioMin < self.legatoRatioMax):
            raise ValueError(
                "Articulation ratios must satisfy staccatoRatioMax < tenutoRatioMin < legatoRatioMin < legatoRatioMax"
            )
        return self


class ConductorConfig(CamelModel):
    timeCircleBeats: float = Field(default=4.0, gt=0.0)  # Horizontal sweep radius (in beats) for hairpins & tempo
    familyPromotionMinRatio: float = Field(default=0.60, gt=0.0, le=1.0)
    hairpinMinNotes: int = Field(default=3, ge=2)  # Min consecutive notes forming monotonic dynamic slope
    hairpinMinStepDelta: int = Field(default=2, ge=1)  # Min dynamic rank delta (e.g. p -> mf or mp -> f)
    tempoCurveMinSlope: float = Field(default=0.14, gt=0.0)  # Relative beat-duration slope threshold
    dpGridSwitchPenalty: float = Field(default=0.025, ge=0.0)  # Penalize rapid grid switching
    enableConductorPass: bool = True
    enableDpQuantizer: bool = True


class DNAUniverseConfig(CamelModel):
    universeDbPath: Path = DEFAULT_DNA_UNIVERSE_DB
    codecProfile: CodecProfileName = "youtube_opus128"
    piecesPerStyle: int = Field(default=4, ge=1)
    barsPerPiece: int = Field(default=16, ge=1)
    autoFetchExternal: bool = True
    downloadLiveAudio: bool = True
    enableDnaBridge: bool = True
    allowedStyles: list[str] | None = None
    vebCandidateRadius: int = Field(default=24, ge=1)
    topKMatches: int = Field(default=8, ge=1)
    _ownerRef: _OwnerRef | None = PrivateAttr(default=None)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "codecProfile" and self._ownerRef is not None:
            owner = self._ownerRef.ref()
            if owner is not None and owner.dna is self:
                object.__setattr__(owner.calibration, "youtubeCodec", self.codecProfile)
                owner.calibration.model_fields_set.add("youtubeCodec")


class ExportConfig(CamelModel):
    divisionsPerQuarter: int = Field(default=24, ge=1)  # Exact integer arithmetic for 1/4, 1/8, 1/12, 1/16, 1/32
    gridSubdivision: int = Field(default=4, ge=1)  # 4 = 16th-note fallback grid per quarter note
    minQuantizedBeats: float = Field(default=0.125, gt=0.0)  # 1/32 note = 0.125 beats (preserves 1/24 & 1/32 grids)
    enableDualUrtextOutput: bool = False  # DEACTIVATED (preserved non-destructively; recovered-only output)
    enableRedNoteImputation: bool = False  # DEACTIVATED (preserved non-destructively; 0 red notes)
    redNotePlayback: Literal["off", "on"] = "off"  # Preserved dormant (red-note imputation disabled)
    applyMusescoreMixerAdapter: bool = False  # LOCKED OFF until S1-S10 dry baseline passes Layer 2 Unlock Gate
    acousticStageBaseline: Literal["berlin_philharmonie", "live_matched"] = "berlin_philharmonie"
    externalVst3PluginPath: Path | None = None  # Optional separate-layer VST3 FX hook


class DomainFusionFlags(CamelModel):
    enableD1DiscreteBus: bool = False
    enableD2HandTcn: bool = True
    enableD2KeyTcn: bool = True
    enableD2GridTcn: bool = True
    enableD2OrnamentTcn: bool = True
    enableD2VoiceTcn: bool = True
    enableD3BarNodeMatrix: bool = True
    enableD3ExternalDna: bool = True
    enableD3TrackBRedNotes: bool = False
    enablePass2PreUpCache: bool = False


class EngineConfig(CamelModel):
    preset: NonEmptyStr = "chamber_strings"
    cqt: CQTConfig = Field(default_factory=CQTConfig)
    structure: StructureConfig = Field(default_factory=StructureConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    nmf: NMFConfig = Field(default_factory=NMFConfig)
    ropetree: RopeTreeConfig = Field(default_factory=RopeTreeConfig)
    synthesis: SynthesisConfig = Field(default_factory=SynthesisConfig)
    conductor: ConductorConfig = Field(default_factory=ConductorConfig)
    dna: DNAUniverseConfig = Field(default_factory=DNAUniverseConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    fusionFlags: DomainFusionFlags = Field(default_factory=DomainFusionFlags)
    inferenceDevice: Literal["auto", "cpu", "cuda"] = "auto"
    musescorePath: Path | None = None
    ffmpegPath: Path | None = None
    transkunAdapterPath: Path | None = None
    yourmt3AdapterPath: Path | None = None

    @model_validator(mode="after")
    def _validateCrossConfig(self) -> EngineConfig:
        if self.nmf.minNoteDurationSec > self.synthesis.appoggiaturaMaxSec:
            raise ValueError(
                f"nmf.minNoteDurationSec ({self.nmf.minNoteDurationSec}s) exceeds "
                f"synthesis.appoggiaturaMaxSec ({self.synthesis.appoggiaturaMaxSec}s)"
            )
        calExplicit = "youtubeCodec" in self.calibration.model_fields_set
        dnaExplicit = "codecProfile" in self.dna.model_fields_set
        if calExplicit and dnaExplicit:
            if self.calibration.youtubeCodec != self.dna.codecProfile:
                raise ValueError(
                    f"calibration.youtubeCodec ({self.calibration.youtubeCodec!r}) conflicts with "
                    f"dna.codecProfile ({self.dna.codecProfile!r})"
                )
        elif calExplicit:
            object.__setattr__(self.dna, "codecProfile", self.calibration.youtubeCodec)
            self.dna.model_fields_set.add("codecProfile")
        elif dnaExplicit:
            object.__setattr__(self.calibration, "youtubeCodec", self.dna.codecProfile)
            self.calibration.model_fields_set.add("youtubeCodec")
        elif self.calibration.youtubeCodec != self.dna.codecProfile:
            raise ValueError(
                f"calibration.youtubeCodec ({self.calibration.youtubeCodec!r}) conflicts with "
                f"dna.codecProfile ({self.dna.codecProfile!r})"
            )
        self._bindCodecSync()
        return self

    def _bindCodecSync(self) -> None:
        ownerRef = _OwnerRef(self)
        object.__setattr__(self.calibration, "_ownerRef", ownerRef)
        object.__setattr__(self.dna, "_ownerRef", ownerRef)

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> EngineConfig:
        copied = super().__deepcopy__(memo)
        copied._bindCodecSync()
        return copied

    def model_copy(self, *, update: Any = None, deep: bool = False) -> EngineConfig:
        copied = super().model_copy(update=update, deep=deep)
        if deep:
            copied._bindCodecSync()
        return copied
