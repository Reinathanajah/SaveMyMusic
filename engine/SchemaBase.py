from __future__ import annotations

import math
import numbers
import re
import types
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationInfo, field_validator, model_validator

_SNAKE_ALIAS_EXCEPTIONS: dict[str, str] = {
    "familyOnehot5": "family_onehot_5", "harmonicProfile8": "harmonic_profile_8",
    "intervalHist6": "interval_hist_6", "raw20msEnvCorr": "raw_20ms_env_corr",
}


def _camelToSnakeAlias(fieldName: str) -> str:
    if fieldName in _SNAKE_ALIAS_EXCEPTIONS:
        return _SNAKE_ALIAS_EXCEPTIONS[fieldName]
    s1 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", fieldName)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _validateNoNonFiniteAny(val: Any) -> Any:
    if isinstance(val, numbers.Real) and not isinstance(val, (bool, int)):
        if not math.isfinite(float(val)):
            raise ValueError(f"Non-finite float not allowed in schema payload: {val!r}")
    elif isinstance(val, dict):
        for k, v in val.items():
            _validateNoNonFiniteAny(k)
            _validateNoNonFiniteAny(v)
    elif isinstance(val, (list, tuple, set)):
        for item in val:
            _validateNoNonFiniteAny(item)
    return val


def _isNumericAnnotation(ann: Any) -> bool:
    if ann in (int, float):
        return True
    if get_origin(ann) in (Union, types.UnionType):
        args = set(get_args(ann))
        return bool(args & {int, float}) and args <= {int, float, type(None)}
    return False


class CamelModel(BaseModel):
    """Transkun-style camelCase Pydantic base preserving snake_case JSON wire compatibility."""

    model_config = ConfigDict(
        alias_generator=_camelToSnakeAlias, populate_by_name=True,
        allow_inf_nan=False, extra="forbid", validate_assignment=True,
    )

    @field_validator("*", mode="before")
    @classmethod
    def _rejectBoolOnNumericFields(cls, val: Any, info: ValidationInfo) -> Any:
        if isinstance(val, bool) and info.field_name is not None:
            fi = cls.model_fields.get(info.field_name)
            if fi is not None and _isNumericAnnotation(fi.annotation):
                raise ValueError(f"Boolean value {val!r} is not allowed for numeric field {info.field_name!r}")
        return val

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in self.__class__.model_fields or self.model_config.get("frozen"):
            super().__setattr__(name, value)
            return
        prevDict, prevSet = self.__dict__.copy(), set(self.__pydantic_fields_set__)
        try:
            super().__setattr__(name, value)
        except Exception:
            self.__dict__.clear(); self.__dict__.update(prevDict)
            self.__pydantic_fields_set__.clear(); self.__pydantic_fields_set__.update(prevSet)
            raise

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("by_alias", True)
        return super().model_dump(*args, **kwargs)

    def model_dump_json(self, *args: Any, **kwargs: Any) -> str:
        kwargs.setdefault("by_alias", True)
        return super().model_dump_json(*args, **kwargs)


class FrozenCamelModel(CamelModel):
    """Shallow-immutable CamelModel inheriting all CamelModel validation contracts with frozen=True."""
    model_config = ConfigDict(frozen=True)


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ExpressionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=48)]
DYNAMICS_ORDER_8: tuple[str, ...] = ("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff")
_DYNAMICS_RANK: dict[str, int] = {d: i for i, d in enumerate(DYNAMICS_ORDER_8)}
DynamicLevel = Literal["ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"]
TRANSIENT_DYNAMIC_MARKS: tuple[str, ...] = ("sf", "sfz", "sffz", "fz", "fp", "sfp", "rfz")
TransientDynamicMark = Literal["sf", "sfz", "sffz", "fz", "fp", "sfp", "rfz"]
ArticulationType = Literal["none", "staccato", "staccatissimo", "legato", "accent", "tenuto", "appoggiatura"]
OrnamentType = Literal[
    "none", "arpeggiate", "acciaccatura", "appoggiatura", "grace_run", "cadenza_fioritura",
    "trill", "mordent", "inverted_mordent", "turn", "inverted_turn",
    "tremolo_single", "tremolo_double", "glissando",
]

_PEDAL_CC_TO_TYPE: dict[int, Literal["sustain", "sostenuto", "una_corda"]] = {64: "sustain", 66: "sostenuto", 67: "una_corda"}
_PEDAL_TYPE_TO_CC: dict[str, Literal[64, 66, 67]] = {v: k for k, v in _PEDAL_CC_TO_TYPE.items()}
_RIGHT_DEFAULT_MARKERS = frozenset({"double_barline", "final_barline", "fermata", "repeat_end"})


def isAdvisoryNote(note: Any) -> bool:
    """Layer-0 SSOT predicate for Tier-1 Red (`isAdvisoryRedNote`) and Tier-2 Amber (`advisoryTier > 0`) notes."""
    return bool(getattr(note, "isAdvisoryRedNote", False)) or int(getattr(note, "advisoryTier", 0) or 0) > 0


def toPascalStem(stem: str) -> str:
    """Convert any filename stem cleanly into deterministic Transkun-aligned PascalCase."""
    tokens = [tok for tok in re.split(r"[^A-Za-z0-9]+", str(stem).strip()) if tok]
    if not tokens:
        return "Score"
    return "".join(
        (t[0].upper() + t[1:])
        if (any(c.isupper() for c in t) and any(c.islower() for c in t))
        else (t[0].upper() + t[1:].lower())
        for t in tokens
    )


class AudioMetadata(CamelModel):
    sourcePath: Path
    durationSec: float = Field(gt=0.0)
    sampleRate: int = Field(gt=0)
    channels: int = Field(gt=0)
    codec: str = "unknown"
    bitRate: int | None = Field(default=None, ge=0)


class CodecMetadataVersion(FrozenCamelModel):
    metadataVersion: int = Field(default=1, ge=1)
    taskName: NonEmptyStr = "mc13_full_plus_256"
    vocabSize: int = Field(ge=1)
    programVocabHash: NonEmptyStr
    trainedProgramsCount: int = Field(ge=1)
    maxShiftTicks: int = Field(default=1000, ge=1)
    logitTemp: float = Field(default=1.0, gt=0.0)


class BeatWindow(CamelModel):
    windowIndex: int = Field(ge=0)
    startBeat: float
    endBeat: float
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    label: str

    @model_validator(mode="after")
    def _validateWindowTimes(self) -> "BeatWindow":
        if self.endBeat <= self.startBeat:
            raise ValueError(f"BeatWindow endBeat ({self.endBeat}) must exceed startBeat ({self.startBeat})")
        if self.endSec <= self.startSec:
            raise ValueError(f"BeatWindow endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        return self


class SoftDnaSummary(FrozenCamelModel):
    dominantStyle: NonEmptyStr = "unknown"
    alphaBar: float = Field(default=0.0, ge=0.0, le=1.0)
    chromaticTolerance: float = Field(default=0.35, ge=0.0, le=1.0)
    barAlphas: dict[int, float] = Field(default_factory=dict)
    barStyles: dict[int, str] = Field(default_factory=dict)
    styleAffinities: dict[str, float] = Field(default_factory=dict)

    @field_validator("barAlphas")
    @classmethod
    def _validateBarAlphas(cls, v: dict[int, float]) -> dict[int, float]:
        for barNum, alpha in v.items():
            if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not (0.0 <= float(alpha) <= 1.0):
                raise ValueError(f"barAlphas[{barNum}] must be finite in [0, 1], got {alpha!r}")
        return v

    @field_validator("styleAffinities")
    @classmethod
    def _validateStyleAffinities(cls, v: dict[str, float]) -> dict[str, float]:
        for stName, weight in v.items():
            if isinstance(weight, bool) or not math.isfinite(float(weight)) or not (0.0 <= float(weight) <= 1.0):
                raise ValueError(f"styleAffinities[{stName!r}] must be finite in [0, 1], got {weight!r}")
        return v


class GraceNoteSpec(FrozenCamelModel):
    midiPitch: int = Field(ge=0, le=127)
    slash: bool = True
    velocity: int = Field(default=72, ge=1, le=127)
    onsetSec: float = Field(default=0.0, ge=0.0)
    durationSec: float = Field(default=0.04, gt=0.0)


class TransientDynamicEvent(FrozenCamelModel):
    instrumentId: NonEmptyStr
    onsetSec: float = Field(ge=0.0)
    mark: TransientDynamicMark = "fz"
    impulseDb: float = Field(default=0.0, allow_inf_nan=False)


class OrnamentEvent(FrozenCamelModel):
    ornamentId: NonEmptyStr
    ornamentType: OrnamentType
    instrumentId: NonEmptyStr
    voice: int = Field(default=1, ge=1, le=4)
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    anchorOnsetSec: float = Field(ge=0.0)
    memberNoteIndices: tuple[int, ...] = ()
    memberPitches: tuple[int, ...] = ()
    direction: Literal["up", "down", "none"] = "none"
    slash: bool = False
    crossStaff: bool = False
    auxPitch: int | None = Field(default=None, ge=0, le=127)
    realizedNoteCount: int = Field(default=1, ge=1)
    barNumber: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validateOrnamentTimes(self) -> "OrnamentEvent":
        if self.endSec <= self.startSec:
            raise ValueError(f"OrnamentEvent endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        return self
