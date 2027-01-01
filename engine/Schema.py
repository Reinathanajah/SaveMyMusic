"""Canonical Pydantic v2 domain models with camelCase attributes and snake_case JSON aliases."""
from __future__ import annotations

import math
import numbers
import re
import types
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationInfo, field_validator, model_validator


def _camelToSnakeAlias(fieldName: str) -> str:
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
        alias_generator=_camelToSnakeAlias,
        populate_by_name=True,
        allow_inf_nan=False,
        extra="forbid",
        validate_assignment=True,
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
        prevDict = self.__dict__.copy()
        prevSet = set(self.__pydantic_fields_set__)
        try:
            super().__setattr__(name, value)
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(prevDict)
            self.__pydantic_fields_set__.clear()
            self.__pydantic_fields_set__.update(prevSet)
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
TransientDynamicType = Literal["none", "sfz", "fp", "rfz"]
SlurActionType = Literal["none", "start", "continue", "stop"]
ArticulationType = Literal["none", "staccato", "staccatissimo", "legato", "accent", "strong_accent", "tenuto", "appoggiatura"]
OrnamentType = Literal[
    "none", "arpeggiate", "acciaccatura", "appoggiatura", "grace_run", "cadenza_fioritura",
    "trill", "mordent", "inverted_mordent", "turn", "inverted_turn",
    "tremolo_single", "tremolo_double", "glissando",
]

_PEDAL_CC_TO_TYPE: dict[int, Literal["sustain", "sostenuto", "una_corda"]] = {
    64: "sustain",
    66: "sostenuto",
    67: "una_corda",
}
_PEDAL_TYPE_TO_CC: dict[str, Literal[64, 66, 67]] = {v: k for k, v in _PEDAL_CC_TO_TYPE.items()}
_RIGHT_DEFAULT_MARKERS = frozenset({"double_barline", "final_barline", "fermata", "repeat_end"})


def toPascalStem(stem: str) -> str:
    """Convert any filename stem cleanly into deterministic PascalCase."""
    tokens = [tok for tok in re.split(r"[^A-Za-z0-9]+", str(stem).strip()) if tok]
    if not tokens:
        return "Score"
    parts: list[str] = []
    for tok in tokens:
        hasMixedCase = any(c.isupper() for c in tok) and any(c.islower() for c in tok)
        if hasMixedCase:
            parts.append(tok[0].upper() + tok[1:])
        else:
            parts.append(tok[0].upper() + tok[1:].lower())
    return "".join(parts)


class BeatWindow(CamelModel):
    windowIndex: int = Field(ge=0)
    startBeat: float
    endBeat: float
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    label: str

    @model_validator(mode="after")
    def _validateWindowTimes(self) -> BeatWindow:
        if self.endBeat <= self.startBeat:
            raise ValueError(f"BeatWindow endBeat ({self.endBeat}) must exceed startBeat ({self.startBeat})")
        if self.endSec <= self.startSec:
            raise ValueError(f"BeatWindow endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        return self


class GraceNoteSpec(FrozenCamelModel):
    midiPitch: int = Field(ge=0, le=127)
    slash: bool = True
    velocity: int = Field(default=72, ge=1, le=127)
    onsetSec: float = Field(default=0.0, ge=0.0)
    durationSec: float = Field(default=0.04, gt=0.0)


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
    auxPitch: int | None = Field(default=None, ge=0, le=127)
    realizedNoteCount: int = Field(default=1, ge=1)
    barNumber: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validateOrnamentTimes(self) -> OrnamentEvent:
        if self.endSec <= self.startSec:
            raise ValueError(f"OrnamentEvent endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        return self


class InstrumentSpec(CamelModel):
    id: NonEmptyStr
    name: NonEmptyStr
    abbreviation: NonEmptyStr
    family: Literal["strings", "woodwinds", "brass", "percussion", "keyboard"]
    musicxmlSound: NonEmptyStr
    midiProgram: int = Field(ge=1, le=128)
    clefSign: Literal["G", "F", "C", "percussion"] = "G"
    clefLine: int = Field(default=2, ge=1, le=5)
    midiMin: int = Field(ge=0, le=127)
    midiMax: int = Field(ge=0, le=127)
    transposeSemitones: int = 0
    maxPolyphony: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validateRange(self) -> InstrumentSpec:
        if self.midiMin > self.midiMax:
            raise ValueError(f"Invalid MIDI range for {self.id}: {self.midiMin} > {self.midiMax}")
        return self


class InstrumentationPreset(CamelModel):
    name: NonEmptyStr
    description: str = ""
    instruments: list[InstrumentSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _validateUniqueIds(self) -> InstrumentationPreset:
        seen: set[str] = set()
        for inst in self.instruments:
            if inst.id in seen:
                raise ValueError(f"Duplicate instrument id {inst.id!r} in preset {self.name!r}")
            seen.add(inst.id)
        return self

    def byId(self, instrumentId: str) -> InstrumentSpec:
        for inst in self.instruments:
            if inst.id == instrumentId:
                return inst
        raise KeyError(f"Instrument '{instrumentId}' not found in preset '{self.name}'")


class SegmentStructure(CamelModel):
    segmentIndex: int
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    tempoBpm: float = Field(gt=0.0)
    timeSigNum: int = Field(default=4, gt=0)
    timeSigDen: int = Field(default=4, gt=0)
    keyTonic: str = "C"
    keyMode: Literal["major", "minor"] = "major"
    keyFifths: int = Field(default=0, ge=-7, le=7)
    keyConfidence: float = Field(default=0.0, ge=0.0, le=1.0)
    beatTimesSec: list[float] = Field(default_factory=list)
    windows: list[BeatWindow] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validateSegmentTimes(self) -> SegmentStructure:
        if self.endSec <= self.startSec:
            raise ValueError(f"SegmentStructure endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        return self

    @property
    def durationSec(self) -> float:
        return self.endSec - self.startSec


class StructureMap(CamelModel):
    sourcePath: Path
    durationSec: float = Field(gt=0.0)
    sampleRate: int = Field(gt=0)
    globalTempoBpm: float = Field(gt=0.0)
    globalTimeSigNum: int = Field(default=4, gt=0)
    globalTimeSigDen: int = Field(default=4, gt=0)
    globalKeyTonic: str = "C"
    globalKeyMode: Literal["major", "minor"] = "major"
    globalKeyFifths: int = Field(default=0, ge=-7, le=7)
    globalKeyConfidence: float = Field(default=0.0, ge=0.0, le=1.0)
    beatTimesSec: list[float] = Field(default_factory=list)
    downbeatBeatIndices: list[int] = Field(default_factory=list)
    tempoChanges: list[TempoChangeEvent] = Field(default_factory=list)
    timeSigChanges: list[TimeSigChangeEvent] = Field(default_factory=list)
    regimeBoundariesSec: list[float] = Field(default_factory=list)
    leadInSec: float = Field(default=0.0, ge=0.0)
    segments: list[SegmentStructure] = Field(default_factory=list)


class NoteEvent(CamelModel):
    instrumentId: NonEmptyStr
    midiPitch: int = Field(ge=0, le=127)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    velocity: int = Field(default=80, ge=1, le=127)
    rawVelocity: int | None = Field(default=None, ge=1, le=127)
    rawDurationSec: float | None = Field(default=None, gt=0.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    voice: int = Field(default=1, ge=1, le=4)
    dynamic: DynamicLevel = "mf"
    transientDynamic: TransientDynamicType = "none"
    articulation: ArticulationType = "none"
    slurAction: SlurActionType = "none"
    source: Literal["nmf", "fused", "neural_piano", "neural_orchestra"] = "neural_piano"
    ornamentId: str | None = None
    chordClusterId: int | None = Field(default=None, ge=0)
    notatedOffsetSec: float | None = Field(default=None, gt=0.0)
    microtoneAlter: float = Field(default=0.0, ge=-0.5, le=0.5)

    @model_validator(mode="after")
    def _validateTimes(self) -> NoteEvent:
        if self.offsetSec <= self.onsetSec:
            raise ValueError(f"offsetSec ({self.offsetSec}) must exceed onsetSec ({self.onsetSec})")
        if self.microtoneAlter not in (-0.5, 0.0, 0.5):
            raise ValueError(f"microtoneAlter must be in (-0.5, 0.0, 0.5), got {self.microtoneAlter!r}")
        if self.rawVelocity is None:
            object.__setattr__(self, "rawVelocity", self.velocity)
        if self.rawDurationSec is None:
            object.__setattr__(self, "rawDurationSec", max(1e-6, round(self.offsetSec - self.onsetSec, 6)))
        return self

    @property
    def durationSec(self) -> float:
        return self.offsetSec - self.onsetSec


class HairpinEvent(CamelModel):
    instrumentId: NonEmptyStr
    wedgeType: Literal["crescendo", "diminuendo"]
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    startDynamic: DynamicLevel = "p"
    endDynamic: DynamicLevel = "f"
    hidden: bool = False
    source: Literal["conductor", "phrase"] = "conductor"

    @model_validator(mode="after")
    def _validateHairpinTimes(self) -> HairpinEvent:
        if self.endSec <= self.startSec:
            raise ValueError(f"HairpinEvent endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        if "startDynamic" not in self.model_fields_set and "endDynamic" not in self.model_fields_set:
            if self.wedgeType == "diminuendo":
                sDyn, eDyn = "f", "p"
            else:
                sDyn, eDyn = "p", "f"
            object.__setattr__(self, "startDynamic", sDyn)
            object.__setattr__(self, "endDynamic", eDyn)
        sRank = _DYNAMICS_RANK[self.startDynamic]
        eRank = _DYNAMICS_RANK[self.endDynamic]
        if (self.wedgeType == "crescendo" and eRank < sRank) or (self.wedgeType == "diminuendo" and eRank > sRank):
            raise ValueError(f"HairpinEvent {self.wedgeType} contradicts {self.startDynamic}->{self.endDynamic}")
        return self


class TempoCurveEvent(CamelModel):
    label: Literal["rit.", "rall.", "allargando", "morendo", "accel.", "stringendo", "rubato", "a tempo", "Tempo I"]
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    startBpm: float = Field(gt=0.0)
    endBpm: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validateTempoCurve(self) -> TempoCurveEvent:
        if self.endSec <= self.startSec:
            raise ValueError(f"TempoCurveEvent endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        if self.label in ("rit.", "rall.", "allargando", "morendo") and self.endBpm >= self.startBpm:
            raise ValueError(f"{self.label} requires endBpm ({self.endBpm}) < startBpm ({self.startBpm})")
        if self.label in ("accel.", "stringendo") and self.endBpm <= self.startBpm:
            raise ValueError(f"{self.label} requires endBpm ({self.endBpm}) > startBpm ({self.startBpm})")
        return self


_VALID_TIME_SIG_DENS: frozenset[int] = frozenset({1, 2, 4, 8, 16})


class TimeSigChangeEvent(CamelModel):
    measureNumber: int = Field(ge=1)
    timeSec: float = Field(ge=0.0)
    timeSigNum: int = Field(gt=0)
    timeSigDen: int = Field(gt=0)

    @field_validator("timeSigDen")
    @classmethod
    def _validateTimeSigDen(cls, v: int) -> int:
        if v not in _VALID_TIME_SIG_DENS:
            raise ValueError(f"timeSigDen must be in {sorted(_VALID_TIME_SIG_DENS)}, got {v!r}")
        return v


class TempoChangeEvent(CamelModel):
    measureNumber: int = Field(ge=1)
    timeSec: float = Field(ge=0.0)
    tempoBpm: float = Field(gt=0.0)
    label: str = ""


class ExpressionEvent(CamelModel):
    instrumentId: NonEmptyStr
    measureNumber: int = Field(ge=1)
    text: ExpressionText


class PedalEvent(CamelModel):
    ccNumber: Literal[64, 66, 67] = 64
    pedalType: Literal["sustain", "sostenuto", "una_corda"] = "sustain"
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    source: Literal["neural_piano", "hybrid_acoustic"] = "neural_piano"

    @model_validator(mode="after")
    def _validatePedalTimes(self) -> PedalEvent:
        if self.endSec <= self.startSec:
            raise ValueError(f"Pedal endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        hasCc = "ccNumber" in self.model_fields_set
        hasType = "pedalType" in self.model_fields_set
        if hasCc and not hasType:
            object.__setattr__(self, "pedalType", _PEDAL_CC_TO_TYPE[self.ccNumber])
            self.model_fields_set.add("pedalType")
        elif hasType and not hasCc:
            object.__setattr__(self, "ccNumber", _PEDAL_TYPE_TO_CC[self.pedalType])
            self.model_fields_set.add("ccNumber")
        elif _PEDAL_CC_TO_TYPE[self.ccNumber] != self.pedalType:
            raise ValueError(f"Pedal ccNumber ({self.ccNumber}) conflicts with pedalType ({self.pedalType!r})")
        return self


class FormMarkerEvent(CamelModel):
    measureNumber: int = Field(ge=1)
    markerType: Literal[
        "double_barline", "final_barline", "fermata", "repeat_start", "repeat_end",
        "ending_1", "ending_2", "segno", "coda", "rehearsal",
    ]
    label: str = ""
    placement: Literal["left", "right"] = "left"

    @model_validator(mode="after")
    def _defaultPlacement(self) -> FormMarkerEvent:
        if "placement" not in self.model_fields_set:
            defaultSide = "right" if self.markerType in _RIGHT_DEFAULT_MARKERS else "left"
            object.__setattr__(self, "placement", defaultSide)
        return self


class OctaveShiftEvent(CamelModel):
    instrumentId: NonEmptyStr
    shiftType: Literal["8va", "8vb"] = "8va"
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validateOctaveTimes(self) -> OctaveShiftEvent:
        if self.endSec <= self.startSec:
            raise ValueError(f"OctaveShift endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        return self


class QuantizedSlot(CamelModel):
    instrumentId: NonEmptyStr
    voice: int = Field(default=1, ge=1, le=4)
    midiPitch: int = Field(ge=0, le=127)
    startDiv: int = Field(ge=0)
    endDiv: int = Field(gt=0)
    gridName: Literal["1/16", "1/12", "1/20", "1/24", "1/32"] = "1/16"
    dynamic: DynamicLevel = "mf"
    transientDynamic: TransientDynamicType = "none"
    articulation: ArticulationType = "none"
    slurAction: SlurActionType = "none"
    velocity: int = Field(default=80, ge=1, le=127)
    ornamentId: str | None = None
    noteOrnament: OrnamentType = "none"
    arpeggiateDirection: Literal["up", "down", "none"] = "none"
    arpeggiateNumber: int | None = Field(default=None, ge=1, le=6)
    leadingGraces: list[GraceNoteSpec] = Field(default_factory=list)
    isCueSized: bool = False
    microtoneAlter: float = Field(default=0.0, ge=-0.5, le=0.5)

    @model_validator(mode="after")
    def _validateSlotDivs(self) -> QuantizedSlot:
        if self.endDiv <= self.startDiv:
            raise ValueError(f"QuantizedSlot endDiv ({self.endDiv}) must exceed startDiv ({self.startDiv})")
        if self.microtoneAlter not in (-0.5, 0.0, 0.5):
            raise ValueError(f"microtoneAlter must be in (-0.5, 0.0, 0.5), got {self.microtoneAlter!r}")
        return self


class CandidateNoteGraph(CamelModel):
    presetName: NonEmptyStr
    durationSec: float = Field(gt=0.0)
    tempoBpm: float = Field(gt=0.0)
    timeSigNum: int = Field(default=4, gt=0)
    timeSigDen: int = Field(default=4, gt=0)
    keyFifths: int = Field(default=0, ge=-7, le=7)
    keyMode: Literal["major", "minor"] = "major"
    notes: list[NoteEvent] = Field(default_factory=list)
    notesPerInstrument: dict[str, int] = Field(default_factory=dict)
    hairpins: list[HairpinEvent] = Field(default_factory=list)
    tempoCurves: list[TempoCurveEvent] = Field(default_factory=list)
    tempoChanges: list[TempoChangeEvent] = Field(default_factory=list)
    timeSigChanges: list[TimeSigChangeEvent] = Field(default_factory=list)
    beatTimesSec: list[float] = Field(default_factory=list)
    downbeatBeatIndices: list[int] = Field(default_factory=list)
    regimeBoundariesSec: list[float] = Field(default_factory=list)
    leadInSec: float = Field(default=0.0, ge=0.0)
    expressions: list[ExpressionEvent] = Field(default_factory=list)
    quantizedSlots: list[QuantizedSlot] = Field(default_factory=list)
    pedals: list[PedalEvent] = Field(default_factory=list)
    formMarkers: list[FormMarkerEvent] = Field(default_factory=list)
    octaveShifts: list[OctaveShiftEvent] = Field(default_factory=list)
    hallProfile: dict[str, Any] | None = None
    beatTemposBpm: list[float] = Field(default_factory=list)
    beatDynamics: list[str] = Field(default_factory=list)
    barLocalKeys: dict[int, tuple[int, str]] = Field(default_factory=dict)
    styleSpellingTpcBiasByBar: dict[int, dict[int, float]] = Field(default_factory=dict)
    featureRoutingPlan: dict[str, Any] | None = None
    ornaments: list[OrnamentEvent] = Field(default_factory=list)

    @field_validator("hallProfile", "featureRoutingPlan")
    @classmethod
    def _validateFiniteAnyPayloads(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        return _validateNoNonFiniteAny(v)


class RecoveryResult(CamelModel):
    inputAudio: Path
    musicxmlPath: Path
    msczPath: Path | None = None
    structure: StructureMap
    noteCount: int = Field(ge=0)
    notesPerInstrument: dict[str, int] = Field(default_factory=dict)
    youtubeCodec: str = "youtube_opus128"
    frontendMode: str = ""
    hairpinCount: int = 0
    tempoCurveCount: int = 0
    familyPromotions: int = 0
    pedalCount: int = 0
    formMarkerCount: int = 0
    hallRt60Sec: float | None = None
    hallTuningA4Hz: float | None = None
    elapsedSec: float = Field(default=0.0, ge=0.0)


StructureMap.model_rebuild()
CandidateNoteGraph.model_rebuild()
