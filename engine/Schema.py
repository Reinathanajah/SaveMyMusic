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
ArticulationType = Literal["none", "staccato", "legato", "accent", "tenuto", "appoggiatura"]

_PEDAL_CC_TO_TYPE: dict[int, Literal["sustain", "sostenuto", "una_corda"]] = {64: "sustain", 66: "sostenuto", 67: "una_corda"}
_PEDAL_TYPE_TO_CC: dict[str, Literal[64, 66, 67]] = {v: k for k, v in _PEDAL_CC_TO_TYPE.items()}
_RIGHT_DEFAULT_MARKERS = frozenset({"double_barline", "final_barline", "fermata", "repeat_end"})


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
    def _validateRange(self) -> "InstrumentSpec":
        if self.midiMin > self.midiMax:
            raise ValueError(f"Invalid MIDI range for {self.id}: {self.midiMin} > {self.midiMax}")
        return self


class InstrumentationPreset(CamelModel):
    name: NonEmptyStr
    description: str = ""
    instruments: list[InstrumentSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _validateUniqueIds(self) -> "InstrumentationPreset":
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


class AudioMetadata(CamelModel):
    sourcePath: Path
    durationSec: float = Field(gt=0.0)
    sampleRate: int = Field(gt=0)
    channels: int = Field(gt=0)
    codec: str = "unknown"
    bitRate: int | None = Field(default=None, ge=0)


class BeatWindow(CamelModel):
    windowIndex: int = Field(ge=0)
    startBeat: float
    endBeat: float
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    label: str  # e.g. "1/4-4/4", "2/4-5/4"

    @model_validator(mode="after")
    def _validateWindowTimes(self) -> "BeatWindow":
        if self.endBeat <= self.startBeat:
            raise ValueError(f"BeatWindow endBeat ({self.endBeat}) must exceed startBeat ({self.startBeat})")
        if self.endSec <= self.startSec:
            raise ValueError(f"BeatWindow endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        return self


class SegmentStructure(CamelModel):
    segmentIndex: int
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    tempoBpm: float = Field(gt=0.0)
    timeSigNum: int = Field(default=4, gt=0)
    timeSigDen: int = Field(default=4, gt=0)
    keyTonic: str = "C"
    keyMode: Literal["major", "minor"] = "major"
    keyFifths: int = Field(default=0, ge=-7, le=7)  # MusicXML <fifths> (-7..+7)
    keyConfidence: float = Field(default=0.0, ge=0.0, le=1.0)
    beatTimesSec: list[float] = Field(default_factory=list)
    windows: list[BeatWindow] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validateSegmentTimes(self) -> "SegmentStructure":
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
    regimeBoundariesSec: list[float] = Field(default_factory=list)
    leadInSec: float = Field(default=0.0, ge=0.0)
    segments: list[SegmentStructure]


class DeTailRecord(CamelModel):
    instrumentId: NonEmptyStr
    midiPitch: int = Field(ge=0, le=127)
    dynamic: str = "mf"
    sampleRate: int = Field(default=44100, gt=0)
    nCqtBins: int = Field(default=264, gt=0)
    spectralCentroidHz: float = Field(ge=0.0)
    attackRms: float = Field(ge=0.0)
    sustainRms: float = Field(ge=0.0)
    sustainCqtNorm: float = Field(default=0.0, ge=0.0)
    tailCqtNorm: float = Field(default=0.0, ge=0.0)
    tailDecaySec: float = Field(ge=0.0)
    harmonicRatios: list[float] = Field(default_factory=list)  # H1..H10 normalized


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
    articulation: ArticulationType = "none"
    source: Literal["nmf", "midi_seed", "fused", "neural_piano", "neural_orchestra", "hybrid_verified", "urtext_repaired", "advisory_red_imputation"] = "nmf"
    isAdvisoryRedNote: bool = False
    advisoryReason: str | None = None
    advisoryConfidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validateTimes(self) -> "NoteEvent":
        if self.offsetSec <= self.onsetSec:
            raise ValueError(f"offsetSec ({self.offsetSec}) must exceed onsetSec ({self.onsetSec})")
        if self.isAdvisoryRedNote != (self.source == "advisory_red_imputation"):
            raise ValueError(f"isAdvisoryRedNote ({self.isAdvisoryRedNote}) conflicts with source ({self.source!r})")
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
    source: Literal["conductor", "sphere_print", "sphere_perform"] = "conductor"

    @model_validator(mode="after")
    def _validateHairpinTimes(self) -> "HairpinEvent":
        if self.endSec <= self.startSec:
            raise ValueError(f"HairpinEvent endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        if "startDynamic" not in self.model_fields_set and "endDynamic" not in self.model_fields_set:
            sDyn, eDyn = ("f", "p") if self.wedgeType == "diminuendo" else ("p", "f")
            object.__setattr__(self, "startDynamic", sDyn)
            object.__setattr__(self, "endDynamic", eDyn)
        sRank, eRank = _DYNAMICS_RANK[self.startDynamic], _DYNAMICS_RANK[self.endDynamic]
        if (self.wedgeType == "crescendo" and eRank < sRank) or (self.wedgeType == "diminuendo" and eRank > sRank):
            raise ValueError(f"HairpinEvent {self.wedgeType} contradicts {self.startDynamic}->{self.endDynamic}")
        return self


class TempoCurveEvent(CamelModel):
    label: Literal["rit.", "accel."]
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    startBpm: float = Field(gt=0.0)
    endBpm: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validateTempoCurve(self) -> "TempoCurveEvent":
        if self.endSec <= self.startSec:
            raise ValueError(f"TempoCurveEvent endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        if self.label == "rit." and self.endBpm >= self.startBpm:
            raise ValueError(f"rit. requires endBpm ({self.endBpm}) < startBpm ({self.startBpm})")
        if self.label == "accel." and self.endBpm <= self.startBpm:
            raise ValueError(f"accel. requires endBpm ({self.endBpm}) > startBpm ({self.startBpm})")
        return self


class TempoChangeEvent(CamelModel):
    measureNumber: int = Field(ge=1)
    timeSec: float = Field(ge=0.0)
    tempoBpm: float = Field(gt=0.0)
    label: str = ""


class ExpressionEvent(CamelModel):
    instrumentId: NonEmptyStr  # instrument id or "all"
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
    def _validatePedalTimes(self) -> "PedalEvent":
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
    def _defaultPlacement(self) -> "FormMarkerEvent":
        if "placement" not in self.model_fields_set:
            object.__setattr__(self, "placement", "right" if self.markerType in _RIGHT_DEFAULT_MARKERS else "left")
        return self


class OctaveShiftEvent(CamelModel):
    instrumentId: NonEmptyStr
    shiftType: Literal["8va", "8vb"] = "8va"
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validateOctaveTimes(self) -> "OctaveShiftEvent":
        if self.endSec <= self.startSec:
            raise ValueError(f"OctaveShift endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        return self


class QuantizedSlot(CamelModel):
    instrumentId: NonEmptyStr
    voice: int = Field(default=1, ge=1, le=4)
    midiPitch: int = Field(ge=0, le=127)
    startDiv: int = Field(ge=0)  # Absolute division index (divisions_per_quarter = 24)
    endDiv: int = Field(gt=0)
    gridName: Literal["1/16", "1/12", "1/20", "1/24", "1/32"] = "1/16"
    dynamic: DynamicLevel = "mf"
    articulation: ArticulationType = "none"
    velocity: int = Field(default=80, ge=1, le=127)
    isAdvisoryRedNote: bool = False

    @model_validator(mode="after")
    def _validateSlotDivs(self) -> "QuantizedSlot":
        if self.endDiv <= self.startDiv:
            raise ValueError(f"QuantizedSlot endDiv ({self.endDiv}) must exceed startDiv ({self.startDiv})")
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
    nmfReconstructionError: float = Field(default=0.0, ge=0.0)
    notesPerInstrument: dict[str, int] = Field(default_factory=dict)
    instrumentGains: dict[str, float] = Field(default_factory=dict)
    mixerBypassed: bool = True
    residualBars: list["ResidualBar"] = Field(default_factory=list)
    hairpins: list[HairpinEvent] = Field(default_factory=list)
    tempoCurves: list[TempoCurveEvent] = Field(default_factory=list)
    tempoChanges: list[TempoChangeEvent] = Field(default_factory=list)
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
    beatPlaybackDynamics: list[str] = Field(default_factory=list)
    sphereProfile: dict[str, Any] | None = None
    populisPreferredGrids: dict[int, str] = Field(default_factory=dict)
    populisMotifAnchors: dict[int, int] = Field(default_factory=dict)
    barLocalKeys: dict[int, tuple[int, str]] = Field(default_factory=dict)
    globalControllerReport: dict[str, Any] | None = None
    featureRoutingPlan: dict[str, Any] | None = None

    @field_validator("hallProfile", "sphereProfile", "globalControllerReport", "featureRoutingPlan")
    @classmethod
    def _validateFiniteAnyPayloads(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        return _validateNoNonFiniteAny(v)

    @field_validator("instrumentGains")
    @classmethod
    def _validateGraphGains(cls, v: dict[str, float]) -> dict[str, float]:
        for iid, gain in v.items():
            if gain < 0.0:
                raise ValueError(f"CandidateNoteGraph gain for {iid!r} must be >= 0.0, got {gain}")
        return v


class ResidualBar(CamelModel):
    measureNumber: int = Field(ge=1)
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    cqtResidual: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    flagged: bool = False

    @model_validator(mode="after")
    def _validateBarTimes(self) -> "ResidualBar":
        if self.endSec <= self.startSec:
            raise ValueError(f"ResidualBar endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        return self


class RopeSlice(CamelModel):
    sliceIndex: int = Field(ge=0)
    startMeasure: int = Field(ge=1)
    endMeasure: int = Field(ge=1)  # inclusive 1-based measure index
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    tuttiDensity: float = Field(default=0.0, ge=0.0, le=1.0)
    depthLevel: Literal[1, 2, 3] = 1  # 1=contracted solo, 2=family expanded, 3=full instrument + beam search
    activeFamilies: list[str] = Field(default_factory=list)
    cqtResidual: float = Field(default=1.0, ge=0.0)
    dirty: bool = True
    iterations: int = Field(default=0, ge=0)
    notes: list[NoteEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validateSliceBounds(self) -> "RopeSlice":
        if self.endMeasure < self.startMeasure:
            raise ValueError(f"RopeSlice endMeasure ({self.endMeasure}) < startMeasure ({self.startMeasure})")
        if self.endSec <= self.startSec:
            raise ValueError(f"RopeSlice endSec ({self.endSec}) must exceed startSec ({self.startSec})")
        return self

    @property
    def durationSec(self) -> float:
        return self.endSec - self.startSec


class MixerSolution(CamelModel):
    instrumentGains: dict[str, float] = Field(default_factory=dict)
    instrumentDynamics: dict[str, str] = Field(default_factory=dict)
    predictedErrorBefore: float = Field(default=0.0, ge=0.0)
    predictedErrorAfter: float = Field(default=0.0, ge=0.0)
    mixerBypassed: bool = True
    reason: str = ""

    @model_validator(mode="after")
    def _validateGains(self) -> "MixerSolution":
        for iid, gain in self.instrumentGains.items():
            if gain < 0.0:
                raise ValueError(f"MixerSolution gain for {iid!r} must be >= 0.0, got {gain}")
        return self


class RecoveryResult(CamelModel):
    inputAudio: Path
    musicxmlPath: Path
    msczPath: Path | None = None
    urtextMusicxmlPath: Path | None = None
    urtextMsczPath: Path | None = None
    urtextDiffPath: Path | None = None
    urtextEditsApplied: int = 0
    urtextNoteCount: int | None = None
    heatmapJsonPath: Path | None = None
    heatmapHtmlPath: Path | None = None
    structure: StructureMap
    noteCount: int = Field(ge=0)
    notesPerInstrument: dict[str, int] = Field(default_factory=dict)
    nmfReconstructionError: float = 0.0
    meanSliceResidual: float | None = None
    stage2Iterations: int = 0
    youtubeCodec: str = "youtube_opus128"
    frontendMode: str = ""
    hairpinCount: int = 0
    tempoCurveCount: int = 0
    familyPromotions: int = 0
    dnaDominantStyle: str | None = None
    dnaIsHybrid: bool = False
    dnaHex: str | None = None
    dnaComposerAffinity: dict[str, float] = Field(default_factory=dict)
    dnaChromaticTolerance: float | None = None
    dnaProtectedBars: list[int] = Field(default_factory=list)
    dnaNormBefore: float | None = None
    dnaNormAfter: float | None = None
    mixerBypassed: bool = True
    instrumentGains: dict[str, float] = Field(default_factory=dict)
    residualBars: list[ResidualBar] = Field(default_factory=list)
    pedalCount: int = 0
    formMarkerCount: int = 0
    hallRt60Sec: float | None = None
    hallTuningA4Hz: float | None = None
    sphereHiddenBeats: int = 0
    gaussNewtonObjBefore: float | None = None
    gaussNewtonObjAfter: float | None = None
    eigenMissingCandidates: int = 0
    eigenSpuriousCandidates: int = 0
    reverbAuxSend: float | None = None
    trebleShelfDb: float | None = None
    elapsedSec: float = Field(default=0.0, ge=0.0)


StructureMap.model_rebuild()
CandidateNoteGraph.model_rebuild()
