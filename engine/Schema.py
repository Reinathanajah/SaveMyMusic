from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_SNAKE_ALIAS_EXCEPTIONS: dict[str, str] = {
    "familyOnehot5": "family_onehot_5",
    "harmonicProfile8": "harmonic_profile_8",
    "intervalHist6": "interval_hist_6",
    "raw20msEnvCorr": "raw_20ms_env_corr",
    "topKDirtyBars": "top_k_dirty_bars",
    "topKMatches": "top_k_matches",
}


def _camelToSnakeAlias(fieldName: str) -> str:
    if fieldName in _SNAKE_ALIAS_EXCEPTIONS:
        return _SNAKE_ALIAS_EXCEPTIONS[fieldName]
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", fieldName).lower()


class CamelModel(BaseModel):
    """Transkun-style camelCase Pydantic base preserving snake_case JSON wire compatibility."""

    model_config = ConfigDict(alias_generator=_camelToSnakeAlias, populate_by_name=True)

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("by_alias", True)
        return super().model_dump(*args, **kwargs)

    def model_dump_json(self, *args: Any, **kwargs: Any) -> str:
        kwargs.setdefault("by_alias", True)
        return super().model_dump_json(*args, **kwargs)


class FrozenCamelModel(CamelModel):
    """Immutable hashable CamelModel accepting both camelCase and legacy snake_case JSON kwargs."""

    model_config = ConfigDict(alias_generator=_camelToSnakeAlias, populate_by_name=True, frozen=True)



class InstrumentSpec(CamelModel):
    id: str
    name: str
    abbreviation: str
    family: Literal["strings", "woodwinds", "brass", "percussion", "keyboard"]
    musicxmlSound: str
    midiProgram: int = Field(ge=1, le=128)
    clefSign: Literal["G", "F", "C"] = "G"
    clefLine: int = Field(default=2, ge=1, le=5)
    midiMin: int = Field(ge=21, le=108)
    midiMax: int = Field(ge=21, le=108)
    transposeSemitones: int = 0

    @model_validator(mode="after")
    def _validateRange(self) -> "InstrumentSpec":
        if self.midiMin > self.midiMax:
            raise ValueError(f"Invalid MIDI range for {self.id}: {self.midiMin} > {self.midiMax}")
        return self


class InstrumentationPreset(CamelModel):
    name: str
    description: str = ""
    instruments: list[InstrumentSpec]

    def byId(self, instrumentId: str) -> InstrumentSpec:
        for inst in self.instruments:
            if inst.id == instrumentId:
                return inst
        raise KeyError(f"Instrument '{instrumentId}' not found in preset '{self.name}'")


class AudioMetadata(CamelModel):
    sourcePath: Path
    durationSec: float
    sampleRate: int
    channels: int
    codec: str = "unknown"
    bitRate: int | None = None


class BeatWindow(CamelModel):
    windowIndex: int
    startBeat: float
    endBeat: float
    startSec: float
    endSec: float
    label: str  # e.g. "1/4-4/4", "2/4-5/4"


class SegmentStructure(CamelModel):
    segmentIndex: int
    startSec: float
    endSec: float
    tempoBpm: float
    timeSigNum: int = 4
    timeSigDen: int = 4
    keyTonic: str = "C"
    keyMode: Literal["major", "minor"] = "major"
    keyFifths: int = 0  # MusicXML <fifths> (-7..+7)
    keyConfidence: float = 0.0
    beatTimesSec: list[float] = Field(default_factory=list)
    windows: list[BeatWindow] = Field(default_factory=list)

    @property
    def durationSec(self) -> float:
        return max(0.0, self.endSec - self.startSec)


class StructureMap(CamelModel):
    sourcePath: Path
    durationSec: float
    sampleRate: int
    globalTempoBpm: float
    globalTimeSigNum: int = 4
    globalTimeSigDen: int = 4
    globalKeyTonic: str = "C"
    globalKeyMode: Literal["major", "minor"] = "major"
    globalKeyFifths: int = 0
    globalKeyConfidence: float = 0.0
    beatTimesSec: list[float] = Field(default_factory=list)
    downbeatBeatIndices: list[int] = Field(default_factory=list)
    tempoChanges: list[TempoChangeEvent] = Field(default_factory=list)
    regimeBoundariesSec: list[float] = Field(default_factory=list)
    leadInSec: float = Field(default=0.0, ge=0.0)
    segments: list[SegmentStructure]


class DeTailRecord(CamelModel):
    instrumentId: str
    midiPitch: int = Field(ge=21, le=108)
    dynamic: str = "mf"
    sampleRate: int = 44100
    nCqtBins: int = 264
    spectralCentroidHz: float
    attackRms: float
    sustainRms: float
    sustainCqtNorm: float = 0.0
    tailDecaySec: float
    harmonicRatios: list[float] = Field(default_factory=list)  # H1..H10 normalized


class NoteEvent(CamelModel):
    instrumentId: str
    midiPitch: int = Field(ge=21, le=108)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    velocity: int = Field(default=80, ge=1, le=127)
    rawVelocity: int | None = Field(default=None, ge=1, le=127)
    rawDurationSec: float | None = Field(default=None, gt=0.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    voice: int = Field(default=1, ge=1, le=4)
    dynamic: str = "mf"
    articulation: Literal["none", "staccato", "legato", "accent", "tenuto", "appoggiatura"] = "none"
    source: Literal[
        "nmf",
        "midi_seed",
        "fused",
        "refiner",
        "neural_piano",
        "neural_orchestra",
        "hybrid_verified",
        "urtext_repaired",
        "advisory_red_imputation",
    ] = "nmf"
    isAdvisoryRedNote: bool = False
    advisoryReason: str | None = None
    advisoryConfidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validateTimes(self) -> "NoteEvent":
        if self.offsetSec <= self.onsetSec:
            raise ValueError(f"offset_sec ({self.offsetSec}) must exceed onset_sec ({self.onsetSec})")
        if self.rawVelocity is None:
            self.rawVelocity = self.velocity
        if self.rawDurationSec is None:
            self.rawDurationSec = round(self.offsetSec - self.onsetSec, 4)
        return self

    @property
    def durationSec(self) -> float:
        return self.offsetSec - self.onsetSec


class HairpinEvent(CamelModel):
    instrumentId: str
    wedgeType: Literal["crescendo", "diminuendo"]
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    startDynamic: str = "p"
    endDynamic: str = "f"
    hidden: bool = False
    source: Literal["conductor", "sphere_print", "sphere_perform"] = "conductor"


class TempoCurveEvent(CamelModel):
    label: Literal["rit.", "accel."]
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    startBpm: float = Field(gt=0.0)
    endBpm: float = Field(gt=0.0)


class TempoChangeEvent(CamelModel):
    measureNumber: int = Field(ge=1)
    timeSec: float = Field(ge=0.0)
    tempoBpm: float = Field(gt=0.0)
    label: str = ""


class ExpressionEvent(CamelModel):
    instrumentId: str  # instrument id or "all"
    measureNumber: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=48)


class PedalEvent(CamelModel):
    ccNumber: Literal[64, 67] = 64
    pedalType: Literal["sustain", "una_corda"] = "sustain"
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    source: Literal["neural_piano", "hybrid_acoustic", "refiner"] = "neural_piano"

    @model_validator(mode="after")
    def _validatePedalTimes(self) -> "PedalEvent":
        if self.endSec <= self.startSec:
            raise ValueError(f"Pedal end_sec ({self.endSec}) must exceed start_sec ({self.startSec})")
        return self


class FormMarkerEvent(CamelModel):
    measureNumber: int = Field(ge=1)
    markerType: Literal[
        "double_barline",
        "final_barline",
        "fermata",
        "repeat_start",
        "repeat_end",
        "ending_1",
        "ending_2",
        "segno",
        "coda",
        "rehearsal",
    ]
    label: str = ""
    placement: Literal["left", "right"] = "left"


class OctaveShiftEvent(CamelModel):
    instrumentId: str
    shiftType: Literal["8va", "8vb"] = "8va"
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validateOctaveTimes(self) -> "OctaveShiftEvent":
        if self.endSec <= self.startSec:
            raise ValueError(f"OctaveShift end_sec ({self.endSec}) must exceed start_sec ({self.startSec})")
        return self


class QuantizedSlot(CamelModel):
    instrumentId: str
    voice: int = Field(default=1, ge=1, le=4)
    midiPitch: int = Field(ge=21, le=108)
    startDiv: int = Field(ge=0)  # Absolute division index (divisions_per_quarter = 24)
    endDiv: int = Field(gt=0)
    gridName: Literal["1/16", "1/12", "1/24", "1/32"] = "1/16"
    dynamic: str = "mf"
    articulation: Literal["none", "staccato", "legato", "accent", "tenuto", "appoggiatura"] = "none"
    velocity: int = Field(default=80, ge=1, le=127)
    isAdvisoryRedNote: bool = False


class CandidateNoteGraph(CamelModel):
    presetName: str
    durationSec: float
    tempoBpm: float
    timeSigNum: int = 4
    timeSigDen: int = 4
    keyFifths: int = 0
    keyMode: Literal["major", "minor"] = "major"
    notes: list[NoteEvent] = Field(default_factory=list)
    nmfReconstructionError: float = 0.0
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
    hallProfile: dict[str, float | str | int] | None = None
    beatTemposBpm: list[float] = Field(default_factory=list)
    beatPlaybackDynamics: list[str] = Field(default_factory=list)
    sphereProfile: dict[str, Any] | None = None
    populisPreferredGrids: dict[int, str] = Field(default_factory=dict)
    populisMotifAnchors: dict[int, int] = Field(default_factory=dict)
    barLocalKeys: dict[int, tuple[int, str]] = Field(default_factory=dict)
    globalControllerReport: dict[str, Any] | None = None
    featureRoutingPlan: dict[str, Any] | None = None


class ResidualBar(CamelModel):
    measureNumber: int
    startSec: float
    endSec: float
    cqtResidual: float
    confidence: float
    flagged: bool = False


class RopeSlice(CamelModel):
    sliceIndex: int
    startMeasure: int = Field(ge=1)
    endMeasure: int = Field(ge=1)  # inclusive 1-based measure index
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    tuttiDensity: float = Field(default=0.0, ge=0.0, le=1.0)
    depthLevel: Literal[1, 2, 3] = 1  # 1=contracted solo, 2=family expanded, 3=full instrument + beam search
    activeFamilies: list[str] = Field(default_factory=list)
    cqtResidual: float = Field(default=1.0, ge=0.0)
    dirty: bool = True
    iterations: int = 0
    notes: list[NoteEvent] = Field(default_factory=list)

    @property
    def durationSec(self) -> float:
        return max(0.0, self.endSec - self.startSec)


class MixerSolution(CamelModel):
    instrumentGains: dict[str, float] = Field(default_factory=dict)
    instrumentDynamics: dict[str, str] = Field(default_factory=dict)
    predictedErrorBefore: float = 0.0
    predictedErrorAfter: float = 0.0
    mixerBypassed: bool = True
    reason: str = ""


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
    noteCount: int
    notesPerInstrument: dict[str, int] = Field(default_factory=dict)
    nmfReconstructionError: float = 0.0
    meanSliceResidual: float | None = None
    stage2Iterations: int = 0
    youtubeCodec: str = "youtube_opus128"
    frontendMode: str = ""
    hairpinCount: int = 0
    tempoCurveCount: int = 0
    familyPromotions: int = 0
    byokProvider: str | None = None
    refinerPatchesApplied: int = 0
    dnaDominantStyle: str | None = None
    dnaIsHybrid: bool = False
    dnaHex: str | None = None
    dnaComposerAffinity: dict[str, float] = Field(default_factory=dict)
    dnaChromaticTolerance: float | None = None
    dnaProtectedBars: list[int] = Field(default_factory=list)
    dnaOvercorrectionsBlocked: int = 0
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
    elapsedSec: float = 0.0
