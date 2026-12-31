"""Ensemble tier and acoustic archetype feature-routing policy."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from pydantic import Field

from engine.Schema import CamelModel, InstrumentSpec, InstrumentationPreset

EnsembleTier = Literal[
    "tier_1a_solo_melodic",
    "tier_1b_solo_polyphonic",
    "tier_2_chamber",
    "tier_3_orchestra",
]

InstrumentArchetype = Literal[
    "hammered_plucked_poly",
    "bowed_strings",
    "woodwinds",
    "brass",
    "pitched_percussion",
    "unpitched_percussion",
]

PitchFrontendMode = Literal[
    "transkun_piano",
    "yourmt3_orchestra",
    "dual_head_concerto",
]

_WOODWIND_KW = (
    "flute", "piccolo", "oboe", "english_horn", "cor_anglais", "basset_horn",
    "clarinet", "bassoon", "saxophone", "sax",
)
_BRASS_KW = ("horn", "trumpet", "trombone", "tuba")
_STRING_KW = ("violin", "viola", "cello", "contrabass", "double_bass")
_HAMMERED_PLUCKED_KW = ("piano", "harp", "organ", "harpsichord", "celesta", "guitar")
_PITCHED_PERC_KW = (
    "timpani", "marimba", "vibraphone", "xylophone", "glockenspiel", "tubular", "chimes", "bells",
)
_ARCH_TIE_ORDER: tuple[InstrumentArchetype, ...] = (
    "bowed_strings",
    "hammered_plucked_poly",
    "woodwinds",
    "brass",
    "pitched_percussion",
    "unpitched_percussion",
)
_MULTI_STAFF_SUFFIXES = ("_rh", "_lh", "_ped", "_pedal")
_PEDALED_INST_TOKENS = ("piano", "pno", "keyboard", "harp", "celesta", "harpsichord", "organ")


def isPedaledInstrumentId(instrumentId: str) -> bool:
    """Return True only for keyboard/harp instruments physically affected by CC64 sustain."""
    low = instrumentId.lower()
    return any(tok in low for tok in _PEDALED_INST_TOKENS)


class FeatureRoutingPlan(CamelModel):
    """Ensemble Tier x 5 Acoustic Archetype routing plan."""

    ensembleTier: EnsembleTier
    presetName: str
    presetInstrumentCount: int = Field(ge=1)
    logicalPlayerCount: int = Field(ge=1)
    archetypesPresent: list[InstrumentArchetype] = Field(default_factory=list)
    primaryArchetype: InstrumentArchetype = "hammered_plucked_poly"
    hasPianoOrHarp: bool = False
    tuningCentsDetected: float = Field(default=0.0, allow_inf_nan=False)
    hallRt60Sec: float = Field(default=0.0, allow_inf_nan=False)
    pitchFrontend: PitchFrontendMode = "yourmt3_orchestra"
    enableRtreeCircle2FamilyPromotion: bool = False


@dataclass(frozen=True)
class ArchetypePhysicsProfile:
    """Table-driven acoustic & notational physics inherited by every instrument of an archetype."""

    allowArpeggiate: bool
    allowCadenza: bool
    allowLegatoSlur: bool
    allowStaccato: bool
    staccatoRatioMax: float
    legatoRatioMin: float
    accentVelDeltaMin: int
    sustainedFractureHfDb: float | None
    sustainedFractureBbDb: float | None
    hardRefractorySec: float
    isKeyless: bool
    isUnpitched: bool


ARCHETYPE_PHYSICS: dict[InstrumentArchetype, ArchetypePhysicsProfile] = {
    "hammered_plucked_poly": ArchetypePhysicsProfile(
        allowArpeggiate=True, allowCadenza=True, allowLegatoSlur=True, allowStaccato=True,
        staccatoRatioMax=0.42, legatoRatioMin=0.88, accentVelDeltaMin=16,
        sustainedFractureHfDb=None, sustainedFractureBbDb=None, hardRefractorySec=0.045,
        isKeyless=False, isUnpitched=False,
    ),
    "bowed_strings": ArchetypePhysicsProfile(
        allowArpeggiate=True, allowCadenza=True, allowLegatoSlur=True, allowStaccato=True,
        staccatoRatioMax=0.38, legatoRatioMin=0.84, accentVelDeltaMin=16,
        sustainedFractureHfDb=2.5, sustainedFractureBbDb=1.5, hardRefractorySec=0.045,
        isKeyless=False, isUnpitched=False,
    ),
    "brass": ArchetypePhysicsProfile(
        allowArpeggiate=False, allowCadenza=True, allowLegatoSlur=True, allowStaccato=True,
        staccatoRatioMax=0.45, legatoRatioMin=0.86, accentVelDeltaMin=18,
        sustainedFractureHfDb=2.0, sustainedFractureBbDb=1.2, hardRefractorySec=0.045,
        isKeyless=False, isUnpitched=False,
    ),
    "woodwinds": ArchetypePhysicsProfile(
        allowArpeggiate=False, allowCadenza=True, allowLegatoSlur=True, allowStaccato=True,
        staccatoRatioMax=0.44, legatoRatioMin=0.85, accentVelDeltaMin=16,
        sustainedFractureHfDb=2.0, sustainedFractureBbDb=1.3, hardRefractorySec=0.040,
        isKeyless=False, isUnpitched=False,
    ),
    "pitched_percussion": ArchetypePhysicsProfile(
        allowArpeggiate=False, allowCadenza=False, allowLegatoSlur=False, allowStaccato=True,
        staccatoRatioMax=0.30, legatoRatioMin=1.00, accentVelDeltaMin=16,
        sustainedFractureHfDb=2.0, sustainedFractureBbDb=1.0, hardRefractorySec=0.045,
        isKeyless=True, isUnpitched=False,
    ),
    "unpitched_percussion": ArchetypePhysicsProfile(
        allowArpeggiate=False, allowCadenza=False, allowLegatoSlur=False, allowStaccato=False,
        staccatoRatioMax=0.00, legatoRatioMin=1.00, accentVelDeltaMin=18,
        sustainedFractureHfDb=None, sustainedFractureBbDb=None, hardRefractorySec=0.028,
        isKeyless=True, isUnpitched=True,
    ),
}


def classifyInstrumentArchetype(inst: InstrumentSpec) -> InstrumentArchetype:
    iid = inst.id.lower()
    iname = inst.name.lower()
    fam = inst.family.lower()
    sound = inst.musicxmlSound.lower()
    isPlucked = (
        fam == "keyboard"
        or "pluck.harp" in sound
        or "pluck.guitar" in sound
        or any(k in iid or k in iname for k in _HAMMERED_PLUCKED_KW)
    )
    if isPlucked:
        return "hammered_plucked_poly"
    if fam == "woodwinds" or any(k in iid or k in iname for k in _WOODWIND_KW):
        return "woodwinds"
    if fam == "brass" or any(k in iid for k in _BRASS_KW):
        return "brass"
    if fam == "strings" or any(k in iid for k in _STRING_KW):
        return "bowed_strings"
    isPitchedPerc = (
        inst.clefSign != "percussion"
        and (
            int(inst.midiProgram) == 48
            or (9 <= int(inst.midiProgram) <= 16)
            or any(k in iid or k in iname or k in sound for k in _PITCHED_PERC_KW)
        )
    )
    if isPitchedPerc:
        return "pitched_percussion"
    return "unpitched_percussion"


def resolveInstrumentPhysics(inst: InstrumentSpec) -> ArchetypePhysicsProfile:
    """Resolve immutable acoustic & notational physics profile for an instrument spec."""
    return ARCHETYPE_PHYSICS[classifyInstrumentArchetype(inst)]


def resolvePresetPhysics(preset: InstrumentationPreset | None) -> dict[str, ArchetypePhysicsProfile]:
    """Map every `instrumentId` in `preset` to its inherited `ArchetypePhysicsProfile`."""
    if preset is None:
        return {}
    return {inst.id: resolveInstrumentPhysics(inst) for inst in preset.instruments}


def _uniqueInstruments(preset: InstrumentationPreset) -> list[InstrumentSpec]:
    if not preset.instruments:
        raise ValueError(f"InstrumentationPreset {preset.name!r} must contain at least one instrument")
    seen: set[str] = set()
    uniq: list[InstrumentSpec] = []
    for inst in preset.instruments:
        low = inst.id.lower()
        if low not in seen:
            seen.add(low)
            uniq.append(inst)
    return uniq


def _logicalPlayerKey(iidLower: str) -> str:
    for suf in _MULTI_STAFF_SUFFIXES:
        if iidLower.endswith(suf) and len(iidLower) > len(suf):
            return iidLower[: -len(suf)]
    return iidLower


def _hasPianoSoloist(uniqInsts: list[InstrumentSpec]) -> bool:
    for inst in uniqInsts:
        iid = inst.id.lower()
        iname = inst.name.lower()
        if "piano" in iid or "piano" in iname:
            return True
        if inst.family == "keyboard" and not any(k in iid or k in iname for k in ("organ", "harpsichord", "celesta")):
            return True
    return False


def _countLogicalPlayers(preset: InstrumentationPreset, uniqInsts: list[InstrumentSpec] | None = None) -> tuple[int, bool, bool]:
    uniq = _uniqueInstruments(preset) if uniqInsts is None else uniqInsts
    logical = max(1, len({_logicalPlayerKey(i.id.lower()) for i in uniq}))
    hasPianoOrHarp = any(
        i.family == "keyboard"
        or "piano" in i.id.lower()
        or "harp" in i.id.lower()
        or "pluck.harp" in i.musicxmlSound.lower()
        for i in uniq
    )
    hasPolySolo = hasPianoOrHarp or any(classifyInstrumentArchetype(i) == "hammered_plucked_poly" for i in uniq)
    return logical, hasPianoOrHarp, (logical == 1 and hasPolySolo)


def _selectPrimaryArchetype(
    uniqInsts: list[InstrumentSpec],
    logicalN: int,
) -> tuple[list[InstrumentArchetype], InstrumentArchetype]:
    counts: dict[InstrumentArchetype, int] = {}
    ordered: list[InstrumentArchetype] = []
    for inst in uniqInsts:
        arch = classifyInstrumentArchetype(inst)
        if arch not in ordered:
            ordered.append(arch)
        counts[arch] = counts.get(arch, 0) + 1
    if logicalN == 1 or len(counts) == 1:
        return ordered, ordered[0]
    best = max(counts.keys(), key=lambda a: (counts[a], -_ARCH_TIE_ORDER.index(a)))
    return ordered, best


def planFeatureRouting(
    preset: InstrumentationPreset,
    hallRt60Sec: float = 0.0,
    tuningCents: float = 0.0,
) -> FeatureRoutingPlan:
    if not (math.isfinite(tuningCents) and math.isfinite(hallRt60Sec)):
        raise ValueError("tuningCents and hallRt60Sec must be finite")

    uniqInsts = _uniqueInstruments(preset)
    logicalN, hasPianoOrHarp, isPureSoloPoly = _countLogicalPlayers(preset, uniqInsts=uniqInsts)
    hasPiano = _hasPianoSoloist(uniqInsts)
    archetypesOrd, primaryArch = _selectPrimaryArchetype(uniqInsts, logicalN)
    if logicalN == 1:
        tier: EnsembleTier = "tier_1b_solo_polyphonic" if isPureSoloPoly else "tier_1a_solo_melodic"
    else:
        tier = "tier_2_chamber" if logicalN <= 5 else "tier_3_orchestra"

    if tier == "tier_1b_solo_polyphonic":
        pitchFe: PitchFrontendMode = "transkun_piano" if hasPiano else "yourmt3_orchestra"
        circle2 = False
    elif tier == "tier_1a_solo_melodic":
        pitchFe = "yourmt3_orchestra"
        circle2 = False
    else:
        pitchFe = "dual_head_concerto" if hasPiano else "yourmt3_orchestra"
        circle2 = True

    return FeatureRoutingPlan(
        ensembleTier=tier,
        presetName=preset.name,
        presetInstrumentCount=len(uniqInsts),
        logicalPlayerCount=logicalN,
        archetypesPresent=archetypesOrd,
        primaryArchetype=primaryArch,
        hasPianoOrHarp=hasPianoOrHarp,
        tuningCentsDetected=round(float(tuningCents), 2),
        hallRt60Sec=round(float(hallRt60Sec), 3),
        pitchFrontend=pitchFe,
        enableRtreeCircle2FamilyPromotion=circle2,
    )
