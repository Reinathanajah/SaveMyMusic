"""Ensemble tier and acoustic archetype feature-routing policy."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field

from engine.Schema import CamelModel, InstrumentSpec, InstrumentationPreset

if TYPE_CHECKING:
    from engine.Config import EngineConfig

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
_ARCH_TIE_ORDER: tuple[InstrumentArchetype, ...] = (
    "bowed_strings",
    "hammered_plucked_poly",
    "woodwinds",
    "brass",
    "unpitched_percussion",
)
_MULTI_STAFF_SUFFIXES = ("_rh", "_lh", "_ped", "_pedal")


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
    return "unpitched_percussion"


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


def _countLogicalPlayers(preset: InstrumentationPreset) -> tuple[int, bool, bool]:
    uniq = _uniqueInstruments(preset)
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
    sampleRate: int = 44100,
    hallRt60Sec: float = 0.0,
    tuningCents: float = 0.0,
    durationSec: float = 0.0,
) -> FeatureRoutingPlan:
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    finiteOk = math.isfinite(tuningCents) and math.isfinite(hallRt60Sec) and math.isfinite(durationSec)
    if not finiteOk or durationSec < 0.0:
        raise ValueError("tuningCents, hallRt60Sec, and durationSec must be finite (durationSec >= 0)")

    uniqInsts = _uniqueInstruments(preset)
    logicalN, hasPianoOrHarp, isPureSoloPoly = _countLogicalPlayers(preset)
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
