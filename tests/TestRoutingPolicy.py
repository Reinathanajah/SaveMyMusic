"""Unit tests for lean `RoutingPolicy` (`classifyInstrumentArchetype`, `_countLogicalPlayers`, `planFeatureRouting`)."""
from __future__ import annotations

import pytest

from engine.conductor.RoutingPolicy import (
    ARCHETYPE_PHYSICS,
    _countLogicalPlayers,
    classifyInstrumentArchetype,
    isPedaledInstrumentId,
    planFeatureRouting,
    resolveInstrumentPhysics,
    resolvePresetPhysics,
)
from engine.Config import loadPreset
from engine.Schema import InstrumentationPreset, InstrumentSpec


def _spec(iid: str, name: str, fam: str, sound: str, prog: int = 1, lo: int = 36, hi: int = 96) -> InstrumentSpec:
    return InstrumentSpec(
        id=iid, name=name, abbreviation=iid[:3], family=fam,  # type: ignore[arg-type]
        musicxmlSound=sound, midiProgram=prog, midiMin=lo, midiMax=hi,
    )


def test_archetype_classification_and_logical_player_counts() -> None:
    assert classifyInstrumentArchetype(_spec("timpani", "Timpani", "percussion", "drum.timpani", 48)) == "pitched_percussion"
    drumSpec = InstrumentSpec(
        id="drums", name="Drum Set", abbreviation="Drs.", family="percussion",
        musicxmlSound="drum.group.set", midiProgram=128, clefSign="percussion", clefLine=2, midiMin=35, midiMax=81,
    )
    assert classifyInstrumentArchetype(drumSpec) == "unpitched_percussion"
    assert classifyInstrumentArchetype(_spec("basset_horn", "Basset Horn", "woodwinds", "wind.reed.clarinet.basset", 72)) == "woodwinds"
    assert classifyInstrumentArchetype(_spec("alto_sax", "Alto Saxophone", "woodwinds", "wind.reed.saxophone.alto", 66)) == "woodwinds"
    assert classifyInstrumentArchetype(_spec("classical_guitar", "Classical Guitar", "strings", "pluck.guitar.nylon-string", 25)) == "hammered_plucked_poly"

    soloHarp = InstrumentationPreset(name="solo_harp", instruments=[
        _spec("harp_rh", "Harp RH", "strings", "pluck.harp", 47),
        _spec("harp_lh", "Harp LH", "strings", "pluck.harp", 47),
    ])
    soloOrgan = InstrumentationPreset(name="solo_organ", instruments=[
        _spec("organ_rh", "Organ RH", "keyboard", "keyboard.organ", 20),
        _spec("organ_lh", "Organ LH", "keyboard", "keyboard.organ", 20),
        _spec("organ_ped", "Organ Pedal", "keyboard", "keyboard.organ", 20),
    ])
    assert _countLogicalPlayers(soloHarp)[0] == 1
    assert _countLogicalPlayers(soloOrgan)[0] == 1
    assert planFeatureRouting(soloHarp).ensembleTier == "tier_1b_solo_polyphonic"
    assert planFeatureRouting(soloOrgan).ensembleTier == "tier_1b_solo_polyphonic"

    dupPreset = InstrumentationPreset.model_construct(name="dup_vln", instruments=[
        _spec("Violin_1", "Violin 1", "strings", "strings.violin", 41),
        _spec("violin_1", "Violin 1", "strings", "strings.violin", 41),
    ])
    assert _countLogicalPlayers(dupPreset)[0] == 1


def test_frontend_routing_solo_piano_cello_symphony_and_concerto() -> None:
    assert planFeatureRouting(loadPreset("solo_piano")).pitchFrontend == "transkun_piano"

    # Solo cello & chamber strings route directly to YourMT3+
    celloPlan = planFeatureRouting(loadPreset("solo_cello"))
    assert celloPlan.ensembleTier == "tier_1a_solo_melodic"
    assert celloPlan.pitchFrontend == "yourmt3_orchestra"

    symphonyWithHarp = InstrumentationPreset(name="symphony_harp", instruments=[
        _spec("flute_1", "Flute 1", "woodwinds", "wind.flutes.flute", 74),
        _spec("violin_1", "Violin 1", "strings", "strings.violin", 41),
        _spec("violin_2", "Violin 2", "strings", "strings.violin", 41),
        _spec("viola", "Viola", "strings", "strings.viola", 42),
        _spec("cello", "Cello", "strings", "strings.cello", 43),
        _spec("harp", "Harp", "strings", "pluck.harp", 47),
    ])
    symPlan = planFeatureRouting(symphonyWithHarp)
    assert symPlan.primaryArchetype == "bowed_strings"
    assert symPlan.pitchFrontend == "yourmt3_orchestra"

    pianoConcerto = InstrumentationPreset(name="piano_concerto", instruments=[
        _spec("piano_rh", "Piano RH", "keyboard", "keyboard.piano", 1),
        _spec("piano_lh", "Piano LH", "keyboard", "keyboard.piano", 1),
        _spec("violin_1", "Violin 1", "strings", "strings.violin", 41),
        _spec("viola", "Viola", "strings", "strings.viola", 42),
        _spec("cello", "Cello", "strings", "strings.cello", 43),
    ])
    assert planFeatureRouting(pianoConcerto).pitchFrontend == "dual_head_concerto"

    with pytest.raises(ValueError):
        planFeatureRouting(InstrumentationPreset.model_construct(name="empty", instruments=[]))
    with pytest.raises(ValueError):
        planFeatureRouting(loadPreset("solo_cello"), tuningCents=float("nan"))
    with pytest.raises(ValueError):
        planFeatureRouting(loadPreset("solo_cello"), hallRt60Sec=float("inf"))

    # Verify all 6 Phase 2 anchor/symphonic presets load and route to expected archetypes & tiers
    for pName, expTier, expArch in (
        ("solo_horn", "tier_1a_solo_melodic", "brass"),
        ("solo_clarinet", "tier_1a_solo_melodic", "woodwinds"),
        ("solo_flute", "tier_1a_solo_melodic", "woodwinds"),
        ("solo_timpani", "tier_1a_solo_melodic", "pitched_percussion"),
        ("solo_drums", "tier_1a_solo_melodic", "unpitched_percussion"),
        ("symphonic_orchestra_percussion", "tier_3_orchestra", "bowed_strings"),
    ):
        plan = planFeatureRouting(loadPreset(pName))
        assert plan.ensembleTier == expTier and plan.primaryArchetype == expArch and plan.pitchFrontend == "yourmt3_orchestra"
    symPlan2 = planFeatureRouting(loadPreset("symphonic_orchestra_percussion"))
    assert "pitched_percussion" in symPlan2.archetypesPresent and "unpitched_percussion" in symPlan2.archetypesPresent


def test_archetype_physics_table_and_preset_inheritance() -> None:
    assert set(ARCHETYPE_PHYSICS.keys()) == {
        "hammered_plucked_poly", "bowed_strings", "woodwinds",
        "brass", "pitched_percussion", "unpitched_percussion",
    }
    symPhys = resolvePresetPhysics(loadPreset("symphonic_orchestra_percussion"))
    assert symPhys["cello"].allowArpeggiate is True and symPhys["cello"].sustainedFractureHfDb == 2.5
    assert symPhys["horn"].allowArpeggiate is False and symPhys["horn"].accentVelDeltaMin == 18
    assert symPhys["clarinet"].allowArpeggiate is False and symPhys["clarinet"].hardRefractorySec == 0.040
    assert symPhys["timpani"].allowCadenza is False and symPhys["timpani"].allowLegatoSlur is False and symPhys["timpani"].isKeyless is True
    assert symPhys["percussion"].allowStaccato is False and symPhys["percussion"].isUnpitched is True and symPhys["percussion"].hardRefractorySec == 0.028
    assert resolvePresetPhysics(None) == {}
    assert resolveInstrumentPhysics(loadPreset("solo_piano").instruments[0]).allowArpeggiate is True
    assert isPedaledInstrumentId("piano_lh") is True and isPedaledInstrumentId("harp") is True
    assert isPedaledInstrumentId("cello") is False and isPedaledInstrumentId("drums") is False

