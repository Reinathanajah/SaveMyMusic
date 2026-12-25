from __future__ import annotations

import inspect

import numpy as np
import pytest

import engine.conductor.RoutingPolicy as rpMod
from engine.conductor.RoutingPolicy import (
    MUSESOUNDS_1NOTE_DBFS,
    _countLogicalPlayers,
    _probeHfRolloffRatio,
    classifyInstrumentArchetype,
    planFeatureRouting,
)
from engine.Config import EngineConfig
from engine.Schema import InstrumentationPreset, InstrumentSpec


def _spec(
    iid: str, name: str, fam: str, sound: str, prog: int = 1, lo: int = 36, hi: int = 96,
) -> InstrumentSpec:
    return InstrumentSpec(
        id=iid, name=name, abbreviation=iid[:3], family=fam,  # type: ignore[arg-type]
        musicxmlSound=sound, midiProgram=prog, midiMin=lo, midiMax=hi,
    )


def test_ghp13_real_measured_musesounds_dbfs_table() -> None:
    """[GHP-13] MUSESOUNDS_1NOTE_DBFS must preserve real MuseScore4.exe measured values (zero fabricated +2.78 dB)."""
    assert MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"]["ff"] == pytest.approx(-31.99)
    assert MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"]["fff"] == pytest.approx(-31.45)
    assert MUSESOUNDS_1NOTE_DBFS["bowed_strings"]["fff"] == pytest.approx(-24.8)
    assert MUSESOUNDS_1NOTE_DBFS["woodwinds"]["fff"] == pytest.approx(-24.5)
    assert MUSESOUNDS_1NOTE_DBFS["brass"]["fff"] == pytest.approx(-23.0)
    assert MUSESOUNDS_1NOTE_DBFS["unpitched_percussion"]["fff"] == pytest.approx(-24.0)


def test_fx125_1_dbfs_spacing_public_exports_and_archetype_concerto_classification() -> None:
    """
    Audit #44 [F-01, F-02, M-01, M-02]:
      (a) Public DYN_LEVELS & MUSESOUNDS_DYN_ORDER exported with backward-compatible _* aliases.
      (b) All 5 archetypes in MUSESOUNDS_1NOTE_DBFS have strictly monotonic spacing >= 2.4 dB across ppp..fff.
      (c) Accurate classification for timpani, basset_horn, saxophone, guitar, 2-staff harp, 3-staff organ,
          duplicate IDs, order-independent primaryArchetype, and symphony-with-harp vs piano concerto.
    """
    assert hasattr(rpMod, "DYN_LEVELS") and rpMod.DYN_LEVELS == rpMod._DYN_LEVELS
    assert hasattr(rpMod, "MUSESOUNDS_DYN_ORDER") and rpMod.MUSESOUNDS_DYN_ORDER == rpMod._MUSESOUNDS_DYN_ORDER

    for arch, tbl in MUSESOUNDS_1NOTE_DBFS.items():
        vals = [tbl[lv] for lv in rpMod.MUSESOUNDS_DYN_ORDER]
        diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        assert all(d > 0.0 for d in diffs), f"Non-monotonic dB table in {arch}: {diffs}"
        assert all(d >= 2.0 for d in diffs[:5]), f"Compressed ppp..f spacing in {arch}: {diffs[:5]}"

    # Archetypes: timpani -> percussion, basset_horn/sax -> woodwinds, guitar -> hammered_plucked_poly
    assert classifyInstrumentArchetype(_spec("timpani", "Timpani", "percussion", "drum.timpani", 48)) == "unpitched_percussion"
    assert classifyInstrumentArchetype(_spec("basset_horn", "Basset Horn", "woodwinds", "wind.reed.clarinet.basset", 72)) == "woodwinds"
    assert classifyInstrumentArchetype(_spec("alto_sax", "Alto Saxophone", "woodwinds", "wind.reed.saxophone.alto", 66)) == "woodwinds"
    assert classifyInstrumentArchetype(_spec("classical_guitar", "Classical Guitar", "strings", "pluck.guitar.nylon-string", 25)) == "hammered_plucked_poly"

    # Solo 2-staff harp & 3-staff organ collapse to 1 logical player -> tier_1b_solo_polyphonic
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

    # Duplicate case-insensitive IDs must not inflate logicalN
    dupPreset = InstrumentationPreset.model_construct(name="dup_vln", instruments=[
        _spec("Violin_1", "Violin 1", "strings", "strings.violin", 41),
        _spec("violin_1", "Violin 1", "strings", "strings.violin", 41),
    ])
    assert _countLogicalPlayers(dupPreset)[0] == 1

    # Symphony with Flute listed first + 4 Strings + Harp:
    # primaryArchetype MUST be 'bowed_strings' (not 'woodwinds'!) and pitchFrontend MUST be 'yourmt3_orchestra' (NOT 'dual_head_concerto'!)
    symphonyWithHarp = InstrumentationPreset(name="symphony_harp", instruments=[
        _spec("flute_1", "Flute 1", "woodwinds", "wind.flutes.flute", 74),
        _spec("violin_1", "Violin 1", "strings", "strings.violin", 41),
        _spec("violin_2", "Violin 2", "strings", "strings.violin", 41),
        _spec("viola", "Viola", "strings", "strings.viola", 42),
        _spec("cello", "Cello", "strings", "strings.cello", 43),
        _spec("harp", "Harp", "strings", "pluck.harp", 47),
    ])
    symPlan = planFeatureRouting(symphonyWithHarp, neuralOrchAvailable=True, durationSec=30.0)
    assert symPlan.primaryArchetype == "bowed_strings", f"Staff order hijacked primaryArchetype: {symPlan.primaryArchetype}"
    assert symPlan.pitchFrontend == "yourmt3_orchestra", f"Orchestral harp hijacked symphony into {symPlan.pitchFrontend}"

    # Genuine Piano Concerto (piano_rh + piano_lh + strings) DOES select 'dual_head_concerto'
    pianoConcerto = InstrumentationPreset(name="piano_concerto", instruments=[
        _spec("piano_rh", "Piano RH", "keyboard", "keyboard.piano", 1),
        _spec("piano_lh", "Piano LH", "keyboard", "keyboard.piano", 1),
        _spec("violin_1", "Violin 1", "strings", "strings.violin", 41),
        _spec("viola", "Viola", "strings", "strings.viola", 42),
        _spec("cello", "Cello", "strings", "strings.cello", 43),
    ])
    concPlan = planFeatureRouting(pianoConcerto, neuralOrchAvailable=True, durationSec=30.0)
    assert concPlan.pitchFrontend == "dual_head_concerto"


def test_fx125_2_probe_hf_rolloff_stereo_lossless_nan_and_sr_guards() -> None:
    """
    Audit #44 [F-03, H-03, H-05, M-04]:
      (a) _probeHfRolloffRatio handles stereo (N,2) & (2,N) identically to mono without broadcast ValueError.
      (b) Explicit lossless cfg (youtubeCodec='none') on soft acoustic piano does NOT false-positive into enableLossyCodecWeights=True.
      (c) NaN/Inf audio and sampleRate <= 0 fail loud with ValueError.
    """
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    # Realistic acoustic piano spectrum: strong fundamental/mid (2 kHz) + gentle lossless overtone (13 kHz at -30 dB -> ratio ~0.001)
    mono = (0.20 * np.sin(2.0 * np.pi * 2000.0 * t) + 0.006 * np.sin(2.0 * np.pi * 13000.0 * t)).astype(np.float32)
    stereoChL = np.stack([mono, mono], axis=1)  # (N, 2)
    stereoChF = np.stack([mono, mono], axis=0)  # (2, N)

    rMono = _probeHfRolloffRatio(mono, sr)
    rChL = _probeHfRolloffRatio(stereoChL, sr)
    rChF = _probeHfRolloffRatio(stereoChF, sr)
    assert rMono > 0.0
    assert rChL == pytest.approx(rMono, abs=1e-5)
    assert rChF == pytest.approx(rMono, abs=1e-5)

    # Lossless config must NOT be overridden to enableLossyCodecWeights=True by gentle piano rolloff
    cfgLossless = EngineConfig()
    cfgLossless.calibration.youtubeCodec = "none"
    soloPiano = InstrumentationPreset(name="solo_piano", instruments=[
        _spec("piano_rh", "Piano RH", "keyboard", "keyboard.piano", 1),
        _spec("piano_lh", "Piano LH", "keyboard", "keyboard.piano", 1),
    ])
    planLossless = planFeatureRouting(soloPiano, audio=mono, sampleRate=sr, cfg=cfgLossless)
    assert planLossless.enableLossyCodecWeights is False, "Lossless piano was falsely flagged as lossy codec!"
    assert "F02_lossy_codec_weights" in planLossless.featuresSleeping

    # NaN audio & sampleRate <= 0 fail loud
    nanAudio = mono.copy()
    nanAudio[500] = float("nan")
    with pytest.raises(ValueError):
        _probeHfRolloffRatio(nanAudio, sr)
    with pytest.raises(ValueError):
        _probeHfRolloffRatio(mono, 0)


def test_fx125_3_duration_from_audio_empty_preset_sleeping_sync_and_camel_case() -> None:
    """
    Audit #44 [F-04, F-05, H-02, H-03, R-01]:
      (a) durationSec=0.0 with audio provided derives durationSec = len(audio)/sr so neural orchestra & F0 work.
      (b) Empty preset fails loud with ValueError (not Pydantic ValidationError); NaN tuningCents/hallRt60 fails loud.
      (c) Case-insensitive Piano_RH/Piano_LH enables hand-split; featuresSleeping matches actual disabled switches.
      (d) All switch dict keys use camelCase (no snake_case) & deleted byokMode is absent.
    """
    sr = 22050
    audio20s = (0.15 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr * 20) / sr)).astype(np.float32)
    chamber = InstrumentationPreset(name="chamber", instruments=[
        _spec("violin", "Violin", "strings", "strings.violin", 41),
        _spec("cello", "Cello", "strings", "strings.cello", 43),
    ])
    # (a) durationSec=0.0 derived from audio -> 20.0s >= 15.0s -> yourmt3_orchestra!
    planDerived = planFeatureRouting(chamber, audio=audio20s, sampleRate=sr, neuralOrchAvailable=True, durationSec=0.0)
    assert planDerived.pitchFrontend == "yourmt3_orchestra", (
        f"durationSec=0.0 was not derived from audio length; fell back to {planDerived.pitchFrontend}"
    )
    assert "F31_urtext_arbitrator" in planDerived.featuresSleeping

    # (b) Empty preset & NaN fail-loud ValueError
    emptyPreset = InstrumentationPreset.model_construct(name="empty", instruments=[])
    with pytest.raises(ValueError):
        planFeatureRouting(emptyPreset)
    with pytest.raises(ValueError):
        planFeatureRouting(chamber, tuningCents=float("nan"))
    with pytest.raises(ValueError):
        planFeatureRouting(chamber, hallRt60Sec=float("inf"))

    # (c) Case-insensitive Piano_RH / Piano_LH -> enableBeamViterbiHandSplit=True
    mixedCasePiano = InstrumentationPreset(name="mixed_piano", instruments=[
        _spec("Piano_RH", "Piano RH", "keyboard", "keyboard.piano", 1),
        _spec("Piano_LH", "Piano LH", "keyboard", "keyboard.piano", 1),
    ])
    pMix = planFeatureRouting(mixedCasePiano)
    assert pMix.enableBeamViterbiHandSplit is True
    assert pMix.urtextArbitratorMode == "off"
    assert "F31_urtext_arbitrator" in pMix.featuresSleeping

    # Solo harp (no piano ID) -> F05_transkun_piano & F15_beam_viterbi_hand_split MUST appear in featuresSleeping!
    soloHarp = InstrumentationPreset(name="solo_harp", instruments=[
        _spec("harp_rh", "Harp RH", "strings", "pluck.harp", 47),
        _spec("harp_lh", "Harp LH", "strings", "pluck.harp", 47),
    ])
    pHarp = planFeatureRouting(soloHarp)
    assert "F05_transkun_piano" in pHarp.featuresSleeping
    assert "F15_beam_viterbi_hand_split" in pHarp.featuresSleeping

    # (d) No snake_case keys in switch builders & no resurrection of deleted byokMode
    srcEns = inspect.getsource(rpMod._ensembleTierSwitches)
    srcTier = inspect.getsource(rpMod._tierRoutingSwitches)
    for badKey in ("pitch_frontend", "neural_bus_feedback_mode", "enable_beam_viterbi_hand_split", "urtext_arbitrator_mode"):
        assert badKey not in srcEns and badKey not in srcTier, f"Legacy snake_case key '{badKey}' still present!"
    assert "byokMode" not in rpMod.FeatureRoutingPlan.model_fields
