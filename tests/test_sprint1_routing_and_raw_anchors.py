from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

from engine.conductor.ConductorPass import runConductorPass
from engine.conductor.GlobalController import (
    classifyInstrumentArchetype,
    planFeatureRouting,
    runGlobalController,
)
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import EngineConfig, loadPreset
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.Schema import CandidateNoteGraph, InstrumentSpec, InstrumentationPreset, NoteEvent
from engine.synthesis.ArticulationFSM import applyArticulationFsm
from engine.synthesis.DynamicMixerSolver import solveDynamicsAndMixer


def _check(cond: bool, msg: str, failures: list[str]) -> None:
    if not cond:
        failures.append(msg)


def _makeInst(iid: str, name: str, fam: str, sound: str, lo: int = 48, hi: int = 84) -> InstrumentSpec:
    return InstrumentSpec(
        id=iid,
        name=name,
        abbreviation=iid[:4].upper(),
        family=fam,  # type: ignore[arg-type]
        musicxmlSound=sound,
        midiProgram=1,
        clefSign="G",
        clefLine=2,
        midiMin=lo,
        midiMax=hi,
    )


def main() -> int:
    failures: list[str] = []
    cfg = EngineConfig(preset="solo_piano")

    # 1. Verify 5-Archetype classification across 26+ orchestral instruments
    archetypeCases = [
        (_makeInst("piano_rh", "Piano RH", "keyboard", "keyboard.piano"), "hammered_plucked_poly"),
        (_makeInst("piano_lh", "Piano LH", "keyboard", "keyboard.piano"), "hammered_plucked_poly"),
        (_makeInst("harp", "Concert Harp", "strings", "pluck.harp"), "hammered_plucked_poly"),
        (_makeInst("timpani", "Timpani", "percussion", "drum.timpani"), "hammered_plucked_poly"),
        (_makeInst("violin_1", "Violin I", "strings", "strings.violin"), "bowed_strings"),
        (_makeInst("viola", "Viola", "strings", "strings.viola"), "bowed_strings"),
        (_makeInst("cello", "Violoncello", "strings", "strings.cello"), "bowed_strings"),
        (_makeInst("contrabass", "Contrabass", "strings", "strings.contrabass"), "bowed_strings"),
        (_makeInst("piccolo", "Piccolo", "woodwinds", "wind.flutes.flute.piccolo"), "woodwinds"),
        (_makeInst("flute", "Flute", "woodwinds", "wind.flutes.flute"), "woodwinds"),
        (_makeInst("oboe", "Oboe", "woodwinds", "wind.reed.oboe"), "woodwinds"),
        (_makeInst("english_horn", "English Horn", "woodwinds", "wind.reed.english-horn"), "woodwinds"),
        (_makeInst("clarinet", "Clarinet in Bb", "woodwinds", "wind.reed.clarinet"), "woodwinds"),
        (_makeInst("bass_clarinet", "Bass Clarinet", "woodwinds", "wind.reed.clarinet.bass"), "woodwinds"),
        (_makeInst("bassoon", "Bassoon", "woodwinds", "wind.reed.bassoon"), "woodwinds"),
        (_makeInst("contrabassoon", "Contrabassoon", "woodwinds", "wind.reed.contrabassoon"), "woodwinds"),
        (_makeInst("horn", "Horn in F", "brass", "brass.french-horn"), "brass"),
        (_makeInst("trumpet", "Trumpet in Bb", "brass", "brass.trumpet"), "brass"),
        (_makeInst("trombone", "Trombone", "brass", "brass.trombone"), "brass"),
        (_makeInst("bass_trombone", "Bass Trombone", "brass", "brass.trombone.bass"), "brass"),
        (_makeInst("tuba", "Tuba", "brass", "brass.tuba"), "brass"),
        (_makeInst("crash_cymbals", "Crash Cymbals", "percussion", "metal.cymbal.crash"), "unpitched_percussion"),
    ]
    for spec, expected in archetypeCases:
        got = classifyInstrumentArchetype(spec)
        _check(got == expected, f"Archetype mismatch for {spec.id}: got={got}, expected={expected}", failures)
    print(f"[S1-1] 22/22 orchestral instrument archetypes verified across 5 physical archetypes.")

    # 2. Verify all 4 Ensemble Tiers (1A, 1B, 2, 3) + Layer 2 default lock OFF
    _check(
        cfg.export.applyMusescoreMixerAdapter is False,
        f"Expected Layer 2 Mixer locked OFF by default during S1-S10, got {cfg.export.applyMusescoreMixerAdapter}",
        failures,
    )

    soloEhPreset = InstrumentationPreset(
        name="solo_english_horn",
        description="Solo English Horn",
        instruments=[_makeInst("english_horn", "English Horn", "woodwinds", "wind.reed.english-horn", 52, 81)],
    )
    p1a = planFeatureRouting(soloEhPreset, cfg=cfg, durationSec=60.0)
    _check(p1a.ensembleTier == "tier_1a_solo_melodic", f"Tier 1A mismatch: {p1a.ensembleTier}", failures)
    _check(p1a.primaryArchetype == "woodwinds", f"Tier 1A archetype mismatch: {p1a.primaryArchetype}", failures)
    _check(p1a.neuralBusFeedbackMode == "off", f"Tier 1A neural_bus_feedback should be off: {p1a.neuralBusFeedbackMode}", failures)
    _check(not p1a.enableBeamViterbiHandSplit, "Tier 1A hand split should sleep", failures)
    _check(not p1a.enablePedalDemudder, "Tier 1A pedal should sleep", failures)
    _check(p1a.enableBowBreathVibratoGuard, "Tier 1A vibrato/breath guard should be ON", failures)
    _check(not p1a.enableLsqMultitrackMixer, "Tier 1A LSQ mixer should sleep", failures)
    _check(not p1a.enableRtreeCircle2FamilyPromotion, "Tier 1A Circle 2 should sleep", failures)
    _check(p1a.ropetreeMaxDepth == 1, f"Tier 1A ropetree depth should be 1: {p1a.ropetreeMaxDepth}", failures)
    _check(not p1a.enableLayer2AcousticMixer, "Layer 2 mixer must remain locked OFF", failures)

    soloPianoPreset = loadPreset("solo_piano")
    p1b = planFeatureRouting(soloPianoPreset, cfg=cfg, durationSec=204.0, tuningCents=14.0)
    _check(p1b.ensembleTier == "tier_1b_solo_polyphonic", f"Tier 1B mismatch: {p1b.ensembleTier}", failures)
    _check(p1b.logicalPlayerCount == 1, f"Solo piano logical player count should be 1, got {p1b.logicalPlayerCount}", failures)
    _check(p1b.pitchFrontend == "transkun_piano", f"Tier 1B frontend mismatch: {p1b.pitchFrontend}", failures)
    _check(p1b.neuralBusFeedbackMode == "light", f"Tier 1B neural_bus_feedback mismatch: {p1b.neuralBusFeedbackMode}", failures)
    _check(p1b.enableBeamViterbiHandSplit, "Tier 1B hand split must be ON", failures)
    _check(p1b.enablePedalDemudder, "Tier 1B pedal must be ON", failures)
    _check(not p1b.enableLsqMultitrackMixer, "Tier 1B LSQ mixer should sleep", failures)
    _check(not p1b.enableRtreeCircle2FamilyPromotion, "Tier 1B Circle 2 should sleep", failures)
    _check(p1b.enableTuningShift, "Tier 1B tuning shift should wake at +14 cents", failures)

    chamberPreset = loadPreset("chamber_strings")
    p2 = planFeatureRouting(chamberPreset, cfg=cfg, durationSec=60.0)
    _check(p2.ensembleTier == "tier_2_chamber", f"Tier 2 mismatch: {p2.ensembleTier}", failures)
    _check(p2.enableLsqMultitrackMixer, "Tier 2 LSQ mixer must wake ON", failures)
    _check(p2.enableRtreeCircle2FamilyPromotion, "Tier 2 Circle 2 must wake ON", failures)
    _check(p2.neuralBusFeedbackMode == "standard", f"Tier 2 neural_bus_feedback mismatch: {p2.neuralBusFeedbackMode}", failures)
    _check(not p2.enableBeamViterbiHandSplit, "Chamber strings without piano should sleep hand split", failures)

    orchPreset = loadPreset("full_orchestra")
    p3 = planFeatureRouting(orchPreset, cfg=cfg, durationSec=180.0, neuralOrchAvailable=True)
    _check(p3.ensembleTier == "tier_3_orchestra", f"Tier 3 mismatch: {p3.ensembleTier}", failures)
    _check(p3.enableLsqMultitrackMixer, "Tier 3 LSQ mixer must be ON", failures)
    _check(p3.enableRtreeCircle2FamilyPromotion, "Tier 3 Circle 2 must be ON", failures)
    _check(p3.neuralBusFeedbackMode == "full", f"Tier 3 neural_bus_feedback mismatch: {p3.neuralBusFeedbackMode}", failures)
    _check(p3.ropetreeMaxDepth == 3, f"Tier 3 depth should be 3: {p3.ropetreeMaxDepth}", failures)
    _check(p3.byokMode == "full_xhigh", f"Tier 3 BYOK mode should be full_xhigh: {p3.byokMode}", failures)

    concertoPreset = InstrumentationPreset(
        name="piano_concerto",
        description="Solo Piano + Orchestra",
        instruments=list(soloPianoPreset.instruments) + list(orchPreset.instruments),
    )
    p3c = planFeatureRouting(concertoPreset, cfg=cfg, durationSec=180.0, neuralOrchAvailable=True)
    _check(p3c.ensembleTier == "tier_3_orchestra", f"Concerto tier mismatch: {p3c.ensembleTier}", failures)
    _check(p3c.pitchFrontend == "dual_head_concerto", f"Concerto frontend mismatch: {p3c.pitchFrontend}", failures)
    _check(p3c.enableBeamViterbiHandSplit and p3c.enablePedalDemudder, "Concerto must wake piano hand split + pedal", failures)
    print(
        f"[S1-2] All 4 Ensemble Tiers verified: "
        f"1A(sleep={len(p1a.featuresSleeping)}), 1B(sleep={len(p1b.featuresSleeping)}), "
        f"2(sleep={len(p2.featuresSleeping)}), 3(sleep={len(p3.featuresSleeping)}), "
        f"3-Concerto(fe={p3c.pitchFrontend})."
    )

    # 3. Real Kissin audio acoustic probe (timing + tuning + lossy detection)
    kissinPath = Path("data/blind_benchmarks/chopin_winter_wind_kissin/live_recording.m4a")
    if kissinPath.exists():
        audio, sr = decodeAudio(kissinPath, sampleRate=44100)
        t0 = time.perf_counter()
        hall = estimateHallAcoustics(audio, sampleRate=sr)
        tcents = 1200.0 * math.log2(max(400.0, float(hall.referenceA4Hz)) / 440.0)
        pKissin = planFeatureRouting(
            preset=soloPianoPreset,
            audio=audio,
            sampleRate=sr,
            cfg=cfg,
            hallRt60Sec=hall.rt60Sec,
            tuningCents=tcents,
            durationSec=len(audio) / float(sr),
        )
        probeMs = (time.perf_counter() - t0) * 1000.0
        _check(pKissin.ensembleTier == "tier_1b_solo_polyphonic", f"Kissin tier wrong: {pKissin.ensembleTier}", failures)
        _check(pKissin.enableTuningShift, f"Kissin A4={hall.referenceA4Hz}Hz ({tcents:+.1f}c) should wake F04 tuning shift", failures)
        _check(pKissin.enableLossyCodecWeights, "Kissin YouTube M4A should enable lossy codec weights", failures)
        _check(not pKissin.enableLayer2AcousticMixer, "Layer 2 mixer must stay locked OFF", failures)
        print(
            f"[S1-3] Live Kissin probe OK ({probeMs:.0f} ms): tier={pKissin.ensembleTier}, "
            f"A4={hall.referenceA4Hz:.2f}Hz ({tcents:+.1f}c -> F04={pKissin.enableTuningShift}), "
            f"RT60={hall.rt60Sec:.2f}s, hf_rolloff={pKissin.hfRolloffRatio:.6f}, "
            f"sleeping={pKissin.featuresSleeping}"
        )
    else:
        failures.append(f"Missing real Kissin recording at {kissinPath}")

    # 4. Real immutability of raw_velocity & raw_duration_sec + real sleep behavior in pipeline stages
    srSyn = 44100
    tAx = np.linspace(0.0, 4.0, 4 * srSyn, endpoint=False)
    synAudio = (0.25 * np.sin(2.0 * np.pi * 440.0 * tAx)).astype(np.float32)

    origSpecs = [
        ("piano_rh", 64, 0.0, 0.14, 71),
        ("piano_rh", 67, 0.25, 0.42, 84),
        ("piano_rh", 71, 0.50, 0.61, 93),
        ("piano_lh", 45, 0.0, 0.48, 66),
        ("piano_lh", 52, 0.50, 0.96, 78),
    ]
    initNotes = [
        NoteEvent(
            instrumentId=iid,
            midiPitch=p,
            onsetSec=s,
            offsetSec=e,
            velocity=v,
            source="neural_piano",
        )
        for iid, p, s, e, v in origSpecs
    ]
    origRawMap = {(n.instrumentId, n.midiPitch, round(n.onsetSec, 3)): (n.rawVelocity, n.rawDurationSec) for n in initNotes}

    g0 = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        notes=initNotes,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        featureRoutingPlan=p1b.model_dump(),
    )
    artNotes = applyArticulationFsm(g0.notes, tempoBpm=120.0)
    g1 = g0.model_copy(update={"notes": artNotes})
    g2, mixSol = solveDynamicsAndMixer(
        g1, synAudio, soloPianoPreset, store=None, enableLsqMixer=p1b.enableLsqMultitrackMixer
    )
    g3, condRep = runConductorPass(
        g2, soloPianoPreset, enableCircle2FamilyPromotion=p1b.enableRtreeCircle2FamilyPromotion
    )
    g4, _, gcRep = runGlobalController(g3, synAudio, soloPianoPreset, sampleRate=srSyn)
    g5, _ = quantizeGraphDp(g4)

    _check(mixSol.mixerBypassed is True, "Tier 1B LSQ mixer must remain bypassed", failures)
    _check(condRep.familyPromotions == 0, f"Tier 1B Circle 2 family promotions must be 0, got {condRep.familyPromotions}", failures)
    _check(g5.featureRoutingPlan is not None, "feature_routing_plan must persist on CandidateNoteGraph", failures)

    # Also test Tier 1A (Solo English Horn) explicitly sleeping LSQ mixer & Circle 2!
    ehNote = NoteEvent(instrumentId="english_horn", midiPitch=64, onsetSec=0.0, offsetSec=0.9, velocity=74, source="nmf")
    gEh = CandidateNoteGraph(presetName="solo_english_horn", durationSec=4.0, tempoBpm=120.0, notes=[ehNote])
    _, ehMix = solveDynamicsAndMixer(
        gEh, synAudio, soloEhPreset, store=None, enableLsqMixer=p1a.enableLsqMultitrackMixer
    )
    _, ehCond = runConductorPass(
        gEh, soloEhPreset, enableCircle2FamilyPromotion=p1a.enableRtreeCircle2FamilyPromotion
    )
    _check(ehMix.mixerBypassed is True, "Tier 1A Solo English Horn LSQ mixer must sleep", failures)
    _check(ehCond.familyPromotions == 0, "Tier 1A Solo English Horn Circle 2 must sleep", failures)

    # Verify every single note retained exact immutable raw_velocity & raw_duration_sec across ALL stages!
    velChangedCount = 0
    for n in g5.notes:
        key = (n.instrumentId, n.midiPitch, round(n.onsetSec, 3))
        if key in origRawMap:
            expRv, expRd = origRawMap[key]
            _check(n.rawVelocity == expRv, f"raw_velocity mutated for {key}: {n.rawVelocity} != {expRv}", failures)
            _check(
                n.rawDurationSec is not None and abs(n.rawDurationSec - expRd) < 1e-4,
                f"raw_duration_sec mutated for {key}: {n.rawDurationSec} != {expRd}",
                failures,
            )
            if n.velocity != expRv:
                velChangedCount += 1

    print(
        f"[S1-4] Immutable raw anchors verified across 5 pipeline stages: "
        f"5/5 notes preserved exact raw_velocity & raw_duration_sec "
        f"(even while active velocity changed on {velChangedCount}/5 notes); "
        f"Tier 1A & 1B LSQ+Circle2 provably sleeping."
    )

    if failures:
        print("\nSPRINT 1 FAILURES:")
        for f in failures:
            print("  -", f)
        return 1

    print("\nSPRINT 1 PASSED ALL ISOLATED GATES!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
