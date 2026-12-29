from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from engine.conductor.ExcitationCurve import (
    computeDeconfoundedExcitationCurve,
    detectTransientSpikes,
)
from engine.conductor.HairpinPlaSolver import solvePlane2HairpinPlaDp
from engine.conductor.RoutingPolicy import MUSESOUNDS_1NOTE_DBFS, _MUSESOUNDS_DYN_ORDER
from engine.conductor.SphereHairpinBuilder import (
    buildDualEntitySphereHairpins,
    reconcileHairpinsToCalibratedDynamics,
    syncDualEntitySphereHairpins,
)
from engine.conductor.SymbolicLexicon import (
    applySymbolicLexiconWave10a,
    syncMultibarDynamicTexts,
)
from engine.conductor.TempoWaveSmoother import solveMusesoundsInverseBeatDynamics
from engine.Config import loadPreset
from engine.export.DirectionXMLBuilder import _appendDynamicDirection
from engine.export.ExportDirectionMaps import _buildExpressionMap, _buildPedalMaps
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.Schema import (
    CandidateNoteGraph,
    ExpressionEvent,
    HairpinEvent,
    InstrumentationPreset,
    InstrumentSpec,
    NoteEvent,
    PedalEvent,
    TransientDynamicEvent,
)
from engine.SchemaBase import SoftDnaSummary
from engine.SymbolicCatalog import (
    ABRSM_SYMBOL_CATALOG,
    CHARACTER_ARCHETYPES,
    classifyBarCharacterSymbol,
)


def test_p4d09_all_7_transients_schema_xml_roundtrip_and_emitter_fp_state() -> None:
    """[P4D-09] All 7 MusicXML 4.0 transients validate, roundtrip in XML without 'mf' rewrite, & reset playback dyn."""
    all7 = ("sf", "sfz", "sffz", "fz", "fp", "sfp", "rfz")
    for mk in all7:
        ev = TransientDynamicEvent(instrumentId="piano_rh", onsetSec=0.5, mark=mk, impulseDb=14.0)
        assert ev.mark == mk
        mEl = ET.Element("measure", number="1")
        _appendDynamicDirection(mEl, mk, staffNum=1)
        dynTags = [ch.tag for ch in mEl.findall("./direction/direction-type/dynamics/*")]
        assert dynTags == [mk], f"Transient {mk!r} rewritten to {dynTags}"

    mCollide = ET.Element("measure", number="1")
    lastPlay = ["f"]
    _emitVoiceMeasure(
        mCollide,
        events=[(0, 24, 60, False, False, "f", "none", 96, False), (24, 48, 62, False, False, "f", "none", 60, False)],
        measureDivs=96,
        voice=1,
        divisions=24,
        dynState=["p"],
        lastPlaybackDyn=lastPlay,
        transientDyns={0: "sfz", 24: "fp"},
        staffNum=1,
    )
    allDyns = [ch.tag for ch in mCollide.findall("./direction/direction-type/dynamics/*")]
    assert "f" in allDyns and "sfz" not in allDyns, f"Same-div transient collided with printed dyn: {allDyns}"
    assert "fp" in allDyns and lastPlay[0] == "p", f"fp did not restore lastPlaybackDyn to 'p': {lastPlay}, {allDyns}"


def test_p4d09_presto_220bpm_zero_false_fp_and_physical_pitch_decay() -> None:
    """[P4D-09] Presto 220 BPM (spb=0.273s) must emit 0 false fp from -100 dB tail; low strings decay slower than high."""
    sr = 22050
    spb = 60.0 / 220.0
    nBeats = 16
    totalSec = nBeats * spb
    t = np.arange(int(round(totalSec * sr)), dtype=np.float64) / float(sr)
    amp = np.full_like(t, 0.05)
    tSpike = 4 * spb
    amp[(t >= tSpike) & (t < tSpike + 0.40)] = 0.35
    audio = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    beatSpans = [(k * spb, (k + 1) * spb) for k in range(nBeats)]
    vels = [62] * 4 + [116, 112, 108, 104] + [64] * 8
    notes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=72, onsetSec=k * spb, offsetSec=(k + 1) * spb - 0.02, velocity=vels[k],
        )
        for k in range(nBeats)
    ]
    events = detectTransientSpikes(notes, audio, sr, beatSpans, leadInstrumentId="piano_rh")
    fpMarks = [e for e in events if e.mark in ("fp", "sfp")]
    assert fpMarks == [], f"Presto 220 BPM fabricated false fp/sfp from short tail window: {events}"

    ped = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=3.0)]
    spans4 = [(k * 0.5, (k + 1) * 0.5) for k in range(4)]
    _, nLow, _ = computeDeconfoundedExcitationCurve(
        [NoteEvent(instrumentId="piano_lh", midiPitch=33, onsetSec=0.0, offsetSec=0.25, velocity=80)],
        ped, spans4, np.full(4, -24.0), set(),
    )
    _, nHigh, _ = computeDeconfoundedExcitationCurve(
        [NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=0.0, offsetSec=0.25, velocity=80)],
        ped, spans4, np.full(4, -24.0), set(),
    )
    ratioLow = float(nLow[3]) / max(1e-6, float(nLow[0]))
    ratioHigh = float(nHigh[3]) / max(1e-6, float(nHigh[0]))
    assert ratioLow > ratioHigh * 1.4, f"Pitch-dependent string decay tau(p) missing: low={ratioLow:.3f}, high={ratioHigh:.3f}"


def test_p4d10_unified_plane1_coherence_zero_2rung_clashes_and_no_climax_cap() -> None:
    """[P4D-10] Outside subito breaks, |hidRank - visRank| <= 1 across all bars and ff climax reaches ff without mf/f cap."""
    nBars = 8
    bpb = 4
    nBeats = nBars * bpb
    beatSpans = [(k * 0.5, (k + 1) * 0.5) for k in range(nBeats)]
    printed = ["pp", "pp", "mp", "mf", "f", "ff", "ff", "pp"]
    rmsDb = np.array(
        [-42.0] * 8 + [-35.0] * 4 + [-30.0] * 4 + [-24.0] * 4 + [-18.0] * 8 + [-42.0] * 4,
        dtype=np.float64,
    )
    notes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=60 + (k % 5), onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.45,
            velocity=50 if k < 8 or k >= 28 else 108, dynamic=printed[k // bpb],
        )
        for k in range(nBeats)
    ]
    beatDyns, _ = solveMusesoundsInverseBeatDynamics(
        notes=notes, pedals=[], beatSpans=beatSpans, smoothBeatRmsDb=rmsDb,
        suddenBeats=set(), suddenBars={7}, beatsPerBar=bpb, printedBarDyns=printed,
    )
    lvRank = {lv: i for i, lv in enumerate(_MUSESOUNDS_DYN_ORDER)}
    for k, hidLv in enumerate(beatDyns):
        m = k // bpb
        if m == 7 and k == 28:
            continue
        visRank = lvRank[printed[m]]
        hidRank = lvRank[hidLv]
        assert abs(hidRank - visRank) <= 1, (
            f"2-rung printed-hidden clash at beat {k} (bar {m + 1}): vis={printed[m]} vs hid={hidLv}"
        )
    assert "ff" in beatDyns[20:28], f"Climax ff still capped below ff: {beatDyns[20:28]}"


def test_p4d11_pava_noisy_ramp_monotonic_16beat_gould_split_and_short_satie_swell() -> None:
    """[P4D-11] Noisy +0.8 dB ripple climb -> 0 alternating hairpins; 16-beat climb -> vis <= 10 beats + hidden; 3-beat swell lives."""
    table = MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"]
    levelDbs = np.array([table[lv] for lv in _MUSESOUNDS_DYN_ORDER], dtype=np.float64)

    nNoisy = 12
    ripple = np.array([0.0, 0.8, -0.4, 0.8, -0.4, 0.8, -0.4, 0.8, -0.4, 0.8, -0.4, 0.0], dtype=np.float64)
    yNoisy = np.linspace(-44.0, -34.0, nNoisy) + ripple
    segsNoisy = solvePlane2HairpinPlaDp(yNoisy, np.ones(nNoisy, dtype=bool), levelDbs, breakBeats=set())
    rampsNoisy = [s for s in segsNoisy if s.regime == "R"]
    assert len(rampsNoisy) >= 1 and all(s.endRank > s.startRank for s in rampsNoisy), (
        f"Noisy +0.8 dB ripple produced alternating ramps: {rampsNoisy}"
    )

    nLong = 18
    yLong = np.linspace(-48.0, -31.0, nLong)
    beatSpansLong = [(k * 0.5, (k + 1) * 0.5) for k in range(nLong)]
    dynsLong = ["pp", "pp", "p", "p", "p", "mp", "mp", "mp", "mf", "mf", "mf", "f", "f", "f", "ff", "ff", "ff", "ff"]
    hpsLong, nPrintLong, nPerfLong, _ = buildDualEntitySphereHairpins(
        beatPlaybackDynamics=dynsLong,
        beatSpans=beatSpansLong,
        smoothBeatRmsDb=yLong,
        printedBarDyns=["pp", "mp", "mf", "f", "ff"],
        suddenBeats=set(),
        suddenBars=set(),
        beatsPerBar=4,
        leadInstrumentId="piano_rh",
        excCurveLDyn=yLong,
        hasNotes=np.ones(nLong, dtype=bool),
    )
    visHps = [h for h in hpsLong if not h.hidden]
    assert len(visHps) >= 1 and all((h.endSec - h.startSec) / 0.5 <= 10.0 + 1e-6 for h in visHps), (
        f"16-beat crescendo exceeded Gould 10-beat visible cap: {visHps}"
    )
    assert all(h.wedgeType == "crescendo" for h in hpsLong), f"Alternating wedges inside monotonic climb: {hpsLong}"

    ySubRung = np.array([-44.0, -44.0, -43.2, -42.4, -41.7, -41.7, -41.7, -41.7], dtype=np.float64)
    spansSub = [(k * 0.5, (k + 1) * 0.5) for k in range(8)]
    dynsFlat = ["p"] * 8
    hpsSub, _, nPerfSub, _ = buildDualEntitySphereHairpins(
        beatPlaybackDynamics=dynsFlat,
        beatSpans=spansSub,
        smoothBeatRmsDb=ySubRung,
        printedBarDyns=["p", "p"],
        suddenBeats=set(),
        suddenBars=set(),
        beatsPerBar=4,
        leadInstrumentId="piano_rh",
        excCurveLDyn=ySubRung,
        hasNotes=np.ones(8, dtype=bool),
    )
    assert nPerfSub >= 1 and any(h.hidden and h.wedgeType == "crescendo" for h in hpsSub), (
        f"Sub-rung 3-beat swell killed instead of emitting hidden hairpin: {hpsSub}"
    )

    gRec = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0,
        beatTimesSec=[k * 0.5 for k in range(8)], beatTemposBpm=[120.0] * 8,
        beatPlaybackDynamics=dynsFlat, hairpins=hpsSub,
    )
    recOut = reconcileHairpinsToCalibratedDynamics(gRec)
    assert any(h.hidden for h in recOut.hairpins), f"reconcileHairpinsToCalibratedDynamics killed sub-rung hidden hairpin: {recOut.hairpins}"


def test_p4d12_quiet_satie_no_con_fuoco_all_42_symbols_reachable_and_3_lane_export() -> None:
    """[P4D-12] Quiet pp Satie -> 0 con fuoco; all 42 character words reachable; 16th pedal & 3-lane cresc. export."""
    beatTimes = [k * 0.8 for k in range(33)]
    notesSatie = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=64 + (k % 5), onsetSec=beatTimes[k],
            offsetSec=beatTimes[k] + 0.72, velocity=38 + (k % 10), articulation="legato",
        )
        for k in range(32)
    ]
    gSatie = CandidateNoteGraph(
        presetName="solo_piano", durationSec=beatTimes[-1], tempoBpm=75.0, keyMode="major",
        beatTimesSec=beatTimes, beatTemposBpm=[75.0] * 32, notes=notesSatie,
        softDnaSummary=SoftDnaSummary(dominantStyle="chopin", alphaBar=0.70),
    )
    from engine.coupled.StateTensor import StateTensor

    with StateTensor.openRun("cp4d_w3_satie", sampleRate=22050, durationSec=gSatie.durationSec) as z:
        z.commitSlot("excCurveLDyn", "GlobalController", np.full(32, -36.0, dtype=np.float64))
        outSatie, _ = applySymbolicLexiconWave10a(gSatie, loadPreset("solo_piano"), stateTensor=z)
    satieTexts = {e.text.lower() for e in outSatie.expressions}
    assert not (satieTexts & {"con fuoco", "feroce", "tempestoso", "marcatissimo"}), (
        f"Quiet pp Satie misclassified as fiery/heavy due to -11.5 dB re-centering: {satieTexts}"
    )

    allCharSyms = {e.symbol for e in ABRSM_SYMBOL_CATALOG if e.track == "character"}
    assert len(allCharSyms) == 42
    rng = np.random.default_rng(42)
    reached: set[str] = set()
    for era in ("baroque", "classical", "romantic", "modern"):
        for mode in ("major", "minor"):
            for _ in range(600):
                bpm = float(np.exp(rng.uniform(np.log(36.0), np.log(195.0))))
                lDyn = float(rng.uniform(-44.0, -6.0))
                nps = float(rng.uniform(0.5, 16.0))
                art = float(rng.uniform(-1.0, 1.0))
                pitch = float(rng.uniform(36.0, 88.0))
                poly = float(rng.uniform(1.0, 5.5))
                reached.add(classifyBarCharacterSymbol(bpm, lDyn, nps, art, pitch, poly, keyMode=mode, styleOrEra=era))
    missing = allCharSyms - reached
    assert len(missing) == 0, f"Unreachable character words ({len(missing)}/42): {sorted(missing)}"

    gExpr = CandidateNoteGraph(
        presetName="solo_piano", durationSec=8.0, tempoBpm=120.0, notes=[],
        expressions=[
            ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="dolce"),
            ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="cresc."),
            ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="pizz."),
        ],
    )
    eMap = _buildExpressionMap(gExpr, totalMeasures=4)
    assert set(eMap.get(("piano_rh", 0), [])) == {"dolce", "cresc.", "pizz."}, (
        f"3-lane expression map dropped cresc. alongside character word: {eMap}"
    )

    harpPreset = InstrumentationPreset(
        name="solo_harp",
        instruments=[
            InstrumentSpec(
                id="harp_solo", name="Harp", abbreviation="Hrp", family="strings",
                musicxmlSound="pluck.harp", midiProgram=47, midiMin=24, midiMax=103,
            )
        ],
    )
    gPed16 = CandidateNoteGraph(
        presetName="solo_harp", durationSec=4.0, tempoBpm=120.0, notes=[],
        pedals=[PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=0.125)],
    )
    pedMap16, _ = _buildPedalMaps(
        gPed16, measureDivs=96, totalMeasures=2, divisions=24, editorialUrtext=False,
        buckets={("harp_solo", 3, 0): [(0, 6, 48), (6, 96, 52)]}, preset=harpPreset,
    )
    assert "start" in pedMap16.get(0, {}).get(0, []) and "stop" in pedMap16.get(0, {}).get(6, []), (
        f"16th-note sustain release on dynamic non-piano staff erased: {pedMap16}"
    )


def test_p4d12_lagrangian_beta_bisection_covers_coda_and_post_rms_cresc_resync() -> None:
    """[P4D-12] Lagrangian betaSpan bisection covers full piece to coda without [:k] slice; post-RMS rescans cresc."""
    from engine.conductor.SymbolicLexicon import BAR_FEAT_DIM, solveSymbolicRegimeSpans

    nBars = 48
    feats = np.zeros((nBars, BAR_FEAT_DIM), dtype=np.float64)
    for b in range(nBars):
        if (b // 8) % 2 == 0:
            feats[b] = [-0.65, -5.0, 1.0, 0.35, 0.1, 1.2]
        else:
            feats[b] = [0.52, -2.1, 3.3, -0.1, 0.2, 2.2]
    spans = solveSymbolicRegimeSpans(feats, breakBars=set(), barModes=["minor"] * nBars, dominantEra="romantic", alphaBar=0.8)
    assert len(spans) <= max(2, nBars // 16)
    assert spans[0].startBar == 1 and spans[-1].endBar == nBars, f"Lagrangian spans truncated before coda: {spans}"

    gSync = CandidateNoteGraph(
        presetName="solo_piano", durationSec=16.0, tempoBpm=120.0,
        beatTimesSec=[k * 0.5 for k in range(33)],
        expressions=[ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="dim.")],
        hairpins=[
            HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=4.0, endSec=8.0, hidden=False),
            HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=8.0, endSec=12.0, hidden=True),
        ],
    )
    synced = syncMultibarDynamicTexts(gSync, loadPreset("solo_piano"))
    texts = {(e.measureNumber, e.text) for e in synced.expressions}
    assert (1, "dim.") not in texts and (3, "cresc.") in texts, f"Post-RMS cresc. resync failed: {texts}"

    nDip = 16
    yDip = np.linspace(-46.0, -32.0, nDip)
    dynsDip = ["p", "p", "mp", "mp", "f", "f", "f", "f", "mf", "mf", "f", "f", "ff", "ff", "ff", "ff"]
    hpsDip, _, _, _ = buildDualEntitySphereHairpins(
        beatPlaybackDynamics=dynsDip, beatSpans=[(k * 0.5, (k + 1) * 0.5) for k in range(nDip)],
        smoothBeatRmsDb=yDip, printedBarDyns=["p", "f", "mf", "ff"],
        suddenBeats=set(), suddenBars=set(), beatsPerBar=4, leadInstrumentId="piano_rh",
        excCurveLDyn=yDip, hasNotes=np.ones(nDip, dtype=bool),
    )
    visDip = [h for h in hpsDip if not h.hidden]
    assert len(visDip) >= 1 and all((h.endSec - h.startSec) / 0.5 <= 10.0 + 1e-6 for h in visDip)

