"""Wave CP4D-7B RED->GREEN multi-regime unit tests: RC-03 dynamics/wedges/cadenza, RC-09 spelling, RC-10 clefs, RC-11a anatomy."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from engine.conductor.RoutingPolicy import MUSESOUNDS_1NOTE_DBFS, _MUSESOUNDS_DYN_ORDER
from engine.conductor.SphereHairpinBuilder import buildDualEntitySphereHairpins
from engine.conductor.TempoWaveSmoother import _stepInverseBeatDynamics
from engine.Config import EngineConfig, loadPreset
from engine.export.EngravingLayoutPass import _planSingleStaffBarClefs, planMidMeasureClefs
from engine.export.HarmonicPitchSpeller import spellPitchSequenceViterbi
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.export.WedgeDirectionPlanner import _splitSingleWedgeAtBarriers
from engine.Schema import CandidateNoteGraph, HairpinEvent, NoteEvent, OrnamentEvent
from engine.spectral.HandAnatomyCosts import _handPartitionCost


def _n(
    inst: str, pitch: int, onset: float, offset: float, vel: int = 80, dyn: str = "mf",
    ornId: str | None = None,
) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        velocity=vel,
        rawVelocity=vel,
        rawDurationSec=max(0.01, offset - onset),
        dynamic=dyn,
        ornamentId=ornId,
        confidence=0.95,
    )


def test_rc03_printed_bar_anchor_unity_and_no_beat0_to_beat1_whipsaw() -> None:
    """[RC-03a] Printed bar transitions anchor beatPlaybackDynamics at printedRank, killing Beat0->Beat1 whipsaws."""
    table = MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"]
    levelDbs = np.array([table[lv] for lv in _MUSESOUNDS_DYN_ORDER], dtype=np.float64)
    printed = ["p", "ff", "pp"]
    hasNotes = np.ones(12, dtype=bool)
    rmsDb = np.array(
        [-38.0, -37.0, -37.0, -37.0, -17.0, -16.5, -16.5, -16.5, -45.0, -44.0, -44.0, -44.0],
        dtype=np.float64,
    )
    beatDyns, _ = _stepInverseBeatDynamics(
        hasNotes, rmsDb, np.zeros(12), set(), levelDbs,
        climaxTotalSynDb=table["fff"], liveP95Db=-16.5, hysteresisDb=2.8,
        beatsPerBar=4, printedBarDyns=printed,
    )
    assert beatDyns[0] == "p" and beatDyns[1] == "p", f"Bar 1 Beat0->Beat1 whipsaw: {beatDyns[:4]}"
    assert beatDyns[4] == "ff" and beatDyns[5] == "ff", f"Bar 2 Beat0->Beat1 whipsaw: {beatDyns[4:8]}"
    assert beatDyns[8] == "pp" and beatDyns[9] == "pp", f"Bar 3 Beat0->Beat1 whipsaw: {beatDyns[8:12]}"


def test_rc03_uncut_wedge_slope_veto_zero_same_tick_tip_and_cadenza_close(tmp_path: Path) -> None:
    """[RC-03b] Uncut wedges reject inverted slope (ff > fff, p > mp); tips clear dynamics; wedges close before cadenza."""
    visB = {0: 7, 192: 6}
    hidB = {48: 8}
    assert _splitSingleWedgeAtBarriers(0, 48, "diminuendo", True, 24, visB, hidB, set()) == [], (
        "Uncut diminuendo ff(7)->fff(8) bypassed slope contradiction check"
    )
    assert _splitSingleWedgeAtBarriers(0, 48, "crescendo", True, 24, {0: 6}, {48: 5}, set()) == [], (
        "Uncut crescendo f(6)->mf(5) bypassed slope contradiction check"
    )

    preset = loadPreset("solo_piano")
    cfg = EngineConfig()
    notes: list[NoteEvent] = []
    for b in range(2):
        dyn = "ff" if b == 0 else "fff"
        for s in range(24):
            t0 = b * 2.0 + s * (2.0 / 24.0)
            notes.append(_n("piano_rh", 72 + (s % 6), t0, t0 + 0.06, 105, dyn=dyn))
        notes.append(_n("piano_lh", 45, b * 2.0, b * 2.0 + 1.9, 95, dyn=dyn))
    cadId = "cad_bar3"
    for k in range(26):
        t0 = 4.0 + k * (1.9 / 26.0)
        notes.append(_n("piano_rh", 60 + (k % 18), t0, t0 + 0.05, 100, dyn="fff", ornId=cadId))
        notes.append(_n("piano_lh", 36 + (k % 18), t0, t0 + 0.05, 100, dyn="fff", ornId=cadId))

    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=6.0,
        tempoBpm=120.0,
        beatTimesSec=[k * 0.5 for k in range(13)],
        beatPlaybackDynamics=["ff", "ff", "ff", "ff", "fff", "fff", "fff", "fff", "fff", "fff", "fff", "fff"],
        notes=notes,
        hairpins=[
            HairpinEvent(instrumentId="piano_rh", startSec=0.0, endSec=2.0, wedgeType="crescendo", hidden=False),
            HairpinEvent(instrumentId="piano_rh", startSec=3.0, endSec=5.0, wedgeType="crescendo", hidden=True),
        ],
        ornaments=[
            OrnamentEvent(
                ornamentId=cadId, ornamentType="cadenza_fioritura", instrumentId="piano_rh",
                anchorOnsetSec=4.0, startSec=4.0, endSec=5.95,
            ),
            OrnamentEvent(
                ornamentId=cadId, ornamentType="cadenza_fioritura", instrumentId="piano_lh",
                anchorOnsetSec=4.0, startSec=4.0, endSec=5.95,
            ),
        ],
    )
    xmlOut, _ = exportCandidateGraph(graph, preset, tmp_path / "rc03_full.musicxml", exportCfg=cfg.export)
    root = ET.parse(xmlOut).getroot()
    openWedges: set[str] = set()
    sameTickClashes: list[tuple[int, int]] = []
    for mIdx, m in enumerate(root.findall("./part/measure")):
        pos = 0
        dynTicks: set[int] = set()
        wedgeTicks: set[int] = set()
        for ch in m:
            if ch.tag == "backup":
                pos -= int(ch.findtext("duration", "0"))
            elif ch.tag == "forward":
                pos += int(ch.findtext("duration", "0"))
            elif ch.tag == "direction":
                off = int(round(float(ch.findtext("offset", "0"))))
                eff = pos + off
                for dt in ch.findall("direction-type"):
                    if dt.find("dynamics") is not None:
                        dynTicks.add(eff)
                    w = dt.find("wedge")
                    if w is not None:
                        wt = w.attrib.get("type", "")
                        num = w.attrib.get("number", "1")
                        wedgeTicks.add(eff)
                        if wt in ("crescendo", "diminuendo"):
                            openWedges.add(num)
                        elif wt == "stop":
                            openWedges.discard(num)
            elif ch.tag == "note" and ch.find("chord") is None and ch.find("grace") is None:
                pos += int(ch.findtext("duration", "0"))
        for d in sorted(dynTicks & wedgeTicks):
            sameTickClashes.append((mIdx + 1, d))
    assert not openWedges, f"Unclosed wedge leaked into cadenza/EOF: {openWedges}"
    assert not sameTickClashes, f"Dynamic & wedge tip shared same tick: {sameTickClashes}"


def test_rc03_silent_rest_beats_do_not_hold_hidden_wedges() -> None:
    """[RC-03c] Hairpins must trim trailing/leading silent rest beats even with decaying reverb tails."""
    y = np.array([-24.0, -25.0, -26.0, -29.0, -33.0, -37.0, -41.0, -45.0], dtype=np.float64)
    hasNotes = np.array([True, True, True, False, False, False, False, False], dtype=bool)
    spans = [(k * 0.5, (k + 1) * 0.5) for k in range(8)]
    hps, _, _, _ = buildDualEntitySphereHairpins(
        beatPlaybackDynamics=["f", "f", "mf", "mf", "mp", "p", "p", "pp"],
        beatSpans=spans, smoothBeatRmsDb=y, printedBarDyns=["f", "p"],
        suddenBeats=set(), suddenBars=set(), beatsPerBar=4, leadInstrumentId="piano_rh",
        excCurveLDyn=y, hasNotes=hasNotes,
    )
    assert all(h.endSec <= 1.5 + 1e-6 for h in hps), f"Wedge extended into silent rest beats: {hps}"


def test_rc09_leading_tone_tritone_and_consistent_descending_chromatic_spelling() -> None:
    """[RC-09] G3->[G#3,D4] spells G#3 in both A minor & C major; descending chromatic -> flats; F##4/C##4 intact."""
    dnaRom = SimpleNamespace(alphaBar=0.65, styleAffinities={"romantic": 0.90})
    for mode in ("minor", "major"):
        spAm = spellPitchSequenceViterbi([[55, 60], [56, 62]], keyFifths=0, keyMode=mode, softDnaSummary=dnaRom)
        assert ("G", 1, 3) in spAm[1], f"{mode} G3->[G#3,D4] regressed to Ab3: {spAm}"

    descChromatic = [[p] for p in range(64, 44, -1)]
    spDesc = spellPitchSequenceViterbi(descChromatic, keyFifths=0, keyMode="minor", softDnaSummary=dnaRom)
    alts = [s[0][1] for s in spDesc if s[0][1] != 0]
    assert alts and all(a == -1 for a in alts), f"Descending chromatic run mixed sharps and flats: {spDesc}"

    spDouble = spellPitchSequenceViterbi([[68, 59], [67, 58], [68, 59]], keyFifths=4, keyMode="major", softDnaSummary=dnaRom)
    assert spDouble[1][0] == ("F", 2, 4), f"G#4-F##4-G#4 neighbor broke double sharp: {spDouble}"


def test_rc10_single_beat_opening_lh_treble_clef_with_midbar_bass_return() -> None:
    """[RC-10] High Beat-1 LH run (min>=60, max>=69) opens in treble clef even when next bar is bass, & returns mid-bar."""
    barPrev = [(0, 24, 36), (24, 48, 31), (48, 72, 36), (72, 96, 28)]
    barHighOpen = [
        (0, 4, 69), (4, 8, 64), (8, 12, 67), (12, 16, 61), (16, 20, 65), (20, 24, 61),
        (24, 36, 58), (36, 48, 55),
        (48, 60, 60), (60, 72, 52),
        (72, 84, 55), (84, 96, 46),
    ]
    barNext = [(0, 24, 40), (24, 48, 45), (48, 72, 40), (72, 96, 33)]
    barClefs = _planSingleStaffBarClefs([barPrev, barHighOpen, barNext], initClef=("F", "4"), isRh=False)
    assert barClefs[1] == ("G", "2"), f"High Beat-1 LH bar cancelled back to bass clef: {barClefs}"
    mid = planMidMeasureClefs(barHighOpen, startClef=("G", "2"), measureDivs=96, divisions=24, nextBarClef=("F", "4"))
    assert 72 in mid and mid[72] == ("F", "4"), f"High Beat-1 LH bar failed mid-bar return to bass clef: {mid}"


def test_rc11a_protect_lh_anchor_on_wave_reset_and_keep_compact_lh_chord_intact() -> None:
    """[RC-11a] (1) Compact 1-octave LH chord under distant RH stays in LH; (2) Active LH stream keeps Beat-1 reset anchor."""
    cIntact = _handPartitionCost(
        [64, 69, 72, 76], [], prevLh=83.0, prevRh=93.0, dtLh=0.10, dtRh=0.08,
        lhStreaming=True, rhStreaming=True,
    )
    cSplit = _handPartitionCost(
        [64, 69, 72], [76], prevLh=83.0, prevRh=93.0, dtLh=0.10, dtRh=0.08,
        lhStreaming=True, rhStreaming=True,
    )
    assert cIntact < cSplit, f"Distant RH (A6=93) tore E5(76) off compact LH chord: intact={cIntact:.2f} vs split={cSplit:.2f}"

    cKeep = (
        _handPartitionCost([72], [79, 82], prevLh=36.0, prevRh=73.0, dtLh=0.08, dtRh=0.50, lhStreaming=True, lhDominantFast=True)
        + _handPartitionCost([67], [], prevLh=72.0, prevRh=80.5, dtLh=0.08, dtRh=0.08, lhStreaming=True, lhDominantFast=True)
    )
    cSteal = (
        _handPartitionCost([], [72, 79, 82], prevLh=36.0, prevRh=73.0, dtLh=0.08, dtRh=0.50, lhStreaming=True, lhDominantFast=True)
        + _handPartitionCost([67], [], prevLh=36.0, prevRh=77.0, dtLh=0.16, dtRh=0.08, lhStreaming=True, lhDominantFast=True)
    )
    assert cKeep < cSteal, f"RH stole LH Beat-1 wave-reset anchor C5 (prevRh=73): keep={cKeep:.2f} vs steal={cSteal:.2f}"
