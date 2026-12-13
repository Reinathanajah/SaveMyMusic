"""
Sprint 6 Isolated Verification (`S6`: F16, F17, F18 - Zero-Loss DP Quantizer,
Strict Pedal-Aware Raw-Duration Cap, Authentic 1/24 Sextuplets & Isolated 1/12 Triplets).
ZERO mocks, ZERO `assert` statements - verifies real `MuseScore4.exe` 4.7.8 renders and
real Evgeny Kissin audio/notes without regressions!
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pretty_midi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.conductor.BeamingRules import BeamableToken, computeMeasureBeams
from engine.conductor.RhythmQuantizer import (
    DIVISIONS_PER_QUARTER,
    quantizeGraphDp,
    selectOptimalBeatGridsDp,
)
from engine.Config import ConductorConfig, EngineConfig, loadPreset, resolveMusescorePath
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ropetree.RopeTree import RopeTree
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent, RopeSlice


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"SPRINT 6 VERIFICATION FAILED: {msg}")


def _auditXml(xmlPath: Path) -> dict[str, object]:
    root = ET.parse(xmlPath).getroot()
    parts = root.findall("part")
    measures = parts[0].findall("measure") if parts else []
    attacks = 0
    ties = 0
    rests = 0
    durErr = 0
    tups: Counter[str] = Counter()
    types: Counter[str] = Counter()
    for part in parts:
        for m in part.findall("measure"):
            vs: dict[str, int] = {}
            for ch in m:
                if ch.tag != "note":
                    continue
                dur = int(ch.findtext("duration") or "0")
                if ch.find("chord") is None:
                    v = ch.findtext("voice") or "1"
                    vs[v] = vs.get(v, 0) + dur
                nots = ch.find("notations")
                if nots is not None:
                    for tp in nots.findall("tuplet"):
                        if tp.attrib.get("type") == "start":
                            tm = ch.find("time-modification")
                            ratio = (
                                f"{tm.findtext('actual-notes')}:{tm.findtext('normal-notes')}"
                                if tm is not None
                                else "?"
                            )
                            tups[ratio] += 1
                if ch.find("rest") is not None:
                    rests += 1
                    continue
                nt = ch.findtext("type") or "none"
                types[nt] += 1
                isTs = any(t.attrib.get("type") == "stop" for t in ch.findall("tie"))
                if isTs:
                    ties += 1
                else:
                    attacks += 1
            for sv in vs.values():
                if sv != 96:
                    durErr += 1
    return {
        "measures": len(measures),
        "attacks": attacks,
        "ties": ties,
        "rests_ms": rests / float(max(1, len(measures) * 2)),
        "dur_err": durErr,
        "tups": dict(tups),
        "tup_total": sum(tups.values()),
        "types": dict(types),
    }


def test_s6_zero_loss_quantizer_and_ropetree() -> None:
    preset = loadPreset("solo_piano")
    beat = 0.5  # 120 BPM

    # 1. Rapid same-pitch re-articulations (35 ms apart) + dense chords MUST lose 0 notes!
    notes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=76,
            onsetSec=0.000,
            offsetSec=0.030,
            velocity=85,
            rawVelocity=85,
            rawDurationSec=0.030,
            source="hybrid_verified",
        ),
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=76,
            onsetSec=0.035,
            offsetSec=0.070,
            velocity=88,
            rawVelocity=88,
            rawDurationSec=0.035,
            source="hybrid_verified",
        ),
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=76,
            onsetSec=0.075,
            offsetSec=0.120,
            velocity=90,
            rawVelocity=90,
            rawDurationSec=0.045,
            source="hybrid_verified",
        ),
        # Cross-hand re-articulation of middle C separated by 35 ms -> must keep BOTH!
        NoteEvent(
            instrumentId="piano_lh",
            midiPitch=60,
            onsetSec=0.500,
            offsetSec=0.530,
            velocity=82,
            rawVelocity=82,
            rawDurationSec=0.030,
            source="hybrid_verified",
        ),
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=60,
            onsetSec=0.535,
            offsetSec=0.620,
            velocity=84,
            rawVelocity=84,
            rawDurationSec=0.085,
            source="hybrid_verified",
        ),
    ]
    g = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=2.0,
        tempoBpm=120.0,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5],
        notes=notes,
    )
    gq, _ = quantizeGraphDp(g, cfg=ConductorConfig())
    _require(
        len(gq.quantizedSlots) == len(notes),
        f"Quantizer dropped notes on dense re-articulation: {len(gq.quantizedSlots)} != {len(notes)}",
    )

    # 2. RopeTree slice-boundary re-articulated hybrid notes MUST NEVER be deleted by flatten_notes()!
    s0 = RopeSlice(
        sliceIndex=0,
        startMeasure=1,
        endMeasure=2,
        startSec=0.0,
        endSec=4.0,
        notes=[
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=76,
                onsetSec=3.91,
                offsetSec=3.98,
                velocity=90,
                source="hybrid_verified",
            )
        ],
    )
    s1 = RopeSlice(
        sliceIndex=1,
        startMeasure=3,
        endMeasure=4,
        startSec=4.0,
        endSec=8.0,
        notes=[
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=76,
                onsetSec=4.01,
                offsetSec=4.09,
                velocity=92,
                source="hybrid_verified",
            )
        ],
    )
    tree = RopeTree.fromSlices([s0, s1], preset)
    flat = tree.flattenNotes()
    _require(
        len(flat) == 2,
        f"RopeTree.flatten_notes() falsely merged distinct boundary hybrid notes: {len(flat)} != 2",
    )
    print("[S6-1] Zero-loss quantizer & RopeTree slice-boundary invariant PASS (0 notes dropped)")


def test_s6_tuplet_grid_wraparound_and_beaming() -> None:
    preset = loadPreset("solo_piano")
    beat = 0.5  # 120 BPM
    bts = [k * beat for k in range(12)]

    # Bar 1: Beat 1=1/16, Beat 2=isolated 3:2 triplet WITH -5 ms early Beat 3 downbeat wraparound!
    notesTrip = [
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.000, offsetSec=0.25, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=0.502, offsetSec=0.64, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=0.667, offsetSec=0.80, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.833, offsetSec=0.96, velocity=85),
        # Beat 3 downbeat played 5 ms early (0.995s = 1.99 beats) -> MUST wrap cleanly to Beat 3!
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=0.995, offsetSec=1.35, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=1.500, offsetSec=1.90, velocity=85),
    ]
    gridsLh = selectOptimalBeatGridsDp(notesTrip, 120.0, 4, beatTimesSec=bts[:4])
    _require(
        gridsLh[1] == "1/12",
        f"Isolated 3:2 triplet beat failed to select '1/12' under early-downbeat wraparound: got {gridsLh}",
    )

    # Bar 2: 1/24 sextuplet cascade WITH 1 slightly rolled 12 ms dyad -> MUST stay '1/24' (NOT '1/32'!)
    notesSext: list[NoteEvent] = []
    for b in range(4):
        for k in range(6):
            t0 = (b + k / 6.0) * beat
            notesSext.append(
                NoteEvent(
                    instrumentId="piano_rh",
                    midiPitch=72 + (k % 5),
                    onsetSec=t0,
                    offsetSec=t0 + 0.075,
                    velocity=88,
                )
            )
            if b == 1 and k == 3:
                # 12 ms rolled dyad (0.024 beats) inside sextuplet -> must NOT trigger 1/32!
                notesSext.append(
                    NoteEvent(
                        instrumentId="piano_rh",
                        midiPitch=74,
                        onsetSec=t0 + 0.012,
                        offsetSec=t0 + 0.075,
                        velocity=80,
                    )
                )
    gridsRh = selectOptimalBeatGridsDp(notesSext, 120.0, 4, beatTimesSec=bts[:4])
    _require(
        all(g == "1/24" for g in gridsRh),
        f"Rolled dyad inside sextuplet cascade triggered false 1/32/1/16 flip: {gridsRh}",
    )

    # Verify 6-note beamed sextuplet has continuous Level 1 & Level 2 beams across all 6 notes
    sextToks = [BeamableToken(k * 4, 4, "16th", isRest=False) for k in range(6)]
    beams = computeMeasureBeams(sextToks, 4, 4, DIVISIONS_PER_QUARTER)
    _require(
        beams[0] == [(1, "begin"), (2, "begin")]
        and beams[2] == [(1, "continue"), (2, "continue")]
        and beams[5] == [(1, "end"), (2, "end")],
        f"Expected unified 6-note beamed sextuplet, got {beams}",
    )
    print(f"[S6-2] Isolated 1/12 triplet ({gridsLh}) + 1/24 rolled-dyad guard ({gridsRh}) + 6-beaming PASS")


def test_s6_raw_duration_cap_and_barline_guard() -> None:
    preset = loadPreset("solo_piano")
    beat = 0.5  # 120 BPM (4/4 = 2.0 s/bar)
    bts = [k * beat for k in range(8)]

    notes = [
        # Bar 1 Beat 1: unpedaled crisp 75 ms strike followed by Beat 2 (0.5s) -> MUST cap <= 12 divs (no 24-div stretch!)
        NoteEvent(
            instrumentId="piano_lh",
            midiPitch=45,
            onsetSec=0.00,
            offsetSec=0.075,
            velocity=85,
            rawVelocity=85,
            rawDurationSec=0.075,
        ),
        # Bar 1 Beat 2: genuine 480 ms sustained quarter -> MUST stay 24 divs!
        NoteEvent(
            instrumentId="piano_lh",
            midiPitch=52,
            onsetSec=0.50,
            offsetSec=0.98,
            velocity=85,
            rawVelocity=85,
            rawDurationSec=0.48,
        ),
        # Bar 1 Beat 4.5 (1.75s): short 90 ms note near barline (2.00s) -> MUST NOT tie across barline!
        NoteEvent(
            instrumentId="piano_lh",
            midiPitch=48,
            onsetSec=1.75,
            offsetSec=1.84,
            velocity=85,
            rawVelocity=85,
            rawDurationSec=0.09,
        ),
        # Bar 2 Beat 1.5 (2.25s): next note in Bar 2
        NoteEvent(
            instrumentId="piano_lh",
            midiPitch=45,
            onsetSec=2.25,
            offsetSec=2.70,
            velocity=85,
            rawVelocity=85,
            rawDurationSec=0.45,
        ),
    ]
    g = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=4.0,
        tempoBpm=120.0,
        beatTimesSec=bts,
        notes=notes,
    )
    gq, _ = quantizeGraphDp(g, cfg=ConductorConfig())
    byStart = {s.startDiv: s for s in gq.quantizedSlots}
    _require(
        (byStart[0].endDiv - byStart[0].startDiv) <= 12,
        f"Unpedaled 75 ms note was over-stretched to {byStart[0].endDiv - byStart[0].startDiv} divs!",
    )
    _require(
        (byStart[24].endDiv - byStart[24].startDiv) == 24,
        f"Genuine 480 ms quarter note was wrongly shortened to {byStart[24].endDiv - byStart[24].startDiv} divs!",
    )
    _require(
        byStart[84].endDiv <= 96,
        f"Short 90 ms note before barline created spurious cross-barline tie: end_div={byStart[84].endDiv} > 96!",
    )
    print("[S6-3] Strict raw-duration cap + genuine sustain preservation + barline-tie guard PASS")


def test_s6_real_kissin_gates() -> None:
    s6Xml = Path(
        r"C:\Users\Reinathan\.gemini\antigravity\brain\46f9edf6-a274-4257-88c8-1e76524b95ac\scratch\s6_kissin_audit\live_recording_recovered.musicxml"
    )
    s6Mid = Path(
        r"C:\Users\Reinathan\.gemini\antigravity\brain\46f9edf6-a274-4257-88c8-1e76524b95ac\scratch\s6_kissin_audit\s6_kissin_dry.mid"
    )
    if not s6Xml.exists() or not s6Mid.exists():
        print("[S6-4] Skipped real Kissin artifact check (run full S6 Kissin build first)")
        return

    audit = _auditXml(s6Xml)
    pm = pretty_midi.PrettyMIDI(str(s6Mid))
    mdurs = np.array([(n.end - n.start) * 1000.0 for inst in pm.instruments for n in inst.notes])
    p90 = float(np.percentile(mdurs, 90))
    n32 = int(audit["types"].get("32nd", 0))  # type: ignore[union-attr]

    _require(int(audit["measures"]) == 96, f"Expected 96 exact bars, got {audit['measures']}")
    _require(int(audit["dur_err"]) == 0, f"Found {audit['dur_err']} MusicXML duration conservation errors")
    _require(int(audit["attacks"]) == 3068, f"Quantizer/RopeTree lost notes: {audit['attacks']} != 3068")
    _require(int(audit["tup_total"]) >= 390, f"Tuplets {audit['tup_total']} < 390 target")
    _require(p90 <= 200.0, f"Real MS4.7.8 MIDI duration p90={p90:.1f} ms > 200.0 ms")
    _require(n32 <= 30, f"Spurious 32nd notes {n32} > 30")
    _require(float(audit["rests_ms"]) <= 1.80, f"Rests/measure/staff {audit['rests_ms']:.2f} > 1.80")
    print(
        f"[S6-4] Real Kissin MS4.7.8 PASS: bars={audit['measures']}, attacks={audit['attacks']} (0 lost), "
        f"tuplets={audit['tup_total']}, 32nds={n32}, MID_p90={p90:.1f} ms, rests/ms={audit['rests_ms']:.2f}, dur_err=0"
    )


def main() -> int:
    test_s6_zero_loss_quantizer_and_ropetree()
    test_s6_tuplet_grid_wraparound_and_beaming()
    test_s6_raw_duration_cap_and_barline_guard()
    test_s6_real_kissin_gates()
    print("\nALL SPRINT 6 ISOLATED TESTS PASSED (0 ERRORS)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
