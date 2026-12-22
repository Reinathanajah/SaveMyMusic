from __future__ import annotations

from pathlib import Path

import mido
import numpy as np
import pytest

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import loadPreset
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.spectral.PedalCleaner import _demudPedalsHarmonicHalfpedal
from tests._audio_helpers import SR, synthesizeHarmonicTone
from tests._xml_helpers import parseXmlRootNoNs


def _buildSprint3Fixture() -> tuple[list[NoteEvent], list[PedalEvent], np.ndarray]:
    """Build 10.0s piano arpeggio/root/scale fixture with real exponential RT60=1.93s reverb audio."""
    durationSec = 10.0
    nSamples = int(round(durationSec * SR))
    audio = np.zeros(nSamples, dtype=np.float32)

    notes: list[NoteEvent] = [
        # Bars 1-2 (0..2s): A minor arpeggio A2 (45) + E3 (52) + C3 (48) + E3 (52) — soft (median vel=75)
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.0, offsetSec=0.5, velocity=80, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=0.4, offsetSec=0.8, velocity=74, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.9, offsetSec=1.3, velocity=72, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=1.4, offsetSec=1.9, velocity=76, source="neural_piano"),
        # Bars 3-4 (4..8s): structural bass roots A2 (45) -> D2 (38) -> E2 (40) — forte (median vel=88)
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=4.0, offsetSec=5.5, velocity=86, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=38, onsetSec=5.8, offsetSec=6.8, velocity=88, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=40, onsetSec=7.0, offsetSec=7.9, velocity=88, source="neural_piano"),
    ]
    # Bars 5-6 (8..9s): rapid 20 notes/sec ascending A minor scale -> sustain MUST lift
    scalePitches = [45, 47, 48, 50, 52, 54, 56, 57, 59, 60, 62, 64, 66, 68, 69, 71, 72, 74, 76, 78]
    for i, p in enumerate(scalePitches):
        t0 = 8.0 + i * 0.05
        notes.append(
            NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.045, velocity=92, source="neural_piano")
        )

    # Render real 10.0s audio with RT60 = 1.93s exponential reverb decay after each note
    rt60Sec = 1.93
    decayRate = 6.907755 / rt60Sec
    for n in notes:
        dur = min(durationSec - n.onsetSec, (n.offsetSec - n.onsetSec) + 0.8)
        if dur <= 0.02:
            continue
        tone = synthesizeHarmonicTone(n.midiPitch, durationSec=dur, sr=SR, amplitude=0.12 * (n.velocity / 100.0))
        tArr = np.arange(len(tone), dtype=np.float32) / float(SR)
        noteDur = max(0.05, n.offsetSec - n.onsetSec)
        tailEnv = np.where(tArr <= noteDur, 1.0, np.exp(-decayRate * np.maximum(0.0, tArr - noteDur))).astype(np.float32)
        i0 = int(round(n.onsetSec * SR))
        i1 = min(nSamples, i0 + len(tone))
        audio[i0:i1] += (tone * tailEnv)[: i1 - i0]

    rawPedals = [
        # 4 chattering micro-spans (<0.04s gaps) across A minor arpeggio (deliberately unsorted) -> coalesce into 1 span!
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.99, endSec=1.46),
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.00, endSec=0.48),
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=1.49, endSec=1.95),
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.50, endSec=0.96),
        # Ultra-short micro-glitch (0.10s < 0.14s) -> MUST drop
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=3.10, endSec=3.20),
        # Long sustain over Bars 3-4 spanning 3 structural roots (4.0s, 5.8s, 7.0s) -> MUST split cleanly
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=4.00, endSec=7.80),
        # Spurious reverb-tail pedal over rapid ascending scale -> MUST lift (0 spans)
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=8.00, endSec=9.05),
        # Post-EOF sustain pedal (> 10.0s) -> MUST be dropped cleanly without ValidationError
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=10.50, endSec=11.20),
        # Soft una_corda (CC67) over Bars 1-2 (median vel=75 <= 78) -> preserved; loud CC67 over Bars 3-4 -> rejected
        PedalEvent(ccNumber=67, pedalType="una_corda", startSec=0.00, endSec=1.90),
        PedalEvent(ccNumber=67, pedalType="una_corda", startSec=4.00, endSec=7.80),
        # Sostenuto (CC66) -> preserved independently without merging into CC67
        PedalEvent(ccNumber=66, pedalType="sostenuto", startSec=4.00, endSec=5.50),
    ]
    return notes, rawPedals, audio


def test_sprint3_pedal_demudder_unit() -> None:
    """Fast native unit test for chatter coalescing, bass-root splits, scale lift, CC66/CC67, and post-EOF safety."""
    notes, rawPedals, audio = _buildSprint3Fixture()
    assert len(audio) == SR * 10, f"Audio length mismatch: {len(audio)} != {SR * 10}"
    assert float(np.max(np.abs(audio))) > 0.05, "Synthetic reverb audio unexpectedly silent"

    cleaned = _demudPedalsHarmonicHalfpedal(
        pedals=rawPedals,
        notes=notes,
        audio=audio,
        sampleRate=SR,
        durationSec=10.0,
        hallRt60Sec=1.93,
    )
    sust = [p for p in cleaned if p.pedalType == "sustain"]
    una = [p for p in cleaned if p.pedalType == "una_corda"]
    sost = [p for p in cleaned if p.pedalType == "sostenuto"]

    bar12 = [p for p in sust if p.startSec < 3.0]
    bar34 = [p for p in sust if 3.5 <= p.startSec < 7.9]
    bar56 = [p for p in sust if p.startSec >= 7.9]

    assert len(bar12) == 1, f"4 A-minor arpeggio chatter fragments must coalesce to exactly 1 span, got {bar12}"
    assert bar12[0].startSec <= 0.05 and 1.50 <= bar12[0].endSec <= 1.95, f"Coalesced bar12 bounds drifted: {bar12[0]}"

    assert len(bar34) == 3, f"Expected 3 structural bass-root spans in bar34 (4.0/5.8/7.0s), got {bar34}"
    assert abs(bar34[0].startSec - 4.0) <= 0.10, f"bar34[0] start drifted from 4.0s: {bar34[0]}"
    assert abs(bar34[1].startSec - 5.8) <= 0.15, f"bar34[1] split drifted from 5.8s: {bar34[1]}"
    assert abs(bar34[2].startSec - 7.0) <= 0.15, f"bar34[2] split drifted from 7.0s: {bar34[2]}"

    assert len(bar56) == 0, f"Rapid ascending scale must lift sustain pedal (0 spans), got {bar56}"
    assert all(p.endSec - p.startSec >= 0.14 for p in sust), f"Micro-glitch < 0.14s survived: {sust}"
    assert all(p.endSec <= 10.0 for p in cleaned), f"Post-EOF pedal leaked past 10.0s: {cleaned}"

    # Verify soft CC67 preserved, loud CC67 rejected, and CC66 sostenuto preserved
    assert len(una) == 1 and una[0].startSec <= 0.05 and una[0].endSec <= 2.0, f"Unexpected una_corda spans: {una}"
    assert len(sost) == 1 and abs(sost[0].startSec - 4.0) < 1e-3 and abs(sost[0].endSec - 5.5) < 1e-3, (
        f"Unexpected sostenuto spans: {sost}"
    )


@pytest.mark.live_ms4
def test_sprint3_pedal_ms4_export(tmp_path: Path) -> None:
    """Real MuseScore 4 export proof with BOTH lower & upper bounds on XML <pedal> tags and mido CC64 events."""
    preset = loadPreset("solo_piano")
    notes, rawPedals, audio = _buildSprint3Fixture()
    cleaned = _demudPedalsHarmonicHalfpedal(
        pedals=rawPedals,
        notes=notes,
        audio=audio,
        sampleRate=SR,
        durationSec=10.0,
        hallRt60Sec=1.93,
    )
    sust = [p for p in cleaned if p.pedalType == "sustain"]
    assert len(sust) >= 3, f"Expected >= 3 cleaned sustain spans before MS4 export, got {sust}"

    xmlP = tmp_path / "s3_pedal_verify.musicxml"
    midP = tmp_path / "s3_pedal_verify.mid"
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=10.0,
        tempoBpm=120.0,
        notes=notes,
        pedals=cleaned,
        beatTimesSec=[0.5 * k for k in range(20)],
    )
    writeMusicxmlScore(g, preset, xmlP, title="Sprint 3 Pedal Verify")
    runMusescoreBatch([(xmlP, midP)])

    root = parseXmlRootNoNs(xmlP)
    xmlPedals = root.findall(".//pedal")
    starts = sum(1 for el in xmlPedals if el.attrib.get("type") == "start")
    stops = sum(1 for el in xmlPedals if el.attrib.get("type") == "stop")
    assert len(xmlPedals) >= len(sust) + 1, f"XML <pedal> missing/dropped: {len(xmlPedals)} < {len(sust) + 1}"
    assert len(xmlPedals) <= 2 * len(sust), f"XML <pedal> inflated: {len(xmlPedals)} > {2 * len(sust)}"
    assert starts >= 1 and starts == stops, f"Unbalanced XML <pedal> start/stop tags: starts={starts}, stops={stops}"

    mid = mido.MidiFile(str(midP))
    cc64 = [msg for tr in mid.tracks for msg in tr if msg.type == "control_change" and msg.control == 64]
    assert len(cc64) >= 2 * len(sust), f"MIDI CC64 missing/dropped: {len(cc64)} < {2 * len(sust)}"
    assert len(cc64) <= 2 * len(sust) + 2, f"MIDI CC64 inflated: {len(cc64)} > {2 * len(sust) + 2}"
    downCnt = sum(1 for m in cc64 if m.value >= 64)
    upCnt = sum(1 for m in cc64 if m.value < 64)
    assert downCnt >= len(sust) and upCnt >= len(sust), f"Unbalanced MIDI CC64 down={downCnt}, up={upCnt}"
