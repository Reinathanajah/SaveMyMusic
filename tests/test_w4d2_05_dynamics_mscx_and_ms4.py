"""W4D2-05 contract tests: Dual-lane wedges, multi-part MscxLayoutPatcher, hall-matched RMS, MS4 lock/batch, & conductor hygiene."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import engine.calibration.MuseScoreOracle as oracle
import engine.PipelineRMSExport as rms_mod
from engine.conductor.ConductorPass import _promoteFamilyDynamics, _smoothOverlapWindowOutliers
from engine.conductor.RoutingPolicy import FeatureRoutingPlan
from engine.conductor.RTree2D import RTree2D
from engine.conductor.SphereHairpinBuilder import buildDualEntitySphereHairpins
from engine.conductor.TempoWaveSmoother import _stepInverseBeatDynamics
from engine.Config import ConductorConfig, EngineConfig, loadPreset
from engine.export.MscxLayoutPatcher import (
    _applyHairpinSegmentOffsets,
    _applyTupletPatchesToRoot,
    _extractXmlTupletMeta,
)
from engine.export.MuseScoreAdapter import (
    adaptMsczVirtualAcoustics,
    apply3bandEqTiltPcm,
    buildMuseFxProEqChainEntry,
)
from engine.export.WedgeDirectionPlanner import planWedgeMaps
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import (
    BeatWindow,
    CandidateNoteGraph,
    HairpinEvent,
    InstrumentationPreset,
    InstrumentSpec,
    NoteEvent,
    SegmentStructure,
    StructureMap,
)
from engine.synthesis.SphereManifold import VirtualAcousticMixTarget


def _spanFn(s: float, e: float, _g: CandidateNoteGraph, divs: int, maxTot: int) -> tuple[int, int] | None:
    return int(round(s * 2.0 * divs)), min(maxTot, int(round(e * 2.0 * divs)))


def test_w4d2_05_dual_lane_wedge_planner_preserves_hidden_tails_swells_and_v2_barriers() -> None:
    """[PROD-23] Visible wedges carve hidden playback wedges without killing tails; < > swells survive; voice-2 barriers scanned."""
    g = CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=8.0,
        beatTimesSec=[0.5 * k for k in range(17)],
        hairpins=[
            HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=1.0, endSec=2.0, hidden=False),
            HairpinEvent(instrumentId="piano_rh", wedgeType="diminuendo", startSec=2.0, endSec=3.0, hidden=False),
            HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=6.0, hidden=True),
        ],
    )
    buckets = {
        ("piano_rh", 2, 0): [(0, 24, 60, False, False, "p", "none", 60, False)],
        ("piano_rh", 1, 2): [(0, 24, 72, False, False, "mf", "none", 85, False)],
    }
    starts, stops = planWedgeMaps(
        g, {"piano_rh"}, measureDivs=96, totalMeasures=4, divisions=24,
        finiteSpanFn=_spanFn, buckets=buckets,
    )
    allStarts = [(m, d, wt, hid) for (_, m), mp in starts.items() for d, (wt, hid) in mp.items()]
    visStarts = [x for x in allStarts if not x[3]]
    hidStarts = [x for x in allStarts if x[3]]
    assert len(visStarts) == 2, f"Canonical < > swell without apex anchor was dropped: {visStarts}"
    assert len(hidStarts) >= 2, f"Hidden playback wedge prefix/tail killed by visible wedge: {allStarts}"
    # Verify zero overlap across all emitted spans
    spans: list[tuple[int, int]] = []
    stAbs = sorted(m * 96 + d for (_, m), mp in starts.items() for d in mp)
    spAbs = sorted(m * 96 + d for (_, m), mp in stops.items() for d in mp)
    assert len(stAbs) == len(spAbs)
    for a, b in zip(stAbs, spAbs):
        assert a < b
        spans.append((a, b))
    for i in range(len(spans) - 1):
        assert spans[i][1] <= spans[i + 1][0], f"Overlapping wedges emitted: {spans}"


def test_w4d2_05_mscx_layout_patcher_multipart_tuplets_and_clean_segment_skip(tmp_path: Path) -> None:
    """[PROD-24] Multi-part orchestra tuplets index per (globalStaff, mIdx, ti); clean dL==dR==0 segment stays untouched."""
    xml = (
        '<score-partwise version="4.0"><part id="P1">'
        '<measure number="1"><attributes><staves>1</staves></attributes>'
        '<note><staff>1</staff><notations><tuplet type="start" placement="above" bracket="no"/></notations></note>'
        '</measure></part>'
        '<part id="P2">'
        '<measure number="1"><attributes><staves>1</staves></attributes>'
        '<note><staff>1</staff><notations><tuplet type="start" placement="below" show-number="none"/></notations></note>'
        '</measure></part></score-partwise>'
    )
    xmlP = tmp_path / "orch.musicxml"
    xmlP.write_text(xml, encoding="utf-8")
    meta = _extractXmlTupletMeta(xmlP)
    assert (1, 0, 0) in meta and (2, 0, 0) in meta, f"Multi-part tuplet meta collapsed across parts: {meta}"
    mscxRoot = ET.fromstring(
        "<museScore><Score>"
        "<Staff id='1'><Measure><voice><Tuplet/></voice></Measure></Staff>"
        "<Staff id='2'><Measure><voice><Tuplet/></voice></Measure></Staff>"
        "</Score></museScore>"
    )
    assert _applyTupletPatchesToRoot(mscxRoot, meta) is True
    st2Tup = mscxRoot.findall("./Score/Staff")[1].find(".//Tuplet")
    assert st2Tup is not None and st2Tup.findtext("direction") == "down" and st2Tup.findtext("numberType") == "2"

    cleanHp = ET.fromstring("<HairPin><Segment><subtype>0</subtype></Segment></HairPin>")
    assert _applyHairpinSegmentOffsets(cleanHp, 0.0, 0.0) is False
    assert cleanHp.find("./Segment/offset") is None and cleanHp.find("./Segment/off2") is None


def test_w4d2_05_conductor_presto_overlap_rubato_bars_archetype_and_dwell() -> None:
    """[PROD-62/63/64] Overlap smoother active at 180 BPM; archetype dBFS wired; unchanging barline anchor preserves dwell."""
    preset = loadPreset("solo_piano")
    # 180 BPM -> 1-beat window = 0.333s (< 0.50s old hardcode!)
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.00, offsetSec=0.08, velocity=80, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.08, offsetSec=0.16, velocity=118, dynamic="fff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=0.16, offsetSec=0.24, velocity=80, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=77, onsetSec=0.24, offsetSec=0.32, velocity=80, dynamic="mf"),
    ]
    st = StructureMap(
        sourcePath=Path("x.wav"), durationSec=1.0, sampleRate=44100, globalTempoBpm=180.0,
        segments=[SegmentStructure(
            segmentIndex=0, startSec=0.0, endSec=1.0, tempoBpm=180.0,
            windows=[BeatWindow(windowIndex=0, startBeat=0.0, endBeat=1.0, startSec=0.0, endSec=0.333, label="w0")],
        )],
    )
    _smoothOverlapWindowOutliers(notes, preset, st)
    assert notes[1].dynamic == "mf", f"180 BPM outlier was skipped by legacy <0.50s cutoff: {notes[1].dynamic}"

    # PROD-62: rubato barBounds passed to _promoteFamilyDynamics
    vlnPreset = InstrumentationPreset(
        name="trio", description="trio",
        instruments=[
            InstrumentSpec(id=f"v{i}", name=f"V{i}", abbreviation=f"V{i}", family="strings",
                           musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2, midiMin=55, midiMax=96)
            for i in (1, 2, 3)
        ],
    )
    rubNotes = [
        NoteEvent(instrumentId="v1", midiPitch=64, onsetSec=2.6, offsetSec=2.9, velocity=95, dynamic="f"),
        NoteEvent(instrumentId="v2", midiPitch=67, onsetSec=2.6, offsetSec=2.9, velocity=95, dynamic="f"),
        NoteEvent(instrumentId="v3", midiPitch=71, onsetSec=2.6, offsetSec=2.9, velocity=68, dynamic="mp"),
    ]
    prom, cnt = _promoteFamilyDynamics(rubNotes, RTree2D(rubNotes, vlnPreset), vlnPreset, 0.5, 4.0, ConductorConfig(), barBounds=[(0.0, 2.5), (2.5, 5.5)])
    assert cnt >= 1 and prom[2].dynamic == "f"

    # PROD-63: buildDualEntitySphereHairpins accepts non-piano primaryArchetype cleanly
    exc = np.array([-34.0, -31.0, -28.0, -24.0, -20.0, -17.0, -15.0, -14.0])
    hps, _, _, _ = buildDualEntitySphereHairpins(
        ["pp", "p", "p", "mp", "mf", "f", "f", "ff"],
        [(k * 0.5, (k + 1) * 0.5) for k in range(8)],
        exc, ["pp", "ff"], set(), set(), 4, "v1", excCurveLDyn=exc, primaryArchetype="bowed_strings",
    )
    assert isinstance(hps, list)

    # PROD-64: barline anchor with anchorIdx == curIdx does NOT reset lastChgBeat dwell timer
    levelsDbs = np.array([-42.0, -36.0, -31.0, -27.0, -23.0, -19.0, -15.0, -11.0])
    hasN = np.ones(8, dtype=bool)
    # Bar 1 = mf (idx 4), Bar 2 printed = mf (no change at k=4!), but k=5 surges to f (-19 dB)
    rms = np.array([-23.0, -23.0, -23.0, -23.0, -23.0, -18.5, -18.5, -18.5])
    dyns, _ = _stepInverseBeatDynamics(
        hasN, rms, np.zeros(8), set(), levelsDbs, climaxTotalSynDb=-18.5, liveP95Db=-18.5,
        hysteresisDb=3.0, beatsPerBar=4, printedBarDyns=["mf", "mf"],
    )
    assert dyns[5] == "f", f"Unchanging barline anchor starved dwell at beat 5: {dyns}"


def test_w4d2_05_ms4_batch_partition_chunked_probes_hall_rms_and_eq(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """[PROD-38/74/87, LIVE-24/28] Partition .png vs .wav + dup src; chunked probes; hall-convolved RMS <=2 passes; EQ >=3dB."""
    srcA, srcB = tmp_path / "a.mscz", tmp_path / "b.mscz"
    srcA.write_bytes(b"a")
    srcB.write_bytes(b"b")
    pairs = [
        (srcA, tmp_path / "a.png", tmp_path / "a.png"),
        (srcA, tmp_path / "a.wav", tmp_path / "a.wav"),
        (srcA, tmp_path / "a2.wav", tmp_path / "a2.wav"),
        (srcB, tmp_path / "b.wav", tmp_path / "b.wav"),
    ]
    chunks = oracle._partitionMusescoreBatch(pairs, maxChunkSize=12)
    assert len(chunks) == 3, f"Expected 3 isolated chunks (.png, wav#1, dup-src wav#2), got {len(chunks)}"
    for ch in chunks:
        sufs = {d.suffix.lower() == ".png" for _, d, _ in ch}
        assert len(sufs) == 1 and len({s for s, _, _ in ch}) == len(ch)

    # Chunked probe rendering (never 1-by-1 -o loop)
    calls: list[int] = []
    monkeypatch.setattr(oracle, "runMusescoreBatch", lambda jobs, **kw: calls.append(len(jobs)) or [])
    dummyJobs = [(tmp_path / f"p{i}.musicxml", tmp_path / f"p{i}.wav") for i in range(14)]
    oracle._renderProbeJobs(dummyJobs, maxPitches=48, mscore=tmp_path / "ms4.exe")
    assert calls == [6, 6, 2], f"Expected chunked batch [6,6,2], got {calls}"

    # Hall convolution inside _renderAndMeasureDryWav & 2-pass cap in runClosedLoopRmsCalibration
    preset = loadPreset("solo_piano")
    cfg = EngineConfig()
    cfg.synthesis.renderDirtySlices = True
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=10.0, tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5, velocity=80)],
        beatPlaybackDynamics=["mf", "mf", "mf", "mf"], beatTemposBpm=[120.0] * 4, beatTimesSec=[0.0, 0.5, 1.0, 1.5],
    )
    rp = FeatureRoutingPlan(
        presetName="solo_piano", presetInstrumentCount=2, logicalPlayerCount=1,
        ensembleTier="tier_1b_solo_polyphonic", primaryArchetype="hammered_plucked_poly", pitchFrontend="transkun_piano",
    )
    wavF = tmp_path / "p1.wav"
    wavF.write_bytes(b"RIFF" + b"\x00" * 200)
    hall = HallAcousticProfile(rt60Sec=1.5, wetDryRatio=0.40, referenceA4Hz=440.0)
    hallCalled = {"n": 0}
    audio = np.zeros(44100 * 10, dtype=np.float32)

    def _spyHall(y, hp, sampleRate=44100):
        hallCalled["n"] += 1
        return y

    with (
        patch("engine.PipelineRMSExport.runMusescoreBatch", return_value=[wavF]),
        patch("engine.PipelineRMSExport.decodeAudio", return_value=(audio, 44100)),
        patch("engine.PipelineRMSExport.applyHallConvolution", side_effect=_spyHall),
        patch("engine.PipelineRMSExport.evaluateDryWavEnvelopeMetrics", return_value={"bar_rms_mae_db": 1.0, "bar_db_corr": 0.8, "raw_20ms_env_corr": 0.8, "bar_rms_corr": 0.8}),
    ):
        rms_mod._renderAndMeasureDryWav(
            g, preset, tmp_path / "p1.musicxml", wavF, "T", audio, 44100, 4, cfg, writeXml=False, hallProfile=hall,
        )
    assert hallCalled["n"] == 1, "applyHallConvolution was not invoked during RMS WAV measurement"

    # Default maxMs4Passes=2 skips polish passes (caps MS4 to <=2 renders)
    m1 = {"bar_rms_mae_db": 2.0, "bar_db_corr": 0.6, "raw_20ms_env_corr": 0.6, "bar_rms_corr": 0.6}
    m2 = {"bar_rms_mae_db": 1.2, "bar_db_corr": 0.75, "raw_20ms_env_corr": 0.75, "bar_rms_corr": 0.75}
    with (
        patch("engine.PipelineRMSExport.exportCandidateGraph", return_value=(tmp_path / "p1.musicxml", None)),
        patch("engine.PipelineRMSExport._renderAndMeasureDryWav", side_effect=[(audio, m1), (audio, m2)]),
        patch("engine.PipelineRMSExport.calibrateBeatDynamicsClosedLoopRms", return_value=(g, type("R", (), {"dynamicLevelsChanged": 2})())),
        patch("engine.PipelineRMSExport.syncDualEntitySphereHairpins", side_effect=lambda **kw: kw["graph"]),
        patch("engine.PipelineRMSExport.reconcileHairpinsToCalibratedDynamics", side_effect=lambda x: x),
        patch("engine.PipelineRMSExport._runPolishPasses") as mockPolish,
    ):
        _, iters = rms_mod.runClosedLoopRmsCalibration(g, audio, 44100, preset, rp, tmp_path / "p1.musicxml", "T", cfg, hallProfile=hall)
    assert iters == 1
    mockPolish.assert_not_called()

    # EQ shift >= 3 dB at 120 Hz for lowShelfDb=+6 dB + valid MuseFX ProEQ chain builder
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / float(sr)
    loSig = 0.2 * np.sin(2.0 * np.pi * 120.0 * t)
    eqSig = apply3bandEqTiltPcm(loSig, sr, lowShelfDb=6.0, midGainDb=0.0, trebleShelfDb=0.0)
    shiftDb = 20.0 * math.log10(float(np.sqrt(np.mean(eqSig ** 2))) / float(np.sqrt(np.mean(loSig ** 2))))
    assert shiftDb >= 3.0, f"Expected >= 3.0 dB low-shelf boost, got {shiftDb:.2f} dB"
    fx = buildMuseFxProEqChainEntry(6.0, 0.0, -4.0)
    assert fx["resourceMeta"]["id"] == "ProEQ" and fx["resourceMeta"]["type"] == "vst_plugin"
    assert "componentState" in fx["unitConfiguration"]
    mscz = tmp_path / "eq_test.mscz"
    with zipfile.ZipFile(mscz, "w") as zout:
        zout.writestr("score.mscx", "<museScore><Score><Part id='1'><trackName>Piano</trackName><Instrument><instrumentId>keyboard.piano</instrumentId></Instrument></Part></Score></museScore>")
        zout.writestr("audiosettings.json", '{"activeSoundProfile":"MuseSounds","aux":[],"master":{"balance":0,"fxChain":{},"volumeDb":0},"tracks":[]}')
    mix = VirtualAcousticMixTarget(lowShelfDb=6.0, midGainDb=0.0, trebleShelfDb=-4.0)
    repDefault = adaptMsczVirtualAcoustics(mscz, g, preset, mixTarget=mix)
    assert repDefault.musefxEqAttached is False
    with patch("engine.export.MuseScoreAdapter.hasInstalledMuseFxEq", return_value=True):
        repOpt = adaptMsczVirtualAcoustics(mscz, g, preset, mixTarget=mix, attachMuseFxEq=True)
    assert repOpt.musefxEqAttached is True
