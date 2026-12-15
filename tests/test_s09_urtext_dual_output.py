from __future__ import annotations

import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from engine.CLI import _buildParser
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.conductor.RoutingPolicy import FeatureRoutingPlan, planFeatureRouting
from engine.Config import EngineConfig, loadPreset
from engine.coupled.ScoreMotifGraph import buildScoreMotifGraph
from engine.coupled.UrtextArbitrator import (
    IDIOM_PRIOR_TABLE,
    arbitrateUrtextGraph,
    computeBarBounds,
    resolveIdiomPriors,
)
from engine.coupled.UrtextTrackBuilder import buildUrtextTrackB, toPascalStem
from engine.dna.ScoreParsers import parseExternalMusicxmlToGraph
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.PipelineFrontend import _syncNeuralBeatsAndKeys
from engine.PipelineRMSExport import finalizeAndExportDualTracks
from engine.Schema import CandidateNoteGraph, HairpinEvent, NoteEvent
from engine.structure import analyzeStructure
from engine.structure.FormAnalyzer import detectOctaveShifts

ROOT = Path(__file__).resolve().parent.parent


def _pianoPlan() -> FeatureRoutingPlan:
    return FeatureRoutingPlan(
        ensembleTier="tier_1b_solo_polyphonic",
        presetName="solo_piano",
        presetInstrumentCount=2,
        logicalPlayerCount=1,
        primaryArchetype="hammered_plucked_poly",
        urtextArbitratorMode="single_instrument",
    )


def _makeMonophonicReprisePiece(
    nBars: int = 8,
    slipOnBar: int = 2,
    slipLouderLonger: bool = True,
    contraOnBar: int | None = None,
    dtOnSec: float = 0.002,
    dtOffSec: float = 0.002,
) -> CandidateNoteGraph:
    """Build a clean 4/4 piano piece with 12 RH notes/bar + LH chords and optional lockstep split-key slip."""
    beatSec = 0.50
    beats = [round(k * beatSec, 4) for k in range(nBars * 4 + 1)]
    dbs = [k * 4 for k in range(nBars)]
    motif = [76, 72, 75, 71, 74, 69, 72, 67, 71, 65, 69, 64]
    notes: list[NoteEvent] = []
    for m in range(nBars):
        shift = 2 if m in (3, 7) else 0
        tBar = m * 4 * beatSec
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45 + shift, onsetSec=round(tBar, 4), offsetSec=round(tBar + 0.90, 4), velocity=70, confidence=0.98))
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=52 + shift, onsetSec=round(tBar + 1.0, 4), offsetSec=round(tBar + 1.85, 4), velocity=68, confidence=0.98))
        for sIdx, p in enumerate(motif):
            onT = round(tBar + sIdx * (4 * beatSec / 12.0), 4)
            offT = round(onT + 0.080, 4)
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p + shift, onsetSec=onT, offsetSec=offT, velocity=74, confidence=0.9964))
            if (m + 1 == slipOnBar or (contraOnBar is not None and m + 1 == contraOnBar)) and sIdx == 1:
                velSlip = 84 if slipLouderLonger else 55
                notes.append(NoteEvent(
                    instrumentId="piano_rh",
                    midiPitch=p + shift + 2,
                    onsetSec=round(onT + dtOnSec, 4),
                    offsetSec=round(offT + dtOffSec, 4),
                    velocity=velSlip,
                    confidence=0.9971,
                ))
    return CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=float(nBars * 4 * beatSec),
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=beats,
        downbeatBeatIndices=dbs,
        notes=notes,
    )


def _extractMsczBarSoundingPitches(msczPath: Path, measureNum: int) -> tuple[list[int], int]:
    """Read exact concert sounding MIDI pitches & measure count inside a real MuseScore 4 `.mscz` archive."""
    with zipfile.ZipFile(msczPath, "r") as zf:
        mscxName = next(n for n in zf.namelist() if n.endswith(".mscx"))
        root = ET.fromstring(zf.read(mscxName).decode("utf-8"))
    pitches: list[int] = []
    nMeasures = 0
    for staff in root.findall(".//Score/Staff"):
        measures = staff.findall("Measure")
        nMeasures = max(nMeasures, len(measures))
        ottavaShift = 0
        for mIdx, meas in enumerate(measures):
            for voice in meas.findall("voice"):
                for el in voice:
                    if el.tag == "Spanner" and el.get("type") == "Ottava":
                        ott = el.find("Ottava")
                        if ott is not None:
                            sub = (ott.findtext("subtype") or "").lower()
                            ottavaShift = 12 if "8va" in sub else (-12 if "8vb" in sub else 0)
                        elif el.find("prev") is not None:
                            ottavaShift = 0
                    elif el.tag == "Chord" and mIdx + 1 == measureNum:
                        for noteEl in el.findall("Note"):
                            pTxt = noteEl.findtext("pitch")
                            if pTxt is not None:
                                pitches.append(int(pTxt) + ottavaShift)
    return pitches, nMeasures


def test_s09_six_gate_7_classical_scores_zero_fp_and_jazz_dream_theater_abstention() -> None:
    """Verify 0/635+ FP across 7 real classical scores, 0 FP on Jazz/Dream Theater, and G1..G6 + Archetype invariants."""
    preset = loadPreset("solo_piano")
    plan = _pianoPlan()

    # 1. 7 real classical scores on disk (>= 635 bars -> 0 FP!)
    scores = [
        ("WinterWind_GT", ROOT / "data/blind_benchmarks/chopin_winter_wind/hidden_ground_truth.musicxml", "chopin"),
        ("Chopin_Op10_12", ROOT / "data/external_corpus/chopin/chopin_etude_10_12.musicxml", "chopin"),
        ("Chopin_Ballade1", ROOT / "data/external_corpus/chopin/chopin_ballade_1.musicxml", "chopin"),
        ("Mozart_K332_1", ROOT / "data/external_corpus/mozart/mozart_k332_1.musicxml", "mozart"),
        ("Bach_BWV846_Pre", ROOT / "data/external_corpus/bach/bach_bwv_846_prelude.musicxml", "bach"),
        ("Debussy_Reflets", ROOT / "data/external_corpus/extended_modern/debussy_reflets_dans_leau.musicxml", "extended_modern"),
        ("Prokofiev_Toccata", ROOT / "data/external_corpus_scaled/extended_modern/asap_prokofiev_toccata.musicxml", "extended_modern"),
    ]
    totalBars = 0
    totalFp = 0
    for name, path, style in scores:
        assert path.exists(), f"Missing classical benchmark score: {path}"
        g = parseExternalMusicxmlToGraph(path, preset, maxBars=300)
        assert g is not None and g.notes, f"Failed parsing {name}"
        res = arbitrateUrtextGraph(g, plan, styleOverride=style)
        nb = len(computeBarBounds(g))
        totalBars += nb
        totalFp += len(res.edits)
        assert len(res.edits) == 0, f"Unexpected FP on {name}: {res.edits}"
    assert totalBars >= 635 and totalFp == 0, f"Expected >=635 bars with 0 FP, got {totalFp}/{totalBars}"

    # 2. Permutation-Symmetric D1 proof (slip louder & longer than kept note -> STILL drops slip via G3!)
    gSym = _makeMonophonicReprisePiece(nBars=8, slipOnBar=2, slipLouderLonger=True)
    resSym = arbitrateUrtextGraph(gSym, plan, styleOverride="chopin")
    assert len(resSym.edits) == 1 and resSym.edits[0].droppedPitch == 74 and resSym.edits[0].keptPitch == 72

    # 3. G4 Zero-Recurrence Intent Shield: 1 parallel bar with transposed dyad -> HARD ABSTAIN!
    gContra = _makeMonophonicReprisePiece(nBars=8, slipOnBar=2, contraOnBar=6)
    resContra = arbitrateUrtextGraph(gContra, plan, styleOverride="chopin")
    assert len(resContra.edits) == 0, f"G4 failed to abstain on recurring dyad: {resContra.edits}"

    # 4. Jazz Stress Suite (0 FP):
    # (a) Thelonious Monk crushed m2 early-release dyad (dt_on=2ms, dt_off=90ms > 25ms) -> G2 blocks!
    gMonk = _makeMonophonicReprisePiece(nBars=8, slipOnBar=2, dtOnSec=0.002, dtOffSec=0.090)
    assert len(arbitrateUrtextGraph(gMonk, plan, styleOverride="jazz_modal").edits) == 0
    # (b) Bill Evans 4-note #11/b9 chords -> G1 cardinality blocks!
    evansNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=round(b * 0.5, 4), offsetSec=round(b * 0.5 + 0.45, 4), velocity=70)
        for b in range(32) for p in (60, 64, 65, 71)
    ]
    gEvans = CandidateNoteGraph(presetName="solo_piano", durationSec=16.0, tempoBpm=120.0, notes=evansNotes)
    assert len(arbitrateUrtextGraph(gEvans, plan, styleOverride="jazz_modal").edits) == 0
    # (c) Coltrane 300 BPM zero-reprise solo -> G3 & G6 rho_imp block!
    rng = np.random.default_rng(7)
    colNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=int(rng.integers(60, 88)), onsetSec=round(k * 0.10, 4), offsetSec=round(k * 0.10 + 0.08, 4), velocity=82)
        for k in range(160)
    ]
    gCol = CandidateNoteGraph(presetName="solo_piano", durationSec=16.0, tempoBpm=300.0, notes=colNotes)
    assert len(arbitrateUrtextGraph(gCol, plan, styleOverride="jazz_bebop").edits) == 0

    # 5. Dream Theater Stress Suite (7/8, 13/16 odd meters + 4th-bar turnaround + 30 nps shred -> 0 FP!)
    # 30 nps consecutive run: IOI = 33.3 ms, dt_on = 11 ms > 0.22 * 33.3 ms = 7.3 ms!
    dtNotes: list[NoteEvent] = []
    for bar in range(8):
        t0 = bar * (7 * 0.25)
        for k in range(14):
            p = 64 + ((k + (1 if bar == 3 and k == 13 else 0)) % 7)  # 4th-bar 1==1 altered turnaround!
            dtNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=round(t0 + k * 0.033, 4), offsetSec=round(t0 + k * 0.033 + 0.030, 4), velocity=92))
    gDt = CandidateNoteGraph(presetName="solo_piano", durationSec=14.0, tempoBpm=120.0, timeSigNum=7, timeSigDen=8, notes=dtNotes)
    assert len(arbitrateUrtextGraph(gDt, plan, styleOverride="prog_metal").edits) == 0

    # 6. Strict Archetype Dispatch: solo_cello (bowed_strings) MUST abstain!
    celloPlan = FeatureRoutingPlan(
        ensembleTier="tier_1b_solo_polyphonic", presetName="solo_cello",
        presetInstrumentCount=1, logicalPlayerCount=1, primaryArchetype="bowed_strings",
        urtextArbitratorMode="single_instrument",
    )
    resCello = arbitrateUrtextGraph(gSym, celloPlan, styleOverride="bach")
    assert not resCello.applied and len(resCello.edits) == 0
    assert resolveIdiomPriors(styleOverride="chopin") == IDIOM_PRIOR_TABLE["chopin"]


def test_s09_track_b_metadata_preservation_total_measures_lock_cli_and_diff_determinism() -> None:
    """Verify metadata-preserving hand split (no P_onset wipe), totalMeasuresA lock, deterministic diff JSON, and --no-urtext CLI."""
    cfg = EngineConfig(preset="solo_piano")
    preset = loadPreset("solo_piano")
    plan = _pianoPlan()

    # Put a slip in the VERY LAST bar (Bar 8) to stress-test totalMeasuresA lock!
    gPre = _makeMonophonicReprisePiece(nBars=8, slipOnBar=8, slipLouderLonger=True)
    gPost, _ = quantizeGraphDp(gPre, cfg=cfg.conductor)
    gPost = gPost.model_copy(update={
        "beatPlaybackDynamics": ["p", "p", "p", "mp", "mf", "f", "f", "f"] + ["mf"] * 24,
        "hairpins": [HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=1.0, endSec=3.0, startDynamic="p", endDynamic="f")],
    })
    origANotes = len(gPre.notes)
    out1 = buildUrtextTrackB(gPre, gPost, preset, cfg, plan, "my_test_piece", styleOverride="chopin")
    out2 = buildUrtextTrackB(gPre, gPost, preset, cfg, plan, "my_test_piece", styleOverride="chopin")

    # Track A strictly unmutated (1-way D1 -> D2 firewall!)
    assert len(gPre.notes) == origANotes and len(gPost.notes) == origANotes
    assert len(out1.arbitration.edits) == 1 and out1.totalMeasuresA == 8
    assert out1.elapsedMs < 80.0, f"Track-B Phase-3 tail took {out1.elapsedMs} ms >= 80 ms"

    # Metadata preservation: P_onset confidence NEVER wiped to 0.92; surviving partner tagged "urtext_repaired"!
    repaired = [n for n in out1.graphB.notes if n.source == "urtext_repaired"]
    assert len(repaired) == 1 and repaired[0].midiPitch == 74
    assert abs(repaired[0].confidence - 0.9964) < 1e-4, f"P_onset wiped: {repaired[0].confidence}"
    assert all(abs(n.confidence - 0.92) > 1e-4 for n in out1.graphB.notes)

    # Track-A post-RMS dynamics & hairpins copied cleanly to Track B
    assert out1.graphB.beatPlaybackDynamics == gPost.beatPlaybackDynamics
    assert len(out1.graphB.hairpins) == 1

    # Byte-identical deterministic UrtextDiff.json (ZERO UUID/timestamp!)
    s1 = json.dumps(out1.diffPayload, indent=2, ensure_ascii=False)
    s2 = json.dumps(out2.diffPayload, indent=2, ensure_ascii=False)
    assert s1 == s2 and out1.diffPayload["piece_stem"] == "MyTestPiece"
    assert "uuid" not in s1.lower() and "timestamp" not in s1.lower()

    # toPascalStem & CLI --no-urtext flag verification
    assert toPascalStem("kissin") == "Kissin"
    assert toPascalStem("chopin_winter_wind") == "ChopinWinterWind"
    assert toPascalStem("KissinLive") == "KissinLive"
    parser = _buildParser()
    argsOn = parser.parse_args(["recover", "kissin.m4a"])
    argsOff = parser.parse_args(["recover", "kissin.m4a", "--no-urtext"])
    assert argsOn.no_urtext is False and argsOff.no_urtext is True


def test_s09_real_kissin_dual_mscz_batch_bar5_d7_and_bar69_g7(tmp_path: Path) -> None:
    """REAL MS4 4.7.8 ORACLE GATE: Kissin Bar 5 D7 & Bar 69 G7 deleted in KissinUrtext.mscz & kept in KissinRecovered.mscz."""
    srcAudio = ROOT / "data/blind_benchmarks/chopin_winter_wind_kissin/live_recording.m4a"
    rawCache = ROOT / "data/blind_benchmarks/chopin_winter_wind_kissin/.transkun_raw_cache.json"
    assert srcAudio.exists() and rawCache.exists(), "Missing Kissin benchmark audio/cache"

    cfg = EngineConfig(preset="solo_piano")
    cfg.synthesis.renderDirtySlices = False  # Isolate 1x MS4 -j dual-track batch export without slow multi-pass RMS renders
    preset = loadPreset("solo_piano")
    audio, sr = decodeAudio(srcAudio, sampleRate=cfg.cqt.sampleRate, ffmpegPath=cfg.ffmpegPath)
    struct = analyzeStructure(audio, sr, sourcePath=srcAudio, cfg=cfg.structure)
    hallProf = estimateHallAcoustics(audio, sampleRate=sr, cqtCfg=cfg.cqt)
    rawData = json.loads(rawCache.read_text(encoding="utf-8"))
    kNotes = [NoteEvent.model_validate(n) for n in rawData["notes"]]
    kGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=struct.durationSec,
        tempoBpm=struct.globalTempoBpm,
        timeSigNum=struct.globalTimeSigNum,
        timeSigDen=struct.globalTimeSigDen,
        beatTimesSec=struct.beatTimesSec,
        downbeatBeatIndices=struct.downbeatBeatIndices,
        notes=kNotes,
    )
    kGraph, struct = _syncNeuralBeatsAndKeys(kGraph, struct, audio, sr, soloPianoMode=True, hallProf=hallProf)
    kGraph = kGraph.model_copy(update={"octaveShifts": detectOctaveShifts(kGraph, preset)})
    plan = planFeatureRouting(preset, audio, sr, cfg, hallProf.rt60Sec, hallProf.tuningCents, False, struct.durationSec)
    mGraph = buildScoreMotifGraph(kGraph.notes, len(computeBarBounds(kGraph)), kGraph.beatTimesSec, kGraph.tempoBpm, 4)

    # Verify Track-B Phase-3 tail latency < 80 ms on full 3,069-note Kissin score
    kQuant, _ = quantizeGraphDp(kGraph, cfg=cfg.conductor)
    _ = buildUrtextTrackB(kGraph, kQuant, preset, cfg, plan, "kissin", hallProf=hallProf, motifGraph=mGraph, styleOverride="chopin")
    tbBench = buildUrtextTrackB(kGraph, kQuant, preset, cfg, plan, "kissin", hallProf=hallProf, motifGraph=mGraph, styleOverride="chopin")
    print(f"\n[S09 Kissin Timing] tailElapsedMs={tbBench.tailElapsedMs:.2f} ms (<80 ms), totalElapsedMs={tbBench.elapsedMs:.2f} ms")
    assert tbBench.tailElapsedMs < 80.0, f"Full 96-bar Kissin Track-B Phase-3 tail took {tbBench.tailElapsedMs:.2f} ms >= 80 ms"

    dualOut = finalizeAndExportDualTracks(
        trackAPreQuant=kGraph,
        outRoot=tmp_path,
        stem="kissin",
        scoreTitle="Chopin Etude Op. 25 No. 11",
        preset=preset,
        routingPlan=plan,
        cfg=cfg,
        audio=audio,
        sr=sr,
        exportMscz=True,
        hallProf=hallProf,
        motifGraph=mGraph,
    )

    assert dualOut.xmlPathA.name == "KissinRecovered.musicxml" and dualOut.xmlPathA.exists()
    assert dualOut.msczPathA is not None and dualOut.msczPathA.name == "KissinRecovered.mscz" and dualOut.msczPathA.exists()
    assert dualOut.urtextXmlPath is not None and dualOut.urtextXmlPath.name == "KissinUrtext.musicxml" and dualOut.urtextXmlPath.exists()
    assert dualOut.urtextMsczPath is not None and dualOut.urtextMsczPath.name == "KissinUrtext.mscz" and dualOut.urtextMsczPath.exists()
    assert dualOut.urtextDiffPath is not None and dualOut.urtextDiffPath.name == "KissinUrtextDiff.json" and dualOut.urtextDiffPath.exists()
    assert dualOut.urtextEditsApplied == 2, f"Expected exact 2 Kissin live slips (Bar 5 D7 + Bar 69 G7), got {dualOut.urtextEditsApplied}"

    # Verify directly inside REAL MuseScore 4.7.8 `.mscz` archives (concert sounding pitches + totalMeasures lock)!
    recBar5, recMeasures = _extractMsczBarSoundingPitches(dualOut.msczPathA, 5)
    urtBar5, urtMeasures = _extractMsczBarSoundingPitches(dualOut.urtextMsczPath, 5)
    recBar69, _ = _extractMsczBarSoundingPitches(dualOut.msczPathA, 69)
    urtBar69, _ = _extractMsczBarSoundingPitches(dualOut.urtextMsczPath, 69)

    assert recMeasures == urtMeasures and recMeasures >= 96, f"Measure count drift: rec={recMeasures} vs urt={urtMeasures}"
    # Bar 5: D7(98) appears twice in KissinRecovered (slot 1 slip + slot 6 genuine D7), once in KissinUrtext!
    assert recBar5.count(98) == urtBar5.count(98) + 1, f"Bar 5 D7(98) count mismatch: rec={recBar5.count(98)} vs urt={urtBar5.count(98)}"
    assert 96 in urtBar5, "Bar 5 genuine C7(96) must be preserved in KissinUrtext.mscz!"
    # Bar 69: G7(103) present in KissinRecovered.mscz and cleanly GONE (0) in KissinUrtext.mscz!
    assert 103 in recBar69 and 103 not in urtBar69, f"Bar 69 G7(103) failed: rec={recBar69.count(103)} vs urt={urtBar69.count(103)}"
    assert 101 in urtBar69, "Bar 69 genuine F7(101) must be preserved in KissinUrtext.mscz!"

    # Verify --no-urtext opt-out produces Track A ONLY!
    cfg.export.enableDualUrtextOutput = False
    noUrtDir = tmp_path / "no_urtext"
    singleOut = finalizeAndExportDualTracks(
        trackAPreQuant=kGraph, outRoot=noUrtDir, stem="kissin", scoreTitle="Chopin",
        preset=preset, routingPlan=plan, cfg=cfg, audio=audio, sr=sr, exportMscz=False,
        hallProf=hallProf, motifGraph=mGraph,
    )
    assert singleOut.xmlPathA.name == "KissinRecovered.musicxml"
    assert singleOut.urtextXmlPath is None and singleOut.urtextMsczPath is None and singleOut.urtextDiffPath is None
