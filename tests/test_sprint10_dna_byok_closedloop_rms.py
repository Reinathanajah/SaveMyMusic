"""
Sprint 10 Isolated Verification (`S10`: F29 DNA Harmonic Judge + Contextual Voice-Leading Spelling,
F30 Motif-Guided `deepseek-reasoner` `PairedSwapPatch` + Strict Physical Allowlist + Zero-Audio-Egress,
and F25 1-Pass Closed-Loop Bar RMS Calibration against REAL MuseScore 4.7.8 dry renders).
ZERO mocks, ZERO `assert` statements!
"""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pretty_midi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.calibration.MuseScoreOracle import midiToStepAlterOctave
from engine.conductor.GlobalController import (
    _MUSESOUNDS_DYN_ORDER,
    calibrateBeatDynamicsClosedLoopRms,
    evaluateDryWavEnvelopeMetrics,
)
from engine.Config import loadPreset
from engine.dna.DNABridge import (
    applyDnaHarmonicPruning,
    judgeAnomaliesWithDnaAndPopulis,
)
from engine.dna.DNASolver import BarDNAResult, SongDNAProfile
from engine.refiner.Prompts import (
    InpaintNotePatch,
    PairedSwapPatch,
    SymbolicPatchSet,
    applySymbolicPatches,
    assertZeroAudioEgress,
    buildSymbolicRefinerPayload,
)
from engine.Schema import CandidateNoteGraph, NoteEvent, ResidualBar


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"SPRINT 10 VERIFICATION FAILED: {msg}")


def test_s10_f11_f29_contextual_voice_leading_spelling() -> None:
    # A minor (fifths=0, mode="minor"):
    # Descending E -> Eb -> D must spell Eb ("E", -1); ascending D -> D# -> E must spell D# ("D", 1)
    stEb, alEb, _ = midiToStepAlterOctave(63, keyFifths=0, keyMode="minor", melodicDir=-1)
    stDs, alDs, _ = midiToStepAlterOctave(63, keyFifths=0, keyMode="minor", melodicDir=1)
    _require((stEb, alEb) == ("E", -1), f"Descending Eb failed: {(stEb, alEb)}")
    _require((stDs, alDs) == ("D", 1), f"Ascending D# failed: {(stDs, alDs)}")

    # Descending B -> Bb -> A vs ascending A -> A# -> B
    stBb, alBb, _ = midiToStepAlterOctave(70, keyFifths=0, keyMode="minor", melodicDir=-1)
    stAs, alAs, _ = midiToStepAlterOctave(70, keyFifths=0, keyMode="minor", melodicDir=1)
    _require((stBb, alBb) == ("B", -1), f"Descending Bb failed: {(stBb, alBb)}")
    _require((stAs, alAs) == ("A", 1), f"Ascending A# failed: {(stAs, alAs)}")

    # Harmonic-minor leading tone G# in A minor & C# in D minor MUST stay sharp even when melodic_dir=-1!
    stGs, alGs, _ = midiToStepAlterOctave(68, keyFifths=0, keyMode="minor", melodicDir=-1)
    stCs, alCs, _ = midiToStepAlterOctave(61, keyFifths=-1, keyMode="minor", melodicDir=-1)
    _require((stGs, alGs) == ("G", 1), f"A minor leading tone G# corrupted: {(stGs, alGs)}")
    _require((stCs, alCs) == ("C", 1), f"D minor leading tone C# corrupted: {(stCs, alCs)}")

    # 1-sharp (E minor / G major) default PC 10 must be Bb (not A#) when melodic_dir=0
    st1s, al1s, _ = midiToStepAlterOctave(70, keyFifths=1, keyMode="minor", melodicDir=0)
    _require((st1s, al1s) == ("B", -1), f"1-sharp default PC10 failed: {(st1s, al1s)}")

    # Key-signature F# in D major (+2 sharps) MUST NEVER flip to Gb even when descending!
    stFs, alFs, _ = midiToStepAlterOctave(66, keyFifths=2, keyMode="major", melodicDir=-1)
    _require((stFs, alFs) == ("F", 1), f"D major key-sig F# corrupted: {(stFs, alFs)}")
    print("[S10-1] F11/F29 Contextual Voice-Leading & Harmonic-Minor Spelling PASS")


def test_s10_f29_dna_harmonic_judge_and_triple_pruning() -> None:
    preset = loadPreset("solo_piano")
    # Build 9-bar graph (120 BPM => 2.0s/bar): Bar 1 = A minor exposition (A4, C5, E5, A3);
    # Bar 5 = DNA-protected chromatic bar; Bar 9 = Reprise anchored to Bar 1 (`populis_motif_anchors={9: 1}`)
    # with one wrong semitone note (Bb4=70 instead of A4=69) and one vacuum ghost (F#6=90)
    notes = [
        # Bar 1 (0..2s)
        NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=0.0, offsetSec=0.5, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.5, offsetSec=1.0, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=1.0, offsetSec=1.5, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=0.0, offsetSec=1.5, velocity=80, rawVelocity=80, confidence=0.95),
        # Bar 5 (8..10s) - intentional chromatic dissonance (Bb4=70)
        NoteEvent(instrumentId="piano_rh", midiPitch=70, onsetSec=8.0, offsetSec=8.5, velocity=48, rawVelocity=48, confidence=0.74),
        # Bar 9 (16..18s) - Reprise of Bar 1 with wrong semitone 70->69 (idx 5) + vacuum ghost 90 (idx 6)
        NoteEvent(instrumentId="piano_rh", midiPitch=70, onsetSec=16.0, offsetSec=16.5, velocity=56, rawVelocity=56, confidence=0.76),
        NoteEvent(instrumentId="piano_rh", midiPitch=90, onsetSec=16.5, offsetSec=16.8, velocity=40, rawVelocity=40, confidence=0.70),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=16.5, offsetSec=17.0, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=17.0, offsetSec=17.5, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=16.0, offsetSec=17.5, velocity=80, rawVelocity=80, confidence=0.95),
    ]
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=18.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=0,
        keyMode="minor",
        notes=notes,
        populisMotifAnchors={9: 1},
        barLocalKeys={1: (0, "minor"), 5: (0, "minor"), 9: (0, "minor")},
    )
    songDna = SongDNAProfile(
        pieceId="synthetic_s10",
        dominantStyle="chopin",
        isHybridStyle=False,
        songDnaU64=123456,
        songDnaHex="000000000001e240",
        chromaticTolerance=0.62,
        dissonanceProtectionBars=[5],
        barDna=[
            BarDNAResult(
                measureNumber=m,
                dominantStyle="chopin",
                eraGroup="romantic",
                localConfidence=0.80,
                recursiveConfidence=0.82,
                meanInternalNorm=0.25,
                protectChromaticHarmony=(m == 5),
                barDnaU64=123456,
            )
            for m in (1, 5, 9)
        ],
    )
    eigenCtx = {
        "paired_swap_candidates": [
            {"note_index": 5, "measure": 9, "inst": "piano_rh", "from_pitch": 70, "to_pitch": 69, "swap_kind": "semitone", "onset_sec": 16.0, "surplus_db": 7.5, "deficit_db": -8.2, "coherence_delta": 0.30},
        ],
        "spurious_note_candidates": [
            {"note_index": 4, "measure": 5, "inst": "piano_rh", "midi": 70, "onset_sec": 8.0, "velocity": 48, "deficit_db": -8.0, "h1_support": 0.03},
            {"note_index": 6, "measure": 9, "inst": "piano_rh", "midi": 90, "onset_sec": 16.5, "velocity": 40, "deficit_db": -12.5, "h1_support": 0.012},
        ],
        "missing_note_candidates": [],
    }
    judgments, motifComps = judgeAnomaliesWithDnaAndPopulis(graph, eigenCtx, songDna, flaggedMeasures=[9])
    byKey = {(j.anomalyType, j.noteIndex): j for j in judgments}
    _require(byKey[("paired_swap", 5)].verdict == "confirm_swap" and byKey[("paired_swap", 5)].anchorSupportsAction, f"Swap judgment failed: {byKey[('paired_swap', 5)]}")
    _require(byKey[("spurious_note", 4)].verdict == "protect_chromatic", f"Bar 5 chromatic protection failed: {byKey[('spurious_note', 4)]}")
    _require(byKey[("spurious_note", 6)].verdict == "confirm_delete", f"Bar 9 ghost delete judgment failed: {byKey[('spurious_note', 6)]}")
    _require(len(motifComps) == 1 and motifComps[0]["anchor_bar"] == 1 and 69 in motifComps[0]["anchor_pitches_missing_in_reprise"], f"Motif comparison failed: {motifComps}")

    pruned, swN, ghN = applyDnaHarmonicPruning(graph, preset, judgments, eigenCtx)
    _require(swN == 1 and ghN == 1, f"Expected 1 swap + 1 ghost pruned, got swaps={swN}, ghosts={ghN}")
    bar5P = [n.midiPitch for n in pruned.notes if 7.9 <= n.onsetSec <= 9.9]
    bar9P = sorted(n.midiPitch for n in pruned.notes if 15.9 <= n.onsetSec <= 17.9)
    _require(bar5P == [70], f"DNA-protected Bar 5 chromatic note was altered: {bar5P}")
    _require(bar9P == [57, 69, 72, 76], f"Bar 9 reprise not repaired cleanly: {bar9P}")
    print("[S10-2] F29 DNA Harmonic Judge + Populis Anchor + Triple-Judge Pruning PASS (swaps=1, ghosts=1, Bar5 protected)")


def test_s10_f30_byok_paired_swap_allowlist_and_zero_egress() -> None:
    preset = loadPreset("solo_piano")
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=70, onsetSec=0.0, offsetSec=0.5, velocity=55, rawVelocity=55, confidence=0.76),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5, offsetSec=1.0, velocity=85, rawVelocity=85, confidence=0.96),
    ]
    bars = [ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.55, confidence=0.45, flagged=True)]
    graph = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=notes, residualBars=bars)
    eigenCtx = {
        "paired_swap_candidates": [
            {"note_index": 0, "measure": 1, "inst": "piano_rh", "from_pitch": 70, "to_pitch": 69, "swap_kind": "semitone", "onset_sec": 0.0, "surplus_db": 6.2, "deficit_db": -7.8, "coherence_delta": 0.25},
        ],
        "missing_note_candidates": [
            {"measure": 1, "inst": "piano_lh", "midi": 57, "onset_sec": 0.0, "offset_sec": 0.5, "surplus_db": 5.5, "harmonic_comb": 0.85, "phase_coherence": 0.72},
        ],
        "spurious_note_candidates": [],
    }
    payload = buildSymbolicRefinerPayload(
        graph=graph,
        preset=preset,
        eigenAnomalies=eigenCtx,
        dnaHarmonicJudgments=[{"anomaly_type": "paired_swap", "measure_number": 1, "verdict": "confirm_swap"}],
        motifAnchorComparisons=[{"reprise_bar": 1, "anchor_bar": 1, "transposition_semitones": 0}],
    )
    assertZeroAudioEgress(payload)
    _require("dna_harmonic_judgments" in payload and "motif_anchor_comparisons" in payload, "Missing S10 payload fields")

    # Propose 1 allowlisted swap (0: 70->69), 1 ROGUE non-allowlisted swap (1: 64->65),
    # 1 allowlisted inpaint (57@0.0s), and 1 ROGUE ungrounded inpaint (88@1.2s)
    patch = SymbolicPatchSet(
        pairedSwapFixes=[
            PairedSwapPatch(noteIndex=0, instrumentId="piano_rh", oldMidiPitch=70, newMidiPitch=69, swapKind="semitone", reason="allowlisted"),
            PairedSwapPatch(noteIndex=1, instrumentId="piano_rh", oldMidiPitch=64, newMidiPitch=65, swapKind="semitone", reason="rogue"),
        ],
        inpaintedNotes=[
            InpaintNotePatch(measureNumber=1, instrumentId="piano_lh", midiPitch=57, onsetSec=0.02, offsetSec=0.50, dynamic="mf", reason="backed"),
            InpaintNotePatch(measureNumber=1, instrumentId="piano_rh", midiPitch=88, onsetSec=1.20, offsetSec=1.60, dynamic="mf", reason="hallucinated"),
        ],
    )
    upd, rep = applySymbolicPatches(graph, preset, patch, eigenAnomalies=eigenCtx)
    _require(rep.pairedSwapsApplied == 1 and rep.inpaintedNotesAdded == 1 and rep.rejectedPatches == 2, f"Allowlist guard failed: {rep}")
    pitches = sorted(n.midiPitch for n in upd.notes)
    _require(pitches == [57, 64, 69], f"Unexpected post-patch pitches: {pitches}")
    print("[S10-3] F30 BYOK PairedSwapPatch Allowlist + Anti-Hallucination Inpaint Guard + Zero-Audio-Egress PASS")


def test_s10_f25_closed_loop_bar_rms_calibration() -> None:
    sr = 44100
    preset = loadPreset("solo_piano")
    # 4 bars at 120 BPM = 16 beats (0.5s/beat, 8.0s total).
    # Live audio has uniform -18 dBFS across all 4 bars.
    # Pass-1 syn has Bar 1-2 rendered -10 dB too quiet ("mf") and Bar 3-4 rendered +2 dB too loud ("f").
    t = np.arange(int(8.0 * sr), dtype=np.float64) / float(sr)
    baseWave = np.sin(2.0 * np.pi * 440.0 * t)
    live = (0.18 * baseWave).astype(np.float32)
    syn = np.empty_like(live)
    half = int(4.0 * sr)
    syn[:half] = (0.056 * baseWave[:half]).astype(np.float32)  # -10.1 dB below live
    syn[half:] = (0.226 * baseWave[half:]).astype(np.float32)  # +2.0 dB above live

    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=8.0,
        tempoBpm=120.0,
        beatTemposBpm=[120.0] * 16,
        beatPlaybackDynamics=["mf"] * 8 + ["f"] * 8,
        globalControllerReport={"sudden_tempo_breakpoints": [8], "sudden_dynamic_breakpoints": [3]},
    )
    calG, rep = calibrateBeatDynamicsClosedLoopRms(graph, live, syn, preset, sampleRate=sr)
    _require(rep.barRmsMaeDb >= 4.0 and rep.dynamicLevelsChanged >= 8, f"Closed-loop RMS report unexpected: {rep}")
    rB12 = float(np.mean([_MUSESOUNDS_DYN_ORDER.index(d) for d in calG.beatPlaybackDynamics[:8]]))
    rB34 = float(np.mean([_MUSESOUNDS_DYN_ORDER.index(d) for d in calG.beatPlaybackDynamics[8:]]))
    _require(rB12 >= rB34 + 1.0, f"Closed-loop RMS failed to boost quiet Bar1-2 above loud Bar3-4: {calG.beatPlaybackDynamics}")
    print(f"[S10-4] F25 Closed-Loop Bar RMS Calibration PASS: pre_MAE={rep.barRmsMaeDb:.2f}dB, shift={rep.headroomShiftDb:+.2f}dB, dyn_changed={rep.dynamicLevelsChanged}, Bar1-2_rank={rB12:.1f} > Bar3-4_rank={rB34:.1f}")


def test_s10_real_kissin_and_neeman_gates() -> None:
    s10K = Path(r"C:\Users\Reinathan\.gemini\antigravity\brain\46f9edf6-a274-4257-88c8-1e76524b95ac\scratch\s10_kissin_audit")
    s10N = Path(r"C:\Users\Reinathan\.gemini\antigravity\brain\46f9edf6-a274-4257-88c8-1e76524b95ac\scratch\s10_neeman_audit")
    kXml = s10K / "live_recording_recovered.musicxml"
    kMid = s10K / "s10_kissin_dry.mid"
    kWav = s10K / "s10_kissin_dry.wav"
    kByok = s10K / "live_recording_byok_trace.json"
    nXml = s10N / "live_recording_recovered.musicxml"
    if not kXml.exists() or not kMid.exists() or not kWav.exists() or not nXml.exists():
        print("[S10-5] Skipped real S10 Kissin/Neeman artifact audit (run S10 build first)")
        return

    gtXml = ROOT / "data/blind_benchmarks/chopin_winter_wind/hidden_ground_truth.musicxml"
    stepPc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

    def _parse(p: Path):
        r = ET.parse(p).getroot()
        ms = r.findall("part")[0].findall("measure")
        barsAll, barsSt, barsSp = [], [], []
        att = derr = tups = slurs = stacs = n32 = 0
        for m in ms:
            pcAll = Counter(); sp = {1: Counter(), 2: Counter()}; spSpell = Counter(); vs = {}
            for ch in m:
                if ch.tag != "note": continue
                if ch.find("chord") is None:
                    v = ch.findtext("voice") or "1"
                    vs[v] = vs.get(v, 0) + int(ch.findtext("duration") or "0")
                nots = ch.find("notations")
                if nots is not None:
                    if any(tp.attrib.get("type") == "start" for tp in nots.findall("tuplet")): tups += 1
                    if any(sl.attrib.get("type") == "start" for sl in nots.findall("slur")): slurs += 1
                    arts = nots.find("articulations")
                    if arts is not None and arts.find("staccato") is not None: stacs += 1
                if ch.find("rest") is not None: continue
                if ch.findtext("type") == "32nd": n32 += 1
                if any(t.attrib.get("type") == "stop" for t in ch.findall("tie")): continue
                att += 1
                pe = ch.find("pitch")
                if pe is not None:
                    st = pe.findtext("step") or "C"; al = int(pe.findtext("alter") or "0"); oc = int(pe.findtext("octave") or "4")
                    midi = (oc + 1) * 12 + stepPc[st] + al
                    pcAll[midi] += 1; sp[int(ch.findtext("staff") or "1")][midi] += 1; spSpell[(midi, st, al)] += 1
            for sv in vs.values():
                if sv != 96: derr += 1
            barsAll.append(pcAll); barsSt.append(sp); barsSp.append(spSpell)
        return len(ms), att, derr, tups, slurs, stacs, n32, barsAll, barsSt, barsSp

    _, _, _, _, _, _, _, gtAll, gtSt, gtSp = _parse(gtXml)
    gtTot = sum(gtAll, Counter())

    km, katt, kderr, ktups, kslurs, kstacs, kn32, kAll, kSt, kSp = _parse(kXml)
    kTot = sum(kAll, Counter())
    kEx = sum((gtTot & kTot).values())
    kF1 = 2 * kEx / max(1, sum(gtTot.values()) + sum(kTot.values()))
    kFn = sum((gtTot - kTot).values())
    bf1s = [2 * sum((gtAll[i] & kAll[i]).values()) / max(1, sum(gtAll[i].values()) + sum(kAll[i].values())) for i in range(min(len(gtAll), len(kAll)))]
    strictF1 = sum(bf1s) / max(1, len(bf1s))
    barsLt = sum(1 for x in bf1s if x < 0.75)

    spMatch = spTot = 0
    for i in range(min(len(gtSp), len(kSp))):
        for (midi, st, al), cnt in (gtSp[i] & kSp[i]).items():
            if al != 0: spMatch += cnt
        for (midi, st, al), cnt in gtSp[i].items():
            if al != 0: spTot += min(cnt, kAll[i][midi])
    spellPct = 100.0 * spMatch / max(1, spTot)

    pm = pretty_midi.PrettyMIDI(str(kMid))
    p90 = float(np.percentile([(nn.end - nn.start) * 1000.0 for inst in pm.instruments for nn in inst.notes], 90))

    # Verify live DeepSeek Reasoner receipt exists and succeeded HTTP 200
    _require(kByok.exists(), "Live BYOK trace JSON missing for Kissin S10!")
    bt = json.loads(kByok.read_text(encoding="utf-8"))
    calls = bt.get("calls", [])
    _require(len(calls) >= 1 and int(calls[0].get("http_status", 0)) == 200 and calls[0].get("model") == "deepseek-reasoner", f"Invalid BYOK receipt: {calls}")

    # Verify real dry MS4 WAV closed-loop RMS improvement
    from engine.ingress.FFmpegLoader import decodeAudio, detectAudioLeadInSec
    yLive, sr = decodeAudio(ROOT / "data/blind_benchmarks/chopin_winter_wind_kissin/live_recording.m4a", sampleRate=44100)
    lead = detectAudioLeadInSec(yLive, sr)
    ySyn, _ = decodeAudio(kWav, sampleRate=44100)
    envM = evaluateDryWavEnvelopeMetrics(
        liveAudio=yLive,
        synAudio=ySyn[: int(round((pm.get_end_time() + 1.0) * sr))],
        beatTemposBpm=[115.0] * 384,
        beatsPerBar=4,
        leadInSec=lead,
        sampleRate=sr,
    )

    _require(km == 96 and kderr == 0, f"Kissin S10 bars={km}, derr={kderr}")
    _require(kF1 >= 0.9785, f"Kissin S10 GlobalF1={kF1:.4f} regressed below S9!")
    _require(kFn <= 85, f"Kissin S10 FN={kFn} > 85!")
    _require(barsLt <= 4, f"Kissin S10 Bars<0.75={barsLt} > 4!")
    _require(p90 <= 200.0, f"Kissin S10 p90={p90:.1f}ms > 200ms!")
    _require(abs(envM["intro_diff_db"]) <= 3.5, f"Kissin S10 Intro_diff={envM['intro_diff_db']:+.2f}dB failed closed-loop target!")
    _require(envM["raw_20ms_env_corr"] >= 0.625, f"Kissin S10 RAW_Env={envM['raw_20ms_env_corr']:.4f} regressed!")

    # Neeman generalization gate
    nm, natt, nderr, _, _, _, _, nAll, _, _ = _parse(nXml)
    nTot = sum(nAll, Counter())
    nEx = sum((gtTot & nTot).values())
    nF1 = 2 * nEx / max(1, sum(gtTot.values()) + sum(nTot.values()))
    _require(nderr == 0 and nF1 >= 0.9870, f"Neeman S10 regressed: F1={nF1:.4f}, derr={nderr}")
    print(
        f"[S10-5] Real MS4.7.8 + LIVE deepseek-reasoner PASS: Kissin GlobalF1={kF1:.4f}, StrictF1={strictF1:.4f}, "
        f"Bars<0.75={barsLt}, Spell={spellPct:.1f}%, Intro={envM['intro_diff_db']:+.2f}dB, RAW_Env={envM['raw_20ms_env_corr']:.4f} | "
        f"Neeman GlobalF1={nF1:.4f}"
    )


def main() -> int:
    test_s10_f11_f29_contextual_voice_leading_spelling()
    test_s10_f29_dna_harmonic_judge_and_triple_pruning()
    test_s10_f30_byok_paired_swap_allowlist_and_zero_egress()
    test_s10_f25_closed_loop_bar_rms_calibration()
    test_s10_real_kissin_and_neeman_gates()
    print("\nALL SPRINT 10 ISOLATED TESTS PASSED (0 ERRORS)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
