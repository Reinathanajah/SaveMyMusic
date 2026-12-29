from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.CLI import buildParser
from engine.Config import ExportConfig, loadPreset
from engine.coupled.DampedBeliefReinforcement import (
    BETA_SUM,
    KM_LAMBDA,
    MAX_BP_ITERS,
    MU_TOT,
    RedNoteDecision,
    _buildBpOperators,
    bpOneStepOperator,
    runDampedBeliefReinforcement,
    runDampedFactorBp,
)
from engine.coupled.GapMotifWitness import GapWitnessProposal
from engine.coupled.RedNoteSlotOverlay import applyRedNoteSlotOverlay
from engine.coupled.StateTensor import StateTensor
from engine.coupled.UrtextArbitrator import IDIOM_PRIOR_TABLE, UrtextArbitrationResult
from engine.dna.ScoreParsers import parseExternalMusicxmlToGraph
from engine.dna.VEBUniverse import DNAUniverseStore
from engine.export.MusicXMLWriter import (
    BatchExportSpec,
    exportCandidateGraphBatch,
    writeMusicxmlScore,
)
from engine.Schema import CandidateNoteGraph, NoteEvent, QuantizedSlot
from tests._xml_helpers import auditMusicxmlDurationConservation, parseXmlRootNoNs

ROOT = Path(__file__).resolve().parents[1]


def _countXmlDurErrs(xmlPath: Path) -> tuple[int, int]:
    """Delegate MusicXML duration conservation audit to shared namespace-aware helper (catches empty bars & non-4/4)."""
    audit = auditMusicxmlDurationConservation(xmlPath)
    return int(audit["measuresChecked"]), int(audit["durErr"])


def _inspectMsczRedNotes(msczPath: Path) -> tuple[int, int]:
    redCount = mutedCount = 0
    with zipfile.ZipFile(msczPath, "r") as zin:
        mscxName = next(n for n in zin.namelist() if n.lower().endswith(".mscx"))
        root = parseXmlRootNoNs(zin.read(mscxName).decode("utf-8", errors="strict"))
    for noteEl in root.iter("Note"):
        isRed = any(
            c.attrib.get("r") == "204" and c.attrib.get("g") == "0" and c.attrib.get("b") == "0"
            for c in noteEl.findall("color")
        )
        if isRed:
            redCount += 1
            if noteEl.findtext("play") == "0":
                mutedCount += 1
    return redCount, mutedCount


def _bandEnergyDb(wavPath: Path, t0: float, t1: float, fHz: float) -> float:
    pcm, sr = sf.read(str(wavPath), dtype="float32")
    mono = pcm.mean(axis=1) if pcm.ndim > 1 else pcm
    i0, i1 = max(0, int(round(t0 * sr))), min(len(mono), int(round(t1 * sr)))
    seg = mono[i0:i1]
    if seg.size < 64:
        return -120.0
    win = np.hanning(seg.size)
    spec = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
    mask = (freqs >= fHz * 0.94) & (freqs <= fHz * 1.06)
    e = float(np.sqrt(np.mean(spec[mask] ** 2))) if np.any(mask) else 0.0
    return 20.0 * math.log10(max(e, 1e-9))


def _assertT1BanachAndT2KmCollapse() -> None:
    assert abs(BETA_SUM - 0.80) < 1e-9
    phi = np.array([0.4, -0.3, 0.8, -0.5, 4.0, 4.0], dtype=np.float64)
    factors = [
        ("mot", [0, 1, 2, 4], [0.9, 0.9, 0.9, 1.0]),
        ("mot", [1, 2, 3, 5], [0.9, 0.9, 0.9, 1.0]),
        ("temp", [0, 1], [0.85, 0.85]),
        ("temp", [2, 3], [0.85, 0.85]),
        ("vert", [0, 2], [0.85, 0.85]),
        ("vert", [1, 3], [0.85, 0.85]),
    ]
    ops = _buildBpOperators(len(phi), factors)
    nEdges = int(ops[3].size)
    rng = np.random.default_rng(42)
    maxRatio = 0.0
    for _ in range(25):
        m1, m2 = rng.uniform(-1.5, 1.5, size=nEdges), rng.uniform(-1.5, 1.5, size=nEdges)
        t1, _ = bpOneStepOperator(m1, phi, *ops)
        t2, _ = bpOneStepOperator(m2, phi, *ops)
        maxRatio = max(maxRatio, float(np.max(np.abs(t1 - t2))) / max(1e-12, float(np.max(np.abs(m1 - m2)))))
    assert maxRatio <= 0.80 + 1e-9

    phi4 = np.array([0.2, -0.2, 0.2, -0.2], dtype=np.float64)
    cycFactors = [("mot", [0, 1], [1.0, 1.0]), ("temp", [1, 2], [1.0, 1.0]), ("mot", [2, 3], [1.0, 1.0]), ("temp", [3, 0], [1.0, 1.0])]
    ops4 = _buildBpOperators(4, cycFactors)
    mu = np.array([1.2, -1.2, 1.2, -1.2, 1.2, -1.2, 1.2, -1.2], dtype=np.float64)
    deltas = []
    for _ in range(MAX_BP_ITERS):
        muTilde, _ = bpOneStepOperator(mu, phi4, *ops4)
        muNext = (1.0 - KM_LAMBDA) * mu + KM_LAMBDA * muTilde
        deltas.append(float(np.max(np.abs(muNext - mu))))
        mu = muNext
    assert deltas[-1] < 0.30 * deltas[0]


def _assertT3SilenceVeto() -> None:
    phiT3 = np.array([-np.inf, 4.0, -6.0, 0.2, 4.0], dtype=np.float64)
    facT3 = [("mot", [0, 1, 2, 3, 4], [1.0] * 5), ("temp", [0, 3, 4], [1.0] * 3), ("vert", [2, 3, 4], [1.0] * 3)]
    finalQ, bpDelta, _ = runDampedFactorBp(phiT3, facT3, nIters=MAX_BP_ITERS, dampingLambda=KM_LAMBDA)
    assert finalQ[0] == -np.inf and finalQ[1] >= 4.0 - MU_TOT > 0.0
    assert finalQ[2] <= -6.0 + MU_TOT < 0.0 and np.all(np.abs(bpDelta) <= MU_TOT + 1e-9)


def _assertT4DeterministicLedger(tmp_path: Path) -> None:
    dnaDb = ROOT / "data" / "dna_universe_piano.smmdna"
    shaBefore = hashlib.sha256(dnaDb.read_bytes()).hexdigest() if dnaDb.exists() else None
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=8.0, tempoBpm=120.0, beatTimesSec=[k * 0.5 for k in range(17)],
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60 + (k % 5), onsetSec=round(k * 0.10, 4), offsetSec=round(k * 0.10 + 0.08, 4), velocity=80) for k in range(80)],
    )
    arb = UrtextArbitrationResult(applied=True, mode="single_instrument", idiomPriors=IDIOM_PRIOR_TABLE["chopin"])
    with StateTensor.openRun("t4_det", scratchRoot=tmp_path) as z:
        z.transkunFrameS0 = np.full((88, 400), -0.5, dtype=np.float16)
        props = [GapWitnessProposal(2, 0, 1, "piano_rh", 64, 2.15, 0.12, "S1_subset4", 3, 0, (1, 3, 4), 0, 0.90, "test")]
        out1 = runDampedBeliefReinforcement(g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=props)
        out2 = runDampedBeliefReinforcement(g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=props)
    s1, s2 = json.dumps(out1.ledger, sort_keys=True), json.dumps(out2.ledger, sort_keys=True)
    assert s1 == s2 and "uuid" not in s1.lower() and "timestamp" not in s1.lower()
    assert len(out1.decisions) == 1 and out1.decisions[0].posteriorProb >= 0.80
    assert dnaDb.exists(), f"Missing required DNA DB: {dnaDb}"
    assert hashlib.sha256(dnaDb.read_bytes()).hexdigest() == shaBefore and DNAUniverseStore(dnaDb).verifyIntegrity()


def test_s14b_four_stability_theorems_and_zero_smmdna_mutation(tmp_path: Path) -> None:
    """Prove T1 Banach<=0.80, T2 KM 4-cycle collapse, T3 silence veto & Gray-Zone confinement, T4 deterministic ledger + 0 .smmdna mutation."""
    _assertT1BanachAndT2KmCollapse()
    _assertT3SilenceVeto()
    _assertT4DeterministicLedger(tmp_path)
    nsXml = tmp_path / "meter_34_and_empty.musicxml"
    nsXml.write_text(
        "<score-partwise xmlns='http://www.musicxml.org/ns/musicxml'>"
        "<part id='P1'>"
        "<measure number='1'><attributes><divisions>24</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>"
        "<note><pitch><step>C</step><octave>4</octave></pitch><duration>72</duration><voice>1</voice></note></measure>"
        "<measure number='2'></measure>"
        "</part></score-partwise>",
        encoding="utf-8",
    )
    assert _countXmlDurErrs(nsXml) == (2, 1)


def _buildS14bOverlayGraphs() -> tuple[CandidateNoteGraph, object, object, object, CandidateNoteGraph]:
    baseSlots = [QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=0, endDiv=24, gridName="1/16", dynamic="mf", velocity=84)]
    gNoRed = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=baseSlots)
    redDecRest = RedNoteDecision(1, 2, 0, "piano_rh", 81, 1.0, 0.25, "S1_subset4", 3, 0, (2, 3, 4), "A1_signal", 1.8, 0.3, 2.2, 0.90, "rest_test")
    ovRest = applyRedNoteSlotOverlay(gNoRed, gNoRed, [redDecRest], totalMeasuresA=1)
    assert ovRest.modeCounts.get("mode1_rest_split") == 1

    redDecChord = RedNoteDecision(1, 0, 0, "piano_rh", 67, 0.0, 0.5, "S3_vertical_octave", 3, 0, (2, 3, 4), "A1_signal", 1.8, 0.3, 2.2, 0.90, "chord_test")
    ovChord = applyRedNoteSlotOverlay(gNoRed, gNoRed, [redDecChord], totalMeasuresA=1)
    assert ovChord.modeCounts.get("mode3_mixed_chord") == 1

    sextSlots = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=p, startDiv=s, endDiv=e, gridName="1/24", dynamic="mf", velocity=80)
        for p, s, e in ((72, 0, 8), (74, 8, 12), (76, 12, 16), (77, 16, 20), (79, 20, 24), (72, 24, 36), (76, 36, 40), (77, 40, 44), (79, 44, 48))
    ]
    gSextA = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=sextSlots)
    decsSext = [
        RedNoteDecision(1, 0, 1, "piano_rh", 69, 0.08, 0.08, "S1_subset4", 4, 0, (2, 3, 4, 5), "A2_masked", 1.2, 0.4, 2.3, 0.91, "split8"),
        RedNoteDecision(1, 1, 1, "piano_rh", 69, 0.58, 0.08, "S1_subset4", 4, 0, (2, 3, 4, 5), "A2_masked", 1.2, 0.4, 2.3, 0.91, "split12a"),
        RedNoteDecision(1, 1, 2, "piano_rh", 74, 0.66, 0.08, "S1_subset4", 4, 0, (2, 3, 4, 5), "A2_masked", 1.2, 0.4, 2.3, 0.91, "split12b"),
    ]
    ovSext = applyRedNoteSlotOverlay(gSextA, gSextA, decsSext, totalMeasuresA=1)
    assert ovSext.modeCounts.get("mode2_stretched_split") == 3
    assert all(sl.voice == 1 for sl in ovSext.graphB.quantizedSlots)
    assert gSextA.quantizedSlots[0].endDiv == 8 and gSextA.quantizedSlots[5].endDiv == 36

    gTied = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0,
        quantizedSlots=[
            QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=0, endDiv=24, gridName="1/16", dynamic="mf", velocity=80),
            QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=76, startDiv=84, endDiv=108, gridName="1/16", dynamic="mf", velocity=76, isAdvisoryRedNote=True),
        ],
    )
    return gNoRed, ovRest, ovChord, ovSext, gTied


def _assertRedNoteXmlInvariants(tmp_path: Path) -> None:
    for xmlName, expBars in (("nored.musicxml", 1), ("rest_muted.musicxml", 1), ("chord_muted.musicxml", 1), ("sext_split.musicxml", 1), ("tied_red.musicxml", 2)):
        assert _countXmlDurErrs(tmp_path / xmlName) == (expBars, 0)

    chordRoot = parseXmlRootNoNs(tmp_path / "chord_muted.musicxml")
    chordNotes = [n for n in chordRoot.findall(".//measure[@number='1']/note") if n.find("rest") is None]
    assert len(chordNotes) == 2 and chordNotes[0].attrib.get("color") is None and chordNotes[0].find("chord") is None
    assert chordNotes[1].attrib.get("color") == "#CC0000" and chordNotes[1].find("chord") is not None and "dynamics" not in chordNotes[1].attrib


def _assertRedNoteMsczInvariants(tmp_path: Path) -> None:
    tiedRoot = parseXmlRootNoNs(tmp_path / "tied_red.musicxml")
    tiedEls = [td for n in tiedRoot.findall(".//note[@color='#CC0000']") for td in n.findall("./notations/tied")]
    assert {(td.attrib.get("type"), td.attrib.get("color")) for td in tiedEls} == {("start", "#CC0000"), ("stop", "#CC0000")}

    expectedMscz = {
        "nored.mscz": (0, 0), "rest_muted.mscz": (1, 1), "rest_on.mscz": (1, 0),
        "chord_muted.mscz": (1, 1), "sext_split.mscz": (3, 3), "tied_red.mscz": (2, 2),
    }
    for name, exp in expectedMscz.items():
        assert _inspectMsczRedNotes(tmp_path / name) == exp


@pytest.mark.live_ms4
def test_s14b_live_ms4_roundtrip_mute_chord_stretched_split_and_tied_red(tmp_path: Path) -> None:
    """LIVE MuseScore4.exe -j roundtrip for: (1) red in rest + WAV mute parity, (2) mixed black+red chord, (3) stretched split dur=8/12, (4) tied red note."""
    preset = loadPreset("solo_piano")
    exportOff = ExportConfig(enableRedNoteImputation=True, redNotePlayback="off")
    exportOn = ExportConfig(enableRedNoteImputation=True, redNotePlayback="on")
    gNoRed, ovRest, ovChord, ovSext, gTied = _buildS14bOverlayGraphs()

    specsOff = [
        BatchExportSpec(gNoRed, preset, tmp_path / "nored.musicxml", tmp_path / "nored.mscz", "NoRed", 1, editorialUrtext=False),
        BatchExportSpec(ovRest.graphB, preset, tmp_path / "rest_muted.musicxml", tmp_path / "rest_muted.mscz", "RestMuted", 1, editorialUrtext=True),
        BatchExportSpec(ovChord.graphB, preset, tmp_path / "chord_muted.musicxml", tmp_path / "chord_muted.mscz", "ChordMuted", 1, editorialUrtext=True),
        BatchExportSpec(ovSext.graphB, preset, tmp_path / "sext_split.musicxml", tmp_path / "sext_split.mscz", "SextSplit", 1, editorialUrtext=True),
        BatchExportSpec(gTied, preset, tmp_path / "tied_red.musicxml", tmp_path / "tied_red.mscz", "TiedRed", 2, editorialUrtext=True),
    ]
    exportCandidateGraphBatch(specsOff, exportCfg=exportOff)
    exportCandidateGraphBatch(
        [BatchExportSpec(ovRest.graphB, preset, tmp_path / "rest_on.musicxml", tmp_path / "rest_on.mscz", "RestOn", 1, editorialUrtext=True)],
        exportCfg=exportOn,
    )
    _assertRedNoteXmlInvariants(tmp_path)
    _assertRedNoteMsczInvariants(tmp_path)

    wavNoRed, wavMuted, wavOn = tmp_path / "nored.wav", tmp_path / "rest_muted.wav", tmp_path / "rest_on.wav"
    runMusescoreBatch([(tmp_path / "nored.mscz", wavNoRed), (tmp_path / "rest_muted.mscz", wavMuted), (tmp_path / "rest_on.mscz", wavOn)])
    pcmBase, _ = sf.read(str(wavNoRed), dtype="float32")
    pcmMute, _ = sf.read(str(wavMuted), dtype="float32")
    rmsDiffDb = abs(20.0 * math.log10((float(np.sqrt(np.mean(pcmMute ** 2))) + 1e-9) / (float(np.sqrt(np.mean(pcmBase ** 2))) + 1e-9)))
    eMute = _bandEnergyDb(wavMuted, 1.0, 1.35, 880.0)
    eOn = _bandEnergyDb(wavOn, 1.0, 1.35, 880.0)
    assert rmsDiffDb <= 0.5 and (eOn - eMute) > 20.0


def _assertZeroFpJazzAndProgMetal(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    with StateTensor.openRun("zero_fp_synth", scratchRoot=tmp_path) as z:
        z.transkunFrameS0 = np.full((88, 20000), 0.0, dtype=np.float16)
        gJazz = CandidateNoteGraph(
            presetName="solo_piano", durationSec=16.0, tempoBpm=280.0,
            notes=[NoteEvent(instrumentId="piano_rh", midiPitch=int(rng.integers(55, 88)), onsetSec=round(k * 0.1, 4), offsetSec=round(k * 0.1 + 0.08, 4), velocity=85) for k in range(150)],
        )
        assert len(runDampedBeliefReinforcement(gJazz, UrtextArbitrationResult(applied=True, mode="single_instrument", idiomPriors=IDIOM_PRIOR_TABLE["jazz_bebop"]), stateTensor=z).decisions) == 0
        gDt = CandidateNoteGraph(
            presetName="solo_piano", durationSec=14.0, tempoBpm=120.0, timeSigNum=7, timeSigDen=8,
            notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60 + ((k * 3) % 14), onsetSec=round(k * 0.08, 4), offsetSec=round(k * 0.08 + 0.06, 4), velocity=95) for k in range(140)],
        )
        assert len(runDampedBeliefReinforcement(gDt, UrtextArbitrationResult(applied=True, mode="single_instrument", idiomPriors=IDIOM_PRIOR_TABLE["prog_metal"]), stateTensor=z).decisions) == 0


def test_s14b_track_a_firewall_circuit_breaker_cli_and_zero_fp_jazz_dt(tmp_path: Path) -> None:
    """Verify Track-A firewall fail-loud assert, Anti-Spam Circuit Breaker, CLI buildParser flags, and 0 FP on Jazz + Dream Theater."""
    preset = loadPreset("solo_piano")
    gRed = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.5, isAdvisoryRedNote=True, source="advisory_red_imputation")],
    )
    with pytest.raises(AssertionError, match="Track-A Firewall"):
        writeMusicxmlScore(gRed, preset, tmp_path / "bad_track_a.musicxml", editorialUrtext=False)
    with pytest.raises(AssertionError, match="Track-A Firewall"):
        applyRedNoteSlotOverlay(gRed, gRed, [], totalMeasuresA=1)

    gSmall = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, beatTimesSec=[k * 0.5 for k in range(9)],
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60 + (k % 8), onsetSec=round(k * 0.25, 4), offsetSec=round(k * 0.25 + 0.2, 4), velocity=80) for k in range(20)],
    )
    arb = UrtextArbitrationResult(applied=True, mode="single_instrument", idiomPriors=IDIOM_PRIOR_TABLE["chopin"])
    spamProps = [GapWitnessProposal(1 + (k % 2), k % 4, 1, "piano_rh", 64 + (k % 5), 0.1 * k, 0.1, "S1_subset4", 3, 0, (1, 2), 0, 0.9, "spam") for k in range(3)]
    cbOut = runDampedBeliefReinforcement(gSmall, arb, totalMeasures=2, proposalsOverride=spamProps)
    assert cbOut.circuitBreakerTripped is True and cbOut.decisions == [] and cbOut.ledger["status"] == "red_note_circuit_breaker_tripped"

    parser = buildParser()
    aDef = parser.parse_args(["recover", "kissin.m4a"])
    aOff = parser.parse_args(["recover", "kissin.m4a", "--no-red-notes", "--red-note-playback", "on"])
    assert aDef.no_red_notes is False and aDef.red_note_playback == "off"
    assert aOff.no_red_notes is True and aOff.red_note_playback == "on"
    _assertZeroFpJazzAndProgMetal(tmp_path)


@pytest.mark.live_assets
def test_s14b_live_assets_zero_fp_external_classical_scores(tmp_path: Path) -> None:
    """[RF20 / R8-14] Live external_corpus asset test: 0 FP across >= 8 real classical MusicXML scores."""
    preset = loadPreset("solo_piano")
    arb = UrtextArbitrationResult(applied=True, mode="single_instrument", idiomPriors=IDIOM_PRIOR_TABLE["chopin"])
    classicalCandidates = sorted((ROOT / "data" / "external_corpus").rglob("*.musicxml"))
    gtWw = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    scorePaths = ([gtWw] if gtWw.exists() else []) + [p for p in classicalCandidates if p != gtWw]
    tested = 0
    with StateTensor.openRun("zero_fp_classical", scratchRoot=tmp_path) as z:
        z.transkunFrameS0 = np.full((88, 20000), 0.0, dtype=np.float16)
        for sp in scorePaths:
            if tested >= 8:
                break
            gCl = parseExternalMusicxmlToGraph(sp, preset, maxBars=48)
            if gCl is None or len(gCl.notes) < 40:
                continue
            out = runDampedBeliefReinforcement(gCl, arb, stateTensor=z)
            assert len(out.decisions) == 0, f"Unexpected red-note FP on clean classical GT {sp.name}: {out.decisions[:3]}"
            tested += 1
        assert tested >= 8, f"Expected >= 8 classical GT scores tested, got {tested}"
