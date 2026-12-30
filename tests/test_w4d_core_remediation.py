"""Fail-loud RED->GREEN regression suite for WAVE 4D Core Code Remediation (W4D-01..W4D-09)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from engine.calibration.NeuralVoicePrior import (
    DEFAULT_VOICE_PRIOR_MODEL_PATH,
    extractVoiceNoteFeatures,
)
from engine.conductor.NeuralGridPrior import (
    DEFAULT_GRID_PRIOR_MODEL_PATH,
    loadNeuralGridPrior,
    predictBeatGridPotentials,
)
from engine.conductor.NeuralOrnamentPrior import _barDensityArrays
from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.conductor.RMSGainCalibrator import _resolveCalibratedBeatIdx
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.conductor.SymbolicLexicon import applySymbolicLexiconWave10a
from engine.conductor.TempoWaveSmoother import _barCombinedRank
from engine.Config import ConductorConfig, ExportConfig, loadPreset
from engine.coupled.CoupledGraphRunner import (
    _applyWave5BarNodeDnaPriors,
    _patchScopedBarHands,
)
from engine.coupled.StateTensor import StateTensor
from engine.dna.BarNodeMatrix import (
    _estimateBarGridDist4,
    buildBarNodeMatrix,
)
from engine.dna.CorpusCatalog import (
    REAL_EXTERNAL_CORPUS_SPECS,
    SCALED_LIVE_AUDIO_MAP,
    isHeldOutPath,
)
from engine.dna.DNABridge import isProtectedNoteOvercorrection
from engine.dna.NeuralDnaHeads import extractTranspositionInvariantContour24
from engine.export.DurationDecomposer import computeTokenEffectiveTempo
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.Schema import (
    BarNodeStructuralPriors,
    CandidateNoteGraph,
    NoteEvent,
    OctaveShiftEvent,
    OrnamentEvent,
    PedalEvent,
    QuantizedSlot,
)
from engine.structure.KeyDetector import detectLocalBarKeysViterbi
from engine.structure.OnsetEnvelopes import _buildHybridEnvelopes, _coalesceSparseBeatAnchors
from engine.structure.TempogramViterbi import _estimateRegimeTempoCurve
from engine.synthesis.SphereManifold import buildSphereEmotionalManifold

ROOT = Path(__file__).resolve().parents[1]


def _mkNote(
    pitch: int,
    onset: float,
    offset: float,
    inst: str = "piano_rh",
    vel: int = 82,
    voice: int = 1,
    dyn: str = "mf",
) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=round(onset, 4),
        offsetSec=round(offset, 4),
        velocity=vel,
        rawVelocity=vel,
        rawDurationSec=max(0.01, round(offset - onset, 4)),
        confidence=0.92,
        voice=voice,
        dynamic=dyn,
    )


def _scanOctaveSpanAnomalies(xmlPath: Path) -> tuple[int, int, int]:
    root = ET.parse(xmlPath).getroot()
    openSt: dict[tuple[str, str], str] = {}
    dupStarts, orphanStops = 0, 0
    for mEl in root.findall(".//measure"):
        for dEl in mEl.findall("./direction"):
            st = dEl.findtext("staff") or "1"
            for osEl in dEl.findall("./direction-type/octave-shift"):
                oType = osEl.attrib.get("type", "")
                num = osEl.attrib.get("number", "1")
                key = (st, num)
                if oType in ("down", "up"):
                    if key in openSt:
                        dupStarts += 1
                    openSt[key] = oType
                elif oType == "stop":
                    if key not in openSt:
                        orphanStops += 1
                    else:
                        del openSt[key]
    return dupStarts, orphanStops, len(openSt)


def test_w4d_01_cadenza_closes_open_octave_shift_and_prevents_orphan_stop(tmp_path: Path) -> None:
    """[W4D-01 | W4C-01] Cadenza measures must close open 8va/8vb cleanly and never emit DUP_START or ORPHAN_STOP."""
    preset = loadPreset("solo_piano")
    spb = 0.5
    bts = [round(k * spb, 4) for k in range(25)]
    notes: list[NoteEvent] = []
    slots: list[QuantizedSlot] = []
    for bar in range(6):
        t0 = bar * 2.0
        bDiv = bar * 96
        if bar == 2:
            for k in range(24):
                on = t0 + k * (2.0 / 24.0)
                notes.append(_mkNote(72 + (k % 12), on, on + 0.06, "piano_rh"))
        else:
            p = 90 if bar in (0, 1, 5) else 60
            for q in range(4):
                on = t0 + q * spb
                notes.append(_mkNote(p, on, on + 0.40, "piano_rh"))
                slots.append(QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=p, startDiv=bDiv + q * 24, endDiv=bDiv + (q + 1) * 24, velocity=85))
        notes.append(_mkNote(48, t0, t0 + 1.8, "piano_lh"))
        slots.append(QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=48, startDiv=bDiv, endDiv=bDiv + 96, velocity=80))

    cadIdxs = tuple(i for i, n in enumerate(notes) if n.instrumentId == "piano_rh" and 4.0 <= n.onsetSec < 6.0)
    cadOrn = OrnamentEvent(
        ornamentId="orn_cad_1",
        ornamentType="cadenza_fioritura",
        instrumentId="piano_rh",
        voice=1,
        startSec=4.0,
        endSec=5.95,
        anchorOnsetSec=4.0,
        memberNoteIndices=cadIdxs,
        memberPitches=tuple(notes[i].midiPitch for i in cadIdxs),
        direction="up",
        realizedNoteCount=len(cadIdxs),
        barNumber=3,
    )
    graphA = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=12.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=bts,
        downbeatBeatIndices=[0, 4, 8, 12, 16, 20],
        notes=notes,
        quantizedSlots=slots,
        ornaments=[cadOrn],
        octaveShifts=[
            OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=0.0, endSec=5.95),
            OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=10.0, endSec=12.0),
        ],
    )
    xmlA = writeMusicxmlScore(graphA, preset, tmp_path / "volodos_cad.musicxml", exportCfg=ExportConfig(applyMusescoreMixerAdapter=False))
    dupA, orphA, unclosedA = _scanOctaveSpanAnomalies(xmlA)
    assert (dupA, orphA, unclosedA) == (0, 0, 0), f"Zombie 8va across cadenza: dup={dupA}, orph={orphA}, unclosed={unclosedA}"

    graphB = graphA.model_copy(
        update={
            "octaveShifts": [
                OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=4.0, endSec=8.0),
            ]
        }
    )
    xmlB = writeMusicxmlScore(graphB, preset, tmp_path / "kissin_cad.musicxml", exportCfg=ExportConfig(applyMusescoreMixerAdapter=False))
    dupB, orphB, unclosedB = _scanOctaveSpanAnomalies(xmlB)
    assert (dupB, orphB, unclosedB) == (0, 0, 0), f"Orphan octave stop after cadenza: dup={dupB}, orph={orphB}, unclosed={unclosedB}"


def test_w4d_02_domain3_priors_live_wiring_non44_and_ood_guard() -> None:
    """[W4D-02 | W4C-02..06,19,21] Live E2E propagation of grid/chord/ornament priors, non-4/4 meters, OOD guard, & hand sync."""
    spb = 0.5
    bts = [round(k * spb, 4) for k in range(9)]
    ambNotes = [
        _mkNote(60 + (k % 4), b * spb + frac * spb, b * spb + frac * spb + 0.08, "piano_rh")
        for b in range(8)
        for k, frac in enumerate((0.0, 0.26, 0.68))
    ]
    baseGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=bts,
        downbeatBeatIndices=[0, 4],
        notes=ambNotes,
    )
    _, grids16 = quantizeGraphDp(
        baseGraph.model_copy(
            update={"barNodePriors": BarNodeStructuralPriors(gridBiases={1: {"1/16": -0.045, "1/12": 0.045}, 2: {"1/16": -0.045, "1/12": 0.045}})}
        ),
        cfg=ConductorConfig(enableDpQuantizer=True),
    )
    _, grids12 = quantizeGraphDp(
        baseGraph.model_copy(
            update={"barNodePriors": BarNodeStructuralPriors(gridBiases={1: {"1/16": 0.045, "1/12": -0.045}, 2: {"1/16": 0.045, "1/12": -0.045}})}
        ),
        cfg=ConductorConfig(enableDpQuantizer=True),
    )
    assert grids16.count("1/16") > grids12.count("1/16"), f"W4C-02 dead-wired gridBiases: {grids16} vs {grids12}"

    spb180 = 60.0 / 180.0
    dyadNotes = [
        _mkNote(60, 0.000, 0.30, "piano_rh"),
        _mkNote(67, 0.044, 0.30, "piano_rh"),
        _mkNote(64, spb180, spb180 + 0.30, "piano_rh"),
        _mkNote(71, spb180 + 0.044, spb180 + 0.30, "piano_rh"),
    ]
    dyadGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=round(4.0 * spb180, 4),
        tempoBpm=180.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=[round(k * spb180, 4) for k in range(5)],
        downbeatBeatIndices=[0],
        notes=dyadNotes,
    )
    qChord, _ = quantizeGraphDp(dyadGraph.model_copy(update={"barNodePriors": BarNodeStructuralPriors(chordCardPriors={1: 3.0})}))
    qMono, _ = quantizeGraphDp(dyadGraph.model_copy(update={"barNodePriors": BarNodeStructuralPriors(chordCardPriors={1: 1.0})}))
    chordStarts = {s.startDiv for s in qChord.quantizedSlots}
    monoStarts = {s.startDiv for s in qMono.quantizedSlots}
    assert len(chordStarts) < len(monoStarts), f"W4C-03 dead-wired chordCardPriors: chord={chordStarts}, mono={monoStarts}"

    barNotes24 = [_mkNote(60 + (k % 4), k * 0.125, k * 0.125 + 0.10, "piano_rh") for k in range(8)]
    dist24 = _estimateBarGridDist4(
        [[n] for n in barNotes24], barStart=0.0, barDur=1.0, beatsInBar=2.0,
    )
    assert int(np.argmax(dist24)) == 0 and float(dist24[0]) > 0.55, f"W4C-05 2/4 grid distorted: {dist24}"
    barNotes34 = [_mkNote(60 + k * 2, k * 0.5, k * 0.5 + 0.40, "piano_rh") for k in range(3)]
    c34 = extractTranspositionInvariantContour24(barNotes34, 0.0, 1.5, beatsInBar=3.0)
    assert float(c34[22]) < 0.05, f"W4C-05 3/4 off-beat ratio distorted by hardcoded 4.0: {c34[22]:.3f}"

    stubDna = SimpleNamespace(style="chopin")
    mat = buildBarNodeMatrix(baseGraph, songDna=stubDna)
    assert mat.totalBars >= 2

    oodDna = SimpleNamespace(alphaBar=0.05, dissonanceProtectionBars=[1, 2])
    assert isProtectedNoteOvercorrection(0.5, 60, 21, 108, 120.0, 4, 4, oodDna) is False

    dupNotes = [
        _mkNote(60, 0.10, 0.40, "piano_rh", vel=80),
        _mkNote(60, 0.10, 0.40, "piano_lh", vel=80),
    ]
    reSplit = [
        dupNotes[0].model_copy(update={"instrumentId": "piano_rh"}),
        dupNotes[1].model_copy(update={"instrumentId": "piano_lh"}),
    ]
    patched = _patchScopedBarHands(dupNotes, reSplit, ((1, 0.0, 2.0),), {1})
    assert [n.instrumentId for n in patched] == ["piano_rh", "piano_lh"], f"W4C-21 dict collision overwrote duplicate note: {[n.instrumentId for n in patched]}"


def test_w4d_03_track_a_zero_dormant_urtext_imports() -> None:
    """[W4D-03 | W4C-31] Live Track-A imports must pull 0 dormant Track-B Urtext/Red-Note modules."""
    probe = (
        "import json, sys, engine.Pipeline, engine.PipelineRMSExport, engine.coupled.CoupledGraphRunner; "
        "dormant = ['engine.coupled.UrtextTrackBuilder', 'engine.coupled.UrtextDiffIO', 'engine.coupled.UrtextArbitrator', "
        "'engine.coupled.UrtextIdiomPriors', 'engine.coupled.DampedBeliefReinforcement', 'engine.coupled.RedNoteSlotOverlay', "
        "'engine.coupled.GapMotifWitness', 'engine.coupled.AcousticGrayZoneOracle']; "
        "print(json.dumps([m for m in dormant if m in sys.modules]))"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, cwd=str(ROOT))
    loaded = json.loads(proc.stdout.strip())
    assert loaded == [], f"Dormant Track-B modules imported on live Track A: {loaded}"


def test_w4d_04_unified_holdout_firewall_and_universe_v2_48d_alignment(tmp_path: Path) -> None:
    """[W4D-04 | W4C-34,32,18] Holdout firewall blocks Blind ASAP & K.331 with 0 catalog FPs; UniverseV2 uses real 48D vectors."""
    mustBlock = (
        "Bach/Fugue/bwv_866/xml_score.musicxml",
        "Beethoven/Piano_Sonatas/14-3/xml_score.musicxml",
        "Beethoven_Op27_No2_Moonlight.mid",
        "Chopin/Ballades/1/xml_score.musicxml",
        "Chopin_Op23_Ballade_1.mid",
        "Debussy/Pour_le_piano/1/xml_score.musicxml",
        "Mozart/Piano_Sonatas/11-3/xml_score.musicxml",
        "Mozart_K331_Alla_Turca.mid",
        "Evgeny_Kissin_Chopin.mp4",
    )
    leaked = [p for p in mustBlock if not isHeldOutPath(p)]
    assert not leaked, f"W4C-34 CorpusCatalog leaked holdouts: {leaked}"

    for spec in REAL_EXTERNAL_CORPUS_SPECS:
        for val in (spec.pieceId, spec.title, spec.scoreUrl, spec.liveAudioWikiTitle or ""):
            assert not (val and isHeldOutPath(val)), f"Catalog FP on {spec.pieceId}: {val}"
    for k, v in SCALED_LIVE_AUDIO_MAP.items():
        assert not (isHeldOutPath(k) or isHeldOutPath(v)), f"Scaled live audio FP: {k} -> {v}"

    from scripts.TrainDnaDomain3Heads import _extractPieceArraysFromGraph, _resolveComposerPdYears, compileAndSaveUniverseV2

    notes = [_mkNote(60 + (k % 12), k * 0.25, k * 0.25 + 0.20, "piano_rh" if k % 2 == 0 else "piano_lh") for k in range(32)]
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=8.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        beatTimesSec=[k * 0.5 for k in range(17)], notes=notes,
    )
    mat = buildBarNodeMatrix(g)
    samp = _extractPieceArraysFromGraph(g, mat, pieceId="unit_bach_clean", sourcePath="clean/bach.mid", composer="Johann Sebastian Bach", styleLabel="bach", instId=1)
    assert "planar48" in samp and samp["planar48"].shape[1] == 48
    assert float(np.sum(np.abs(samp["planar48"][:, 22:32]))) > 0.0
    outDb = tmp_path / "u2.smmdna"
    compiled = compileAndSaveUniverseV2([samp], outDb)
    assert compiled.csrIndex.nNodes > 0 and float(np.sum(np.abs(compiled.csrIndex.uX[:, 22:32]))) > 0.0
    assert _resolveComposerPdYears("Johann Sebastian Bach")[0] == 1750
    assert _resolveComposerPdYears("Unknown Living Composer")[2] is False


def test_w4d_05_train_transkun_adapter_quota_guard_and_bootstrap_hardening() -> None:
    """[W4D-05 | W4C-07] TrainTranskunAdapter exposes all 6 Colab Pro Quota-Guard flags + T4 bf16 guard; bootstrap has no || true."""
    from scripts.TrainTranskunAdapter import buildArgParser, resolveEffectiveBf16

    args = buildArgParser().parse_args([])
    for attr in ("max_compute_units", "unit_burn_rate", "quota_ledger", "max_wall_minutes", "stop_file", "resume_checkpoint"):
        assert hasattr(args, attr), f"Missing mandatory Quota-Guard CLI flag: --{attr.replace('_', '-')}"
    assert resolveEffectiveBf16(requested=True, deviceStr="cuda", bf16Supported=False) is False
    assert resolveEffectiveBf16(requested=True, deviceStr="cuda", bf16Supported=True) is True

    bootPath = Path(r"D:\SaveMyMusicDatasets\gpu_prep\colab_gpu_bootstrap.sh")
    assert bootPath.is_file(), f"Missing Colab bootstrap script at {bootPath}"
    bootTxt = bootPath.read_text(encoding="utf-8")
    assert "preflight_verify_env.py" in bootTxt
    for line in bootTxt.splitlines():
        if "preflight_verify_env.py" in line:
            assert "|| true" not in line, f"Bootstrap masks preflight failure with || true: {line}"


def test_w4d_06_core_unit_fixes_tempo_rms_smoother_mido_state_tensor() -> None:
    """[W4D-06 | W4C-08,09,10,11,35] Largo 46 BPM, RMS anchor dwell, final bar isPeak, lazy mido, StateTensor.dereverbedProfile."""
    durL, beatL, notesL = 26.0, 60.0 / 46.0, []
    t, k = 0.0, 0
    while t < durL - 0.1:
        notesL.append(_mkNote(64 + (k % 4), t, t + 0.22, "piano_rh", vel=75))
        if k % 4 == 0:
            notesL.append(_mkNote(36 + (5 if (k // 4) % 2 else 0), t, t + 0.90, "piano_lh", vel=95))
        t += beatL * 0.25
        k += 1
    envM, envB, _, _, clL = _buildHybridEnvelopes(np.zeros(int(durL * 44100), dtype=np.float32), 44100, notes=notesL, fps=100)
    medL = float(np.median(_estimateRegimeTempoCurve(envM, envB, 0.0, durL, len(clL) / durL, clL, fps=100, bpmMin=36.0, bpmMax=220.0)))
    assert 41.0 <= medL <= 52.0, f"W4C-08 Largo 46 BPM doubled to {medL:.2f}"

    idxOut, chgOut = _resolveCalibratedBeatIdx(
        k=12, p1Lv="mf", p1Dyns=["mf"] * 16, p1Idx=4, prevIdx=4, targetDb=-14.0, errDb=0.0, cShift=0.0,
        isActive=True, loB=0, hiB=7, isBreak=False, isSparse=False, lastChgBeat=0,
        levelDbs=np.linspace(-28.0, -6.0, 8), hysteresisDb=1.2, anchorIdx=4, nextPrintedChg=False,
    )
    assert idxOut == 4 and chgOut == 0, f"W4C-09 anchor beat reset dwell timer: lastChgBeat={chgOut}"

    rMid = _barCombinedRank(0.50, 0.50, 4, mI=2, nBars=6, maxRank=7.0)
    rLast = _barCombinedRank(0.50, 0.50, 4, mI=5, nBars=6, maxRank=7.0)
    assert abs(rLast - rMid) < 1e-6, f"W4C-10 uniform final bar jumped rank: mid={rMid}, last={rLast}"

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, engine.neural.yourmt3.YourMT3Runner; print('mido' in sys.modules)"],
        capture_output=True, text=True, check=True, cwd=str(ROOT),
    )
    assert proc.stdout.strip() == "False", "W4C-11 YourMT3Runner eagerly imported mido"
    assert "dereverbedProfile" in StateTensor.__dataclass_fields__, "W4C-35 StateTensor missing dereverbedProfile field"


def test_w4d_07_engraving_spelling_expression_tie_slur_rest_tempo_key_grid_grace(tmp_path: Path) -> None:
    """[W4D-07 | W4C-37,12,13,14,15,17,23] Sharp spelling in +4#, B1 expression coherence, tie+slur, beat-0 rest, key pickup, grace."""
    preset = loadPreset("solo_piano")
    slotsCs = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=p, startDiv=bar * 96 + i * 24, endDiv=bar * 96 + (i + 1) * 24, velocity=85)
        for bar in range(8)
        for i, p in enumerate((61, 64, 68, 73))
    ]
    gCs = CandidateNoteGraph(
        presetName="solo_piano", durationSec=16.0, tempoBpm=120.0, keyFifths=4, keyMode="minor",
        barLocalKeys={1: (-5, "major"), 2: (-5, "major"), **{m: (4, "minor") for m in range(3, 9)}},
        quantizedSlots=slotsCs,
    )
    xmlCs = writeMusicxmlScore(gCs, preset, tmp_path / "cs_minor.musicxml", exportCfg=ExportConfig(applyMusescoreMixerAdapter=False))
    alters = [int(a.text) for a in ET.parse(xmlCs).getroot().findall(".//pitch/alter") if a.text]
    assert all(a >= 0 for a in alters) and (1 in alters), f"W4C-37 spelled flats inside +4# C# minor key: alters={alters}"

    bts = [round(k * 0.5, 4) for k in range(33)]
    ppNotes = [_mkNote(60 + (k % 5), k * 0.25, k * 0.25 + 0.20, "piano_rh", vel=32 if k < 16 else 112, dyn="pp" if k < 16 else "ff") for k in range(64)]
    gVol = CandidateNoteGraph(
        presetName="solo_piano", durationSec=16.0, tempoBpm=136.0, timeSigNum=2, timeSigDen=4,
        beatTimesSec=bts, notes=ppNotes, pedals=[PedalEvent(ccNumber=67, startSec=0.0, endSec=4.0)],
    )
    gVolLex, _ = applySymbolicLexiconWave10a(gVol, preset)
    b1WordsVol = " ".join(e.text.lower() for e in gVolLex.expressions if e.measureNumber == 1)
    assert "fuoco" not in b1WordsVol and "feroce" not in b1WordsVol, f"W4C-12 pp+una_corda bar 1 got fiery expression: {b1WordsVol!r}"

    ffNotes = [_mkNote(60 + (k % 5), k * 0.25, k * 0.25 + 0.20, "piano_rh", vel=118, dyn="ff") for k in range(64)]
    gDeb = CandidateNoteGraph(
        presetName="solo_piano", durationSec=16.0, tempoBpm=137.0, timeSigNum=4, timeSigDen=4,
        beatTimesSec=bts, notes=ffNotes,
    )
    gDebLex, _ = applySymbolicLexiconWave10a(gDeb, preset)
    b1WordsDeb = " ".join(e.text.lower() for e in gDebLex.expressions if e.measureNumber == 1)
    assert "grazioso" not in b1WordsDeb and "dolce" not in b1WordsDeb, f"W4C-12 ff bar 1 got gentle expression: {b1WordsDeb!r}"

    mTie = ET.Element("measure", number="1")
    slState = [False]
    _emitVoiceMeasure(
        mTie,
        events=[(0, 96, 64, False, True, "mf", "legato", 82, False)],
        measureDivs=96, voice=1, staffNum=1, slurState=slState, emitDynamics=False,
    )
    hasTieStart = any(t.attrib.get("type") == "start" for t in mTie.findall(".//tied"))
    hasSlurStart = any(s.attrib.get("type") == "start" for s in mTie.findall(".//slur"))
    assert hasTieStart and not hasSlurStart, "W4C-13 emitted simultaneous tie+slur start on 1-chunk barline tie"

    mRest = ET.Element("measure", number="2")
    _emitVoiceMeasure(
        mRest,
        events=[(48, 96, 64, False, False, "mf", "none", 82, False)],
        measureDivs=96, voice=1, staffNum=1, hiddenBeatTempos={0: 112.0, 48: 112.0},
        lastSoundTempo=[110.0], tempoChangeEvent=None, emitDynamics=False,
    )
    firstChild = mRest[0]
    assert firstChild.tag != "sound", f"W4C-14 emitted hidden <sound tempo> on beat-0 rest: {ET.tostring(mRest, 'unicode')}"

    anacNotes = [_mkNote(60, 0.0, 0.45, "piano_rh")] + [
        _mkNote(p, 0.5 + b * 1.0 + k * 0.25, 0.5 + b * 1.0 + k * 0.25 + 0.20, "piano_rh")
        for b in range(6)
        for k, p in enumerate((69, 73, 76, 81) if b >= 2 else (60, 64, 67, 72))
    ]
    locKeys = detectLocalBarKeysViterbi(
        anacNotes, [round(k * 0.5, 4) for k in range(14)], tempoBpm=120.0, beatsPerMeasure=2.0,
        globalFifths=0, globalMode="major", downbeatBeatIndices=[1, 3, 5, 7, 9, 11, 13],
    )
    assert len(locKeys) >= 6

    crushed = [
        _mkNote(51, 1.000, 1.028, "piano_lh", vel=60),
        _mkNote(52, 1.006, 1.480, "piano_lh", vel=96),
        _mkNote(57, 1.500, 1.980, "piano_lh", vel=88),
        _mkNote(64, 2.000, 2.480, "piano_rh", vel=86),
    ]
    gGrace = CandidateNoteGraph(
        presetName="solo_piano", durationSec=3.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], notes=crushed,
    )
    gGraceOut, _ = promoteHigherOrderOrnaments(gGrace, ornamentPriorPath=None)
    assert any(o.ornamentType == "acciaccatura" and 51 in o.memberPitches for o in gGraceOut.ornaments), (
        f"W4C-23 crushed 6ms semitone acciaccatura swallowed: {gGraceOut.ornaments}"
    )


def test_w4d_08_local_spb_wiring_and_grid_model_path_none_parity() -> None:
    """[W4D-08 | W4C-16,22] loadNeuralGridPrior(None) returns None; E-H4 & E-H5 honor per-note/per-bar local SPB."""
    assert loadNeuralGridPrior(None) is None, "W4C-22 loadNeuralGridPrior(None) must disable neural prior"
    assert predictBeatGridPotentials([[0.0, 0.25, 0.5, 0.75]], [0.5], 0.5, modelPath=None) is None
    assert DEFAULT_GRID_PRIOR_MODEL_PATH.is_file() and loadNeuralGridPrior() is not None

    notes = [
        _mkNote(60, 0.0, 0.40, "piano_rh"),
        _mkNote(64, 1.2, 1.60, "piano_rh"),
        _mkNote(67, 2.4, 2.80, "piano_rh"),
        _mkNote(72, 2.85, 3.25, "piano_rh"),
    ]
    fConst = extractVoiceNoteFeatures(notes, effChordWindow=0.045, localSpb=1.2)
    fLocal = extractVoiceNoteFeatures(notes, effChordWindow=0.045, localSpb=1.2, localSpbs=np.array([1.2, 1.2, 0.45, 0.45]))
    assert not np.allclose(fConst[2:], fLocal[2:]), "W4C-16 E-H5 ignored per-note localSpbs"

    onsets = np.array([0.0, 0.6, 1.2, 1.8, 2.4, 2.85, 3.30, 3.75], dtype=np.float64)
    spbs = np.array([1.2, 1.2, 1.2, 1.2, 0.45, 0.45, 0.45, 0.45], dtype=np.float64)
    bounds = [(1, 0.0, 2.4), (2, 2.4, 4.2)]
    _, densLocal = _barDensityArrays(onsets, spbs, bounds)
    assert math.isclose(float(densLocal[0]), 2.0, abs_tol=0.15) and math.isclose(float(densLocal[-1]), 1.0, abs_tol=0.15), (
        f"W4C-16 E-H4 collapsed bar density to global medSpb: {densLocal}"
    )


def test_w4d_09_compound_meter_unit_scale_and_long_pause_subdivision() -> None:
    """[W4D-09 | W4C-38,39] 6/8 6-beat SphereManifold emits quarter BPM (not 2x), non-quarter token tempo, & >6.5-beat pause subdiv."""
    dt8 = 60.0 / 216.0
    bts68 = [round(k * dt8, 5) for k in range(37)]
    g68 = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=bts68[-1] + dt8,
        tempoBpm=108.0,
        timeSigNum=6,
        timeSigDen=8,
        beatTimesSec=bts68,
        downbeatBeatIndices=list(range(0, 37, 6)),
        notes=[_mkNote(60 + (k % 6), bts68[k], bts68[k] + 0.20, "piano_rh") for k in range(36)],
    )
    _, prof = buildSphereEmotionalManifold(g68, np.zeros(int((bts68[-1] + 1.0) * 22050), dtype=np.float32), 22050)
    medBpm = float(np.median(prof.beatTemposBpm))
    assert 102.0 <= medBpm <= 114.0, f"W4C-38 6/8 6-beat SphereManifold emitted 2x tempo: {medBpm:.2f}"

    effTokBpm = computeTokenEffectiveTempo(
        posDiv=12, durDivs=12, measureBeatTempos={0: 108.0, 12: 80.0, 24: 108.0, 36: 108.0}, divisions=24, fallbackBpm=108.0,
    )
    assert math.isclose(effTokBpm, 80.0, abs_tol=0.25), f"W4C-38 DurationDecomposer skipped div=12 tempo key: {effTokBpm}"

    anchorTimes = np.array([k * 0.625 for k in range(10)] + [12.5 + k * 0.625 for k in range(10)], dtype=np.float64)
    expanded, _ = _coalesceSparseBeatAnchors(anchorTimes)
    maxGap = float(np.max(np.diff(expanded)))
    assert maxGap < 1.25, f"W4C-39 10-beat interior pause was not subdivided (maxGap={maxGap:.3f}s)"
