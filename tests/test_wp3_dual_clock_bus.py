"""
Sprint WP3 Verification Suite (`tests/test_wp3_dual_clock_bus.py`).

Verifies the Dual-Clock Von Neumann Single-Bus (`DualClockBus.py`):
  [WP3-0] Pure-unit contract: BarGridSSOT bar-window delegation & `return None` test hygiene.
  [WP3-1/2] Krasnoselskii-Mann `I/2` convergence, statelessness, & full inner-bus non-regression.
  [WP3-3] Zero hall-reverb ghost hallucination with active `betaCarry > 0` on RT60=2.0s piano.
  [WP3-4] Clean-bar freeze, dirty-bar exact repair (no F4=65 / no extra ghosts), & MS4 outer bus.
  [WP3-5] Real virtuoso feature export on Volodos & Yuja Wang strict blind holdout shards.
"""
from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path

import librosa
import numpy as np
import pytest
from scipy.signal import fftconvolve

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import EngineConfig, loadPreset
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import CodecProfile, applyForwardCodecArray
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import HallAcousticProfile, estimateHallAcoustics
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.spectral.EigenNewton import buildHotSpectralDb
from engine.spectral.NeuralPiano import splitPianoHandsDp, transcribePianoPhysicsMultiview
from engine.structure.BarGridSSOT import buildCanonicalBarWindows
from engine.structure.BeatTracker import trackDynamicBeatsAndTempo
from engine.synthesis.DualClockBus import (
    BUS_NOTE_FEAT_DIM,
    DualClockBusConfig,
    computeBusSelfSupervisedTargets,
    extractBusNoteFeatures,
    runDualClockBus,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _convolveSyntheticHall(y: np.ndarray, sampleRate: int, rt60: float, seedKey: str) -> np.ndarray:
    nOrig = len(y)
    seed = int(hashlib.sha256(seedKey.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    irLen = min(int(round(rt60 * 1.15 * sampleRate)), int(2.6 * sampleRate))
    tIr = np.arange(irLen, dtype=np.float64) / float(sampleRate)
    tail = rng.standard_normal(irLen) * np.exp(-tIr / max(0.04, rt60 / 6.907755))
    tail = np.convolve(tail, np.array([0.2, 0.3, 0.3, 0.2], dtype=np.float64), mode="same")
    ir = np.zeros(irLen, dtype=np.float64)
    ir[0] = 1.0
    for ms, amp in ((18.0, 0.16), (31.0, -0.12), (47.0, 0.09), (68.0, -0.06)):
        idxR = int(round((ms / 1000.0) * sampleRate))
        if 0 < idxR < irLen:
            ir[idxR] += amp
    tailRms = float(np.sqrt(np.mean(tail * tail))) + 1e-9
    wetGain = float(np.clip(0.18 + 0.14 * rt60, 0.18, 0.48))
    ir += (wetGain / (tailRms * math.sqrt(irLen / 600.0))) * tail
    ir /= float(np.sqrt(np.sum(ir * ir))) + 1e-9
    conv = fftconvolve(y.astype(np.float64), ir, mode="full")[:nOrig]
    rmsIn = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) + 1e-8
    rmsOut = float(np.sqrt(np.mean(conv * conv))) + 1e-8
    return np.clip(conv * (rmsIn / rmsOut), -0.98, 0.98).astype(np.float32)


def augmentSyntheticPianoWav(
    dryPcm: np.ndarray,
    sampleRate: int,
    rt60Sec: float,
    tuningCents: float,
    codecProfile: str,
    seedKey: str,
    ffmpegPath: Path | None = None,
) -> np.ndarray:
    y = dryPcm.astype(np.float32, copy=True)
    nOrig = len(y)
    if nOrig < 1024:
        return y
    if abs(float(tuningCents)) >= 1.5:
        y = librosa.effects.pitch_shift(
            y=y, sr=sampleRate, n_steps=float(tuningCents) / 100.0, bins_per_octave=12
        ).astype(np.float32)
        y = y[:nOrig] if len(y) >= nOrig else np.pad(y, (0, nOrig - len(y))).astype(np.float32)
    rt60 = float(max(0.0, min(3.0, rt60Sec)))
    if rt60 >= 0.15:
        y = _convolveSyntheticHall(y, sampleRate, rt60, seedKey)
    if codecProfile and codecProfile != "none":
        y = applyForwardCodecArray(
            audio=y, codecProfile=codecProfile, sampleRate=sampleRate, ffmpegPath=ffmpegPath  # type: ignore[arg-type]
        )
        y = y[:nOrig] if len(y) >= nOrig else np.pad(y, (0, nOrig - len(y))).astype(np.float32)
    return y.astype(np.float32)


@pytest.fixture(scope="module")
def ecfg() -> EngineConfig:
    return EngineConfig()


@pytest.fixture(scope="module")
def preset():
    return loadPreset("solo_piano")


@pytest.fixture(scope="module")
def store(ecfg: EngineConfig) -> DeTailStore:
    return DeTailStore(ecfg.calibration.calibrationDbPath)


def _buildBarBoundsFromBeats(
    beatTimesSec: list[float],
    beatsPerBar: int,
    maxBars: int,
    durationSec: float,
    downbeatBeatIndices: list[int] | None = None,
    tempoBpm: float = 120.0,
) -> list[tuple[int, float, float]]:
    """Delegate bar window slicing to `BarGridSSOT.buildCanonicalBarWindows` (honors downbeats & median bar length)."""
    windows = buildCanonicalBarWindows(
        beatTimesSec=beatTimesSec,
        downbeatBeatIndices=downbeatBeatIndices,
        timeSigNum=beatsPerBar,
        timeSigDen=4,
        tempoBpm=tempoBpm,
        durationSec=durationSec,
    )
    return [(w.measureNumber, round(w.startSec, 4), round(w.endSec, 4)) for w in windows[:maxBars]]


def _loadRealShardExcerptNotes(
    shardPath: Path,
    maxSec: float,
) -> tuple[list[NoteEvent], list[tuple[int, float, float]]]:
    with np.load(shardPath, allow_pickle=False) as data:
        mids = data["note_midi"]
        ons = data["note_onset_sec"]
        offs = data["note_offset_sec"]
        vels = data["note_velocity"]
        hands = data["note_pred_hand"]
        beats = [float(b) for b in data["beat_times_sec"] if float(b) <= maxSec + 0.25]

    notes: list[NoteEvent] = []
    for p, t0, t1, v, h in zip(mids, ons, offs, vels, hands):
        if float(t0) >= maxSec - 0.05:
            continue
        t1C = min(maxSec, max(float(t0) + 0.05, float(t1)))
        vel = int(np.clip(int(v), 1, 127))
        notes.append(
            NoteEvent(
                instrumentId="piano_rh" if int(h) == 1 else "piano_lh",
                midiPitch=int(p), onsetSec=round(float(t0), 4), offsetSec=round(t1C, 4),
                velocity=vel, rawVelocity=vel, confidence=0.88, source="neural_piano",
            )
        )
    bounds = _buildBarBoundsFromBeats(beats, beatsPerBar=4, maxBars=12, durationSec=maxSec)
    return notes, bounds


def _loadBasisAndWeights(store: DeTailStore, preset, codecProf: CodecProfile):
    multiBasis = store.loadMultiDynamicBasis(
        presetName=preset.name,
        instrumentIds=[i.id for i in preset.instruments],
        codecProfile=codecProf,
    )
    empLoaded = store.loadCodecWeights(preset.name, codecProf)
    assert empLoaded is not None, f"Missing empirical codec weights for {preset.name}/{codecProf}"
    return multiBasis, empLoaded[0]


def _makePianoNote(inst: str, pitch: int, onset: float, offset: float, vel: int) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst, midiPitch=pitch, onsetSec=onset, offsetSec=offset,
        velocity=vel, rawVelocity=vel, source="neural_piano",
    )


def test_wp3_0_bar_bounds_ssot_and_return_none_contract() -> None:
    """FX140.1 pure-unit contract: all `test_wp3_*` return None and `_buildBarBoundsFromBeats` honors BarGridSSOT."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    badReturns = [
        fn.name
        for fn in tree.body
        if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_wp3_")
        and any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn))
    ]
    assert badReturns == [], f"test_wp3_* functions returning non-None: {badReturns}"

    # Lento 55 BPM (~1.0909s/beat, bar=4.36s): final bar must use median bar duration (NOT hardcoded +2.0s!)
    lentoBeats = [round(k * (60.0 / 55.0), 4) for k in range(13)]
    bounds = _buildBarBoundsFromBeats(lentoBeats, beatsPerBar=4, maxBars=4, durationSec=17.6, tempoBpm=55.0)
    lastDur = bounds[-1][2] - bounds[-1][1]
    assert lastDur > 3.5, f"Final Lento bar truncated to {lastDur:.2f}s (hardcoded +2.0s bug)"

    # Pickup bar downbeat alignment (`downbeatBeatIndices=[2, 6, 10]`)
    pickupBounds = _buildBarBoundsFromBeats(
        lentoBeats, beatsPerBar=4, maxBars=4, durationSec=17.6, downbeatBeatIndices=[2, 6, 10], tempoBpm=55.0,
    )
    assert abs(pickupBounds[1][1] - lentoBeats[2]) < 1e-3, f"Downbeat pickup ignored: {pickupBounds[:2]}"


def _assertKissinBusConvergence(outGraphA, outGraphB, graph, origSnap, repI2A, repI2B, repUndamped, repFullInner) -> None:
    assert repI2A.monotonicBarsRatio == 1.0 and all(t.itersExecuted <= 8 for t in repI2A.barTraces)
    assert repI2A.meanResidualAfter < repI2A.meanResidualBefore - 0.01
    assert repI2A.totalStateSignFlips < repUndamped.totalStateSignFlips
    assert repI2A.meanResidualAfter <= repUndamped.meanResidualAfter + 0.005
    assert [t.residualHistory for t in repI2A.barTraces] == [t.residualHistory for t in repI2B.barTraces]
    assert outGraphA.notes == outGraphB.notes, "Stateless DualClockBus output notes differed across identical runs"
    assert [(n.instrumentId, n.midiPitch, n.onsetSec, n.offsetSec, n.velocity) for n in graph.notes] == origSnap
    assert repFullInner.monotonicBarsRatio == 1.0 and repFullInner.meanResidualAfter < repFullInner.meanResidualBefore
    assert math.isfinite(repI2A.meanInnerMsPerBar) and repI2A.meanInnerMsPerBar > 0.0
    assert math.isfinite(repFullInner.meanInnerMsPerBar) and repFullInner.meanInnerMsPerBar > 0.0


@pytest.mark.live_assets
@pytest.mark.live_ffmpeg
@pytest.mark.live_weights
@pytest.mark.slow
def test_wp3_1_and_2_kissin_i2_convergence_and_speed(
    ecfg: EngineConfig,
    store: DeTailStore,
    preset,
) -> None:
    """[WP3-1 & WP3-2] Kissin 16-bar I/2 convergence, statelessness, immutability, & full inner-bus verification."""
    kissinAudio = PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind_kissin/live_recording.m4a"
    assert kissinAudio.exists(), f"Missing Kissin concert recording: {kissinAudio}"

    pcmFull, sr = decodeAudio(kissinAudio, sampleRate=ecfg.cqt.sampleRate, ffmpegPath=ecfg.ffmpegPath)
    excerptSec = 34.0
    pcm = pcmFull[: int(round(excerptSec * sr))]
    hallProf = estimateHallAcoustics(pcm, sampleRate=sr, cqtCfg=ecfg.cqt)
    hotDb = buildHotSpectralDb(pcm, ecfg.cqt, hallProfile=hallProf)

    views, _ = transcribePianoPhysicsMultiview(
        audio=pcm, sampleRate=sr, tuningCents=hallProf.tuningCents,
        hallRt60Sec=hallProf.rt60Sec, enableMultiview=False,
    )
    notes = splitPianoHandsDp(list(views.get(1, [])), rhId="piano_rh", lhId="piano_lh")
    beatRes = trackDynamicBeatsAndTempo(audio=pcm, sampleRate=sr, notes=notes)
    barBounds = _buildBarBoundsFromBeats(
        beatRes.beatTimesSec, beatsPerBar=4, maxBars=16, durationSec=excerptSec,
        downbeatBeatIndices=beatRes.downbeatBeatIndices, tempoBpm=beatRes.globalTempoBpm,
    )
    assert len(barBounds) >= 12, f"Expected >= 12 bars in 34s Kissin excerpt, got {len(barBounds)}"

    codecProf: CodecProfile = "social_lossy_mix"
    multiBasis, empW = _loadBasisAndWeights(store, preset, codecProf)
    graph = CandidateNoteGraph(
        presetName=preset.name, durationSec=excerptSec, tempoBpm=beatRes.globalTempoBpm,
        timeSigNum=4, timeSigDen=4, keyFifths=0, keyMode="minor", notes=notes, mixerBypassed=True,
    )
    origSnap = [(n.instrumentId, n.midiPitch, n.onsetSec, n.offsetSec, n.velocity) for n in graph.notes]

    cfgI2 = DualClockBusConfig(
        dampingLambda=0.5, operatorStepGamma=1.90, maxInnerIters=8, hysteresisEps=0.0015,
        enableDiscreteRefinement=False, enableEqTilt=False, enableOuterMs4=False,
    )
    cfgUndamped = cfgI2.model_copy(update={"dampingLambda": 1.0})
    cfgFullInner = DualClockBusConfig(
        dampingLambda=0.5, maxInnerIters=8, enableDiscreteRefinement=True, enableEqTilt=True, enableOuterMs4=False,
    )
    common = dict(
        graph=graph, hotDb=hotDb, multiBasis=multiBasis, barBounds=barBounds,
        hallProfile=hallProf, cqtCfg=ecfg.cqt, codecProfile=codecProf, empiricalWeights=empW,
    )
    outGraphA, repI2A = runDualClockBus(**common, config=cfgI2)
    outGraphB, repI2B = runDualClockBus(**common, config=cfgI2)
    _, repUndamped = runDualClockBus(**common, config=cfgUndamped)
    _, repFullInner = runDualClockBus(**common, config=cfgFullInner)
    _assertKissinBusConvergence(outGraphA, outGraphB, graph, origSnap, repI2A, repI2B, repUndamped, repFullInner)


def _buildRt60ProbeNotes() -> list[NoteEvent]:
    specs = [
        # Bar 1: fortissimo C-major chords (beats 1 & 4 -> bloom into silent Bar 2)
        ("piano_lh", 48, 0.0, 1.35, 108), ("piano_rh", 60, 0.0, 1.35, 108),
        ("piano_rh", 64, 0.0, 1.35, 104), ("piano_rh", 67, 0.0, 1.35, 106),
        ("piano_lh", 48, 1.50, 1.92, 114), ("piano_lh", 55, 1.50, 1.92, 110),
        ("piano_rh", 60, 1.50, 1.92, 114), ("piano_rh", 64, 1.50, 1.92, 110), ("piano_rh", 67, 1.50, 1.92, 112),
        # Bar 3: fortissimo G-major chords (beats 1 & 4 -> bloom into silent Bar 4)
        ("piano_lh", 43, 4.0, 5.35, 108), ("piano_rh", 59, 4.0, 5.35, 104),
        ("piano_rh", 62, 4.0, 5.35, 106), ("piano_rh", 67, 4.0, 5.35, 108),
        ("piano_lh", 43, 5.50, 5.92, 114), ("piano_lh", 50, 5.50, 5.92, 110),
        ("piano_rh", 59, 5.50, 5.92, 110), ("piano_rh", 62, 5.50, 5.92, 112), ("piano_rh", 67, 5.50, 5.92, 114),
    ]
    return [_makePianoNote(*s) for s in specs]


@pytest.mark.live_ms4
@pytest.mark.live_ffmpeg
@pytest.mark.slow
def test_wp3_3_zero_reverb_tail_hallucination(
    ecfg: EngineConfig,
    store: DeTailStore,
    preset,
    tmp_path: Path,
) -> None:
    """[WP3-3] Zero hall-reverb ghost hallucination under RT60=2.0s with verified `betaCarry > 0` in Bars 2 & 4."""
    trueNotes = _buildRt60ProbeNotes()
    barBounds = [(1, 0.0, 2.0), (2, 2.0, 4.0), (3, 4.0, 6.0), (4, 6.0, 8.0)]
    graph = CandidateNoteGraph(
        presetName=preset.name, durationSec=8.0, tempoBpm=120.0,
        timeSigNum=4, timeSigDen=4, keyFifths=0, keyMode="major", notes=trueNotes, mixerBypassed=True,
    )
    xmlP, wavP = tmp_path / "rt60_probe.musicxml", tmp_path / "rt60_probe.wav"
    writeMusicxmlScore(graph=graph, preset=preset, outMusicxml=xmlP, title="WP3 RT60 Probe", exportCfg=ecfg.export)
    runMusescoreBatch([(xmlP, wavP)], musescorePath=ecfg.musescorePath)
    assert wavP.exists(), "MuseScore4.exe failed to render WP3 RT60 probe WAV"

    dryPcm, sr = decodeAudio(wavP, sampleRate=ecfg.cqt.sampleRate, ffmpegPath=ecfg.ffmpegPath)
    nTarget = int(round(8.0 * sr))
    dryPcm = dryPcm[:nTarget] if len(dryPcm) >= nTarget else np.pad(dryPcm, (0, nTarget - len(dryPcm))).astype(np.float32)
    wetPcm = augmentSyntheticPianoWav(
        dryPcm=dryPcm, sampleRate=sr, rt60Sec=2.0, tuningCents=0.0,
        codecProfile="youtube_opus128", seedKey="wp3_rt60_2s_probe", ffmpegPath=ecfg.ffmpegPath,
    )
    bar2Rms = float(np.sqrt(np.mean(wetPcm[int(2.05 * sr) : int(3.05 * sr)] ** 2)))
    bar1Rms = float(np.sqrt(np.mean(wetPcm[: int(1.95 * sr)] ** 2)))
    assert bar2Rms > 0.08 * bar1Rms, f"Reverb tail too quiet in Bar 2 ({bar2Rms:.5f} vs {bar1Rms:.5f})"

    hallProf = HallAcousticProfile(rt60Sec=2.0, hfDampingRatio=0.65, wetDryRatio=0.45, hallClass="concert_hall")
    hotDb = buildHotSpectralDb(wetPcm, ecfg.cqt, hallProfile=hallProf)
    codecProf: CodecProfile = "youtube_opus128"
    multiBasis, empW = _loadBasisAndWeights(store, preset, codecProf)
    cfgReverb = DualClockBusConfig(
        dampingLambda=0.5, dirtyBarThreshold=0.15, enableDiscreteRefinement=True, enableOuterMs4=False,
    )
    outGraph, rep = runDualClockBus(
        graph=graph, hotDb=hotDb, multiBasis=multiBasis, barBounds=barBounds,
        hallProfile=hallProf, cqtCfg=ecfg.cqt, codecProfile=codecProf, empiricalWeights=empW, config=cfgReverb,
    )

    bar2Tr, bar4Tr = rep.barTraces[1], rep.barTraces[3]
    assert bar2Tr.betaCarry > 0.0 and bar4Tr.betaCarry > 0.0, (
        f"Expected active reverb carryover (betaCarry > 0) in silent Bars 2 & 4, got b2={bar2Tr.betaCarry}, b4={bar4Tr.betaCarry}"
    )
    assert bar2Tr.notesAdded == 0 and bar2Tr.noteCountAfter == 0
    assert bar4Tr.notesAdded == 0 and bar4Tr.noteCountAfter == 0
    assert rep.totalAdded == 0 and rep.totalPruned == 0 and len(outGraph.notes) == len(trueNotes)


def _buildDirtyRepairGtAndCorrupted() -> tuple[list[NoteEvent], list[NoteEvent]]:
    gtSpecs = [
        ("piano_lh", 48, 0.0, 1.9, 86), ("piano_rh", 60, 0.0, 0.95, 88),
        ("piano_rh", 64, 0.5, 1.45, 86), ("piano_rh", 67, 1.0, 1.95, 90),
        ("piano_lh", 41, 2.0, 2.95, 86), ("piano_rh", 65, 2.0, 2.95, 88),
        ("piano_lh", 43, 3.0, 3.95, 88), ("piano_rh", 62, 3.0, 3.95, 86), ("piano_rh", 67, 3.0, 3.95, 90),
        ("piano_lh", 45, 4.0, 4.95, 90), ("piano_rh", 64, 4.0, 4.95, 92), ("piano_rh", 72, 4.0, 4.95, 88),
        ("piano_lh", 52, 5.0, 5.95, 86), ("piano_rh", 68, 5.0, 5.95, 90),
        ("piano_lh", 48, 6.0, 6.95, 88), ("piano_rh", 72, 6.0, 6.95, 90), ("piano_rh", 79, 7.0, 7.90, 98),
    ]
    gtNotes = [_makePianoNote(*s) for s in gtSpecs]
    corrupted: list[NoteEvent] = []
    for n in gtNotes:
        if abs(n.onsetSec - 4.0) < 0.05 and n.midiPitch == 64:
            corrupted.append(n.model_copy(update={"midiPitch": 65}))
        elif abs(n.onsetSec - 7.0) < 0.05 and n.midiPitch == 79:
            continue
        else:
            corrupted.append(n.model_copy())
    corrupted.append(_makePianoNote("piano_rh", 78, 5.0, 5.90, 94))
    corrupted.sort(key=lambda n: (n.onsetSec, n.midiPitch))
    return gtNotes, corrupted


def _assertOuterDirtyTraceImproved(tr, minEdits: int) -> None:
    assert tr.dirty and tr.outerChecked and tr.outerRolledBack is False
    assert (tr.notesPruned + tr.notesSwapped + tr.notesAdded) >= minEdits
    assert tr.outerMs4ResidualBefore is not None and tr.outerMs4ResidualAfter is not None
    assert tr.outerMs4ResidualAfter < tr.outerMs4ResidualBefore - 0.01


def _assertDirtyBarRepairs(repairedGraph: CandidateNoteGraph, rep) -> None:
    tr1, tr2, tr3, tr4 = rep.barTraces
    assert (tr1.notesPruned + tr1.notesSwapped + tr1.notesAdded) == 0
    assert (tr2.notesPruned + tr2.notesSwapped + tr2.notesAdded) == 0
    _assertOuterDirtyTraceImproved(tr3, minEdits=1)
    _assertOuterDirtyTraceImproved(tr4, minEdits=1)
    assert (tr3.notesPruned + tr3.notesSwapped) >= 1 and tr4.notesAdded >= 1

    # FX140.2: Exact pitch multisets on Bar 3 (no F#5=78, no F4=65, count==5) and Bar 4 (G5=79, count==3)
    bar3Pitches = sorted(n.midiPitch for n in repairedGraph.notes if 4.0 <= n.onsetSec < 6.0)
    assert 78 not in bar3Pitches and 65 not in bar3Pitches and 64 in bar3Pitches
    assert bar3Pitches == [45, 52, 64, 68, 72], f"Bar 3 extra/wrong notes survived: {bar3Pitches}"
    bar4Pitches = sorted(n.midiPitch for n in repairedGraph.notes if 6.0 <= n.onsetSec < 8.0)
    assert 79 in bar4Pitches and bar4Pitches == [48, 72, 79], f"Bar 4 extra/wrong notes: {bar4Pitches}"
    assert rep.outerRoundsExecuted >= 1 and rep.surrogateGapBefore is not None and rep.surrogateGapAfter is not None
    assert rep.surrogateGapAfter <= rep.surrogateGapBefore + 1e-6


@pytest.mark.live_ms4
@pytest.mark.live_ffmpeg
@pytest.mark.slow
def test_wp3_4_dirty_bar_repair_clean_freeze_and_outer_ms4(
    ecfg: EngineConfig,
    store: DeTailStore,
    preset,
    tmp_path: Path,
) -> None:
    """[WP3-4] Clean-bar freeze + exact dirty-bar repair (no F4=65, no extra ghosts) + MS4 outer checkpoint."""
    gtNotes, corruptedNotes = _buildDirtyRepairGtAndCorrupted()
    barBounds = [(1, 0.0, 2.0), (2, 2.0, 4.0), (3, 4.0, 6.0), (4, 6.0, 8.0)]
    gtGraph = CandidateNoteGraph(
        presetName=preset.name, durationSec=8.0, tempoBpm=120.0,
        timeSigNum=4, timeSigDen=4, keyFifths=0, keyMode="major", notes=gtNotes, mixerBypassed=True,
    )
    xmlP, wavP = tmp_path / "gt_4bar.musicxml", tmp_path / "gt_4bar.wav"
    writeMusicxmlScore(graph=gtGraph, preset=preset, outMusicxml=xmlP, title="WP3 4-Bar GT", exportCfg=ecfg.export)
    runMusescoreBatch([(xmlP, wavP)], musescorePath=ecfg.musescorePath)
    assert wavP.exists(), "MuseScore4.exe failed to render WP3 4-bar GT WAV"

    dryPcm, sr = decodeAudio(wavP, sampleRate=ecfg.cqt.sampleRate, ffmpegPath=ecfg.ffmpegPath)
    nTarget = int(round(8.0 * sr))
    dryPcm = dryPcm[:nTarget] if len(dryPcm) >= nTarget else np.pad(dryPcm, (0, nTarget - len(dryPcm))).astype(np.float32)
    obsPcm = augmentSyntheticPianoWav(
        dryPcm=dryPcm, sampleRate=sr, rt60Sec=1.1, tuningCents=6.0,
        codecProfile="youtube_opus128", seedKey="wp3_4bar_outer_test", ffmpegPath=ecfg.ffmpegPath,
    )
    hypGraph = gtGraph.model_copy(update={"notes": corruptedNotes})
    hallProf = estimateHallAcoustics(obsPcm, sampleRate=sr, cqtCfg=ecfg.cqt)
    hotDb = buildHotSpectralDb(obsPcm, ecfg.cqt, hallProfile=hallProf)
    codecProf: CodecProfile = "youtube_opus128"
    multiBasis, empW = _loadBasisAndWeights(store, preset, codecProf)
    cfgOuter = DualClockBusConfig(
        dampingLambda=0.5, dirtyBarThreshold=0.38, enableDiscreteRefinement=True,
        enableEqTilt=True, enableOuterMs4=True, maxOuterRounds=2, topKDirtyBars=4,
    )
    repairedGraph, rep = runDualClockBus(
        graph=hypGraph, hotDb=hotDb, multiBasis=multiBasis, barBounds=barBounds,
        hallProfile=hallProf, cqtCfg=ecfg.cqt, codecProfile=codecProf, empiricalWeights=empW,
        preset=preset, exportCfg=ecfg.export, musescorePath=ecfg.musescorePath,
        ffmpegPath=ecfg.ffmpegPath, config=cfgOuter,
    )
    _assertDirtyBarRepairs(repairedGraph, rep)


def _assertVirtuosoShardFeatures(name: str, notes: list[NoteEvent], feats: np.ndarray, ssTargets: dict, rep) -> None:
    assert feats.shape == (len(notes), BUS_NOTE_FEAT_DIM) and bool(np.all(np.isfinite(feats)))
    assert float(np.std(feats)) > 0.0, f"Constant zero Bus features for {name}"
    for kArr, arr in ssTargets.items():
        assert len(arr) == len(notes) and bool(np.all(np.isfinite(arr))), f"Bad target '{kArr}' for {name}"
    keepP = ssTargets["soft_keep_prob"]
    assert float(np.min(keepP)) >= 0.0 and float(np.max(keepP)) <= 1.0
    assert rep.monotonicBarsRatio == 1.0 and rep.meanResidualAfter < rep.meanResidualBefore
    assert math.isfinite(rep.meanInnerMsPerBar) and rep.meanInnerMsPerBar > 0.0


@pytest.mark.live_assets
@pytest.mark.live_ffmpeg
@pytest.mark.slow
def test_wp3_5_virtuoso_volodos_yuja_feature_export(
    ecfg: EngineConfig,
    store: DeTailStore,
    preset,
) -> None:
    """[WP3-5] Real virtuoso Bus feature export on Volodos & Yuja Wang strict blind holdout shards."""
    holdoutDir = PROJECT_ROOT / "data/training_shards/piano/strict_blind_holdout"
    audioDir = PROJECT_ROOT / "data/training_audio/virtuoso_unaligned"
    cases = [
        ("volodos_turkish_march", audioDir / "volodos_turkish_march.m4a", holdoutDir / "volodos_turkish_march.npz", 24.0),
        ("yuja_wang_bumblebee", audioDir / "yuja_wang_bumblebee.m4a", holdoutDir / "yuja_wang_bumblebee.npz", 24.0),
    ]
    codecProf: CodecProfile = "social_lossy_mix"
    multiBasis, empW = _loadBasisAndWeights(store, preset, codecProf)

    for name, audioP, shardP, maxSec in cases:
        assert audioP.exists() and shardP.exists(), f"Missing virtuoso asset/shard for {name}"
        pcmFull, sr = decodeAudio(audioP, sampleRate=ecfg.cqt.sampleRate, ffmpegPath=ecfg.ffmpegPath)
        pcm = pcmFull[: int(round(maxSec * sr))]
        hallProf = estimateHallAcoustics(pcm, sampleRate=sr, cqtCfg=ecfg.cqt)
        hotDb = buildHotSpectralDb(pcm, ecfg.cqt, hallProfile=hallProf)
        notes, barBounds = _loadRealShardExcerptNotes(shardP, maxSec=maxSec)
        assert len(notes) >= 50 and len(barBounds) >= 8, f"Insufficient notes/bars for {name}"

        busKwargs = dict(
            notes=notes, hotDb=hotDb, multiBasis=multiBasis, barBounds=barBounds,
            hallProfile=hallProf, cqtCfg=ecfg.cqt, codecProfile=codecProf, empiricalWeights=empW,
        )
        feats, rep = extractBusNoteFeatures(**busKwargs)
        ssTargets = computeBusSelfSupervisedTargets(**busKwargs)
        _assertVirtuosoShardFeatures(name, notes, feats, ssTargets, rep)
