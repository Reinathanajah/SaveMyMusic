from __future__ import annotations

import ast
from pathlib import Path

import librosa
import numpy as np
import pytest

from engine.Config import CQTConfig, NMFConfig, PROJECT_ROOT
from engine.Schema import (
    InstrumentSpec,
    InstrumentationPreset,
    SegmentStructure,
    StructureMap,
    TempoChangeEvent,
)
from engine.spectral.CQTNMF import (
    computePhaseInvariantCqt,
    estimateAudioTuningBins,
    runSupervisedNmf,
    transcribeAudioNmf,
    tuningBinsToCents,
)


def _detunedChord(cents: float, durSec: float = 3.0, sr: int = 44100) -> np.ndarray:
    t = np.arange(int(sr * durSec), dtype=np.float64) / float(sr)
    scale = 2.0 ** (cents / 1200.0)
    y = np.zeros_like(t)
    for midi in (45, 52, 57, 64, 69):
        f0 = float(librosa.midi_to_hz(midi)) * scale
        y += 0.35 * np.sin(2.0 * np.pi * f0 * t) + 0.18 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
    return (y / (np.max(np.abs(y)) + 1e-9) * 0.5).astype(np.float32)


def test_fx57_estimate_tuning_circular_median_branch_cut_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX57.1] Circular median around +-50c must not collapse to 0.0; handle stereo 2D, late energy & NaN."""
    ccfg = CQTConfig()
    sr = ccfg.sampleRate

    # 1. Exact +-50c branch-cut wraparound across 4 windows: [-0.49, -0.48, +0.48, +0.49] -> |cents| >= 45c (NOT 0.0!)
    vals = iter([-0.49, -0.48, 0.48, 0.49])
    monkeypatch.setattr(librosa, "estimate_tuning", lambda **kwargs: next(vals))
    yLong = _detunedChord(0.0, durSec=45.0, sr=sr)
    tbWrap = estimateAudioTuningBins(yLong, ccfg)
    assert abs(tuningBinsToCents(tbWrap, ccfg.binsPerOctave)) >= 45.0, (
        f"Branch-cut circular median collapsed to {tuningBinsToCents(tbWrap, ccfg.binsPerOctave):+.2f}c"
    )
    monkeypatch.undo()

    # 2. Real detuned signals at +45c and -45c
    cPos = tuningBinsToCents(estimateAudioTuningBins(_detunedChord(45.0, sr=sr), ccfg), ccfg.binsPerOctave)
    cNeg = tuningBinsToCents(estimateAudioTuningBins(_detunedChord(-45.0, sr=sr), ccfg), ccfg.binsPerOctave)
    assert 38.0 <= cPos <= 50.0, f"+45c chord mis-estimated as {cPos:+.2f}c"
    assert -50.0 <= cNeg <= -38.0, f"-45c chord mis-estimated as {cNeg:+.2f}c"

    # 3. Stereo (2, N) input must downmix rather than returning 0.0 due to len(audio)==2 < sr
    y22 = _detunedChord(22.0, durSec=2.5, sr=sr)
    stereo = np.stack([y22, y22], axis=0)
    cStereo = tuningBinsToCents(estimateAudioTuningBins(stereo, ccfg), ccfg.binsPerOctave)
    assert 17.0 <= cStereo <= 27.0, f"Stereo (2,N) tuning collapsed to {cStereo:+.2f}c"

    # 4. Non-finite audio rejected loudly
    yNan = y22.copy()
    yNan[10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        estimateAudioTuningBins(yNan, ccfg)


def test_fx57_run_supervised_nmf_true_rel_error_seed_prior_and_guards() -> None:
    """[FX57.2] relError must measure W_fixed@H_notes (unmasked by W_noise), seedPriorH must persist, & invalid inputs fail."""
    F, T = 36, 40
    # Orthogonal V vs wFixed: wFixed lives on bins 0..5, V lives on bins 20..25
    wFixed = np.zeros((F, 2), dtype=np.float64)
    wFixed[0:3, 0] = 1.0
    wFixed[3:6, 1] = 1.0
    V = np.zeros((F, T), dtype=np.float64)
    V[20:26, :] = 5.0

    _, relErr = runSupervisedNmf(V, wFixed, nmfCfg=NMFConfig(nIter=60, sparsityL1=0.0, noiseBasisCols=4))
    assert relErr >= 0.90, f"W_noise masked true reconstruction error of W_fixed@H_notes: relErr={relErr:.4f}"

    # Identical competing templates: seedPriorH on row 0 must persist even after 120 KL-NMF iterations
    wDup = np.zeros((F, 2), dtype=np.float64)
    wDup[10:14, 0] = [1.0, 2.0, 1.5, 0.5]
    wDup[10:14, 1] = [1.0, 2.0, 1.5, 0.5]
    vMatch = np.outer(wDup[:, 0], np.ones(T, dtype=np.float64)) * 3.0
    seedPrior = np.zeros((2, T), dtype=np.float64)
    seedPrior[0, :] = 1.0
    hSeeded, _ = runSupervisedNmf(
        vMatch,
        wDup,
        nmfCfg=NMFConfig(nIter=120, sparsityL1=0.05, noiseBasisCols=0, seedMidiBoost=2.0),
        seedPriorH=seedPrior,
    )
    assert float(np.mean(hSeeded[0])) > 1.25 * float(np.mean(hSeeded[1])), (
        f"seedPriorH washed out at convergence: h0={np.mean(hSeeded[0]):.4f}, h1={np.mean(hSeeded[1]):.4f}"
    )

    # Guard checks: nIter<=0, negative V, NaN V, mismatched seedPriorH, hop<=0 / sr<=0
    badNmfCfg = NMFConfig.model_construct(nIter=0, sparsityL1=0.04, noiseBasisCols=0, seedMidiBoost=1.5)
    with pytest.raises(ValueError):
        runSupervisedNmf(vMatch, wDup, nmfCfg=badNmfCfg)
    with pytest.raises(ValueError):
        runSupervisedNmf(-vMatch, wDup)
    vNan = vMatch.copy()
    vNan[0, 0] = np.nan
    with pytest.raises(ValueError):
        runSupervisedNmf(vNan, wDup)
    with pytest.raises(ValueError):
        runSupervisedNmf(vMatch, wDup, seedPriorH=np.ones((3, T)))

    badCqtCfg = CQTConfig.model_construct(sampleRate=44100, hopLength=0, fminMidi=21, fmaxMidi=108, binsPerOctave=36)
    with pytest.raises(ValueError):
        computePhaseInvariantCqt(np.zeros(4096, dtype=np.float32), badCqtCfg)


class _StubStore:
    def __init__(self, nBins: int) -> None:
        self._nBins = nBins

    def loadBasisMatrix(self, presetName: str, instrumentIds: list[str], dynamic: str, cqtCfg: CQTConfig):
        w = np.zeros((self._nBins, 1), dtype=np.float64)
        w[144, 0] = 1.0
        return w, [(instrumentIds[0], 69)], [], w.copy()


def test_fx57_transcribe_audio_nmf_preserves_structure_map_and_direct_import() -> None:
    """[FX57.3] transcribeAudioNmf must preserve beatTimesSec/downbeats/tempoChanges/regimes/leadInSec and guard inputs."""
    from engine.Config import loadPreset

    ccfg = CQTConfig()
    preset = loadPreset("chamber_strings")
    beats = [0.75, 1.25, 1.75, 2.25, 2.75]
    downbeats = [0, 4]
    tChanges = [TempoChangeEvent(measureNumber=2, timeSec=2.75, tempoBpm=132.0, label="Più mosso")]
    regimes = [0.75, 2.75]
    structure = StructureMap(
        sourcePath=Path("dummy.wav"),
        durationSec=3.0,
        sampleRate=ccfg.sampleRate,
        globalTempoBpm=120.0,
        globalTimeSigNum=4,
        globalTimeSigDen=4,
        globalKeyFifths=0,
        globalKeyMode="major",
        beatTimesSec=beats,
        downbeatBeatIndices=downbeats,
        tempoChanges=tChanges,
        regimeBoundariesSec=regimes,
        leadInSec=0.75,
        segments=[SegmentStructure(segmentIndex=0, startSec=0.0, endSec=3.0, tempoBpm=120.0)],
    )
    y = _detunedChord(0.0, durSec=1.5, sr=ccfg.sampleRate)
    vObs = computePhaseInvariantCqt(y, ccfg)
    graph = transcribeAudioNmf(
        audio=np.stack([y, y], axis=0),
        structure=structure,
        preset=preset,
        store=_StubStore(ccfg.nBins),  # type: ignore[arg-type]
        cqtCfg=ccfg,
        nmfCfg=NMFConfig(nIter=15, noiseBasisCols=0),
        vObsPrecomputed=vObs,
    )
    assert graph.beatTimesSec == beats
    assert graph.downbeatBeatIndices == downbeats
    assert graph.tempoChanges == tChanges
    assert graph.regimeBoundariesSec == regimes
    assert graph.leadInSec == pytest.approx(0.75)

    # Bad vObsPrecomputed (negative / NaN) rejected loudly
    vBad = vObs.copy()
    vBad[0, 0] = -1.0
    with pytest.raises(ValueError):
        transcribeAudioNmf(y, structure, preset, _StubStore(ccfg.nBins), cqtCfg=ccfg, vObsPrecomputed=vBad)  # type: ignore[arg-type]

    # Direct VoiceAllocator import (never DeTailStore facade)
    tree = ast.parse((PROJECT_ROOT / "engine" / "spectral" / "CQTNMF.py").read_text(encoding="utf-8"))
    imports = [
        (node.module, [a.name for a in node.names])
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and any(a.name == "assignDuplicateTailVoices" for a in node.names)
    ]
    assert imports == [("engine.calibration.VoiceAllocator", ["assignDuplicateTailVoices"])]


def test_fx58_peel_harmonic_overtones_snapshot_no_double_peel_and_order_invariant() -> None:
    """[FX58.1] _peelHarmonicOvertones must use pre-peel snapshot (order-invariant) and not 0.01x-kill octave/fifth chords."""
    from engine.spectral.CQTNMF import _peelHarmonicOvertones

    # Octave C4(60)+C5(72) & compound fifth G5(79) at 0.45x amplitude survive peeling (> 0.42 same-inst threshold)
    keys = [("piano_rh", 60), ("piano_rh", 72), ("piano_rh", 79)]
    H = np.zeros((3, 10), dtype=np.float64)
    H[0, :] = 1.0
    H[1, :] = 0.45
    H[2, :] = 0.45
    _peelHarmonicOvertones(H, keys)
    assert float(np.mean(H[1])) >= 0.40, f"Octave C5 chord note was crushed to {np.mean(H[1]):.4f}"
    assert float(np.mean(H[2])) >= 0.40, f"Fifth G5 chord note was crushed to {np.mean(H[2]):.4f}"

    # Order-invariance check: weak cascade C2(36)=1.0 -> C3(48)=0.15 -> C4(60)=0.05 must yield identical results regardless of key order
    keysA = [("cello", 36), ("cello", 48), ("cello", 60)]
    hA = np.array([[1.0] * 6, [0.15] * 6, [0.05] * 6], dtype=np.float64)
    keysB = list(reversed(keysA))
    hB = hA[::-1].copy()
    _peelHarmonicOvertones(hA, keysA)
    _peelHarmonicOvertones(hB, keysB)
    assert np.allclose(hA, hB[::-1], atol=1e-12), "In-place peeling produced order-dependent results"


def test_fx58_decode_filters_preserve_unison_semitone_cluster_and_voiced_chord() -> None:
    """[FX58.2] Preserve orchestral unison, piano semitone clusters, and voiced chords under polyphony cap."""
    from engine.spectral.CQTNMF import (
        _enforcePolyphonyCap,
        _suppressCrossInstrumentBleed,
        _suppressVibratoSidebands,
    )

    # 1. Orchestral unison: violin_1 (1.0) + violin_2 (0.45) at A4(69)
    hUni = np.array([[1.0] * 10, [0.45] * 10], dtype=np.float64)
    _suppressCrossInstrumentBleed(hUni, [("violin_1", 69), ("violin_2", 69)])
    assert float(np.mean(hUni[1])) >= 0.40, "Orchestral unison second instrument was deleted"

    # 2. Piano minor-2nd semitone cluster: C4(60)=1.0, C#4(61)=0.40
    hClust = np.array([[1.0] * 10, [0.40] * 10], dtype=np.float64)
    _suppressVibratoSidebands(hClust, [("piano_rh", 60), ("piano_rh", 61)])
    assert float(np.mean(hClust[1])) >= 0.35, "Piano semitone cluster was deleted by vibrato sideband filter"

    # 3. Voiced 3-note chord well under maxPolyphonyPerInstrument=4
    hChord = np.array([[1.0] * 10, [0.35] * 10, [0.30] * 10], dtype=np.float64)
    _enforcePolyphonyCap(
        hChord,
        [("piano_rh", 60), ("piano_rh", 64), ("piano_rh", 67)],
        NMFConfig(maxPolyphonyPerInstrument=4),
        10,
    )
    assert float(np.mean(hChord[1])) >= 0.30 and float(np.mean(hChord[2])) >= 0.25


def test_fx58_single_spike_does_not_mute_soft_instrument() -> None:
    """[FX58.2] A short transient spike in timpani must not inflate globalPeak and mute a sustained soft violin."""
    from engine.spectral.CQTNMF import decodeActivationsToNotes

    ccfg = CQTConfig()
    T = 120
    H = np.zeros((2, T), dtype=np.float64)
    H[0, 50:54] = 100.0  # short 4-frame (< minFrames=5) transient spike in timpani (survives median_filter!)
    H[1, 20:80] = 1.0  # sustained soft violin note
    notes = decodeActivationsToNotes(
        H,
        [("timpani", 36), ("violin", 69)],
        ccfg,
        NMFConfig(activationRelThreshold=0.15, instrumentActivityRatio=0.12, minNoteDurationSec=0.06),
        durationSec=T * ccfg.frameDurationSec,
    )
    assert any(n.instrumentId == "violin" and n.midiPitch == 69 for n in notes), "Violin was muted by transient spike"


def test_fx58_spans_to_note_events_maxtime_guard_and_fast_30ms_notes() -> None:
    """[FX58.3] Guard onset>=maxTime against Pydantic ValidationError and preserve fast 25-35ms notes."""
    from engine.spectral.CQTNMF import _spansToNoteEvents, decodeActivationsToNotes

    row = np.ones(120, dtype=np.float64)
    # Must NOT raise pydantic ValidationError when span starts at/past maxTime or rounds equal to maxTime
    notesOob = _spansToNoteEvents(
        row=row,
        merged=[(95, 105), (86, 90)],
        instId="violin",
        midiPitch=69,
        instPeak=1.0,
        frameSec=0.01161,
        minFrames=2,
        maxTime=1.0,
    )
    assert all(n.offsetSec > n.onsetSec and n.offsetSec <= 1.0 for n in notesOob)

    # Fast 3-frame (~34.8 ms) staccato note must survive decodeActivationsToNotes (old median_filter(1,7) erased it!)
    ccfg = CQTConfig()
    T = 60
    H = np.zeros((1, T), dtype=np.float64)
    H[0, 20:23] = 1.0  # 3 frames = 34.8 ms
    fastNotes = decodeActivationsToNotes(
        H,
        [("piano_rh", 72)],
        ccfg,
        NMFConfig(minNoteDurationSec=0.025, activationRelThreshold=0.2),
        durationSec=T * ccfg.frameDurationSec,
    )
    assert len(fastNotes) == 1, f"Fast 35ms staccato note was erased by smoothing filter: {fastNotes}"


def test_rf2b2_13_repeated_note_valley_reonset_preserved_in_decode() -> None:
    """[RF2B2-13] Valley re-onset (gap==0) must stay split as 2 notes while genuine 1-frame micro-gaps still merge."""
    from engine.spectral.CQTNMF import decodeActivationsToNotes

    ccfg = CQTConfig()
    T = 90
    H = np.zeros((1, T), dtype=np.float64)
    H[0, 10:25] = 1.0
    H[0, 25:32] = 0.45  # dip <= 0.55*peak, still > threshOff (0.40 * 0.20 = 0.08)
    H[0, 32:50] = 1.0   # re-attack >= 1.8 * 0.45 = 0.81 -> valley re-onset at gap == 0
    notes = decodeActivationsToNotes(
        H,
        [("piano_rh", 69)],
        ccfg,
        NMFConfig(minNoteDurationSec=0.05, activationRelThreshold=0.20, mergeGapSec=0.03),
        durationSec=T * ccfg.frameDurationSec,
    )
    assert len(notes) == 2, f"Valley re-onset repeated note was merged back into {len(notes)} note(s): {notes}"
    assert notes[0].offsetSec <= notes[1].onsetSec + 1e-4

    # Genuine 1-frame dropout below threshOff (gap == 1 <= mergeFrames) still merges into 1 note
    Hgap = np.zeros((1, T), dtype=np.float64)
    Hgap[0, 10:25] = 1.0
    Hgap[0, 25:27] = 0.0  # 2-frame dropout survives median(3) as a genuine gap > 0
    Hgap[0, 27:45] = 1.0
    mergedNotes = decodeActivationsToNotes(
        Hgap,
        [("piano_rh", 69)],
        ccfg,
        NMFConfig(minNoteDurationSec=0.05, activationRelThreshold=0.20, mergeGapSec=0.04),
        durationSec=T * ccfg.frameDurationSec,
    )
    assert len(mergedNotes) == 1, f"Genuine micro-gap failed to merge: {mergedNotes}"


def test_ghp29_nmf_defaults_peeling_bleed_and_median5() -> None:
    """[GHP-29] NMFConfig percussive 40ms / bowed 65ms floor, stronger peeling (0.30/0.42/*0.12), bleed 0.40, & median(1,5)."""
    from engine.spectral.CQTNMF import (
        _peelHarmonicOvertones,
        _resolveInstMinFrames,
        _suppressCrossInstrumentBleed,
        decodeActivationsToNotes,
    )

    assert NMFConfig().minNoteDurationSec == pytest.approx(0.04)
    assert _resolveInstMinFrames(False, 3, 0.04, CQTConfig().frameDurationSec) >= 6
    assert _resolveInstMinFrames(True, 3, 0.04, CQTConfig().frameDurationSec) == 3

    hCross = np.array([[1.0] * 8, [0.25] * 8], dtype=np.float64)
    _peelHarmonicOvertones(hCross, [("cello", 48), ("violin", 60)])
    assert float(np.mean(hCross[1])) == pytest.approx(0.25 * 0.12, abs=1e-6)

    hSame = np.array([[1.0] * 8, [0.35] * 8], dtype=np.float64)
    _peelHarmonicOvertones(hSame, [("piano_rh", 60), ("piano_rh", 72)])
    assert float(np.mean(hSame[1])) == pytest.approx(0.35 * 0.12, abs=1e-6)

    hBleed = np.array([[1.0] * 8, [0.32] * 8], dtype=np.float64)
    _suppressCrossInstrumentBleed(hBleed, [("violin", 69), ("flute", 69)])
    assert float(np.max(hBleed[1])) == pytest.approx(0.0)

    ccfg = CQTConfig()
    hSpike2 = np.zeros((1, 40), dtype=np.float64)
    hSpike2[0, 15:17] = 1.0
    notesSpike2 = decodeActivationsToNotes(
        hSpike2, [("piano_rh", 69)], ccfg, NMFConfig(minNoteDurationSec=0.01, activationRelThreshold=0.2),
        durationSec=40 * ccfg.frameDurationSec,
    )
    assert notesSpike2 == [], f"2-frame spike survived median(1,5): {notesSpike2}"


