"""Wave T1 verification: cross-staff 8va/8vb MS4 parity, opt-in --urtext CLI, and Applause-Robust AudioFlowPolarEvaluator."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np
import pretty_midi
import pytest

import engine.CLI as cliMod
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import EngineConfig, loadPreset
from engine.evaluation.AudioFlowPolarEvaluator import evaluateAudioFlowPolar
from engine.evaluation.PolarEvaluator import evaluatePolarTranscription
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, NoteEvent, OctaveShiftEvent


def _synthHarmonicPianoBeatSequence(
    pitches: list[int],
    beatDurSec: list[float],
    beatGainDb: list[float],
    sr: int = 44100,
    shiftSemitones: int = 0,
    silenceBeats: set[int] | None = None,
) -> tuple[np.ndarray, list[float]]:
    silenceSet = silenceBeats or set()
    starts = [0.0]
    for dt in beatDurSec:
        starts.append(starts[-1] + dt)
    totalN = int(round(starts[-1] * sr)) + 2048
    out = np.zeros(totalN, dtype=np.float64)
    for k, (midiP, dt, gDb) in enumerate(zip(pitches, beatDurSec, beatGainDb)):
        if k in silenceSet:
            continue
        s0 = int(round(starts[k] * sr))
        nSamp = max(64, int(round(dt * 0.92 * sr)))
        t = np.arange(nSamp, dtype=np.float64) / float(sr)
        f0 = float(librosa.midi_to_hz(midiP + shiftSemitones))
        env = np.exp(-3.2 * t) * np.minimum(1.0, t / 0.008)
        sig = (
            1.00 * np.sin(2.0 * np.pi * f0 * t)
            + 0.45 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.20 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        ) * env
        amp = 10.0 ** (gDb / 20.0)
        end = min(totalN, s0 + nSamp)
        out[s0:end] += amp * sig[: end - s0]
    return out.astype(np.float32), starts


@pytest.mark.live_ms4
def test_t1_01_cross_staff_8va_8vb_real_ms4_midi_concert_pitch_parity(tmp_path: Path) -> None:
    """[T1-01] Overlapping Staff-1 8va + Staff-2 8vb MUST NOT invert subsequent 8va in real MuseScore 4 MIDI."""
    preset = loadPreset("solo_piano")
    cfg = EngineConfig(preset="solo_piano")
    notes: list[NoteEvent] = []
    rhBarPitches = [92, 94, 96, 95, 76, 93]
    lhBarPitches = [48, 28, 30, 48, 45, 48]
    for b in range(6):
        tBar = b * 2.0
        for q in range(4):
            t0 = round(tBar + q * 0.5, 4)
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=rhBarPitches[b], onsetSec=t0, offsetSec=round(t0 + 0.42, 4), velocity=82))
            notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=lhBarPitches[b], onsetSec=t0, offsetSec=round(t0 + 0.42, 4), velocity=78))
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=12.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=[round(k * 0.5, 4) for k in range(25)],
        beatTemposBpm=[120.0] * 24,
        notes=notes,
        octaveShifts=[
            OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=0.0, endSec=8.0),
            OctaveShiftEvent(instrumentId="piano_lh", shiftType="8vb", startSec=2.0, endSec=6.0),
            OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=10.0, endSec=12.0),
        ],
    )
    xmlP, msczP, midP = tmp_path / "oct_overlap.musicxml", tmp_path / "oct_overlap.mscz", tmp_path / "oct_overlap.mid"
    exportCandidateGraph(graph=graph, preset=preset, outMusicxml=xmlP, outMscz=msczP, title="T1 Octave Overlap", exportCfg=cfg.export, musescorePath=cfg.musescorePath)
    runMusescoreBatch([(msczP, midP)], musescorePath=cfg.musescorePath)

    pm = pretty_midi.PrettyMIDI(str(midP))
    midiPitchesByBar: dict[int, list[int]] = {b: [] for b in range(6)}
    for inst in pm.instruments:
        for n in inst.notes:
            bIdx = min(5, max(0, int(n.start // 2.0)))
            midiPitchesByBar[bIdx].append(int(n.pitch))

    for b in range(6):
        got = sorted(midiPitchesByBar[b])
        expected = sorted([rhBarPitches[b]] * 4 + [lhBarPitches[b]] * 4)
        assert got == expected, f"Bar {b + 1} concert-pitch inversion detected: got {got} != expected {expected}"


def test_t1_03_cli_recovered_only_default_and_urtext_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """[T1-03] CLI stays Recovered-only by default, activates Track B on --urtext, and supports --red-notes opt-in."""
    captured: list[EngineConfig] = []

    def _fakeStage2(**kwargs: object) -> SimpleNamespace:
        captured.append(kwargs["cfg"])  # type: ignore[arg-type]
        return SimpleNamespace(model_dump_json=lambda indent=2: json.dumps({"ok": True}))

    monkeypatch.setattr(cliMod, "runRecoveryStage2", _fakeStage2)
    wav = str(tmp_path / "in.wav")
    assert cliMod.main(["recover", wav]) == 0
    assert cliMod.main(["recover", wav, "--urtext"]) == 0
    assert cliMod.main(["recover", wav, "--urtext", "--red-notes", "--red-note-playback", "on"]) == 0
    assert cliMod.main(["recover", wav, "--urtext", "--no-urtext"]) == 0
    _ = capsys.readouterr()

    assert captured[0].export.enableDualUrtextOutput is False
    assert captured[0].export.enableRedNoteImputation is False
    assert captured[1].export.enableDualUrtextOutput is True
    assert captured[1].export.enableRedNoteImputation is False
    assert captured[2].export.enableDualUrtextOutput is True
    assert captured[2].export.enableRedNoteImputation is True
    assert captured[2].export.redNotePlayback == "on"
    assert captured[3].export.enableDualUrtextOutput is False


def test_t1_04_audio_flow_polar_applause_robustness_and_anti_goodhart_guards() -> None:
    """[T1-04] Verify clean parity, applause masking, +12st 8va anti-Goodhart guard, cliff/hairpin detection, and fail-loud."""
    sr = 44100
    nBeats = 16
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 72, 71, 69, 67, 65, 64, 62, 60]
    beatDurs = [0.50 + 0.04 * np.sin(2.0 * np.pi * k / 16.0) for k in range(nBeats)]
    beatBpms = [round(60.0 / dt, 3) for dt in beatDurs]
    gainDb = [-28.0, -26.5, -24.5, -22.5, -20.0, -18.0, -16.0, -14.5, -15.5, -17.5, -19.5, -21.5, -23.5, -25.5, -27.5, -29.0]

    cleanSig, beatStarts = _synthHarmonicPianoBeatSequence(pitches, beatDurs, gainDb, sr=sr)
    repClean = evaluateAudioFlowPolar(
        liveAudio=cleanSig, synAudio=cleanSig, beatTemposBpm=beatBpms,
        beatsPerBar=4, sampleRate=sr, liveBeatTimesSec=beatStarts, synBeatTimesSec=beatStarts,
        applyHallMatch=False,
    )
    assert repClean.contaminatedBeats == 0 and repClean.contaminatedBeatFrac == 0.0
    assert repClean.flowBarDbCorr >= 0.98 and repClean.flowBeatDbMae <= 0.1
    assert repClean.hairpinSlopeCorr >= 0.98 and repClean.hairpinSignAgreement == 1.0
    assert repClean.flowOctaveCqtCosine >= 0.98 and repClean.flowChromaCosine >= 0.98
    assert repClean.tempoFlowCorr >= 0.98 and repClean.polarAudioFlowScore >= 0.98

    # Inject 3.0s intro applause + 3.5s outro applause + mid-piece broadband applause burst on beats 14..15
    rng = np.random.default_rng(12345)
    introLen, outroLen = int(3.0 * sr), int(3.5 * sr)
    applauseIntro = (0.12 * rng.standard_normal(introLen)).astype(np.float32)
    applauseOutro = (0.14 * rng.standard_normal(outroLen)).astype(np.float32)
    noisyMid = cleanSig.copy()
    s14, s16 = int(round(beatStarts[14] * sr)), min(len(noisyMid), int(round(beatStarts[16] * sr)))
    noisyMid[s14:s16] = (0.16 * rng.standard_normal(s16 - s14)).astype(np.float32)
    liveNoisy = np.concatenate([applauseIntro, noisyMid, applauseOutro])
    shiftedLiveBeats = [round(t + 3.0, 5) for t in beatStarts]

    repNoisy = evaluateAudioFlowPolar(
        liveAudio=liveNoisy, synAudio=cleanSig, beatTemposBpm=beatBpms,
        beatsPerBar=4, sampleRate=sr, liveBeatTimesSec=shiftedLiveBeats, synBeatTimesSec=beatStarts,
        applyHallMatch=False,
    )
    assert repNoisy.outsideMusicNoiseSec >= 5.5, f"Missed intro/outro applause: {repNoisy.outsideMusicNoiseSec}"
    assert repNoisy.contaminatedBeats >= 2, f"Missed in-score broadband applause beats: {repNoisy}"
    assert abs(repNoisy.flowBarDbCorr - repClean.flowBarDbCorr) <= 0.03
    assert abs(repNoisy.hairpinSlopeCorr - repClean.hairpinSlopeCorr) <= 0.03
    assert abs(repNoisy.flowOctaveCqtCosine - repClean.flowOctaveCqtCosine) <= 0.03

    # Anti-Goodhart Guard #1: +12st octave shift with identical loudness MUST crash flowOctaveCqtCosine!
    shiftedOctSig, _ = _synthHarmonicPianoBeatSequence(pitches, beatDurs, gainDb, sr=sr, shiftSemitones=12)
    repOct = evaluateAudioFlowPolar(
        liveAudio=cleanSig, synAudio=shiftedOctSig, beatTemposBpm=beatBpms,
        beatsPerBar=4, sampleRate=sr, liveBeatTimesSec=beatStarts, synBeatTimesSec=beatStarts,
        applyHallMatch=False,
    )
    assert repOct.flowBarDbCorr >= 0.95
    assert repOct.flowOctaveCqtCosine <= 0.55, f"88-key CQT guard failed to catch +12st shift: {repOct.flowOctaveCqtCosine}"

    # Anti-Goodhart Guard #2: inverted hairpin curve (V-shape vs triangle) + abrupt cliff MUST drop sign agreement & spike cliff error!
    invGainDb = [-g - 42.0 for g in gainDb]
    invGainDb[7] = -40.0
    invSig, _ = _synthHarmonicPianoBeatSequence(pitches, beatDurs, invGainDb, sr=sr)
    repInv = evaluateAudioFlowPolar(
        liveAudio=cleanSig, synAudio=invSig, beatTemposBpm=beatBpms,
        beatsPerBar=4, sampleRate=sr, liveBeatTimesSec=beatStarts, synBeatTimesSec=beatStarts,
        applyHallMatch=False,
    )
    assert repInv.hairpinSignAgreement <= 0.25, f"Inverted hairpin not caught: {repInv.hairpinSignAgreement}"
    assert repInv.maxCliffDiscrepancyDb >= 12.0, f"Sudden cliff not caught: {repInv.maxCliffDiscrepancyDb}"

    # Hall-convolution integration & PolarEvaluationReport wiring
    hall = HallAcousticProfile(rt60Sec=1.2, wetDryRatio=0.35, referenceA4Hz=440.0)
    repHall = evaluateAudioFlowPolar(
        liveAudio=cleanSig, synAudio=cleanSig, beatTemposBpm=beatBpms,
        beatsPerBar=4, sampleRate=sr, liveBeatTimesSec=beatStarts, synBeatTimesSec=beatStarts,
        hallProfile=hall, applyHallMatch=True,
    )
    assert repHall.hallMatched is True and repHall.polarAudioFlowScore >= 0.80
    pol = evaluatePolarTranscription([], gtNotes=None, audioFlow=repHall)
    assert pol.audioFlow is not None and pol.audioFlow.polarAudioFlowScore == repHall.polarAudioFlowScore

    # Fail-loud boundary checks
    with pytest.raises(ValueError):
        evaluateAudioFlowPolar(cleanSig, cleanSig, beatBpms, sampleRate=0)
    with pytest.raises(ValueError):
        evaluateAudioFlowPolar(cleanSig, cleanSig, beatBpms, beatsPerBar=0)
    badAudio = cleanSig.copy()
    badAudio[100] = float("nan")
    with pytest.raises(ValueError):
        evaluateAudioFlowPolar(badAudio, cleanSig, beatBpms, sampleRate=sr)
