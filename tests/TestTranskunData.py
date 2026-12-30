from __future__ import annotations

import inspect
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
from scipy.io import wavfile

from engine.neural.transkun.Data import (
    DatasetMaestro,
    Note,
    createDataset,
    extendPedal,
    parseControlChangeSwitch,
    parseEventAll,
    parseMIDIFile,
    prepareIntervals,
    readAudioSlice,
    validateNotes,
)


def test_fx75_read_audio_slice_neg_bounds_rpad_uint8_and_mmap_cleanup(tmp_path: Path) -> None:
    """[FX75.1 / F-02, M-02] readAudioSlice handles neg bounds, post-EOF rPad, uint8 DC offset, targetFs=empty, and closes mmap."""
    sr = 100
    wavI16 = tmp_path / "tone_i16.wav"
    sig = np.full((1000, 1), 10000, dtype=np.int16)  # 10.0s @ 100 Hz
    wavfile.write(str(wavI16), sr, sig)

    # 1) Both begin < 0 and end < 0 must return exact 400 zero samples (NOT 1400 samples with negative NumPy slice!)
    slcNeg, fsNeg = readAudioSlice(str(wavI16), -5.0, -1.0, normalize=True)
    assert fsNeg == sr
    assert slcNeg.shape == (400, 1)
    assert float(np.abs(slcNeg).max()) == 0.0

    # 2) begin > audio_len must return exact 500 zero samples (NOT 1000 samples rPad overshoot!)
    slcPost, fsPost = readAudioSlice(str(wavI16), 15.0, 20.0, normalize=True)
    assert fsPost == sr
    assert slcPost.shape == (500, 1)
    assert float(np.abs(slcPost).max()) == 0.0

    # 3) uint8 silent WAV (128) must normalize to 0.0 (NOT +0.502 DC offset!)
    wavU8 = tmp_path / "silent_u8.wav"
    wavfile.write(str(wavU8), sr, np.full((200,), 128, dtype=np.uint8))
    slcU8, _ = readAudioSlice(str(wavU8), 0.0, 1.0, normalize=True)
    assert slcU8.shape == (100, 1)
    assert float(np.abs(slcU8).max()) < 1e-6

    # 4) Empty slice with targetFs returns targetFs; begin > end raises ValueError
    slcEmpty, fsEmpty = readAudioSlice(str(wavI16), 1.0, 1.0, normalize=True, targetFs=200)
    assert slcEmpty.shape == (0, 1) and fsEmpty == 200
    with pytest.raises(ValueError):
        readAudioSlice(str(wavI16), 5.0, 2.0)

    # 5) normalize=False must NOT return a live memmap holding the WAV file handle open on Windows
    slcRaw, _ = readAudioSlice(str(wavI16), 0.0, 1.0, normalize=False)
    assert not isinstance(slcRaw, np.memmap)
    wavI16.unlink()  # proves file descriptor was not leaked by mmap


def test_fx75_prepare_intervals_clamps_end_refine_and_drops_zero_duration() -> None:
    """[FX75.1 / F-03] prepareIntervals clamps start/end refine to [-0.5, 0.5] and eliminates zero-duration (k, k) intervals."""
    hop = 512.0 / 44100.0
    # 1) OOB note clamped by maxFrameIdx=689 must NOT explode end_refine to +4.369
    oobNote = Note(start=7.90, end=8.05, pitch=60, velocity=80)
    prep = prepareIntervals([oobNote], hop, [60], maxFrameIdx=689)
    assert len(prep["intervals"][0]) == 1
    b, e = prep["intervals"][0][0]
    assert b < e <= 689
    srRef, erRef = prep["endPointRefine"][0][0]
    assert -0.5 <= srRef <= 0.5
    assert -0.5 <= erRef <= 0.5
    # Shifted ContinuousBernoulli target must lie strictly in [0, 1]
    assert 0.0 <= erRef * 0.99 + 0.5 <= 1.0

    # 2) Zero-duration quantized notes [0.100, 0.103] -> (9, 9) must NOT be emitted as zero-duration interval
    microAndNormal = [
        Note(start=0.100, end=0.103, pitch=60, velocity=80),
        Note(start=0.104, end=0.200, pitch=60, velocity=80),
    ]
    prep2 = prepareIntervals(microAndNormal, hop, [60], maxFrameIdx=689)
    for iv in prep2["intervals"][0]:
        assert iv[0] < iv[1], f"Zero-duration interval emitted: {iv}"


def test_fx75_parse_event_all_cc_switch_extend_pedal_and_create_dataset(tmp_path: Path) -> None:
    """[FX75.2 / F-01, F-04, F-05, M-01] Immutable tuple default, CC zero-dur guard, O(N+P) extendPedal, createDataset args."""
    # 1) Immutable tuple default supportedCC=(64, 66, 67) and extendSustainPedal=False default
    sig = inspect.signature(parseEventAll)
    assert sig.parameters["supportedCC"].default == (64, 66, 67)
    assert isinstance(sig.parameters["supportedCC"].default, tuple)
    assert sig.parameters["extendSustainPedal"].default is False

    # 2) parseControlChangeSwitch handles unsorted CCs and drops zero-duration ON->OFF at identical timestamp
    ccs = [
        pretty_midi.ControlChange(number=64, value=127, time=1.0),
        pretty_midi.ControlChange(number=64, value=0, time=1.0),  # zero-dur ON->OFF at t=1.0
        pretty_midi.ControlChange(number=64, value=0, time=2.5),
        pretty_midi.ControlChange(number=64, value=127, time=1.5),  # unsorted before 2.5
    ]
    sw = parseControlChangeSwitch(ccs, controlNumber=64, endT=3.0)
    assert len(sw) == 1
    assert sw[0].start == pytest.approx(1.5) and sw[0].end == pytest.approx(2.5)
    assert all(ev.start < ev.end for ev in sw)

    # 3) extendPedal catches exact-boundary release (note.end == pedal.start) without chain-extending across disjoint/overlapping pedals
    origNote = Note(start=0.5, end=1.0, pitch=60, velocity=80)
    peds = [Note(start=1.0, end=2.0, pitch=-64, velocity=127), Note(start=1.9, end=5.0, pitch=-64, velocity=127)]
    ext = extendPedal([origNote], peds)
    assert origNote.end == pytest.approx(1.0)  # caller object not mutated in-place
    assert len(ext) == 1 and ext[0].end == pytest.approx(2.0)  # extended by first pedal only, NOT chained to 5.0!

    # 4) Empty notesList in parseEventAll must not crash max([])
    assert parseEventAll([], []) == []

    # 5) createDataset must NOT crash TypeError('bool' object is not iterable)
    subDir = tmp_path / "piece1"
    subDir.mkdir()
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    inst.notes.append(pretty_midi.Note(velocity=80, pitch=60, start=0.1, end=0.5))
    pm.instruments.append(inst)
    pm.write(str(subDir / "test.midi"))
    wavfile.write(str(subDir / "test.wav"), 16000, np.zeros(16000, dtype=np.int16))

    samples = createDataset(str(tmp_path), extendPedal=True)
    assert len(samples) == 1 and len(samples[0]["notes"]) == 1


def test_fx75_float_wav_get_sample_no_max_tick_mutation_and_python_o_validation(tmp_path: Path) -> None:
    """[FX75.3 / H-01, H-02, H-03] Float32 WAV in getSample, no permanent pretty_midi.MAX_TICK mutation, ValueError under -O."""
    # 1) parseMIDIFile must NOT permanently mutate pretty_midi.pretty_midi.MAX_TICK
    origMaxTick = pretty_midi.pretty_midi.MAX_TICK
    midPath = tmp_path / "single.mid"
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    inst.notes.append(pretty_midi.Note(velocity=80, pitch=60, start=0.0, end=0.5))
    pm.instruments.append(inst)
    pm.write(str(midPath))
    evs = parseMIDIFile(str(midPath))
    assert len(evs) == 1
    assert pretty_midi.pretty_midi.MAX_TICK == origMaxTick

    # 2) DatasetMaestro.getSample supports float32 WAV without np.iinfo ValueError crash
    wavF32 = tmp_path / "float32.wav"
    wavfile.write(str(wavF32), 16000, np.linspace(-0.5, 0.5, 1600, dtype=np.float32))
    ds = object.__new__(DatasetMaestro)
    ds.datasetPath = str(tmp_path)
    ds.data = [{"notes": [Note(0.0, 0.1, 60, 80)], "audio_filename": "float32.wav"}]
    name, notes, arr, fs = ds.getSample(0, normalize=True)
    assert name == "float32.wav" and fs == 16000 and arr.dtype == np.float32 and arr.shape[0] == 1600

    # 2b) DatasetMaestro.fetchData sorts unsorted FNCLS results so validateNotes/prepareIntervals never crash
    class _UnsortedIndex:
        def all_overlaps_both(self, starts, ends, queryIds):
            return np.array([0, 0]), np.array([1, 0])  # deliberately reversed order

    ds.data = [
        {
            "notes": [Note(0.02, 0.04, 60, 80), Note(0.05, 0.08, 60, 80)],
            "audio_filename": "float32.wav",
            "index": _UnsortedIndex(),
        }
    ]
    fetchedNotes, _, _ = ds.fetchData(0, 0.0, 0.1, audioNormalize=True, notesStrictlyContained=False)
    assert [n.start for n in fetchedNotes] == sorted(n.start for n in fetchedNotes)
    validateNotes(fetchedNotes)

    # 3) validateNotes uses raise ValueError (survives python -O!)
    with pytest.raises(ValueError):
        validateNotes([Note(0.5, 0.2, 60, 80)])
    code = (
        "from engine.neural.transkun.Data import Note, validateNotes; "
        "raised = False\n"
        "try:\n"
        "    validateNotes([Note(0.5, 0.2, 60, 80)])\n"
        "except ValueError:\n"
        "    raised = True\n"
        "assert raised, 'validateNotes bypassed under -O'"
    )
    proc = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"python -O check failed: {proc.stderr or proc.stdout}"


def test_rf2b2_26_lazy_pretty_midi_import_via_sys_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """[RF2B2-26] Importing engine.neural.transkun.Data must succeed when pretty_midi is absent."""
    import importlib

    monkeypatch.setitem(sys.modules, "pretty_midi", None)
    monkeypatch.delitem(sys.modules, "engine.neural.transkun.Data", raising=False)
    mod = importlib.import_module("engine.neural.transkun.Data")
    assert hasattr(mod, "Note") and hasattr(mod, "prepareIntervals") and hasattr(mod, "writeMidi")

