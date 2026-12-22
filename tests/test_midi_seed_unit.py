from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import mido
import pytest

from engine.Config import loadPreset
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.spectral.MIDISeed import _mapProgramToInstrument, fuseSeedMidi, loadSeedMidi


def _note(
    inst: str,
    pitch: int,
    onset: float,
    offset: float,
    conf: float = 0.65,
    source: str = "neural_piano",
    vel: int = 80,
) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        velocity=vel,
        confidence=conf,
        voice=1,
        source=source,
    )


def test_fx71_lazy_mido_import() -> None:
    """[FX71.3 / L-04] Importing MIDISeed must NOT eagerly import mido."""
    code = (
        "import sys; "
        "import engine.spectral.MIDISeed as ms; "
        "assert callable(ms.loadSeedMidi) and callable(ms.fuseSeedMidi); "
        "assert 'mido' not in sys.modules, 'mido was eagerly imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import failed: {proc.stderr or proc.stdout}"


def test_fx71_no_self_matching_nearest_onset_piano_split_and_clamping() -> None:
    """[FX71.1 / F-01, F-02, F-05, H-03, M-01, M-02] Fuse integrity without self-matching or duplication."""
    # 1) Empty graph + two rapid seed notes <= 0.10s apart must NOT self-match or fabricate source='fused'
    emptyGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=160.0,
        notes=[],
        notesPerInstrument={"piano_rh": 0, "piano_lh": 0},
    )
    rapidSeeds = [
        _note("piano_rh", 60, 1.0000, 1.0700, conf=0.75, source="midi_seed"),
        _note("piano_rh", 60, 1.0900, 1.1600, conf=0.75, source="midi_seed"),
    ]
    resEmpty = fuseSeedMidi(emptyGraph, rapidSeeds, onsetTolSec=0.10)
    assert len(resEmpty.notes) == 2
    assert all(n.source == "midi_seed" for n in resEmpty.notes)
    assert all(n.confidence == pytest.approx(0.75, abs=1e-4) for n in resEmpty.notes)
    assert resEmpty.notesPerInstrument["piano_rh"] == 2
    assert resEmpty.notesPerInstrument["piano_lh"] == 0

    # 2) Nearest-onset 1-to-1 matching (not greedy first-match) + noisy-OR distinguishes weak vs strong base conf
    nearGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=5.0,
        tempoBpm=120.0,
        notes=[
            _note("piano_rh", 64, 1.00, 1.40, conf=0.05),
            _note("piano_rh", 64, 1.08, 1.45, conf=0.70),
        ],
        notesPerInstrument={"piano_rh": 2, "piano_lh": 0},
    )
    resNear = fuseSeedMidi(
        nearGraph,
        [_note("piano_rh", 64, 1.08, 1.45, conf=0.75, source="midi_seed")],
        onsetTolSec=0.10,
    )
    byOnset = {n.onsetSec: n for n in resNear.notes}
    assert byOnset[1.08].source == "fused"
    assert byOnset[1.00].source == "neural_piano"

    # Weak base note (0.05) fused with 0.75 must NOT saturate to identical score as strong base (0.75)
    weakGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[
            _note("piano_rh", 60, 0.50, 1.00, conf=0.05),
            _note("piano_rh", 62, 1.50, 2.00, conf=0.75),
        ],
    )
    resConf = fuseSeedMidi(
        weakGraph,
        [
            _note("piano_rh", 60, 0.50, 1.00, conf=0.75, source="midi_seed"),
            _note("piano_rh", 62, 1.50, 2.00, conf=0.75, source="midi_seed"),
        ],
    )
    confByPitch = {n.midiPitch: n.confidence for n in resConf.notes}
    assert confByPitch[62] > confByPitch[60] + 0.10

    # 3) Many-to-one protection: two rapid seeds must NOT double-boost one base note & delete 2nd seed
    singleBase = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[_note("piano_rh", 67, 1.00, 1.06, conf=0.60)],
    )
    resMany = fuseSeedMidi(
        singleBase,
        [
            _note("piano_rh", 67, 1.00, 1.06, conf=0.75, source="midi_seed"),
            _note("piano_rh", 67, 1.08, 1.14, conf=0.75, source="midi_seed"),
        ],
    )
    assert len(resMany.notes) == 2
    assert sum(1 for n in resMany.notes if n.source == "fused") == 1
    assert sum(1 for n in resMany.notes if n.source == "midi_seed") == 1

    # 4) leadInSec alignment, durationSec clamping, chronological sort, and cross-hand piano dedup
    leadGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=3.0,
        leadInSec=0.85,
        tempoBpm=120.0,
        notes=[
            _note("piano_lh", 48, 0.85, 1.50, conf=0.70),
            _note("piano_rh", 72, 1.85, 2.50, conf=0.70),
        ],
        notesPerInstrument={"piano_rh": 1, "piano_lh": 1},
    )
    # Seed starts at 0.0 (unaligned to leadInSec=0.85) and includes a post-EOF note at t=5.0
    unalignedSeeds = [
        _note("piano_rh", 48, 0.00, 0.65, conf=0.75, source="midi_seed"),  # wrong hand on bass
        _note("piano_rh", 72, 1.00, 2.80, conf=0.75, source="midi_seed"),
        _note("piano_lh", 36, 1.50, 4.50, conf=0.75, source="midi_seed"),  # extends past 3.0s
        _note("piano_rh", 76, 5.00, 5.50, conf=0.75, source="midi_seed"),  # completely post-EOF
    ]
    resLead = fuseSeedMidi(leadGraph, unalignedSeeds, onsetTolSec=0.10)
    # Bass 48 fused with piano_lh instead of duplicating onto piano_rh; post-EOF 76 dropped; bass 36 clamped <= 3.0
    assert len(resLead.notes) == 3
    assert all(n.offsetSec <= leadGraph.durationSec for n in resLead.notes)
    assert [n.onsetSec for n in resLead.notes] == sorted(n.onsetSec for n in resLead.notes)
    assert resLead.notesPerInstrument["piano_lh"] == 2
    assert resLead.notesPerInstrument["piano_rh"] == 1


def test_fx71_smf_type1_isolation_type2_error_cc64_cc123_zombie_cap_and_rounding(tmp_path: Path) -> None:
    """[FX71.2 / FX71.3 / F-03, F-04, H-04, H-05, M-03, L-01] Multi-track SMF Type-1, Type-2, CC64/123, EOF cap, rounding."""
    orch = loadPreset("full_orchestra")
    piano = loadPreset("solo_piano")

    # 1) SMF Type-1 multi-track on SAME channel=0: Track 1 Violin (prog=40), Track 2 Cello (prog=42)
    # Also test tick-0 ordering (note_on before program_change on Track 1) and same-pitch overlap across tracks
    t1Path = tmp_path / "type1_multi_ch0.mid"
    mid1 = mido.MidiFile(type=1, ticks_per_beat=480)
    trTempo = mido.MidiTrack()
    trTempo.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 BPM => 960 ticks = 1.0s
    mid1.tracks.append(trTempo)

    trVln = mido.MidiTrack()
    trVln.append(mido.MetaMessage("track_name", name="Violin", time=0))
    trVln.append(mido.Message("note_on", channel=0, note=67, velocity=115, time=0))  # tick-0 before program_change
    trVln.append(mido.Message("program_change", channel=0, program=40, time=0))  # GM 41 Violin
    trVln.append(mido.Message("note_off", channel=0, note=67, velocity=0, time=960))  # 0.0 -> 1.0s
    mid1.tracks.append(trVln)

    trVcl = mido.MidiTrack()
    trVcl.append(mido.MetaMessage("track_name", name="Cello", time=0))
    trVcl.append(mido.Message("program_change", channel=0, program=42, time=0))  # GM 43 Cello on SAME ch=0
    trVcl.append(mido.Message("note_on", channel=0, note=67, velocity=22, time=240))  # 0.25s overlap SAME pitch!
    trVcl.append(mido.Message("note_off", channel=0, note=67, velocity=0, time=480))  # 0.25 -> 0.75s
    mid1.tracks.append(trVcl)
    mid1.save(str(t1Path))

    loaded1 = loadSeedMidi(t1Path, orch)
    assert len(loaded1) == 2
    byInst = {n.instrumentId: n for n in loaded1}
    assert set(byInst.keys()) == {"violin", "cello"}
    assert byInst["violin"].onsetSec == pytest.approx(0.0, abs=1e-3)
    assert byInst["violin"].offsetSec == pytest.approx(1.0, abs=1e-3)
    assert byInst["violin"].dynamic in ("ff", "fff")
    assert byInst["cello"].onsetSec == pytest.approx(0.25, abs=1e-3)
    assert byInst["cello"].offsetSec == pytest.approx(0.75, abs=1e-3)
    assert byInst["cello"].dynamic in ("ppp", "pp")

    # 2) SMF Type-2 raises clean ValueError (not raw TypeError)
    t2Path = tmp_path / "type2_async.mid"
    mid2 = mido.MidiFile(type=2, ticks_per_beat=480)
    tr2 = mido.MidiTrack([mido.Message("note_on", note=60, velocity=80, time=0), mido.Message("note_off", note=60, velocity=0, time=480)])
    mid2.tracks.append(tr2)
    mid2.save(str(t2Path))
    with pytest.raises(ValueError, match="Type 2"):
        loadSeedMidi(t2Path, piano)

    # 3) Directory path raises FileNotFoundError cleanly
    with pytest.raises(FileNotFoundError):
        loadSeedMidi(tmp_path, piano)

    # 4) CC64 sustain extension, CC123 All Notes Off, and EOF zombie duration cap
    ccPath = tmp_path / "cc64_cc123_zombie.mid"
    midCc = mido.MidiFile(type=1, ticks_per_beat=480)
    trCc = mido.MidiTrack()
    trCc.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    # Note A (pitch 48): struck 0.0 -> note_off at 0.1s while CC64=127 -> released when CC64=0 at 1.5s
    trCc.append(mido.Message("control_change", channel=0, control=64, value=127, time=0))
    trCc.append(mido.Message("note_on", channel=0, note=48, velocity=80, time=0))
    trCc.append(mido.Message("note_off", channel=0, note=48, velocity=0, time=96))  # 0.10s
    trCc.append(mido.Message("control_change", channel=0, control=64, value=0, time=1344))  # 1.50s
    # Note B (pitch 60): struck at 2.0s, closed by CC123 (All Notes Off) at 2.5s (no note_off)
    trCc.append(mido.Message("note_on", channel=0, note=60, velocity=80, time=480))  # 2.00s
    trCc.append(mido.Message("control_change", channel=0, control=123, value=0, time=480))  # 2.50s
    # Note C (pitch 72): unclosed zombie note struck at 3.0s, MIDI extends to 30.0s
    trCc.append(mido.Message("note_on", channel=0, note=72, velocity=80, time=480))  # 3.00s
    trCc.append(mido.Message("note_on", channel=0, note=76, velocity=80, time=25920))  # 30.00s
    trCc.append(mido.Message("note_off", channel=0, note=76, velocity=0, time=480))  # 30.50s
    midCc.tracks.append(trCc)
    midCc.save(str(ccPath))

    loadedCc = loadSeedMidi(ccPath, piano)
    byPitch = {n.midiPitch: n for n in loadedCc}
    assert byPitch[48].offsetSec == pytest.approx(1.5, abs=0.02)
    assert byPitch[60].offsetSec == pytest.approx(2.5, abs=0.02)
    assert byPitch[72].offsetSec - byPitch[72].onsetSec <= 4.05  # capped, NOT 27.5s zombie

    # 5) Micro-duration rounding guard: minDurationSec=0.0 with 40us note must NOT crash ValidationError
    microPath = tmp_path / "micro_round.mid"
    midMicro = mido.MidiFile(type=0, ticks_per_beat=10000)
    trMicro = mido.MidiTrack()
    trMicro.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 1 tick = 50 us = 0.00005 s
    trMicro.append(mido.Message("note_on", channel=0, note=60, velocity=80, time=20000))  # 1.00000 s
    trMicro.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=1))  # 1.00005 s -> rounds to 1.0
    midMicro.tracks.append(trMicro)
    midMicro.save(str(microPath))
    microNotes = loadSeedMidi(microPath, piano, minDurationSec=0.00005)
    assert all(n.offsetSec > n.onsetSec for n in microNotes)


def test_fx71_playability_and_gm_family_routing() -> None:
    """[FX71.3 / F-06] Enforce [midiMin, midiMax] playability and GM family routing."""
    orch = loadPreset("full_orchestra")
    # 1) Flute (GM 74, range 60..96) MUST NOT receive bass C2 (36)
    assert _mapProgramToInstrument(74, 36, orch) != "flute"
    # 2) String Ensemble 1 (GM 49) at C4 (60), G4 (67), C#5 (73) MUST stay in strings (NOT horn/trumpet/oboe)
    stringIds = {i.id for i in orch.instruments if i.family == "strings"}
    assert _mapProgramToInstrument(49, 60, orch) in stringIds
    assert _mapProgramToInstrument(49, 67, orch) in stringIds
    assert _mapProgramToInstrument(49, 73, orch) in stringIds
    # 3) Tie at midpoint 43.0 (tuba vs contrabass) on bass pitch 36 prefers strings (contrabass) over brass (tuba)
    assert _mapProgramToInstrument(None, 36, orch) == "contrabass"


def test_rf2b2_24_channel9_percussion_and_piano_concerto_fallback(tmp_path: Path) -> None:
    """[RF2B2-24] MIDI ch=9 routes to percussion (prog=48) on piano_concerto & symph_no_piano; _pickByPitch doesn't hijack."""
    from engine.Schema import InstrumentSpec, InstrumentationPreset

    pianoConcerto = InstrumentationPreset(
        name="piano_concerto_test",
        instruments=[
            InstrumentSpec(id="piano_rh", name="Piano RH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, midiMin=48, midiMax=108),
            InstrumentSpec(id="piano_lh", name="Piano LH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=72),
            InstrumentSpec(id="violin", name="Violin", abbreviation="Vln.", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=103),
            InstrumentSpec(id="timpani", name="Timpani", abbreviation="Timp.", family="percussion", musicxmlSound="drum.timpani", midiProgram=48, midiMin=38, midiMax=62),
        ],
    )
    symphNoPiano = InstrumentationPreset(
        name="symph_no_piano_test",
        instruments=[
            InstrumentSpec(id="violin", name="Violin", abbreviation="Vln.", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=103),
            InstrumentSpec(id="contrabass", name="Contrabass", abbreviation="Cb.", family="strings", musicxmlSound="strings.contrabass", midiProgram=44, midiMin=28, midiMax=67),
            InstrumentSpec(id="timpani", name="Timpani", abbreviation="Timp.", family="percussion", musicxmlSound="drum.timpani", midiProgram=48, midiMin=38, midiMax=62),
        ],
    )

    ch9Path = tmp_path / "ch9_drums.mid"
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.Message("note_on", channel=9, note=45, velocity=100, time=0))
    tr.append(mido.Message("note_off", channel=9, note=45, velocity=0, time=480))
    tr.append(mido.Message("note_on", channel=9, note=50, velocity=95, time=240))
    tr.append(mido.Message("note_off", channel=9, note=50, velocity=0, time=480))
    mid.tracks.append(tr)
    mid.save(str(ch9Path))

    notesConc = loadSeedMidi(ch9Path, pianoConcerto)
    assert len(notesConc) == 2 and all(n.instrumentId == "timpani" for n in notesConc), (
        f"ch=9 drum notes hijacked in piano_concerto: {[n.instrumentId for n in notesConc]}"
    )

    notesSymph = loadSeedMidi(ch9Path, symphNoPiano)
    assert len(notesSymph) == 2 and all(n.instrumentId == "timpani" for n in notesSymph), (
        f"ch=9 drum notes misrouted in symph_no_piano: {[n.instrumentId for n in notesSymph]}"
    )

    # Unmapped program on piano_concerto at pitch 79 (violin center=79 vs piano_rh center=78) must pick violin, not blindly hijack
    assert _mapProgramToInstrument(None, 79, pianoConcerto) == "violin"

