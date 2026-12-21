"""FX18 contract tests for engine/dna/ScorePartRouting.py (Audit #129)."""
from __future__ import annotations

import pytest

import engine.dna.ScorePartRouting as spr
from engine.Config import loadPreset
from engine.Schema import InstrumentationPreset, InstrumentSpec


def _makePianoTrioPreset() -> InstrumentationPreset:
    piano = loadPreset("solo_piano")
    strings = loadPreset("chamber_strings")
    violin = next(i for i in strings.instruments if i.id == "violin")
    cello = next(i for i in strings.instruments if i.id == "cello")
    return InstrumentationPreset(
        name="piano_trio",
        description="Mixed preset: Violin + Cello + Piano (RH/LH)",
        instruments=[violin, cello, *piano.instruments],
    )


def test_fx18_1_mixed_preset_piano_trio_preserves_violin_and_cello() -> None:
    """FX18.1: Piano short-circuit must NOT drop non-keyboard parts on mixed presets (piano_trio)."""
    trio = _makePianoTrioPreset()
    vln = spr._mapInstrumentForExternal(41, 72.0, trio, partName="Violin")
    cel = spr._mapInstrumentForExternal(43, 48.0, trio, partName="Cello")
    pRh = spr._mapInstrumentForExternal(1, 72.0, trio, staffNum=1, partName="Piano")
    pLh = spr._mapInstrumentForExternal(1, 48.0, trio, staffNum=2, partName="Piano")

    assert vln is not None and vln.id == "violin", f"Violin dropped in piano_trio: {vln}"
    assert cel is not None and cel.id == "cello", f"Cello dropped in piano_trio: {cel}"
    assert pRh is not None and pRh.id == "piano_rh"
    assert pLh is not None and pLh.id == "piano_lh"


def test_fx18_2_firewall_closes_10_leaks_and_gm_family_complete() -> None:
    """FX18.2: solo_piano rejects GM 9-16/22-24/'Violin (Forte)'/Guitar/Voice/Violon/Hautbois; _gmProgramFamily complete."""
    piano = loadPreset("solo_piano")
    leaks = [
        (12, 65.0, "Vibraphone"),
        (13, 60.0, "Marimba"),
        (10, 76.0, "Glockenspiel"),
        (15, 64.0, "Tubular Bells"),
        (22, 62.0, "Accordion"),
        (23, 67.0, "Harmonica"),
        (None, 70.0, "Violin (Forte)"),
        (None, 74.0, "Flute (Piano cues)"),
        (None, 55.0, "Acoustic Guitar"),
        (None, 64.0, "Soprano Voice"),
        (None, 70.0, "Violon"),
        (None, 68.0, "Hautbois"),
    ]
    for gm, pitch, name in leaks:
        routed = spr._mapInstrumentForExternal(gm, pitch, piano, partName=name)
        assert routed is None, f"Firewall leak on solo_piano: ({gm}, {name!r}) -> {routed}"

    # _gmProgramFamily coverage: Organ (17-24), Harp (47), Percussion (9-16, 113-120)
    assert spr._gmProgramFamily(17) == "keyboard"
    assert spr._gmProgramFamily(20) == "keyboard"
    assert spr._gmProgramFamily(24) == "keyboard"
    assert spr._gmProgramFamily(47) == "strings"
    assert spr._gmProgramFamily(12) == "percussion"
    assert spr._gmProgramFamily(117) == "percussion"


def test_fx18_3a_word_boundary_lh_rh_and_cross_family_keywords() -> None:
    """FX18.3a: No 'lh'/'rh' hijacking inside words and no cross-family keyword hijacking."""
    piano = loadPreset("solo_piano")
    orch = loadPreset("full_orchestra")

    # 'lh'/'rh' inside words must NOT hijack piano staff routing
    phil = spr._mapInstrumentForExternal(1, 76.0, piano, staffNum=1, partName="Philharmonic Piano")
    assert phil is not None and phil.id == "piano_rh", f"Philharmonic Piano hijacked: {phil}"
    rhap = spr._mapInstrumentForExternal(1, 45.0, piano, staffNum=None, partName="Rhapsody Piano")
    assert rhap is not None and rhap.id == "piano_lh", f"Rhapsody Piano hijacked: {rhap}"

    # Multi-word & cross-family keywords
    assert spr._mapInstrumentForExternal(None, 40.0, orch, partName="Contrabassoon").id == "bassoon"  # type: ignore[union-attr]
    assert spr._mapInstrumentForExternal(None, 62.0, orch, partName="English Horn").id == "oboe"  # type: ignore[union-attr]
    assert spr._mapInstrumentForExternal(None, 62.0, orch, partName="Corno Inglese").id == "oboe"  # type: ignore[union-attr]
    assert spr._mapInstrumentForExternal(None, 48.0, orch, partName="Bass Clarinet").id == "clarinet"  # type: ignore[union-attr]
    assert spr._mapInstrumentForExternal(None, 72.0, orch, partName="Piccolo Trumpet").id == "trumpet"  # type: ignore[union-attr]


def test_fx18_3b_unicode_nfkd_and_european_aliases() -> None:
    """FX18.3b: NFKD diacritics & European aliases route accurately across orchestra and solo_piano."""
    piano = loadPreset("solo_piano")
    orch = loadPreset("full_orchestra")

    assert spr._mapInstrumentForExternal(None, 76.0, orch, partName="Flûte").id == "flute"  # type: ignore[union-attr]
    assert spr._mapInstrumentForExternal(None, 70.0, orch, partName="Violon").id == "violin"  # type: ignore[union-attr]
    assert spr._mapInstrumentForExternal(None, 68.0, orch, partName="Hautbois").id == "oboe"  # type: ignore[union-attr]
    clavecinPiano = spr._mapInstrumentForExternal(None, 68.0, piano, partName="Clavecin")
    assert clavecinPiano is not None and clavecinPiano.id == "piano_rh"
    assert spr._mapInstrumentForExternal(None, 68.0, orch, partName="Clavecin") is None


def test_fx18_4_nan_pitch_empty_nearest_gm0_and_public_api() -> None:
    """FX18.4: avgPitch=NaN safe, _nearestByMidpoint([]) safe, GM 0-based safe, public API & __all__ exposed."""
    piano = loadPreset("solo_piano")
    orch = loadPreset("full_orchestra")

    assert hasattr(spr, "mapInstrumentForExternal")
    assert hasattr(spr, "__all__") and "mapInstrumentForExternal" in spr.__all__
    assert spr._nearestByMidpoint([], 60.0) is None

    # avgPitch=NaN must NOT silently route to piano_lh or violin via NaN comparison
    assert spr.mapInstrumentForExternal(1, float("nan"), piano, staffNum=None, partName="Piano") is None
    assert spr.mapInstrumentForExternal(49, float("nan"), orch, partName="") is None

    # GM 0-based (0 == Acoustic Grand Piano in mido) handled safely
    assert spr._gmProgramFamily(0) == "keyboard"
    gm0 = spr.mapInstrumentForExternal(0, 68.0, piano, partName="Piano")
    assert gm0 is not None and gm0.id == "piano_rh"


def test_fx19_1_identical_gm_multipart_ordinal_routing() -> None:
    """FX19.1: Multi-part identical-GM preset (violin_1/violin_2, horn_1..4) routes ordinals I/II/1/2/3/4 accurately."""
    v1 = InstrumentSpec(
        id="violin_1", name="Violin I", abbreviation="Vln. I", family="strings",
        musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2,
        midiMin=55, midiMax=93,
    )
    v2 = InstrumentSpec(
        id="violin_2", name="Violin II", abbreviation="Vln. II", family="strings",
        musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2,
        midiMin=55, midiMax=93,
    )
    h1 = InstrumentSpec(
        id="horn_1", name="Horn 1", abbreviation="Hn. 1", family="brass",
        musicxmlSound="brass.french-horn", midiProgram=61, clefSign="G", clefLine=2,
        midiMin=41, midiMax=77,
    )
    h2 = InstrumentSpec(
        id="horn_2", name="Horn 2", abbreviation="Hn. 2", family="brass",
        musicxmlSound="brass.french-horn", midiProgram=61, clefSign="G", clefLine=2,
        midiMin=41, midiMax=77,
    )
    h3 = InstrumentSpec(
        id="horn_3", name="Horn 3", abbreviation="Hn. 3", family="brass",
        musicxmlSound="brass.french-horn", midiProgram=61, clefSign="G", clefLine=2,
        midiMin=41, midiMax=77,
    )
    multiPreset = InstrumentationPreset(
        name="multi_part_test",
        description="Multi-part identical GM preset",
        instruments=[v1, v2, h1, h2, h3],
    )

    assert spr.mapInstrumentForExternal(41, 72.0, multiPreset, partName="Violin I").id == "violin_1"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(41, 68.0, multiPreset, partName="Violin II").id == "violin_2"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(41, 68.0, multiPreset, partName="2nd Violin").id == "violin_2"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(61, 58.0, multiPreset, partName="Horn in F 3").id == "horn_3"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(61, 60.0, multiPreset, partName="Horn II").id == "horn_2"  # type: ignore[union-attr]


def test_fx19_2_strings_transcription_blocks_vocal_brass_percussion_allows_keyboard() -> None:
    """FX19.2: allowStringsTranscription=True rejects Vocal/Brass/Percussion even with midiProgram=None, allows Piano."""
    strings = loadPreset("chamber_strings")

    # Must REJECT Vocal, Brass, Percussion, Woodwinds (both with GM and with GM=None!)
    for gm, pitch, name in (
        (None, 64.0, "Soprano Voice"),
        (53, 64.0, "Soprano Choir"),
        (None, 68.0, "Trumpet in Bb"),
        (57, 68.0, "Trumpet in Bb"),
        (None, 48.0, "Timpani"),
        (48, 48.0, "Timpani"),
        (None, 74.0, "Flute"),
    ):
        routed = spr.mapInstrumentForExternal(
            gm, pitch, strings, partName=name, allowStringsTranscription=True,
        )
        assert routed is None, f"allowStringsTranscription leaked ({gm}, {name!r}) -> {routed}"

    # Explicit keyboard part IS still allowed to transcribe onto chamber_strings when requested
    pnoHigh = spr.mapInstrumentForExternal(1, 74.0, strings, partName="Piano", allowStringsTranscription=True)
    pnoCello = spr.mapInstrumentForExternal(None, 52.0, strings, partName="Piano", allowStringsTranscription=True)
    pnoLow = spr.mapInstrumentForExternal(None, 40.0, strings, partName="Piano", allowStringsTranscription=True)
    assert pnoHigh is not None and pnoHigh.id == "violin"
    assert pnoCello is not None and pnoCello.id == "cello"
    assert pnoLow is not None and pnoLow.id == "contrabass"

    # CorpusBuilder helper must support custom pure-string presets without hardcoded name == 'chamber_strings'
    from engine.dna.CorpusBuilder import _allowStringsCorpusTranscription

    customStrings = InstrumentationPreset(
        name="string_quartet_custom",
        description="Custom pure strings preset",
        instruments=list(strings.instruments),
    )
    assert _allowStringsCorpusTranscription(customStrings) is True
    assert _allowStringsCorpusTranscription(loadPreset("full_orchestra")) is False


def test_rf13_r4_07_non_keyboard_firewall_closes_16_leaks_on_piano_and_strings() -> None:
    """RF13 / R4-07 (CRITICAL): 0/16 leaks across percussion, organ, secondary brass, lower vocals, plucked, and synth."""
    piano = loadPreset("solo_piano")
    strings = loadPreset("chamber_strings")
    sixteenLeaks = [
        "Snare Drum", "Bass Drum", "Cymbals", "Triangle", "Tambourine", "Gong",
        "Pipe Organ", "Hammond Organ",
        "Cornet", "Flugelhorn", "Euphonium",
        "Basso", "Mezzo-Soprano", "Contralto",
        "Banjo", "Mandolin", "Synth Pad",
    ]
    for name in sixteenLeaks:
        assert spr.mapInstrumentForExternal(None, 60.0, piano, partName=name) is None, (
            f"solo_piano leaked {name!r}"
        )
        assert spr.mapInstrumentForExternal(
            None, 60.0, strings, partName=name, allowStringsTranscription=True
        ) is None, f"chamber_strings(allowStringsTranscription=True) leaked {name!r}"


def test_rf13_r4_08_piano_trio_blocks_gm_17_24_organ_accordion_harmonica() -> None:
    """RF13 / R4-08 (HIGH): Mixed piano_trio must reject GM 17..24 (Organ/Accordion/Harmonica) unless preset has one."""
    trio = _makePianoTrioPreset()
    for gm, name in (
        (17, "Drawbar Organ"),
        (20, "Church Organ"),
        (20, ""),
        (22, "Accordion"),
        (23, "Harmonica"),
        (None, "Pipe Organ"),
    ):
        routed = spr.mapInstrumentForExternal(gm, 60.0, trio, partName=name)
        assert routed is None, f"piano_trio leaked GM={gm} {name!r} -> {routed}"

    # When a preset explicitly includes an Organ (GM 20), routing still succeeds
    organSpec = InstrumentSpec(
        id="pipe_organ", name="Pipe Organ", abbreviation="Org.", family="keyboard",
        musicxmlSound="keyboard.organ", midiProgram=20, clefSign="G", clefLine=2,
        midiMin=36, midiMax=96,
    )
    withOrgan = InstrumentationPreset(
        name="trio_with_organ", description="Trio + Organ",
        instruments=[*trio.instruments, organSpec],
    )
    matched = spr.mapInstrumentForExternal(20, 60.0, withOrgan, partName="Church Organ")
    assert matched is not None and matched.id == "pipe_organ"


def test_rf13_r4_09_r4_10_piano_bass_treble_gm_harp_block_and_primary_ordinal() -> None:
    """RF13 / R4-09 & R4-10: Explicit GM 1..8 allows Bass/Treble piano staves; GM 47 Harp never maps to bowed strings; primary ordinal first."""
    piano = loadPreset("solo_piano")
    strings = loadPreset("chamber_strings")

    # R4-09a: Explicit GM 1..8 with staff labels 'Bass' / 'Treble' routes to piano_lh / piano_rh
    lh = spr.mapInstrumentForExternal(1, 48.0, piano, staffNum=None, partName="Bass")
    rh = spr.mapInstrumentForExternal(1, 72.0, piano, staffNum=None, partName="Treble")
    assert lh is not None and lh.id == "piano_lh", f"Piano GM=1 'Bass' rejected or misrouted: {lh}"
    assert rh is not None and rh.id == "piano_rh", f"Piano GM=1 'Treble' rejected or misrouted: {rh}"
    # Generic vocal 'Bass' (GM=None) and 'Electric Bass' (even with bad GM=1) remain blocked
    assert spr.mapInstrumentForExternal(None, 48.0, piano, partName="Bass") is None
    assert spr.mapInstrumentForExternal(1, 40.0, piano, partName="Electric Bass") is None

    # R4-09b: GM 47 (Orchestral Harp) must NOT fall back to bowed strings when preset has no harp
    assert spr.mapInstrumentForExternal(47, 60.0, strings, partName="Harp") is None
    assert spr.mapInstrumentForExternal(47, 60.0, strings, partName="") is None
    assert spr.mapInstrumentForExternal(47, 60.0, strings, partName="Harp", allowStringsTranscription=True) is None

    # R4-10: Primary first ordinal ignoring parenthetical notes
    assert spr._extractPartOrdinal("Violin I (divisi in 2)") == 1
    assert spr._extractPartOrdinal("Horn 1 (in F, 3 players)") == 1
    assert spr._extractPartOrdinal("Horn II (2nd desk, 4 players)") == 2
    assert spr._extractPartOrdinal("2nd Violin (div. 3)") == 2


def test_rf13_r4_11_corpus_builder_warning_and_codec(
    tmp_path: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """RF13 / R4-11 (HIGH): _packLiveDtwRenders applies codecProfile when != 'none' and logs warning with pid on failure."""
    import logging
    from pathlib import Path
    import numpy as np
    import engine.dna.CorpusBuilder as cb
    from engine.Config import CQTConfig
    from engine.Schema import CandidateNoteGraph, NoteEvent

    piano = loadPreset("solo_piano")
    liveWav = Path(tmp_path) / "late_live.wav"
    liveWav.write_bytes(b"0" * 8192)
    codecCalls: list[str] = []

    def _fakeBatch(jobs, **_kw):
        for _xp, wp in jobs:
            Path(wp).write_bytes(b"RIFF" + b"\x00" * 4096)

    def _fakeCodec(wp, codecProfile, sampleRate, ffmpegPath=None):
        codecCalls.append(str(codecProfile))
        return np.zeros(sampleRate, dtype=np.float32), sampleRate

    def _boomAlign(*_a, **_kw):
        raise RuntimeError("DTW sync boom")

    monkeypatch.setattr(cb, "runMusescoreBatch", _fakeBatch)
    monkeypatch.setattr(cb, "applyForwardCodecFile", _fakeCodec)
    monkeypatch.setattr(cb, "alignLiveAudioToScoreBarSpans", _boomAlign)

    okGraph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=2.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.0, velocity=80)],
    )
    cacheJson = Path(tmp_path) / "late_live_dtw_bars.json"
    with caplog.at_level(logging.WARNING, logger="engine.dna.CorpusBuilder"):
        cb._packLiveDtwRenders(
            [(0, "pid_boom_42", "chopin", okGraph, liveWav, cacheJson)],
            piano, None, "mf", CQTConfig(), None, None,
            codecProfile="youtube_opus128",
        )
    assert codecCalls == ["youtube_opus128"], f"Expected applyForwardCodecFile call, got {codecCalls}"
    assert any("pid_boom_42" in rec.message and "DTW sync boom" in rec.message for rec in caplog.records), (
        f"Expected warning containing pid and error, got {[r.message for r in caplog.records]}"
    )


def test_rf13_r4_12_corpus_builder_fallback_duration_stems_and_cc(tmp_path: pytest.TempPathFactory) -> None:
    """RF13 / R4-12 (MED): _prepareLiveSpecs covers fallback note duration, unique indexed stems prevent 64-char collision, CC<=12."""
    import ast
    from pathlib import Path
    import engine.dna.CorpusBuilder as cb
    from engine.Schema import CandidateNoteGraph, NoteEvent

    lateNotes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=45.0, offsetSec=47.5, velocity=80)]
    lateGraph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=50.0, notes=lateNotes,
    )
    liveWav = Path(tmp_path) / "late_live.wav"
    liveWav.write_bytes(b"0" * 8192)
    prepared, needRender = cb._prepareLiveSpecs([("late_piece", "chopin", lateGraph, liveWav)], maxBars=4)
    assert len(prepared) == 1 and len(needRender) == 1
    assert prepared[0][2].durationSec >= 47.5

    longPrefix = "chopin_001_" + "a" * 70
    s0 = cb._safeIndexedStem(0, longPrefix + "_part1")
    s1 = cb._safeIndexedStem(1, longPrefix + "_part2")
    assert s0 != s1 and len(s0) <= 64 and len(s1) <= 64 and s0.startswith("0000_") and s1.startswith("0001_")

    tree = ast.parse(Path("engine/dna/CorpusBuilder.py").read_text(encoding="utf-8"))
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            cc = 1
            for ch in ast.walk(fn):
                if isinstance(ch, (ast.If, ast.While, ast.For, ast.ExceptHandler, ast.With, ast.IfExp, ast.comprehension)):
                    cc += 1
                elif isinstance(ch, ast.BoolOp):
                    cc += len(ch.values) - 1
            assert cc <= 12, f"CorpusBuilder.{fn.name} McCabe CC={cc} > 12"


def test_rf3_02_mixed_preset_blocks_non_keyboard_default_gm_and_explicit_non_preset_gm() -> None:
    """[RF3-02] Mixed piano_trio rejects 14 non-keyboard parts with GM=0/1/2; chamber_strings rejects explicit non-preset parts with GM=41."""
    trio = _makePianoTrioPreset()
    strings = loadPreset("chamber_strings")

    nonKeyboardParts = [
        "Voice", "Soprano", "Baritone", "Singstimme", "Choir",
        "Flute", "Trumpet", "Timpani", "Snare Drum", "Guitar",
        "Saxophone", "Church Organ", "Harp", "Electric Bass",
    ]
    for idx, name in enumerate(nonKeyboardParts):
        gm = (0, 1, 2)[idx % 3]
        routed = spr.mapInstrumentForExternal(gm, 60.0, trio, partName=name)
        assert routed is None, f"piano_trio leaked non-keyboard ({name!r}, GM={gm}) -> {routed}"

    # Valid piano_trio parts still route cleanly
    assert spr.mapInstrumentForExternal(41, 72.0, trio, partName="Violin").id == "violin"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(43, 48.0, trio, partName="Cello").id == "cello"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(1, 72.0, trio, staffNum=1, partName="Piano").id == "piano_rh"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(1, 48.0, trio, staffNum=2, partName="Piano").id == "piano_lh"  # type: ignore[union-attr]

    # Explicit non-preset instruments with bogus GM=41 must NOT fall back to violin on chamber_strings
    for name in ("Voice", "Soprano", "Flute", "Timpani"):
        routed = spr.mapInstrumentForExternal(41, 72.0, strings, partName=name)
        assert routed is None, f"chamber_strings leaked ({name!r}, GM=41) -> {routed}"

