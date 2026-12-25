"""FX162 unit tests for engine/dna/Benchmark.py (Audit #118 F-02, F-04..F-08, H-01) — 0 real MS4/ffmpeg."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import engine.dna.Benchmark as bm
from engine.Config import CQTConfig, loadPreset
from engine.dna.DNASolver import SongDNAProfile
from engine.Schema import CandidateNoteGraph


def test_fx162_1_no_keytonic_long_durations_and_non_strings_presets() -> None:
    """[FX162.1] 0 keyTonic=, all 3 benchmark pieces >= 16.0s, sorted notes, & work on solo_piano + chamber_strings."""
    srcText = Path("engine/dna/Benchmark.py").read_text(encoding="utf-8")
    assert "keyTonic=" not in srcText, "Fictional keyTonic= field still present in Benchmark.py!"
    assert "_runOvercorrectionAbProbe" not in srcText and "enableLiveByok" not in srcText and "engine.refiner" not in srcText

    for presetName in ("chamber_strings", "solo_piano"):
        preset = loadPreset(presetName)
        validInsts = {spec.id: (spec.midiMin, spec.midiMax) for spec in preset.instruments}
        pieces = bm.buildUnseenBenchmarkPieces(presetName)
        assert len(pieces) == 3
        for caseName, expectedStyles, graph in pieces:
            assert isinstance(graph, CandidateNoteGraph)
            assert expectedStyles
            assert graph.durationSec >= 16.0, f"{caseName} ({presetName}) too short ({graph.durationSec:.2f}s < 16.0s)!"
            assert len(graph.notes) >= 32, f"{caseName} ({presetName}) produced too few notes ({len(graph.notes)})!"
            # Every note must belong to the active preset and lie within its playable MIDI range
            for n in graph.notes:
                assert n.instrumentId in validInsts, f"{caseName} ({presetName}) hardcoded foreign instrument {n.instrumentId!r}!"
                lo, hi = validInsts[n.instrumentId]
                assert lo <= n.midiPitch <= hi, f"{caseName} ({presetName}) note {n.midiPitch} OOB [{lo}, {hi}] for {n.instrumentId}"
                if n.articulation == "appoggiatura":
                    assert (n.offsetSec - n.onsetSec) <= 0.085, f"Overlong appoggiatura {n.offsetSec - n.onsetSec:.3f}s"
            # Chronologically sorted notes & populated notesPerInstrument
            onsets = [n.onsetSec for n in graph.notes]
            assert onsets == sorted(onsets), f"{caseName} notes not sorted chronologically!"
            assert sum(graph.notesPerInstrument.values()) == len(graph.notes)


def test_fx162_2_xmlns_expressions_codec_basis3_parity_and_f1_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX162.2] _countMusicxmlExpressions handles xmlns & excludes tempo/pedal; codec/Basis-3 parity + note F1 metrics."""
    # (a) Tempo & pedal <words> must NOT be counted as expressive markings
    xmlTempo = tmp_path / "tempo_only.musicxml"
    xmlTempo.write_text(
        "<score-partwise><part id='P1'><measure number='1'>"
        "<direction><direction-type><words>Allegro</words></direction-type></direction>"
        "<direction><direction-type><words>rit.</words></direction-type></direction>"
        "<direction><direction-type><words>una corda</words></direction-type></direction>"
        "<direction><direction-type><words>tre corde</words></direction-type></direction>"
        "<direction><direction-type><words>a tempo</words></direction-type></direction>"
        "</measure></part></score-partwise>",
        encoding="utf-8",
    )
    assert bm._countMusicxmlExpressions(xmlTempo) == 0, (
        f"Tempo/pedal words falsely counted as expressions: {bm._countMusicxmlExpressions(xmlTempo)}"
    )

    # (b) Namespaced MusicXML with 2 real expressions + 1 tempo word -> must return 2 (NOT 0!)
    xmlNs = tmp_path / "namespaced.musicxml"
    xmlNs.write_text(
        "<score-partwise xmlns='http://www.musicxml.org/ns/score-partwise'>"
        "<part id='P1'><measure number='1'>"
        "<direction><direction-type><words>espressivo</words></direction-type></direction>"
        "<direction><direction-type><words>cantabile</words></direction-type></direction>"
        "<direction><direction-type><words>Allegro ma non troppo</words></direction-type></direction>"
        "</measure></part></score-partwise>",
        encoding="utf-8",
    )
    assert bm._countMusicxmlExpressions(xmlNs) == 2, (
        f"Namespaced MusicXML expression count wrong: {bm._countMusicxmlExpressions(xmlNs)}"
    )

    # (c) _evaluateBenchmarkCase: codec parity + calibrationStore Basis-3 parity + Note F1 metrics (0 real MS4/ffmpeg!)
    preset = loadPreset("solo_piano")
    gtGraph = bm.buildUnseenBenchmarkPieces("solo_piano")[0][2]
    wavGt = tmp_path / "gt.wav"
    wavGt.write_bytes(b"RIFF" + b"\x00" * 4096)
    calDb = tmp_path / "cal.sqlite"
    calDb.write_bytes(b"SQLite format 3\x00" + b"\x00" * 100)

    xmlNo = tmp_path / "no_dna.musicxml"
    xmlWith = tmp_path / "with_dna.musicxml"
    xmlNo.write_text(xmlTempo.read_text(encoding="utf-8"), encoding="utf-8")
    xmlWith.write_text(xmlNs.read_text(encoding="utf-8"), encoding="utf-8")
    msczNo = tmp_path / "no_dna.mscz"
    msczWith = tmp_path / "with_dna.mscz"
    msczNo.write_bytes(b"PK\x03\x04" + b"\x00" * 512)
    msczWith.write_bytes(b"PK\x03\x04" + b"\x00" * 512)

    solveCalls: list[dict] = []
    cqtCalls: list[dict] = []

    monkeypatch.setattr(bm, "_encodeOpus128k", lambda w, out, *_a: out.write_bytes(b"WEBM" + b"\x00" * 2048))
    monkeypatch.setattr(bm, "decodeAudio", lambda *_a, **_kw: (np.ones(44100, dtype=np.float32) * 0.2, 44100))

    class _FakeDeTailStore:
        def __init__(self, path):
            self.path = path

    monkeypatch.setattr(bm, "DeTailStore", _FakeDeTailStore)

    def _fakeSolveSongDna(**kw):
        solveCalls.append(kw)
        return SongDNAProfile(pieceId=kw["pieceId"], dominantStyle="bach", chromaticTolerance=0.22)

    monkeypatch.setattr(bm, "solveSongDna", _fakeSolveSongDna)

    def _fakeMs4(jobs, **_kw):
        for _inP, outP in jobs:
            Path(outP).write_bytes(b"RIFF" + b"\x00" * 1_000_000)

    monkeypatch.setattr(bm, "runMusescoreBatch", _fakeMs4)

    def _fakeCqtRes(obs, syn, cfg, **kw):
        cqtCalls.append(kw)
        return 0.15

    monkeypatch.setattr(bm, "computeGainInvariantCqtResidual", _fakeCqtRes)
    monkeypatch.setattr(bm, "parseExternalMusicxmlToGraph", lambda xmlP, *_a, **_kw: gtGraph if "with_dna" in str(xmlP) else gtGraph.model_copy(update={"notes": gtGraph.notes[: len(gtGraph.notes) // 2]}))

    def _fakeRecovery(**kw):
        isWith = bool(kw["cfg"].dna.enableDnaBridge)
        return SimpleNamespace(
            noteCount=len(gtGraph.notes) if isWith else len(gtGraph.notes) // 2,
            musicxmlPath=xmlWith if isWith else xmlNo,
            msczPath=msczWith if isWith else msczNo,
            dnaDominantStyle="bach" if isWith else None,
            dnaHex="0000000000001234" if isWith else None,
            dnaNormBefore=0.30 if isWith else None,
            dnaNormAfter=0.20 if isWith else None,
        )

    row = bm._evaluateBenchmarkCase(
        caseName="unseen_baroque_bach",
        expectedStyles=["bach"],
        gtGraph=gtGraph,
        wavP=wavGt,
        root=tmp_path,
        preset=preset,
        universe=SimpleNamespace(),  # type: ignore[arg-type]
        universeDbPath=tmp_path / "u.smmdna",
        calibrationDbPath=calDb,
        musescorePath=None,
        ffmpegPath=None,
        cqtCfg=CQTConfig(),
        runRecoveryStage2=_fakeRecovery,
    )
    # Basis-3 parity: solveSongDna MUST receive calibrationStore when calibrationDbPath exists!
    assert len(solveCalls) == 1 and solveCalls[0].get("calibrationStore") is not None, (
        f"gtDna solveSongDna omitted calibrationStore: {solveCalls}"
    )
    # Codec parity: BOTH cqtResNo and cqtResWith MUST evaluate with codecProfile='youtube_opus128' & applyForwardCodec=True!
    assert len(cqtCalls) == 2 and all(c.get("codecProfile") == "youtube_opus128" and c.get("applyForwardCodec") is True for c in cqtCalls), (
        f"CQT residual calls lacked codec parity: {cqtCalls}"
    )
    # Note F1 metrics populated on StyleBenchmarkRow & report round-trips JSON cleanly
    assert row.withDnaNoteF1 >= 0.95 and row.noDnaNoteF1 < row.withDnaNoteF1
    assert row.noDnaExpressions == 0 and row.withDnaExpressions == 2
    fakeManifest = SimpleNamespace(sha256Digest="a" * 64, totalNodes=100, codecProfile="youtube_opus128")
    report = bm._aggregateBenchmarkReport(tmp_path / "u.smmdna", fakeManifest, [row], 1.5)  # type: ignore[arg-type]
    assert report.meanNoteF1WithDna == pytest.approx(row.withDnaNoteF1, abs=1e-4)
    reloaded = bm.Stage3ppBenchmarkReport.model_validate_json(report.model_dump_json())
    assert reloaded.meanNoteF1WithDna == report.meanNoteF1WithDna


def test_rf2b4_34_map_voice_slots_prioritizes_treble_clef_on_solo_piano() -> None:
    """[RF2B4-34|HIGH] _mapVoiceSlots must place piano_rh (G clef) on upper voices (S/A) and piano_lh (F clef) on lower (T/B)."""
    slots = bm._mapVoiceSlots("solo_piano")
    ids = [s[0] for s in slots]
    assert ids == ["piano_rh", "piano_rh", "piano_lh", "piano_lh"], f"solo_piano hands inverted: {ids}"

