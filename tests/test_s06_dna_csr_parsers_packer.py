from __future__ import annotations

import heapq
from pathlib import Path
import time

import mido
import numpy as np

from engine.Config import DATA_DIR, loadPreset
from engine.dna.BarPacker import _buildDynamicBarWindows, packGraphToBarFootprints
from engine.dna.BarPackerFeatures import (
    computeLogNoteDensity,
    computeOnsetClusterPolyphony,
    computeRelRegisterNorm,
)
from engine.dna.CSRIndex import (
    buildCsrIndex,
    loadCsrCache,
    saveCsrCache,
    viterbiStyleTrajectory,
)
from engine.dna.DNASolver import solveSongDna
from engine.dna.ScoreParsers import (
    _mapInstrumentForExternal,
    parseExternalMidiToGraph,
    parseExternalMusicxmlToGraph,
)
from engine.dna.VEBUniverse import DNAUniverseStore
from engine.Schema import CandidateNoteGraph, NoteEvent


def _referenceDijkstra(obsCost: np.ndarray, trans: np.ndarray) -> tuple[np.ndarray, list[int], float, np.ndarray]:
    nBars, nStyles = obsCost.shape
    distFwd = np.full((nBars, nStyles), float("inf"), dtype=np.float64)
    parent = np.full((nBars, nStyles), -1, dtype=np.int32)
    pq: list[tuple[float, int, int]] = []
    for s in range(nStyles):
        c0 = float(obsCost[0, s])
        distFwd[0, s] = c0
        heapq.heappush(pq, (c0, 0, s))
    while pq:
        curD, b, s = heapq.heappop(pq)
        if curD > distFwd[b, s] + 1e-12 or b + 1 >= nBars:
            continue
        for ns in range(nStyles):
            nd = curD + float(trans[s, ns]) + float(obsCost[b + 1, ns])
            if nd < distFwd[b + 1, ns] - 1e-12:
                distFwd[b + 1, ns] = nd
                parent[b + 1, ns] = s
                heapq.heappush(pq, (nd, b + 1, ns))
    bestLast = int(np.argmin(distFwd[nBars - 1]))
    path = [0] * nBars
    cur = bestLast
    for b in range(nBars - 1, -1, -1):
        path[b] = cur
        cur = int(parent[b, cur]) if b > 0 else -1

    distBwd = np.full((nBars, nStyles), float("inf"), dtype=np.float64)
    pqB: list[tuple[float, int, int]] = []
    for s in range(nStyles):
        cE = float(obsCost[nBars - 1, s])
        distBwd[nBars - 1, s] = cE
        heapq.heappush(pqB, (cE, nBars - 1, s))
    while pqB:
        curD, b, s = heapq.heappop(pqB)
        if curD > distBwd[b, s] + 1e-12 or b - 1 < 0:
            continue
        for ps in range(nStyles):
            nd = curD + float(trans[ps, s]) + float(obsCost[b - 1, ps])
            if nd < distBwd[b - 1, ps] - 1e-12:
                distBwd[b - 1, ps] = nd
                heapq.heappush(pqB, (nd, b - 1, ps))
    return distFwd, path, float(distFwd[nBars - 1, bestLast]), distBwd


def test_s06_viterbi_exact_zero_diff_and_csr_cache_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    for nBars, nStyles in ((12, 6), (48, 24)):
        obs = rng.uniform(0.05, 4.0, size=(nBars, nStyles))
        trans = np.full((nStyles, nStyles), 0.75, dtype=np.float64)
        np.fill_diagonal(trans, 0.0)
        dFwdRef, pathRef, costRef, dBwdRef = _referenceDijkstra(obs, trans)
        dFwd, path, cost, dBwd = viterbiStyleTrajectory(obs, trans)
        assert path == pathRef
        assert abs(cost - costRef) == 0.0
        assert float(np.max(np.abs(dFwd - dFwdRef))) == 0.0
        assert float(np.max(np.abs(dBwd - dBwdRef))) == 0.0

    # Roundtrip CSR-IVF binary cache
    n = 1200
    raw48 = rng.uniform(0.0, 1.0, size=(n, 48)).astype(np.float32)
    idx = buildCsrIndex(
        digest="a" * 64,
        styleNames=["bach", "chopin", "liszt"],
        eraNames=["baroque", "romantic_lyric", "romantic_virtuoso"],
        rawVec48=raw48,
        nodeIds=np.arange(1, n + 1, dtype=np.int32),
        styleIdx=(np.arange(n) % 3).astype(np.uint16),
        mortonU24=np.arange(n, dtype=np.uint32),
        bitstringU64=np.arange(n, dtype=np.uint64),
        instFamily=np.zeros(n, dtype=np.uint8),
        measureNumber=np.ones(n, dtype=np.uint16),
        noteCount=np.full(n, 8, dtype=np.uint16),
    )
    cp = tmp_path / "test_csr.smmcsr"
    saveCsrCache(idx, cp)
    loaded = loadCsrCache(cp, "a" * 64, n)
    assert loaded is not None
    assert loaded.nNodes == n
    assert np.array_equal(loaded.uX, idx.uX)
    assert loadCsrCache(cp, "b" * 64, n) is None


def test_s06_score_parsers_b8_transpose_ks_key_clamps_and_no_range_guess(tmp_path: Path) -> None:
    orch = loadPreset("full_orchestra")
    # 1. Piano part MUST NOT pitch-range guess onto timpani/brass/winds
    assert _mapInstrumentForExternal(1, 48.0, orch, staffNum=2, partName="Piano") is None
    assert _mapInstrumentForExternal(None, 48.0, orch, staffNum=2, partName="Harpsichord") is None
    assert _mapInstrumentForExternal(72, 65.0, orch, partName="Clarinet in Bb") is not None
    assert _mapInstrumentForExternal(72, 65.0, orch, partName="Clarinet in Bb").id == "clarinet"

    # 2. MusicXML <transpose> -> concert sounding pitch + lifted BPM [20,360] & tsNum [1,32] & 15ms dur
    xmlText = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Clarinet in Bb</part-name><midi-instrument id="P1-I1"><midi-program>72</midi-program></midi-instrument></score-part>
    <score-part id="P2"><part-name>Contrabass</part-name><midi-instrument id="P2-I1"><midi-program>44</midi-program></midi-instrument></score-part>
    <score-part id="P3"><part-name>Piano</part-name><midi-instrument id="P3-I1"><midi-program>1</midi-program></midi-instrument></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <time><beats>13</beats><beat-type>16</beat-type></time>
        <transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>
      </attributes>
      <direction><sound tempo="300"/></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <transpose><diatonic>0</diatonic><chromatic>0</chromatic><octave-change>-1</octave-change></transpose>
      </attributes>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
  <part id="P3">
    <measure number="1">
      <attributes><divisions>4</divisions></attributes>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
</score-partwise>
"""
    xmlPath = tmp_path / "transposing_13_16.musicxml"
    xmlPath.write_text(xmlText, encoding="utf-8")
    gXml = parseExternalMusicxmlToGraph(xmlPath, orch, maxBars=8)
    assert gXml is not None
    assert gXml.tempoBpm == 300.0
    assert gXml.timeSigNum == 13 and gXml.timeSigDen == 16
    clNotes = [n for n in gXml.notes if n.instrumentId == "clarinet"]
    cbNotes = [n for n in gXml.notes if n.instrumentId == "contrabass"]
    # Clarinet written C5(72), D5(74) with chromatic=-2 -> sounding Bb4(70), C5(72); 1/16 @ 300BPM = 50ms >= 15ms
    assert [n.midiPitch for n in clNotes] == [70, 72]
    # Contrabass written G3(55) with octave-change=-1 -> sounding G2(43)
    assert [n.midiPitch for n in cbNotes] == [43]
    # Piano P3 was NOT mapped onto timpani or any orchestral instrument
    assert all(n.instrumentId in ("clarinet", "contrabass") for n in gXml.notes)

    # 3. MIDI Krumhansl-Schmuckler key estimation (D minor, NOT hardcoded C major) + drum ch 9 skip + 18ms note
    piano = loadPreset("solo_piano")
    midPath = tmp_path / "d_minor_fast.mid"
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(300), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=13, denominator=16, time=0))
    tr.append(mido.Message("program_change", channel=0, program=0, time=0))
    # D minor motif (D, F, A, Bb, C#, D) + drum channel 9 hit
    for p in (50, 62, 65, 69, 70, 69, 65, 61, 62, 50, 57, 62):
        tr.append(mido.Message("note_on", channel=0, note=p, velocity=90, time=0))
        tr.append(mido.Message("note_off", channel=0, note=p, velocity=0, time=240))
    # Ultra-fast 18ms note (at 300 BPM, 1 beat = 200ms -> 48 ticks = 20ms >= 15ms)
    tr.append(mido.Message("note_on", channel=0, note=74, velocity=90, time=0))
    tr.append(mido.Message("note_off", channel=0, note=74, velocity=0, time=48))
    # Drum channel 9 note (must be skipped!)
    tr.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=0))
    tr.append(mido.Message("note_off", channel=9, note=36, velocity=0, time=240))
    mid.save(str(midPath))

    gMid = parseExternalMidiToGraph(midPath, piano, maxBars=8)
    assert gMid is not None
    assert gMid.tempoBpm == 300.0
    assert gMid.timeSigNum == 13 and gMid.timeSigDen == 16
    assert gMid.keyMode == "minor" and gMid.keyFifths == -1  # D minor!
    assert any(n.midiPitch == 74 for n in gMid.notes)
    assert not any(n.midiPitch == 36 for n in gMid.notes)


def test_s06_bar_packer_fractional_meter_log_density_polyphony_relreg_and_zero_audio_leak() -> None:
    piano = loadPreset("solo_piano")
    # 1. Fractional downbeats: 7/8 (3.5 beats/bar) & 13/16 (3.25 beats/bar) with 0.000s drift
    bts = [i * 0.5 for i in range(20)]  # 120 BPM quarter-beat grid
    g78 = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=7, timeSigDen=8, durationSec=7.0, beatTimesSec=bts)
    w78 = _buildDynamicBarWindows(g78, beatsPerBar=3.5, secPerBeat=0.5, totalSec=7.0)
    assert abs(w78[0][2] - 1.75) < 1e-6 and abs(w78[1][2] - 3.50) < 1e-6 and abs(w78[2][2] - 5.25) < 1e-6

    g1316 = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=13, timeSigDen=16, durationSec=6.5, beatTimesSec=bts)
    w1316 = _buildDynamicBarWindows(g1316, beatsPerBar=3.25, secPerBeat=0.5, totalSec=6.5)
    assert abs(w1316[0][2] - 1.625) < 1e-6 and abs(w1316[1][2] - 3.250) < 1e-6

    # 2. Log-scaled note density strictly distinguishes 4 vs 8 vs 12 notes/beat
    d4 = computeLogNoteDensity(16, 4.0)
    d8 = computeLogNoteDensity(32, 4.0)
    d12 = computeLogNoteDensity(48, 4.0)
    assert 0.5 < d4 < d8 < d12 <= 1.0

    # 3. True onset-cluster polyphony detects Bill Evans 4-note voice=1 chords
    chords = [
        NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t, offsetSec=t + 0.9, voice=1)
        for t in (0.0, 1.0)
        for p in (60, 64, 67, 71)
    ]
    assert computeOnsetClusterPolyphony(chords) == 1.0

    # 4. relRegisterNorm + zero Basis3 audio leak + planarVector48().shape == (48,)
    gChord = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=2.0, notes=chords)
    sr = 44100
    tArr = np.arange(sr * 2, dtype=np.float32) / float(sr)
    synthAudio = (0.3 * np.sin(2.0 * np.pi * 440.0 * tArr) + 0.2 * np.sin(2.0 * np.pi * 1320.0 * tArr)).astype(np.float32)
    nNoAud = packGraphToBarFootprints(gChord, piano, audio=None, sampleRate=sr)[0]
    nWithAud = packGraphToBarFootprints(gChord, piano, audio=synthAudio, sampleRate=sr)[0]
    assert nNoAud.planarVector48().shape == (48,)
    assert nNoAud.basis3.toArray().tolist() == nWithAud.basis3.toArray().tolist()
    assert nNoAud.bitstringU64 == nWithAud.bitstringU64
    rhSpec = next(i for i in piano.instruments if i.id == "piano_rh")
    assert abs(nNoAud.relRegisterNorm - round(computeRelRegisterNorm([n.midiPitch for n in chords], rhSpec), 4)) < 1e-4


def test_s06_polluted_orchestra_db_deleted_and_yuja_not_mahler() -> None:
    assert not (DATA_DIR / "dna_universe_orchestra.smmdna").exists()

    # Check <45ms loadHotIndex on scaled v1 DBs
    for dbName in ("dna_universe.smmdna", "dna_universe_piano.smmdna"):
        db = DATA_DIR / dbName
        if not db.exists():
            continue
        store = DNAUniverseStore(db)
        store.loadHotIndex()  # ensure CSR cache warmed on D:\
        fresh = DNAUniverseStore(db)
        t0 = time.perf_counter()
        n = fresh.loadHotIndex()
        ms = (time.perf_counter() - t0) * 1000.0
        assert n > 0 and ms < 45.0, f"{dbName} loadHotIndex={ms:.2f}ms >= 45ms"

    # Yuja Wang Bumblebee MIDI must NOT misclassify to mahler
    pianoDb = DATA_DIR / "dna_universe_piano.smmdna"
    yujaMid = DATA_DIR / "blind_benchmarks" / "hidden_eval_external" / "cziffra_bumblebee_v1.mid"
    if pianoDb.exists() and yujaMid.exists():
        piano = loadPreset("solo_piano")
        gMid = parseExternalMidiToGraph(yujaMid, piano, maxBars=48)
        assert gMid is not None
        assert gMid.keyMode == "minor" and gMid.keyFifths == -1
        dna = solveSongDna(gMid, piano, DNAUniverseStore(pianoDb), audio=None, pieceId="yuja_s06")
        assert dna.dominantStyle != "mahler", f"Yuja misclassified to mahler: {dna.composerAffinity}"
        assert dna.dominantStyle in ("liszt", "chopin"), f"Unexpected Yuja style: {dna.dominantStyle} ({dna.composerAffinity})"
