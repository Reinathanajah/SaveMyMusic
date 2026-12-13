from __future__ import annotations

import json
import math
from pathlib import Path

import mido
import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig, NMFConfig, RopeTreeConfig, loadPreset
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.RopeCoordinator import (
    chooseAdaptiveDepth,
    partitionGraphIntoRopeTree,
    runAdaptiveRefinementLoop,
)
from engine.ropetree.RopeTree import RopeTree
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, RopeSlice
from tests.conftest import SR, synthesizeHarmonicTone


def test_rope_tree_ologn_lookup_update_and_dirty_queue(duet_preset: InstrumentationPreset) -> None:
    nSlices = 64
    slices = [
        RopeSlice(
            sliceIndex=i,
            startMeasure=i * 2 + 1,
            endMeasure=i * 2 + 2,
            startSec=i * 4.0,
            endSec=(i + 1) * 4.0,
            cqtResidual=0.10,
            dirty=False,
        )
        for i in range(nSlices)
    ]
    tree = RopeTree.fromSlices(slices, duet_preset)
    assert len(tree) == nSlices
    assert tree.height <= int(math.ceil(math.log2(nSlices))) + 1  # 7 for N=64
    assert tree.dirtyCount == 0

    # O(log N) lookup by time and by index
    found, hops = tree.findSliceAtTime(181.5)  # slice 45 (180..184s)
    assert found is not None and found.sliceIndex == 45
    assert hops <= tree.height

    indexed, idxHops = tree.getSlice(51)
    assert indexed.sliceIndex == 51
    assert idxHops <= tree.height

    # Mark 3 slices dirty with distinct residuals -> O(log N) propagation & priority ordering
    tree.updateSlice(12, cqtResidual=0.45, dirty=True)
    tree.updateSlice(45, cqtResidual=0.82, dirty=True)
    tree.updateSlice(59, cqtResidual=0.61, dirty=True)
    assert tree.dirtyCount == 3

    dirty = tree.getDirtySlicesPrioritized()
    assert [s.sliceIndex for s in dirty] == [45, 59, 12]

    # Mark highest slice clean -> pruned immediately
    tree.updateSlice(45, cqtResidual=0.18, dirty=False)
    assert tree.dirtyCount == 2
    assert [s.sliceIndex for s in tree.getDirtySlicesPrioritized()] == [59, 12]


def test_adaptive_expand_tutti_and_contract_solo() -> None:
    chamber = loadPreset("chamber_strings")  # 4 instruments: violin, viola, cello, contrabass
    # 4 bars at 120 BPM (4/4 -> 2.0 s/bar -> 2 bars per slice = 4.0 s/slice)
    # Slice 0 (0..4s): solo Violin only -> low tutti density -> contracted depth 1
    # Slice 1 (4..8s): all 4 instruments dense chordal tutti -> high density -> expanded depth 3
    soloAudio = synthesizeHarmonicTone(72, durationSec=4.0, sr=SR, amplitude=0.18, harmonics=(1.0, 0.25))
    tuttiAudio = (
        synthesizeHarmonicTone(79, durationSec=4.0, sr=SR, amplitude=0.15, harmonics=(1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2))
        + synthesizeHarmonicTone(67, durationSec=4.0, sr=SR, amplitude=0.15, harmonics=(1.0, 0.7, 0.5, 0.4, 0.3))
        + synthesizeHarmonicTone(55, durationSec=4.0, sr=SR, amplitude=0.15, harmonics=(1.0, 0.7, 0.5, 0.4, 0.3))
        + synthesizeHarmonicTone(43, durationSec=4.0, sr=SR, amplitude=0.15, harmonics=(1.0, 0.7, 0.5, 0.4, 0.3))
    )
    audio = np.concatenate([soloAudio, tuttiAudio])

    notes = [
        # Slice 0: solo Violin
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=3.8),
        # Slice 1: dense 4-instrument tutti (double-stop Violin + Viola + Cello + Contrabass)
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=4.0, offsetSec=7.8, voice=1),
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=4.0, offsetSec=7.8, voice=2),
        NoteEvent(instrumentId="viola", midiPitch=67, onsetSec=4.0, offsetSec=7.8),
        NoteEvent(instrumentId="cello", midiPitch=55, onsetSec=4.0, offsetSec=7.8),
        NoteEvent(instrumentId="contrabass", midiPitch=43, onsetSec=4.0, offsetSec=7.8),
    ]
    graph = CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=8.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        notes=notes,
    )
    ropeCfg = RopeTreeConfig(barsPerSlice=2, soloDensityThreshold=0.35, tuttiDensityThreshold=0.65)
    tree = partitionGraphIntoRopeTree(graph, audio, SR, chamber, ropeCfg)
    assert len(tree) == 2

    sSolo, _ = tree.getSlice(0)
    sTutti, _ = tree.getSlice(1)
    assert sSolo.tuttiDensity < sTutti.tuttiDensity
    assert sSolo.depthLevel == 1
    assert sTutti.depthLevel == 3


def test_orchestration_prior_fit_sqlite_and_cli(
    tmp_path: Path, duet_preset: InstrumentationPreset, capsys
) -> None:
    scoresDir = tmp_path / "reference_scores"
    scoresDir.mkdir()

    # 1. Create a real reference MIDI file with stepwise melody + consonant 3rd/5th/octave harmony
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.Message("program_change", program=40, channel=0, time=0))  # Violin
    tr.append(mido.Message("program_change", program=42, channel=1, time=0))  # Cello
    for vP, cP in [(72, 48), (74, 50), (76, 52), (77, 53), (79, 55)]:
        tr.append(mido.Message("note_on", note=vP, velocity=80, channel=0, time=0))
        tr.append(mido.Message("note_on", note=cP, velocity=80, channel=1, time=0))
        tr.append(mido.Message("note_off", note=vP, velocity=0, channel=0, time=480))
        tr.append(mido.Message("note_off", note=cP, velocity=0, channel=1, time=0))
    mid.save(str(scoresDir / "chorale.mid"))

    # 2. Create a real reference MusicXML score
    refGraph = CandidateNoteGraph(
        presetName=duet_preset.name,
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=0.0, offsetSec=1.0),
            NoteEvent(instrumentId="violin", midiPitch=77, onsetSec=1.0, offsetSec=2.0),
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=2.0, offsetSec=3.0),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=2.0),
            NoteEvent(instrumentId="cello", midiPitch=55, onsetSec=2.0, offsetSec=3.0),
        ],
    )
    writeMusicxmlScore(refGraph, duet_preset, scoresDir / "duet_ref.musicxml")

    presetJson = tmp_path / "duet.json"
    presetJson.write_text(duet_preset.model_dump_json(indent=2), encoding="utf-8")
    dbPath = tmp_path / "prior.sqlite"

    # Run via CLI `train-prior`
    from engine.CLI import main

    rc = main(
        [
            "train-prior",
            "--preset",
            str(presetJson),
            "--scores-dir",
            str(scoresDir),
            "--db",
            str(dbPath),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scores_parsed"] == 2

    loaded = OrchestrationPrior.loadFromSqlite(dbPath, duet_preset.name)
    assert loaded.scoresParsed == 2

    idiomatic = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=0.5),
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=0.5),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.5, offsetSec=1.0),
        NoteEvent(instrumentId="cello", midiPitch=50, onsetSec=0.5, offsetSec=1.0),
    ]
    chaotic = [
        NoteEvent(instrumentId="violin", midiPitch=73, onsetSec=0.0, offsetSec=0.5),
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=0.5),  # m2 clash
        NoteEvent(instrumentId="violin", midiPitch=85, onsetSec=0.5, offsetSec=1.0),  # wide leap
        NoteEvent(instrumentId="cello", midiPitch=60, onsetSec=0.5, offsetSec=1.0),  # +12 jump + m2
    ]
    assert loaded.scoreNotes(idiomatic) > loaded.scoreNotes(chaotic)


def test_adaptive_refinement_loop_skips_clean_and_converges(
    calibrated_duet_store: tuple[DeTailStore, Path],
    duet_preset: InstrumentationPreset,
) -> None:
    store, _ = calibrated_duet_store
    audio = synthesizeHarmonicTone(72, durationSec=8.0, sr=SR, amplitude=0.2)
    slices = [
        RopeSlice(
            sliceIndex=0,
            startMeasure=1,
            endMeasure=2,
            startSec=0.0,
            endSec=4.0,
            depthLevel=1,
            dirty=True,
            notes=[NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=3.5)],
        ),
        RopeSlice(
            sliceIndex=1,
            startMeasure=3,
            endMeasure=4,
            startSec=4.0,
            endSec=8.0,
            depthLevel=1,
            dirty=True,
            notes=[NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=4.0, offsetSec=7.5)],
        ),
    ]
    tree = RopeTree.fromSlices(slices, duet_preset)
    evalCalls: list[list[int]] = []

    def fakeEval(dirtySlices: list[RopeSlice]) -> dict[int, float]:
        evalCalls.append([s.sliceIndex for s in dirtySlices])
        out: dict[int, float] = {}
        for s in dirtySlices:
            # Slice 0 passes immediately (clean on iter 1); Slice 1 starts high then drops on iter 2
            if s.sliceIndex == 0:
                out[0] = 0.14
            else:
                out[1] = 0.55 if len(evalCalls) == 1 else 0.18
        return out

    ropeCfg = RopeTreeConfig(maxLoopIterations=4, residualDirtyThreshold=0.30)
    updatedTree, iters, history = runAdaptiveRefinementLoop(
        tree=tree,
        fullAudio=audio,
        sampleRate=SR,
        preset=duet_preset,
        store=store,
        prior=OrchestrationPrior(presetName=duet_preset.name),
        cqtCfg=CQTConfig(),
        nmfCfg=NMFConfig(),
        ropeCfg=ropeCfg,
        residualEvalFn=fakeEval,
    )
    assert iters == 2
    # Clean slice 0 must NOT be re-evaluated on iteration 2
    assert evalCalls[0] == [0, 1]
    assert evalCalls[1] == [1]
    assert updatedTree.dirtyCount == 0
    assert history[-1] < history[0]
    s1, _ = updatedTree.getSlice(1)
    assert s1.depthLevel >= 2
