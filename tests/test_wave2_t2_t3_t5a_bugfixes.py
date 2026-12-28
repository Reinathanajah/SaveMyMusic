"""Wave 2 (T2 + T3 + T5a) bug-bounty verification suite covering all 16 verified tickets."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

import engine.CLI as cliMod
from engine.Config import EngineConfig, loadPreset
from engine.coupled.TranskunCacheBridge import _mergePitchedSegmentEvent
from engine.dna.BarPacker import estimateBarTripletRatioFromNotes
from engine.dna.BarPackerFeatures import computeOnsetClusterPolyphony
from engine.dna.CSRIndex import buildCsrIndex, selectActiveStyleShelves
from engine.dna.CSRIndexIO import weightsFromActiveMask
from engine.dna.DNASolver import _computeBarSoftAlpha
from engine.dna.ScoreParsers import parseExternalMusicxmlToGraph
from engine.neural.transkun.Data import Note
from engine.neural.transkun.LayersTransformer import Backbone
from engine.Schema import NoteEvent
from engine.spectral.NeuralPiano import RawPianoNote
from engine.spectral.PianoHandSplitter import (
    _heldSpanConflict,
    _pruneBeam,
    _updateHeldSpan,
    splitPianoHandsDp,
)
from engine.spectral.TranskunAdapter import (
    attachDownConvSkip,
    attachTranskunTrainableAdapter,
)
from engine.structure.BarGridSSOT import buildCanonicalBarWindows
from scripts.train_piano_hand_tcn import parseDualStaffMusicxml
from scripts.train_transkun_adapter import (
    _computeStepLr,
    _extractClipNotes,
    _readAudioSliceFast,
    _setAdapterTrainModes,
    augmentPianoAudioAndNotes,
)


def test_t2_b1_b2_b5_csr_active_weight_sums_ivf_starvation_and_basis1_switchbar() -> None:
    """[T2-B1, T2-B2, T2-B5] activeW sums match masked dims; IVF+allowedStyles never starves; Switchbar routes on Basis-1."""
    baseW = np.ones(48, dtype=np.float32)
    halfMask = sum(1 << j for j in range(0, 48, 2))
    activeW, _, wSums = weightsFromActiveMask(halfMask, baseW)
    assert math.isclose(wSums[0], float(np.sum(activeW[0:20])), abs_tol=1e-5)
    assert math.isclose(wSums[1], float(np.sum(activeW[20:32])), abs_tol=1e-5)
    assert math.isclose(wSums[2], float(np.sum(activeW[32:48])), abs_tol=1e-5)
    assert wSums[0] < float(np.sum(baseW[0:20]))

    rng = np.random.default_rng(42)
    nPerStyle = 2500
    nTotal = 2 * nPerStyle
    rawVec = np.zeros((nTotal, 48), dtype=np.float32)
    rawVec[:nPerStyle, :20] = 0.20 + 0.02 * rng.standard_normal((nPerStyle, 20))
    rawVec[nPerStyle:, :20] = 0.80 + 0.02 * rng.standard_normal((nPerStyle, 20))
    rawVec[:nPerStyle, 20:32] = 0.90
    rawVec[nPerStyle:, 20:32] = 0.10
    styleIdx = np.array([0] * nPerStyle + [1] * nPerStyle, dtype=np.uint16)
    idx = buildCsrIndex(
        digest="a" * 32,
        styleNames=["baroque", "jazz"],
        eraNames=["baroque", "jazz"],
        rawVec48=rawVec,
        nodeIds=np.arange(nTotal, dtype=np.int32),
        styleIdx=styleIdx,
        mortonU24=np.zeros(nTotal, dtype=np.uint32),
        bitstringU64=np.zeros(nTotal, dtype=np.uint64),
        instFamily=np.full(nTotal, 4, dtype=np.uint8),
        measureNumber=np.ones(nTotal, dtype=np.uint16),
        noteCount=np.full(nTotal, 8, dtype=np.uint16),
    )
    qJazzB1WithBaroqueB2 = np.zeros((4, 48), dtype=np.float32)
    qJazzB1WithBaroqueB2[:, :20] = 0.80
    qJazzB1WithBaroqueB2[:, 20:32] = 0.90
    shelves = selectActiveStyleShelves(idx, qJazzB1WithBaroqueB2)
    assert shelves == {"jazz"}, f"Basis-2 noise hijacked Switchbar away from Basis-1 jazz shelf: {shelves}"

    perIdiom, top1Idx, _, _ = idx.queryBatchPerIdiom(
        qJazzB1WithBaroqueB2, np.zeros(4, dtype=np.uint64), topK=16, nprobe=2, allowedStyles={"baroque"},
    )
    assert np.all(top1Idx >= 0) and np.all(idx.styleIdx[top1Idx] == 0)
    assert float(np.sum(perIdiom[:, 0])) > 0.0 and float(np.sum(perIdiom[:, 1])) == 0.0


def test_t2_b3_single_style_switchbar_cannot_bypass_ood_gate() -> None:
    """[T2-B3] Restricting to 1 style from a multi-style universe MUST NOT grant free gammaCons=1.0 on OOD audio."""
    _, gammaOod, alphaOod = _computeBarSoftAlpha(
        dIntB1=0.28, rawKde={"baroque": 1.0}, availableStyles=["baroque"],
        timeSigNum=4, totalNodes=4000, restrictedSingleStyle=True,
    )
    assert gammaOod < 0.05 and alphaOod < 0.05, f"OOD bypass on 1-style switchbar: gamma={gammaOod}, alpha={alphaOod}"
    _, gammaIn, alphaIn = _computeBarSoftAlpha(
        dIntB1=0.08, rawKde={"baroque": 1.0}, availableStyles=["baroque"],
        timeSigNum=4, totalNodes=4000, restrictedSingleStyle=True,
    )
    assert gammaIn >= 0.95 and alphaIn >= 0.95, f"In-distribution 1-style match wrongly suppressed: gamma={gammaIn}, alpha={alphaIn}"


def test_t2_b4_barpacker_6_8_triplet32_sequential_voice_and_multitempo_tail(tmp_path: Path) -> None:
    """[T2-B4] 6/8 corpus dotted-quarter beats, 32nd-triplet ratio, sequential multi-voice polyphony=0, & trailing bar dur."""
    notes32 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + (k % 6), onsetSec=k * (0.5 / 12.0), offsetSec=(k + 1) * (0.5 / 12.0), velocity=80)
        for k in range(12)
    ]
    assert estimateBarTripletRatioFromNotes(notes32, secPerBeat=0.5) >= 0.90, "32nd-triplet (1/12 beat) dropped by <0.10 cutoff"

    seqVoice = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.45, velocity=80, voice=1),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.50, offsetSec=0.95, velocity=80, voice=2),
    ]
    assert computeOnsetClusterPolyphony(seqVoice) == 0.0, "Non-overlapping sequential voices falsely scored polyphonic!"

    xml68 = tmp_path / "m68.musicxml"
    xml68.write_text(
        "<score-partwise version='4.0'><part-list><score-part id='P1'><part-name>Piano</part-name></score-part></part-list>"
        "<part id='P1'><measure number='1'><attributes><divisions>2</divisions><time><beats>6</beats><beat-type>8</beat-type></time></attributes>"
        "<direction><sound tempo='120'/></direction>"
        + "".join("<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>" for _ in range(6))
        + "</measure></part></score-partwise>",
        encoding="utf-8",
    )
    g68 = parseExternalMusicxmlToGraph(xml68, loadPreset("solo_piano"))
    assert g68 is not None and len(g68.beatTimesSec) == 2, f"6/8 corpus emitted {len(g68.beatTimesSec) if g68 else None} beats instead of 2 dotted-quarters"

    slowBars = [k * 1.0 for k in range(20)]
    fastBars = [20.0 + k * 0.4 for k in range(20)]
    bts = slowBars + fastBars
    wins = buildCanonicalBarWindows(bts, list(range(0, len(bts), 4)), 4, 4, 120.0, bts[-1] + 2.0)
    lastDur = wins[-1].endSec - wins[-1].startSec
    assert lastDur <= 1.80, f"Final fast-regime bar inflated to slow-regime global median ({lastDur:.2f}s)"


def test_t2_b6_and_t5a_b6_cli_wires_dna_styles_and_transkun_adapter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """[T2-B6 + T5a-B6] CLI parses --dna-styles and --transkun-adapter into EngineConfig."""
    captured: list[EngineConfig] = []

    def _fakeStage2(**kwargs: object) -> SimpleNamespace:
        captured.append(kwargs["cfg"])  # type: ignore[arg-type]
        return SimpleNamespace(model_dump_json=lambda indent=2: json.dumps({"ok": True}))

    monkeypatch.setattr(cliMod, "runRecoveryStage2", _fakeStage2)
    adapterP = tmp_path / "t5.safetensors"
    assert cliMod.main(["recover", str(tmp_path / "a.wav"), "--dna-styles", "baroque, romantic", "--transkun-adapter", str(adapterP)]) == 0
    _ = capsys.readouterr()
    assert captured[0].dna.allowedStyles == ["baroque", "romantic"]
    assert captured[0].transkunAdapterPath == adapterP


def test_t3_b1_b2_b3_b4_expiring_held_notes_pedal_gating_beam_and_tied_tcn_parser(tmp_path: Path) -> None:
    """[T3-B1..B4] Per-note held expiration, sustain pedal gating, held-bucket beam pruning, and tied-note extension."""
    h1 = _updateHeldSpan([36], [1.00], (), tNow=0.0)
    h2 = _updateHeldSpan([60], [2.00], h1, tNow=0.50)
    assert _heldSpanConflict([67], h2, tNow=1.20) <= 2.0, "Expired pitch 36 stayed immortal via maxOff=2.0!"

    rawPed = [
        RawPianoNote(midiPitch=33, onsetSec=0.00, offsetSec=1.80, velocity=90),
        RawPianoNote(midiPitch=76, onsetSec=0.00, offsetSec=0.40, velocity=88),
        RawPianoNote(midiPitch=52, onsetSec=0.10, offsetSec=1.80, velocity=85),
        RawPianoNote(midiPitch=79, onsetSec=0.10, offsetSec=0.40, velocity=88),
        RawPianoNote(midiPitch=55, onsetSec=0.20, offsetSec=1.80, velocity=85),
        RawPianoNote(midiPitch=81, onsetSec=0.20, offsetSec=0.40, velocity=88),
        RawPianoNote(midiPitch=57, onsetSec=0.30, offsetSec=1.80, velocity=85),
        RawPianoNote(midiPitch=84, onsetSec=0.30, offsetSec=0.40, velocity=88),
    ]
    evPed = splitPianoHandsDp(rawPed, pedalIntervals=[(0.0, 2.0)], neuralPriorWeight=0.0)
    lhPitches = sorted(e.midiPitch for e in evPed if e.instrumentId == "piano_lh")
    assert lhPitches == [33, 52, 55, 57], f"Pedaled LH bass+tenor forced into RH: {lhPitches}"

    c1 = (1.0, 48.0, 68.0, 0.0, 0.0, 1, 1, 0.4, 0.4, 0, 1)
    c2 = (1.1, 48.0, 68.0, 0.0, 0.0, 1, 1, 0.4, 0.4, 0, 1)
    pruned = _pruneBeam([c1, c2], beamWidth=4, heldMap={id(c1): ((), ()), id(c2): (((48, 2.0), (57, 2.0)), ())})
    assert len(pruned) == 2, "_pruneBeam collapsed distinct held-span buckets!"

    xmlTie = tmp_path / "tied.musicxml"
    xmlTie.write_text(
        "<score-partwise version='4.0'><part-list><score-part id='P1'><part-name>Piano</part-name></score-part></part-list>"
        "<part id='P1'><measure number='1'><attributes><divisions>4</divisions><staves>2</staves></attributes>"
        "<sound tempo='60'/>"
        "<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><tie type='start'/><voice>1</voice><staff>1</staff></note>"
        "<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><tie type='stop'/><voice>1</voice><staff>1</staff></note>"
        + "".join(
            f"<note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>"
            for _ in range(40)
        )
        + "</measure></part></score-partwise>",
        encoding="utf-8",
    )
    parsed = parseDualStaffMusicxml(xmlTie)
    assert parsed is not None
    pitches, onsets, offsets, _ = parsed
    c5Idx = int(np.where(pitches == 72)[0][0])
    assert math.isclose(float(offsets[c5Idx] - onsets[c5Idx]), 2.0, abs_tol=1e-3), "Tied note duration was truncated!"


def test_t5a_b2_b3_b4_b5_b6_centered_skip_double_attach_stitch_and_trainer_helpers(tmp_path: Path) -> None:
    """[T5a-B2..B6] Centered downConvSkip 0-shift, double-attach guard, stitch parity, overlap cleanup, fast slice & LR."""
    bb = Backbone(inputSize=4, baseSize=8, posEmbedInitGamma=0.1, nHead=2, nLayers=1, downsampleF=True, useGradientCheckpoint=False)
    wrap = SimpleNamespace(backbone=bb, parameters=bb.parameters, scorer=None, velocityPredictor=None)
    skip = attachDownConvSkip(wrap)
    assert tuple(skip.kernel_size) == (9, 5)
    with torch.no_grad():
        skip.weight.zero_()
        skip.weight[0, 0, 4, 2] = 1.0
        hIn = torch.zeros((1, 8, 40, 24), dtype=torch.float32)
        hIn[0, 0, 12, 6] = 1.0
        out = bb._applyDownConvSkip(skip, hIn, 5, 6)
        peakPos = tuple(int(v) for v in torch.nonzero(out[0, 0] > 0.5)[0])
        assert peakPos == (2, 2), f"Centered downConvSkip shifted impulse from (2,2) to {peakPos}!"

    with pytest.raises(RuntimeError, match="already attached"):
        attachTranskunTrainableAdapter(wrap, loraLayerIndices=(0,), trainScorer=False, trainVelocity=False)
        attachTranskunTrainableAdapter(wrap, loraLayerIndices=(0,), trainScorer=False, trainVelocity=False)

    evPrev = Note(1.0, 2.5, 60, 80, hasOnset=True, hasOffset=True)
    setattr(evPrev, "pActive", 0.92)
    track = [evPrev]
    _mergePitchedSegmentEvent(track, Note(1.01, 1.40, 60, 82, hasOnset=True, hasOffset=True))
    assert math.isclose(track[0].end, 2.50, abs_tol=1e-4) and getattr(track[0], "pActive", None) == pytest.approx(0.92)

    ovNotes = [Note(0.0, 1.0, 60, 80), Note(0.4, 1.2, 60, 85)]
    cleaned = _extractClipNotes(ovNotes, 0.0, 2.0)
    assert cleaned[0].end <= cleaned[1].start + 1e-6, f"Overlapping same-pitch notes survived _extractClipNotes: {cleaned}"
    _, augN = augmentPianoAudioAndNotes(np.zeros(4410, dtype=np.float32), ovNotes, 44100, np.random.default_rng(1), enableHallRir=False, enableEq=False, enableNoise=False)
    assert augN[0].end <= augN[1].start + 1e-6

    wavP = tmp_path / "slice.wav"
    sig = np.linspace(-0.5, 0.5, 44100, dtype=np.float32)
    sf.write(str(wavP), sig, 44100)
    sl = _readAudioSliceFast(wavP, 0.25, 0.50, 44100)
    assert sl.shape == (22050,) and float(np.max(np.abs(sl - sig[11025 : 11025 + 22050]))) < 1e-3

    assert _computeStepLr(1, 100, 10, 1e-3) < _computeStepLr(10, 100, 10, 1e-3)
    assert _computeStepLr(100, 100, 10, 1e-3) < _computeStepLr(50, 100, 10, 1e-3)
    _setAdapterTrainModes(bb)
    assert not bb.downConv.training and bb.downConvSkip.training
