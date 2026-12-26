from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.conductor.GlobalController import _noteBeatIndex
from engine.conductor.GridViterbiDP import _computePopulisGridBonus
from engine.conductor.TempoWaveSmoother import _noteBarIndex
from engine.Config import CQTConfig, EngineConfig, loadPreset
from engine.coupled.AcousticGrayZoneOracle import queryAcousticGrayZone
from engine.coupled.GapMotifWitness import findGapMotifWitnesses
from engine.coupled.StateTensor import StateTensor
from engine.coupled.TranskunCacheBridge import transcribeWithCacheAndPosteriors
from engine.coupled.UrtextArbitrator import computeSequentialityPrior, resolveIdiomPriors
from engine.dna.DNASolver import _barAcousticCharacterSymbol
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)
from engine.dna.ScoreParsers import _mapInstrumentForExternal, parseExternalMusicxmlToGraph
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.neural.transkun.CRF.NeuralSemiCRFInterval import forward_backward, forward_backwardOld
from engine.neural.transkun.Data import Note, parseEventAll, prepareIntervals, readAudioSlice
from engine.Schema import CandidateNoteGraph, InstrumentSpec, InstrumentationPreset, NoteEvent, PedalEvent
from engine.spectral.HotSpectralDB import buildHotSpectralDb
from engine.spectral.NeuralPiano import RawPianoNote, _loadTranskunModel
from engine.spectral.PedalCleaner import _debounceUnaCorda
from engine.spectral.PianoHandSplitter import splitPianoHandsDp

ROOT = Path(__file__).resolve().parent.parent
KISSIN_AUDIO = ROOT / "data/blind_benchmarks/chopin_winter_wind_kissin/live_recording.m4a"
A_VIRTUOSO_DIR = ROOT / "data/training_shards/piano/A_virtuoso"


def test_h12_h13_h15_transkun_unit_semicrf_intervals_and_data(tmp_path: Path) -> None:
    """Pure 0-checkpoint unit tests for H-12 (SemiCRF -inf grads), H-13 (prepareIntervals clamp), and H-15 (Data.py)."""
    # H-12: 0 NaN gradients in BOTH forward_backwardOld and forward_backward with seeded RNG & -inf upper triangle
    gen = torch.Generator().manual_seed(14)
    tLen, nB = 12, 4
    sRaw = torch.randn(tLen, tLen, nB, dtype=torch.float32, generator=gen)
    triu = torch.triu(torch.ones((tLen, tLen), dtype=torch.bool), diagonal=1).unsqueeze(-1)
    sInf = torch.where(triu, torch.full_like(sRaw, float("-inf")), sRaw)
    nScore = torch.randn(tLen - 1, nB, dtype=torch.float32, generator=gen)
    for fn in (forward_backwardOld, forward_backward):
        logZ, grad, gradN = fn(sInf, nScore)
        assert bool(torch.isfinite(logZ).all().item()), f"{fn.__name__} returned non-finite logZ"
        assert bool(torch.isfinite(grad).all().item()), f"{fn.__name__} produced NaN/Inf on -inf upper triangle"
        assert bool(torch.isfinite(gradN).all().item()), f"{fn.__name__} produced non-finite gradN"
        assert float(grad[triu.expand_as(grad)].abs().max().item()) == 0.0, f"{fn.__name__} leaked upper-tri gradient"

    # H-13: prepareIntervals clamps OOB end_quantized (691 -> nFrame-1)
    oobNote = Note(start=15.98, end=16.05, pitch=60, velocity=80)
    prep = prepareIntervals([oobNote], 1024.0 / 44100.0, [-64, -67] + list(range(21, 109)), maxFrameIdx=690)
    sym60 = 60 - 19
    assert prep["intervals"][sym60] == [(688, 690)], f"OOB end frame not clamped: {prep['intervals'][sym60]}"

    # H-15 Data.py checks: extendSustainPedal default is False, float32 + 48kHz resample works
    notesRaw = [Note(start=0.0, end=0.2, pitch=60, velocity=80)]
    ccs = [SimpleNamespace(number=64, value=127, time=0.0), SimpleNamespace(number=64, value=0, time=1.0)]
    parsed = parseEventAll(notesRaw, ccs)
    note60 = [n for n in parsed if n.pitch == 60][0]
    assert abs(note60.end - 0.2) < 1e-4, f"extendSustainPedal default must be False, got end={note60.end}"

    wav48 = tmp_path / "f32_48k.wav"
    tArr = np.arange(48000, dtype=np.float32) / 48000.0
    sf.write(str(wav48), (0.3 * np.sin(2.0 * np.pi * 440.0 * tArr)).astype(np.float32), 48000, subtype="FLOAT")
    slc, outFs = readAudioSlice(str(wav48), 0.0, 0.5, normalize=True, targetFs=44100)
    assert outFs == 44100 and slc.dtype == np.float32 and abs(slc.shape[0] - 22050) <= 4, (
        f"Unexpected 48k->44.1k slice: outFs={outFs}, dtype={slc.dtype}, shape={slc.shape}"
    )


@pytest.mark.live_corpus
def test_h16_no_holdout_leak_in_a_virtuoso() -> None:
    """H-16: Verify 0 holdout .npz files (volodos/yuja) inside A_virtuoso/."""
    assert A_VIRTUOSO_DIR.exists(), f"Missing A_virtuoso corpus dir: {A_VIRTUOSO_DIR}"
    leaks = [p.name for p in A_VIRTUOSO_DIR.glob("*.npz") if ("volodos" in p.name.lower() or "yuja" in p.name.lower())]
    assert leaks == [], f"Holdout .npz leak in A_virtuoso/: {leaks}"


def _verifyH10GradientFlow(model: torch.nn.Module, xSmall: torch.Tensor, pedAndNote: list[list[Note]]) -> None:
    for useCkpt in (False, True):
        model.train()
        model.backbone.useGradientCheckpoint = useCkpt
        for p in model.parameters():
            p.requires_grad_(False)
        for layerIdx in (4, 5):
            for p in model.backbone.encoderLayers[layerIdx].parameters():
                p.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        lp = model.log_prob(xSmall, pedAndNote)
        (-lp.mean()).backward()
        g4 = sum(float(p.grad.abs().sum().item()) for p in model.backbone.encoderLayers[4].parameters() if p.grad is not None)
        g5 = sum(float(p.grad.abs().sum().item()) for p in model.backbone.encoderLayers[5].parameters() if p.grad is not None)
        g0 = sum(float(p.grad.abs().sum().item()) for p in model.backbone.encoderLayers[0].parameters() if p.grad is not None)
        assert g4 > 0.0 and g5 > 0.0, f"H-10 grad severed with useGradientCheckpoint={useCkpt}: g4={g4}, g5={g5}"
        assert g0 == 0.0, f"Frozen layer 0 received unexpected grad: {g0}"


@pytest.mark.live_weights
def test_h10_h11_h14_h15_transkun_live_model_grad_lora_and_pedal_mask(tmp_path: Path) -> None:
    """H-10/H-11/H-14/H-15 checks against real 2.0.pt with try...finally singleton cleanup & seeded LoRA RNG."""
    model, fs = _loadTranskunModel(device="cpu")
    assert fs == 44100
    assert EngineConfig().transkunAdapterPath is None

    xSmall = torch.zeros((1, 44100, 1), dtype=torch.float32)
    pedAndNote = [[Note(start=0.1, end=0.4, pitch=-64, velocity=100), Note(start=0.1, end=0.4, pitch=60, velocity=80)]]

    try:
        # H-14: computeStats on silent empty slice (nIntervalsAll == 0) must not crash
        emptyStats = model.computeStats(xSmall, [[]])
        assert emptyStats["nGT"] == 0 and emptyStats["seVelocityForced"] == 0.0

        # H-15: pedalMask zeroes pedal tracks in log_prob
        lpUnmasked = model.log_prob(xSmall, pedAndNote)
        lpMasked = model.log_prob(xSmall, pedAndNote, pedalMask=torch.zeros((1, 2)))
        assert float(lpMasked[0, 0].item()) == 0.0 and float(lpMasked[0, 1].item()) == 0.0
        assert abs(float(lpMasked[0, 60 - 19].item()) - float(lpUnmasked[0, 60 - 19].item())) < 1e-4

        # H-10: Gradient flow through encoderLayers[4..5] while [0..3] stay frozen
        _verifyH10GradientFlow(model, xSmall, pedAndNote)
        model.eval()
        model.backbone.useGradientCheckpoint = False
        for p in model.parameters():
            p.requires_grad_(False)

        # H-11: Deterministic seeded LoRA parity (< 1e-5 zero-delta, > 1e-4 non-zero, fail-loud on bad key)
        with torch.no_grad():
            baseOut = model.log_prob(xSmall, pedAndNote).clone()
        targetKey = next(
            k for k, v in model.state_dict().items() if "encoderLayers.5" in k and k.endswith(".weight") and v.ndim == 2
        )
        outDim, inDim = model.state_dict()[targetKey].shape
        pref = targetKey[: -len(".weight")]

        gen = torch.Generator().manual_seed(14)
        zeroAdapter = tmp_path / "zero_lora.pt"
        torch.save(
            {f"{pref}.lora_A": torch.randn(4, inDim, generator=gen), f"{pref}.lora_B": torch.zeros(outDim, 4)},
            zeroAdapter,
        )
        mZero, _ = _loadTranskunModel(device="cpu", adapterPath=zeroAdapter)
        with torch.no_grad():
            zeroOut = mZero.log_prob(xSmall, pedAndNote)
        assert float((zeroOut - baseOut).abs().max().item()) < 1e-5, "Zero-delta LoRA broke <1e-5 parity"

        nzAdapter = tmp_path / "nz_lora.pt"
        torch.save({f"{pref}.lora_A": torch.full((4, inDim), 0.05), f"{pref}.lora_B": torch.full((outDim, 4), 0.05)}, nzAdapter)
        mNz, _ = _loadTranskunModel(device="cpu", adapterPath=nzAdapter)
        with torch.no_grad():
            nzOut = mNz.log_prob(xSmall, pedAndNote)
        assert float((nzOut - baseOut).abs().max().item()) > 1e-4, "H-11 adapterPath must actually merge into model weights"

        badAdapter = tmp_path / "bad_adapter.pt"
        torch.save({"nonexistent.layer.weight": torch.zeros(2, 2)}, badAdapter)
        with pytest.raises(KeyError):
            _loadTranskunModel(device="cpu", adapterPath=badAdapter)
    finally:
        model.eval()
        model.backbone.useGradientCheckpoint = False
        for p in model.parameters():
            p.requires_grad_(False)
        _loadTranskunModel(device="cpu", adapterPath=None)


@pytest.mark.live_weights
@pytest.mark.live_assets
def test_h08_live_acoustic_gray_zone_oracle_bar7_and_silence_veto(tmp_path: Path) -> None:
    """Live H-08 proof on Kissin audio using isolated scratchRoot=tmp_path."""
    assert KISSIN_AUDIO.exists(), f"Missing Kissin audio: {KISSIN_AUDIO}"
    audio, sr = decodeAudio(KISSIN_AUDIO, sampleRate=44100)
    yClip = audio[: int(32.0 * sr)]
    cqtCfg = CQTConfig()
    hall = estimateHallAcoustics(yClip, sampleRate=sr, cqtCfg=cqtCfg)
    hotDb = buildHotSpectralDb(yClip, cqtCfg=cqtCfg, hallProfile=hall)

    atkSil = hotDb.pitchAttackJumpDb(69, 0.15)
    assert atkSil < 5.0, f"Lead-in silence attack jump bug regressed: {atkSil:.2f} dB"

    model, _ = _loadTranskunModel(device="cpu")
    p2sym = {int(mp): idx for idx, mp in enumerate(model.targetMIDIPitch)}
    assert p2sym[21] == 2 and p2sym[69] == 50, "Transkun targetMIDIPitch offset must be p - 19"

    x = torch.from_numpy(yClip[:, None].astype(np.float32))
    with StateTensor.openRun("test_h08_live", sampleRate=sr, durationSec=32.0, scratchRoot=tmp_path) as z:
        transcribeWithCacheAndPosteriors(model=model, x=x, stateTensor=z, computeMarginals=False)
        assert z.transkunFrameS0 is not None and z.transkunFrameS0.shape[0] == 88 and z.transkunFrameS0.dtype == np.float16

        resSil = queryAcousticGrayZone(69, 0.15, 0.08, hotDb, stateTensor=z)
        assert resSil.channel == "veto_silence" and not resSil.passesAcoustic and resSil.zScore < -2.5

        resA4 = queryAcousticGrayZone(69, 27.420, 0.08, hotDb, stateTensor=z)
        resFs4 = queryAcousticGrayZone(66, 27.591, 0.08, hotDb, stateTensor=z)
        assert resA4.passesAcoustic and resA4.channel in ("A1_signal", "A2_masked") and -2.5 <= resA4.zScore <= 2.5
        assert resFs4.passesAcoustic and resFs4.channel in ("A1_signal", "A2_masked") and -2.5 <= resFs4.zScore <= 2.5


def _assertZeroFpJazzAndOddMeter() -> None:
    """Verify 0 GapMotifWitness FP on improvised Jazz (zero reprise) and 7/8 Dream Theater odd meter."""
    rng = np.random.default_rng(11)
    jazzNotes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=int(rng.integers(58, 86)),
            onsetSec=round(k * 0.10, 4),
            offsetSec=round(k * 0.10 + 0.08, 4),
            velocity=80,
        )
        for k in range(160)
    ]
    gJazz = CandidateNoteGraph(presetName="solo_piano", durationSec=16.0, tempoBpm=240.0, notes=jazzNotes)
    pJazz = resolveIdiomPriors(graph=gJazz)
    assert findGapMotifWitnesses(gJazz, rhoImp=pJazz.rhoImp, rhoOdd=pJazz.rhoOdd) == []

    dtNotes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=64 + ((k + bar) % 7),
            onsetSec=round(bar * 1.75 + k * 0.04, 4),
            offsetSec=round(bar * 1.75 + k * 0.04 + 0.035, 4),
            velocity=90,
        )
        for bar in range(8)
        for k in range(14)
    ]
    gDt = CandidateNoteGraph(presetName="solo_piano", durationSec=14.0, tempoBpm=120.0, timeSigNum=7, timeSigDen=8, notes=dtNotes)
    assert computeSequentialityPrior(gDt)["oddMeterFrac"] == 1.0
    pDt = resolveIdiomPriors(graph=gDt)
    assert pDt.rhoOdd >= 0.85 and findGapMotifWitnesses(gDt, rhoImp=pDt.rhoImp, rhoOdd=pDt.rhoOdd) == []


@pytest.mark.live_corpus
def test_h07_gap_motif_witness_zero_fp_classical_jazz_dt_and_kissin_recall() -> None:
    """H-07 proof: 0 structural FP on 8 real classical GT scores + Jazz + Dream Theater, plus non-vacuous Kissin recall & precision."""
    preset = loadPreset("solo_piano")
    classicalScores = [
        ROOT / "data/blind_benchmarks/chopin_winter_wind/hidden_ground_truth.musicxml",
        ROOT / "data/external_corpus/chopin/chopin_etude_10_12.musicxml",
        ROOT / "data/external_corpus/chopin/chopin_ballade_1.musicxml",
        ROOT / "data/external_corpus/mozart/mozart_k332_1.musicxml",
        ROOT / "data/external_corpus/bach/bach_bwv_846_prelude.musicxml",
        ROOT / "data/external_corpus/bach/bach_bwv_846_fugue.musicxml",
        ROOT / "data/external_corpus/extended_modern/debussy_reflets_dans_leau.musicxml",
        ROOT / "data/external_corpus_scaled/extended_modern/asap_prokofiev_toccata.musicxml",
    ]
    for path in classicalScores:
        assert path.exists(), f"Missing classical score: {path}"
        g = parseExternalMusicxmlToGraph(path, preset, maxBars=150)
        assert g is not None and g.notes
        props = findGapMotifWitnesses(g)
        assert len(props) == 0, f"Unexpected GapMotifWitness FP on {path.name}: {props[:3]}"

    _assertZeroFpJazzAndOddMeter()

    # Controlled recall + precision check on Kissin GT (non-vacuous len(removedPitches) >= 6!)
    gGt = parseExternalMusicxmlToGraph(classicalScores[0], preset, maxBars=96)
    assert gGt is not None
    targetBars = {7, 9, 17, 25, 26, 29, 67, 68, 79}
    spb = 60.0 / float(gGt.tempoBpm)
    barSec = 4.0 * spb
    droppedNotes: list[NoteEvent] = []
    removedPitches: dict[int, int] = {}
    for mNum in sorted(targetBars):
        b0, b1 = (mNum - 1) * barSec, (mNum - 1) * barSec + spb
        beatRh = sorted(
            [n for n in gGt.notes if n.instrumentId == "piano_rh" and b0 - 0.02 <= n.onsetSec < b1 - 0.02],
            key=lambda x: x.onsetSec,
        )
        if len(beatRh) == 6:
            removedPitches[mNum] = beatRh[3].midiPitch
            droppedNotes.append(beatRh[3])

    assert len(removedPitches) >= 6, f"Vacuous recall setup: only {len(removedPitches)} target bars had 6-note sextuplets"
    dropIds = {id(x) for x in droppedNotes}
    gHoled = gGt.model_copy(update={"notes": [n for n in gGt.notes if id(n) not in dropIds]})
    propsHoled = findGapMotifWitnesses(gHoled)
    rhProps = [p for p in propsHoled if p.instrumentId == "piano_rh"]
    recoveredByBar: dict[int, set[int]] = defaultdict(set)
    for p in rhProps:
        recoveredByBar[p.measureNumber].add(p.midiPitch)
    for mNum, expPitch in removedPitches.items():
        assert expPitch in recoveredByBar[mNum], f"Bar {mNum} missed: exp {expPitch}, got {recoveredByBar[mNum]}"
    assert len(rhProps) <= len(removedPitches) + 1, (
        f"False-positive flood on holed GT: {len(rhProps)} proposals for {len(removedPitches)} holes"
    )


def _assertAdversarialScorePartRouting() -> None:
    """Verify H-05 firewall against 7 adversarial external-part routing cases."""
    piano = loadPreset("solo_piano")
    assert _mapInstrumentForExternal(41, 69.0, piano, partName="Violin I") is None
    assert _mapInstrumentForExternal(None, 64.0, piano, partName="Soprano Voice") is None
    assert _mapInstrumentForExternal(1, 69.0, piano, partName="Piano") is not None

    # 7 adversarial cases (Audit #129): Vibraphone, Marimba, Acoustic Guitar, Violon, Violin (Forte), Philharmonic Piano, piano_trio
    assert _mapInstrumentForExternal(12, 67.0, piano, partName="Vibraphone") is None, "Vibraphone GM=12 leaked into solo_piano"
    assert _mapInstrumentForExternal(13, 64.0, piano, partName="Marimba") is None, "Marimba GM=13 leaked into solo_piano"
    assert _mapInstrumentForExternal(25, 60.0, piano, partName="Acoustic Guitar") is None, "Acoustic Guitar leaked into solo_piano"
    assert _mapInstrumentForExternal(None, 72.0, piano, partName="Violon") is None, "French Violon leaked into solo_piano"
    assert _mapInstrumentForExternal(41, 74.0, piano, partName="Violin (Forte)") is None, "Violin (Forte) leaked into solo_piano"

    phil = _mapInstrumentForExternal(1, 69.0, piano, partName="Philharmonic Piano")
    assert phil is not None and phil.id == "piano_rh", f"Philharmonic Piano misrouted (false 'lh' substring?): {phil}"

    chamber = loadPreset("chamber_strings")
    pianoTrio = InstrumentationPreset(
        name="piano_trio_test",
        description="Piano Trio adversarial routing preset",
        instruments=[*piano.instruments, chamber.byId("violin"), chamber.byId("cello")],
    )
    assert (_mapInstrumentForExternal(41, 72.0, pianoTrio, partName="Violin") or InstrumentSpec(
        id="", name="", abbreviation="", family="strings", musicxmlSound="", midiProgram=1, clefSign="G", clefLine=2, midiMin=21, midiMax=108
    )).id == "violin"
    assert (_mapInstrumentForExternal(43, 48.0, pianoTrio, partName="Cello") or InstrumentSpec(
        id="", name="", abbreviation="", family="strings", musicxmlSound="", midiProgram=1, clefSign="F", clefLine=4, midiMin=21, midiMax=108
    )).id == "cello"
    trioLh = _mapInstrumentForExternal(1, 48.0, pianoTrio, partName="Piano")
    trioRh = _mapInstrumentForExternal(1, 72.0, pianoTrio, partName="Piano")
    assert trioLh is not None and trioLh.id == "piano_lh", f"piano_trio bass Piano misrouted: {trioLh}"
    assert trioRh is not None and trioRh.id == "piano_rh", f"piano_trio treble Piano misrouted: {trioRh}"
    assert _mapInstrumentForExternal(74, 76.0, pianoTrio, partName="Flute") is None, "Flute leaked into piano_trio"


def test_h01_h02_h05_h06_stagnation_fixes_unit_checks() -> None:
    """Verify H-01 wraparound (+/- control), H-02 Bar 40-41 hand split, H-05 adversarial routing & coda expr, H-06 Voice/Grid/Pedal."""
    # H-01: +0.045 beat early-downbeat wraparound (1.985s -> Bar 2 Beat 4) + negative control (1.90s -> Bar 1 Beat 3!)
    bts = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    spans = [(bts[i], bts[i + 1]) for i in range(len(bts) - 1)] + [(3.5, 4.0)]
    assert _noteBarIndex(1.985, bts, 120.0, 4) == 2, "Early downbeat 1.985s should wrap to Bar 2"
    assert _noteBeatIndex(1.985, np.array(bts), spans, len(spans) - 1) == 4, "Early downbeat 1.985s should map to beat 4"
    assert _noteBarIndex(1.90, bts, 120.0, 4) == 1, "Negative control 1.90s must stay in Bar 1"
    assert _noteBeatIndex(1.90, np.array(bts), spans, len(spans) - 1) == 3, "Negative control 1.90s must stay in beat 3"

    # H-02: Bar 40-41 fast streaming LH + RH 12-st octave G4-E5-G5 keeps G4 in RH
    rawSeq = [
        RawPianoNote(midiPitch=48 + (k % 3), onsetSec=0.10 * k, offsetSec=0.10 * k + 0.08, velocity=80)
        for k in range(5)
    ]
    rawSeq.extend(
        [
            RawPianoNote(midiPitch=48, onsetSec=0.50, offsetSec=0.58, velocity=82),
            RawPianoNote(midiPitch=67, onsetSec=0.50, offsetSec=0.75, velocity=88),
            RawPianoNote(midiPitch=76, onsetSec=0.50, offsetSec=0.75, velocity=90),
            RawPianoNote(midiPitch=79, onsetSec=0.50, offsetSec=0.75, velocity=92),
        ]
    )
    splitNotes = splitPianoHandsDp(rawSeq)
    g4At050 = [n for n in splitNotes if abs(n.onsetSec - 0.50) < 0.02 and n.midiPitch == 67]
    assert len(g4At050) == 1 and g4At050[0].instrumentId == "piano_rh", f"G4 misrouted out of RH: {g4At050}"

    # H-05: 7 adversarial external part routing cases + positive ff coda expression set
    _assertAdversarialScorePartRouting()
    codaNode = BarFootprintNode(
        measureNumber=94,
        instrumentId="piano_rh",
        startSec=180.0,
        endSec=182.0,
        noteCount=8,
        basis1=Basis1MelodicVector(),
        basis2=Basis2OrnamentVector(dynamicLevelNorm=1.0),
        basis3=Basis3SoundVector(),
        laplaceShard=LaplaceComplexShard(),
        bitstringU64=0,
        mortonU24=0,
    )
    codaExpr = _barAcousticCharacterSymbol("chopin", [codaNode], tempoBpm=128.0, keyMode="minor")
    assert codaExpr in {"con fuoco", "appassionato", "agitato", "marcato", "maestoso", "pesante"}, (
        f"Bar 94 ff coda expression must be energetic positive mark, got {codaExpr!r}"
    )

    # H-06: VoiceAllocator, GridViterbiDP, PedalCleaner loud una_corda rejection
    lhChord = [
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=0.0, offsetSec=0.2, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=0.0, offsetSec=0.8, velocity=80),
    ]
    voiced = assignDuplicateTailVoices(lhChord)
    assert all(n.voice == 1 for n in voiced), f"Single-note LH chord split to Voice 2: {voiced}"
    assert _computePopulisGridBonus(0, "1/24", 4, False, False, {1: "1/24"}, 4.0, attacks=[0.0, 0.25, 0.50, 0.75]) == 0.0
    loudNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + k, onsetSec=0.5 + 0.3 * k, offsetSec=0.7 + 0.3 * k, velocity=92, rawVelocity=92)
        for k in range(10)
    ]
    unaSpan = [PedalEvent(ccNumber=67, pedalType="una_corda", startSec=0.2, endSec=4.5, confidence=0.9, source="neural_piano")]
    assert _debounceUnaCorda(unaSpan, durationSec=10.0, notes=loudNotes) == [], "Loud una_corda span was not rejected"
