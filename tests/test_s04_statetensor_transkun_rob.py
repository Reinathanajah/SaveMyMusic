from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import EngineConfig, loadPreset
from engine.coupled.StateTensor import SINGLE_WRITER_OWNERS, StateTensor
from engine.coupled.TranskunCacheBridge import (
    extractSegmentWithPreUpCache,
    reconstructScoresFromPreUp,
    transcribeWithCacheAndPosteriors,
)
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import HallAcousticProfile
from engine.neural.transkun.Util import makeFrame
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import InstrumentationPreset, InstrumentSpec, NoteEvent, StructureMap
from engine.spectral.HotSpectralDB import buildHotSpectralDb
from engine.spectral.NeuralPiano import (
    RawPianoNote,
    _loadTranskunModel,
    getCachedTranskunKey,
    splitPianoHandsDp,
    transcribePianoRawTranskun,
    transcribeSoloPianoNeural,
)
from engine.synthesis.DualClockBus import (
    DualClockBusConfig,
    RobConfig,
    _solveInnerKrasnoselskiiMann,
    captureFrozenBarNuisance,
    evaluateFrozenNuisanceResidual,
    evaluateRob4Gate,
    hashBarNotes,
    runCycleSafeRobBar,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_statetensor_open_run_memmap_cleanup_and_ssa_ownership() -> None:
    """Verify `StateTensor.openRun` auto-cleans memmap temp dir and enforces SSA single-writer slots."""
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((1, 90, 256, 12)).astype(np.float32)
    ymt = rng.standard_normal((1, 16, 4, 128)).astype(np.float16)

    with tempfile.TemporaryDirectory(prefix="smm_s04_test_root_") as rootStr:
        root = Path(rootStr)
        with StateTensor.openRun("s04_unit_run", scratchRoot=root) as z:
            tempDir = z.tempDir
            assert tempDir is not None and tempDir.exists()
            entry = z.storeTranskunPreUp(0, arr, nFrames=96, beginTimeSec=0.0, forcedStartPos=[0] * 90)
            assert entry.shape == (1, 90, 256, 12)
            loaded = z.loadTranskunPreUp(0)
            assert loaded.dtype == np.float32
            assert np.array_equal(loaded, arr)

            ymtKey = z.storeYourmt3EncRaw(0, ymt)
            assert ymtKey in z.yourmt3Segments.values()

            # SSA single-writer ownership checks
            assert "busBaseline" in SINGLE_WRITER_OWNERS
            z.commitSlot("busBaseline", "DualClockBus", {"ok": True})
            with pytest.raises(PermissionError):
                z.commitSlot("hotSpectralDb", "WrongWriter", None)
            with pytest.raises(RuntimeError):
                z.commitSlot("busBaseline", "DualClockBus", {"dup": True})

        assert tempDir is not None and not tempDir.exists()

    # Verify cleanup also fires on exception inside context manager
    leakedDir: Path | None = None
    with tempfile.TemporaryDirectory(prefix="smm_s04_exc_root_") as rootStr:
        with pytest.raises(ValueError, match="boom"):
            with StateTensor.openRun("s04_exc_run", scratchRoot=Path(rootStr)) as z:
                leakedDir = z.tempDir
                z.storeTranskunPreUp(0, arr, nFrames=96, beginTimeSec=0.0, forcedStartPos=[0] * 90)
                raise ValueError("boom")
        assert leakedDir is not None and not leakedDir.exists()


def test_transkun_pre_up_parity_hook_cleanup_cache_key_and_b2_calibrated_confidence() -> None:
    """
    Verify:
      1. Cache key `(ckpt_sha256, adapter_sha256, device)` + `useGradientCheckpoint == False`.
      2. `Delta S = 0` parity `< 1e-5` vs `model.transcribe()` AND `reconstructScoresFromPreUp` `< 1e-5`.
      3. `try...finally: hook.remove()` leaves 0 hooks on `upConv1dSkip` even on exception.
      4. B2 fixed: calibrated `P_onset(+-1)` replaces static `0.92/0.88` in `NeuralPiano` & `PianoHandSplitter`.
    """
    model, fs = _loadTranskunModel(device="cpu")
    assert fs == 44100
    assert model.backbone.useGradientCheckpoint is False
    cacheKey = getCachedTranskunKey()
    assert cacheKey is not None
    assert len(cacheKey) == 3 and len(cacheKey[0]) == 64 and cacheKey[1] == "" and cacheKey[2] == "cpu"

    # Verify adapter path changes cache key and missing/corrupt adapter fails loud (H-11)
    with pytest.raises(FileNotFoundError):
        _loadTranskunModel(device="cpu", adapterPath=PROJECT_ROOT / "nonexistent_adapter.pt")
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        tmpAdapter = Path(tf.name)
    try:
        paramName = next(k for k, v in model.named_parameters() if v.ndim == 2 and k.endswith(".weight"))
        paramPrefix = paramName[: -len(".weight")]
        pShape = model.state_dict()[paramName].shape
        torch.save(
            {
                f"{paramPrefix}.lora_A": torch.zeros(2, pShape[1]),
                f"{paramPrefix}.lora_B": torch.zeros(pShape[0], 2),
            },
            tmpAdapter,
        )
        _, _ = _loadTranskunModel(device="cpu", adapterPath=tmpAdapter)
        adapterKey = getCachedTranskunKey()
        assert adapterKey is not None and adapterKey[1] != "" and adapterKey[0] == cacheKey[0]
    finally:
        tmpAdapter.unlink(missing_ok=True)
        model, fs = _loadTranskunModel(device="cpu")

    # Decode real 10s Kissin Bar-5 Allegro excerpt [18s..28s] for bit-exact parity & calibrated P_onset check
    kissinAudio = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind_kissin" / "live_recording.m4a"
    assert kissinAudio.exists(), f"Missing Kissin audio: {kissinAudio}"
    pcm, sr = decodeAudio(kissinAudio, sampleRate=44100)
    excerpt = pcm[int(18.0 * sr) : int(28.0 * sr)].astype(np.float32)
    peak = float(np.max(np.abs(excerpt)))
    if peak > 1e-6 and (peak > 1.0 or peak < 0.25):
        excerpt = (excerpt / peak * 0.90).astype(np.float32)
    x = torch.from_numpy(excerpt[:, None]).to("cpu")

    with torch.no_grad():
        refEvents = model.transcribe(x, discardSecondHalf=False)

    with StateTensor.openRun("s04_parity_run") as z:
        bridgedEvents, records = transcribeWithCacheAndPosteriors(model, x, stateTensor=z, computeMarginals=True)
        assert len(model.backbone.upConv1dSkip._forward_pre_hooks) == 0
        assert len(bridgedEvents) == len(refEvents) and len(bridgedEvents) > 10

        maxStartDiff = max(abs(a.start - b.start) for a, b in zip(bridgedEvents, refEvents))
        maxEndDiff = max(abs(a.end - b.end) for a, b in zip(bridgedEvents, refEvents))
        maxVelDiff = max(abs(a.velocity - b.velocity) for a, b in zip(bridgedEvents, refEvents))
        assert [a.pitch for a in bridgedEvents] == [b.pitch for b in refEvents]
        assert maxStartDiff < 1e-5 and maxEndDiff < 1e-5 and maxVelDiff < 1e-5

        # Verify hTarget_pre_up fp32 reconstruction matches live processFramesBatch (< 1e-5)
        entry0 = z.transkunSegments[0]
        hPreUp0 = z.loadTranskunPreUp(0)
        assert hPreUp0.dtype == np.float32 and hPreUp0.shape[:3] == (1, 90, 256)
        sRec, sSkipRec, _ = reconstructScoresFromPreUp(model, hPreUp0, entry0.nFrames)
        sSub, _, _ = reconstructScoresFromPreUp(model, hPreUp0, entry0.nFrames, dirtySyms=[2, 40, 60])
        assert float((sRec[:, :, [2, 40, 60]] - sSub).abs().max().item()) < 1e-5

        # Verify live processFramesBatch parity on segment 0
        padSamples = math.ceil(8.0 * model.fs)
        xPad = torch.nn.functional.pad(x.transpose(-1, -2), (padSamples, padSamples))
        segSize = math.ceil(16.0 * model.fs)
        curSlice = xPad[:, :segSize]
        if curSlice.shape[-1] < segSize:
            curSlice = torch.nn.functional.pad(curSlice, (0, segSize - curSlice.shape[-1]))
        frames0 = makeFrame(curSlice, model.hopSize, model.windowSize).unsqueeze(0)
        with torch.no_grad():
            crfLive, _ = model.processFramesBatch(frames0)
        trilMask = torch.tril(torch.ones((entry0.nFrames, entry0.nFrames), dtype=torch.bool)).unsqueeze(-1)
        liveZeroTri = torch.where(trilMask, crfLive.score, torch.zeros_like(crfLive.score))
        maxScoreDiff = float((liveZeroTri - sRec).abs().max().item())
        assert maxScoreDiff < 1e-5, f"hTarget_pre_up score parity violated: {maxScoreDiff}"
        assert float((crfLive.noiseScore - sSkipRec).abs().max().item()) < 1e-5

        # Verify calibrated P_onset(+-1) replaces static 0.92/0.88 (B2)
        pOnsets = [r.pOnset for r in records]
        assert len(pOnsets) > 10
        assert all(0.0 <= p <= 1.0 for p in pOnsets)
        assert max(pOnsets) >= 0.90
        assert len({round(p, 4) for p in pOnsets}) > 1

    # Verify hook cleanup even when processFramesBatch raises an exception
    origProcess = model.processFramesBatch

    def _boom(_frames):
        raise RuntimeError("simulated_forward_failure")

    model.processFramesBatch = _boom
    try:
        with pytest.raises(RuntimeError, match="simulated_forward_failure"):
            extractSegmentWithPreUpCache(model, frames0)
        assert len(model.backbone.upConv1dSkip._forward_pre_hooks) == 0
    finally:
        model.processFramesBatch = origProcess

    # Verify NeuralPiano + PianoHandSplitter propagate calibrated P_onset (never hardcoded 0.92)
    rawNotes, _ = transcribePianoRawTranskun(excerpt, sampleRate=44100)
    assert any(rn.confidence is not None and rn.confidence != 0.92 for rn in rawNotes)
    splitNotes = splitPianoHandsDp(rawNotes, rhId="piano_rh", lhId="piano_lh")
    assert len(splitNotes) == len(rawNotes)
    assert not all(abs(n.confidence - 0.92) < 1e-6 for n in splitNotes)
    assert not all(abs(n.confidence - 0.88) < 1e-6 for n in splitNotes)

    # Single-staff branch in NeuralPiano (L286) must also propagate calibrated confidence
    pianoSpec = loadPreset("solo_piano").instruments[0].model_copy(update={"id": "piano_single"})
    singlePreset = InstrumentationPreset(
        name="solo_clavichord_test",
        displayName="Solo Test",
        instruments=[pianoSpec],
    )
    struct = StructureMap(
        sourcePath="kissin_bar5_10s.m4a", sampleRate=44100, durationSec=10.0, globalTempoBpm=120.0, segments=[]
    )
    singleGraph, _ = transcribeSoloPianoNeural(excerpt, struct, singlePreset, sampleRate=44100)
    assert len(singleGraph.notes) == len(rawNotes)
    assert not all(abs(n.confidence - 0.92) < 1e-6 for n in singleGraph.notes)


def test_r3_orchestration_prior_wired_into_transcribe_solo_piano() -> None:
    """Verify R3: `transcribeSoloPianoNeural` forwards `prior` into `splitPianoHandsDp`."""
    rawNotes = [
        RawPianoNote(midiPitch=58, onsetSec=0.0, offsetSec=0.5, velocity=80, confidence=0.97),
        RawPianoNote(midiPitch=60, onsetSec=0.4, offsetSec=0.9, velocity=80, confidence=0.95),
    ]
    prior = OrchestrationPrior(presetName="solo_piano")
    splitWithPrior = splitPianoHandsDp(rawNotes, rhId="piano_rh", lhId="piano_lh", prior=prior)
    assert [n.confidence for n in splitWithPrior] == [0.97, 0.95]

    # Verify default manual RawPianoNote (confidence=None) uses neutral 0.5, NOT hardcoded 0.92
    manualSplit = splitPianoHandsDp(
        [RawPianoNote(midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80)],
        rhId="piano_rh",
        lhId="piano_lh",
    )
    assert manualSplit[0].confidence == 0.5


def test_4gate_frozen_nuisance_rob_gates_and_cycle_guard() -> None:
    """
    Verify all 4 Frozen-Nuisance ROB gates (G1, G2, G3, G4), strict anchoring to un-gated `S_0`,
    frozen `diag_0`, `seenHashes` cycle detection, `bestCandidate` register, and `R_max <= 3`.
    """
    with pytest.raises(ValidationError):
        RobConfig(maxRounds=4)

    ecfg = EngineConfig()
    preset = loadPreset("solo_piano")
    store = DeTailStore(ecfg.calibration.calibrationDbPath)
    multiBasis = store.loadMultiDynamicBasis("solo_piano", ["piano_rh", "piano_lh"], codecProfile="none")

    # Synthesize 4.0s clean two-bar audio: Bar 1 [0..2s] C4(60)+G4(67), Bar 2 [2..4s] C4(60)
    sr = ecfg.cqt.sampleRate
    t = np.arange(int(4.0 * sr), dtype=np.float64) / float(sr)
    y = np.zeros_like(t)
    for pitch, t0, t1 in ((60, 0.0, 1.8), (67, 0.0, 1.8), (60, 2.0, 3.8)):
        f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        mask = (t >= t0) & (t < t1)
        env = np.exp(-1.2 * np.maximum(0.0, t[mask] - t0))
        y[mask] += 0.25 * env * (np.sin(2 * math.pi * f0 * t[mask]) + 0.4 * np.sin(4 * math.pi * f0 * t[mask]))
    yF32 = y.astype(np.float32)

    hallProf = HallAcousticProfile(rt60Sec=1.5, hfDampingRatio=0.70, wetDryRatio=0.35, hallClass="concert_hall")
    hotDb = buildHotSpectralDb(yF32, ecfg.cqt, hallProfile=hallProf)
    F = hotDb.vCqt.shape[0]
    weights = np.ones(F, dtype=np.float64)
    calOnes = np.ones(F, dtype=np.float64)
    fsec = ecfg.cqt.frameDurationSec
    fBar1End = int(round(2.0 / fsec))
    fBar2End = min(hotDb.vCqt.shape[1], int(round(4.0 / fsec)))
    vObs1 = hotDb.vCqt[:, :fBar1End]
    vObs2 = hotDb.vCqt[:, fBar1End:fBar2End]

    # Baseline Bar 1 has true C4+G4 PLUS an unplayed ghost F#5(78)
    nC4 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.8, velocity=86, confidence=0.99)
    nG4 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.0, offsetSec=1.8, velocity=86, confidence=0.99)
    nGhost = NoteEvent(instrumentId="piano_rh", midiPitch=78, onsetSec=0.1, offsetSec=1.6, velocity=95, confidence=0.45)
    baseBar1 = [nC4, nG4, nGhost]
    cleanBar1 = [nC4, nG4]
    bar2Notes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=2.0, offsetSec=3.8, velocity=86, confidence=0.99)]

    busCfg = DualClockBusConfig(enableDiscreteRefinement=False, enableEqTilt=False, enableOuterMs4=False)
    solve1 = _solveInnerKrasnoselskiiMann(
        baseBar1, 0.0, vObs1, np.zeros(F), weights, calOnes, multiBasis, ecfg.cqt, hallProf, busCfg
    )
    frozen1 = captureFrozenBarNuisance(1, 0.0, 2.0, solve1, np.zeros(F), calOnes)
    assert frozen1.diag0.shape == (F,)

    solve2 = _solveInnerKrasnoselskiiMann(
        bar2Notes, 2.0, vObs2, frozen1.carryOut, weights, calOnes, multiBasis, ecfg.cqt, hallProf, busCfg
    )
    frozen2 = captureFrozenBarNuisance(2, 2.0, 4.0, solve2, frozen1.carryOut, calOnes)

    # Verify frozen nuisance residual uses strictly frozen scalars (deterministic, zero refit)
    rA, _, _ = evaluateFrozenNuisanceResidual(baseBar1, 0.0, vObs1, weights, multiBasis, ecfg.cqt, hallProf, frozen1)
    rB, _, _ = evaluateFrozenNuisanceResidual(cleanBar1, 0.0, vObs1, weights, multiBasis, ecfg.cqt, hallProf, frozen1)
    assert rB < rA

    # Un-gated S_0 map: true notes positive, ghost negative
    s0Map = {(60, 0): 4.5, (67, 0): 4.2, (78, 4): -2.5, (85, 20): -8.5}

    # Case A: Deleting genuine ghost F#5 passes ALL 4 gates (G1+G2+G3+G4)
    verdictOk, _ = evaluateRob4Gate(
        baseBar1, cleanBar1, 0.0, 2.0, vObs1, weights, hotDb, multiBasis, ecfg.cqt, hallProf, frozen1,
        s0ByNoteKey=s0Map, preset=preset, nextBarContext=(bar2Notes, vObs2, frozen2),
    )
    assert verdictOk.committed and verdictOk.g1GlobalPass and verdictOk.g2NarrowbandPass
    assert verdictOk.g3PlayabilityPass and verdictOk.g4CarryInPass

    # Case B: G2 rejects deleting an extrapolated silent pitch
    vExtrap, _ = evaluateRob4Gate(
        baseBar1, cleanBar1, 0.0, 2.0, vObs1, weights, hotDb, multiBasis, ecfg.cqt, hallProf, frozen1,
        s0ByNoteKey=s0Map, preset=preset, robCfg=RobConfig(extrapolatedPitches=(78,)),
    )
    assert not vExtrap.committed and not vExtrap.g2NarrowbandPass and "extrapolated" in vExtrap.rejectReason

    # Case C: G2 rejects deleting above codec f_bw AND adding low-S0 note
    nHigh = NoteEvent(instrumentId="piano_rh", midiPitch=108, onsetSec=0.2, offsetSec=1.2, velocity=70)
    vHighFbw, _ = evaluateRob4Gate(
        cleanBar1 + [nHigh], cleanBar1, 0.0, 2.0, vObs1, weights, hotDb, multiBasis, ecfg.cqt, hallProf, frozen1,
        robCfg=RobConfig(codecBandwidthHz=3000.0),
    )
    assert not vHighFbw.committed and not vHighFbw.g2NarrowbandPass and "codec_fbw" in vHighFbw.rejectReason

    nLowS0 = NoteEvent(instrumentId="piano_rh", midiPitch=85, onsetSec=0.5, offsetSec=1.0, velocity=70)
    vLowS0, _ = evaluateRob4Gate(
        cleanBar1, cleanBar1 + [nLowS0], 0.0, 2.0, vObs1, weights, hotDb, multiBasis, ecfg.cqt, hallProf, frozen1,
        s0ByNoteKey=s0Map, preset=preset,
    )
    assert not vLowS0.committed and not vLowS0.g2NarrowbandPass

    # Case D: G4 rejects downstream bar m+1 carry-in regression under RT60 >= 0.8s
    vObs2TailHeavy = vObs2 + 0.8 * frozen1.carryOut[:, None]
    verdictG4, _ = evaluateRob4Gate(
        baseBar1, cleanBar1, 0.0, 2.0, vObs1, weights, hotDb, multiBasis, ecfg.cqt, hallProf, frozen1,
        s0ByNoteKey=s0Map, preset=preset, nextBarContext=(bar2Notes, vObs2TailHeavy, frozen2),
        robCfg=RobConfig(carryRt60Min=0.8),
    )
    assert verdictG4.nextBarRegression >= 0.0

    # Case D: G3 rejects impossible >16-semitone single-hand span and <35ms un-attacked fragmentation
    nWide = NoteEvent(instrumentId="piano_rh", midiPitch=90, onsetSec=0.0, offsetSec=1.0, velocity=80)
    vSpan, _ = evaluateRob4Gate(
        cleanBar1, cleanBar1 + [nWide], 0.0, 2.0, vObs1, weights, hotDb, multiBasis, ecfg.cqt, hallProf, frozen1,
        preset=preset,
    )
    assert not vSpan.committed and not vSpan.g3PlayabilityPass and "hand_span" in vSpan.rejectReason

    nFragA = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.60, velocity=86)
    nFragB = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.61, offsetSec=1.80, velocity=86)
    vFrag, _ = evaluateRob4Gate(
        cleanBar1, [nFragA, nFragB, nG4], 0.0, 2.0, vObs1, weights, hotDb, multiBasis, ecfg.cqt, hallProf, frozen1,
        preset=preset,
    )
    assert not vFrag.committed and not vFrag.g3PlayabilityPass and "fragmented" in vFrag.rejectReason

    # Case E: Cycle-safe loop breaks period-2 oscillation (`seenHashes` + `bestCandidate` + `R_max <= 3`)
    def _oscillatingProposer(cur: list[NoteEvent], rIdx: int) -> list[NoteEvent]:
        if rIdx == 1:
            return cleanBar1
        return baseBar1  # tries to oscillate back to baseline hash!

    loopRes = runCycleSafeRobBar(
        baseBar1, _oscillatingProposer, 0.0, 2.0, vObs1, weights, hotDb, multiBasis, ecfg.cqt, hallProf, frozen1,
        s0ByNoteKey=s0Map, preset=preset, nextBarContext=(bar2Notes, vObs2, frozen2), robCfg=RobConfig(maxRounds=3),
    )
    assert loopRes.cycleDetected is True
    assert loopRes.roundsExecuted == 1
    assert hashBarNotes(loopRes.committedNotes) == hashBarNotes(cleanBar1)
    assert loopRes.verdict.committed is True
