from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from engine.calibration.DeTailStore import DeTailStore, MultiDynamicBasis
from engine.Config import CQTConfig, EngineConfig, loadPreset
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
from engine.Schema import DeTailRecord, InstrumentationPreset, NoteEvent, StructureMap
from engine.spectral import NeuralPiano as npMod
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


def _buildSyntheticPianoBasis(dbPath: Path, cqtCfg: CQTConfig) -> MultiDynamicBasis:
    """Build a self-contained synthetic `solo_piano` CQT basis in `tmp_path` (no prod DB dependency)."""
    store = DeTailStore(dbPath)
    nBins = int(cqtCfg.nBins)
    items: list[tuple[DeTailRecord, np.ndarray, np.ndarray]] = []
    for instId in ("piano_rh", "piano_lh"):
        for pitch in (60, 67, 78, 85, 90, 108):
            f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
            baseBin = int(round((pitch - 21) * (cqtCfg.binsPerOctave / 12.0)))
            vec = np.zeros(nBins, dtype=np.float32)
            for mult, amp in ((1, 1.0), (2, 0.4)):
                hb = int(round(baseBin + cqtCfg.binsPerOctave * math.log2(mult)))
                for off, w in ((-1, 0.25), (0, 1.0), (1, 0.25)):
                    if 0 <= hb + off < nBins:
                        vec[hb + off] += float(amp * w)
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            rec = DeTailRecord(
                instrumentId=instId,
                midiPitch=pitch,
                dynamic="mf",
                sampleRate=cqtCfg.sampleRate,
                nCqtBins=nBins,
                spectralCentroidHz=f0 * 1.25,
                attackRms=0.2,
                sustainRms=0.15,
                sustainCqtNorm=1.0,
                tailCqtNorm=0.6,
                tailDecaySec=0.9,
                harmonicRatios=[1.0, 0.4, 0.15, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0, 0.0],
            )
            items.append((rec, vec, vec.copy()))
    store.upsertMany("solo_piano", items)
    return store.loadMultiDynamicBasis("solo_piano", ["piano_rh", "piano_lh"], codecProfile="none", cqtCfg=cqtCfg)


def test_statetensor_open_run_memmap_and_ssa_ownership(tmp_path: Path) -> None:
    """Verify `StateTensor.openRun` auto-cleans memmap temp dir and enforces SSA single-writer slots."""
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((1, 90, 256, 12)).astype(np.float32)
    ymt = rng.standard_normal((1, 16, 4, 128)).astype(np.float16)

    unitRoot = tmp_path / "s04_unit_root"
    unitRoot.mkdir()
    with StateTensor.openRun("s04_unit_run", scratchRoot=unitRoot) as z:
        tempDir = z.tempDir
        assert tempDir is not None and tempDir.exists()
        entry = z.storeTranskunPreUp(0, arr, nFrames=96, beginTimeSec=0.0, forcedStartPos=[0] * 90)
        assert entry.shape == (1, 90, 256, 12)
        loaded = z.loadTranskunPreUp(0)
        assert loaded.dtype == np.float32 and np.array_equal(loaded, arr)
        assert z.storeYourmt3EncRaw(0, ymt) in z.yourmt3Segments.values()
        assert "busBaseline" in SINGLE_WRITER_OWNERS
        z.commitSlot("busBaseline", "DualClockBus", {"ok": True})
        with pytest.raises(PermissionError):
            z.commitSlot("hotSpectralDb", "WrongWriter", None)
        with pytest.raises(RuntimeError):
            z.commitSlot("busBaseline", "DualClockBus", {"dup": True})
    assert tempDir is not None and not tempDir.exists()


def test_statetensor_open_run_cleanup_on_exception(tmp_path: Path) -> None:
    """Verify `StateTensor.openRun` cleans memmap temp dir when an exception escapes the context."""
    arr = np.zeros((1, 90, 256, 12), dtype=np.float32)
    leakedDir: Path | None = None
    excRoot = tmp_path / "s04_exc_root"
    excRoot.mkdir()
    with pytest.raises(ValueError, match="boom"):
        with StateTensor.openRun("s04_exc_run", scratchRoot=excRoot) as z:
            leakedDir = z.tempDir
            z.storeTranskunPreUp(0, arr, nFrames=96, beginTimeSec=0.0, forcedStartPos=[0] * 90)
            raise ValueError("boom")
    assert leakedDir is not None and not leakedDir.exists()


def _verifyAdapterCacheKey(model, cacheKey: tuple[str, str, str], tmp_path: Path):
    """Verify LoRA adapter updates cache key and restores singleton via direct assignment (immune to monkeypatch.undo)."""
    with pytest.raises(FileNotFoundError):
        _loadTranskunModel(device="cpu", adapterPath=tmp_path / "nonexistent_adapter.pt")
    tmpAdapter = tmp_path / "lora_adapter.pt"
    baseCached, baseKey = npMod._CACHED_TRANSKUN, npMod._CACHED_TRANSKUN_KEY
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
        _loadTranskunModel(device="cpu", adapterPath=tmpAdapter)
        adapterKey = getCachedTranskunKey()
        assert adapterKey is not None and adapterKey[1] != "" and adapterKey[0] == cacheKey[0]
    finally:
        tmpAdapter.unlink(missing_ok=True)
        npMod._CACHED_TRANSKUN = baseCached
        npMod._CACHED_TRANSKUN_KEY = baseKey
    return _loadTranskunModel(device="cpu")[0]


def test_adapter_cache_key_restore_avoids_monkeypatch_repoison() -> None:
    """[RF19 / R8-07] Direct restore in finally must never let monkeypatch.undo() re-poison _CACHED_TRANSKUN."""
    origModel, origKey = npMod._CACHED_TRANSKUN, npMod._CACHED_TRANSKUN_KEY
    sentinelBase, sentinelKey = object(), ("base_sha", "", "cpu")
    sentinelPoison, poisonKey = object(), ("base_sha", "deleted_adapter_sha", "cpu")
    try:
        npMod._CACHED_TRANSKUN, npMod._CACHED_TRANSKUN_KEY = sentinelBase, sentinelKey
        with pytest.MonkeyPatch.context():
            baseCached, baseKey = npMod._CACHED_TRANSKUN, npMod._CACHED_TRANSKUN_KEY
            try:
                npMod._CACHED_TRANSKUN, npMod._CACHED_TRANSKUN_KEY = sentinelPoison, poisonKey
            finally:
                npMod._CACHED_TRANSKUN = baseCached
                npMod._CACHED_TRANSKUN_KEY = baseKey
        assert npMod._CACHED_TRANSKUN is sentinelBase
        assert npMod._CACHED_TRANSKUN_KEY == sentinelKey
    finally:
        npMod._CACHED_TRANSKUN, npMod._CACHED_TRANSKUN_KEY = origModel, origKey


def _loadKissinExcerpt() -> tuple[np.ndarray, torch.Tensor]:
    kissinAudio = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind_kissin" / "live_recording.m4a"
    assert kissinAudio.exists(), f"Missing Kissin audio: {kissinAudio}"
    pcm, sr = decodeAudio(kissinAudio, sampleRate=44100)
    excerpt = pcm[int(18.0 * sr) : int(28.0 * sr)].astype(np.float32)
    peak = float(np.max(np.abs(excerpt)))
    if peak > 1e-6 and (peak > 1.0 or peak < 0.25):
        excerpt = (excerpt / peak * 0.90).astype(np.float32)
    return excerpt, torch.from_numpy(excerpt[:, None]).to("cpu")


def _verifyBridgedEventsMatch(bridgedEvents, refEvents) -> None:
    assert len(bridgedEvents) == len(refEvents) and len(bridgedEvents) > 10
    assert [a.pitch for a in bridgedEvents] == [b.pitch for b in refEvents]
    assert max(abs(a.start - b.start) for a, b in zip(bridgedEvents, refEvents)) < 1e-5
    assert max(abs(a.end - b.end) for a, b in zip(bridgedEvents, refEvents)) < 1e-5
    assert max(abs(a.velocity - b.velocity) for a, b in zip(bridgedEvents, refEvents)) < 1e-5


def _verifyPreUpScoresAndMarginals(model, z: StateTensor, x: torch.Tensor, records) -> torch.Tensor:
    entry0 = z.transkunSegments[0]
    hPreUp0 = z.loadTranskunPreUp(0)
    assert hPreUp0.dtype == np.float32 and hPreUp0.shape[:3] == (1, 90, 256)
    sRec, sSkipRec, _ = reconstructScoresFromPreUp(model, hPreUp0, entry0.nFrames)
    sSub, _, _ = reconstructScoresFromPreUp(model, hPreUp0, entry0.nFrames, dirtySyms=[2, 40, 60])
    assert float((sRec[:, :, [2, 40, 60]] - sSub).abs().max().item()) < 1e-5

    frames0 = _sliceFirstSegmentFrames(model, x)
    with torch.no_grad():
        crfLive, _ = model.processFramesBatch(frames0)
    trilMask = torch.tril(torch.ones((entry0.nFrames, entry0.nFrames), dtype=torch.bool)).unsqueeze(-1)
    liveZeroTri = torch.where(trilMask, crfLive.score, torch.zeros_like(crfLive.score))
    assert float((liveZeroTri - sRec).abs().max().item()) < 1e-5
    assert float((crfLive.noiseScore - sSkipRec).abs().max().item()) < 1e-5

    pOnsets = [r.pOnset for r in records]
    assert len(pOnsets) > 10 and all(0.0 <= p <= 1.0 for p in pOnsets)
    assert max(pOnsets) >= 0.90 and len({round(p, 4) for p in pOnsets}) > 1
    return frames0


def _verifyPreUpSegmentParity(model, x: torch.Tensor, parityRoot: Path) -> torch.Tensor:
    with torch.no_grad():
        refEvents = model.transcribe(x, discardSecondHalf=False)
    with StateTensor.openRun("s04_parity_run", scratchRoot=parityRoot) as z:
        bridgedEvents, records = transcribeWithCacheAndPosteriors(model, x, stateTensor=z, computeMarginals=True)
        assert len(model.backbone.upConv1dSkip._forward_pre_hooks) == 0
        _verifyBridgedEventsMatch(bridgedEvents, refEvents)
        return _verifyPreUpScoresAndMarginals(model, z, x, records)


def _sliceFirstSegmentFrames(model, x: torch.Tensor) -> torch.Tensor:
    padSamples = math.ceil(8.0 * model.fs)
    xPad = torch.nn.functional.pad(x.transpose(-1, -2), (padSamples, padSamples))
    segSize = math.ceil(16.0 * model.fs)
    curSlice = xPad[:, :segSize]
    if curSlice.shape[-1] < segSize:
        curSlice = torch.nn.functional.pad(curSlice, (0, segSize - curSlice.shape[-1]))
    return makeFrame(curSlice, model.hopSize, model.windowSize).unsqueeze(0)


def _assertVariedConfidences(vals: list[float]) -> None:
    assert all(0.0 <= c <= 1.0 for c in vals)
    assert len({round(c, 3) for c in vals}) >= 3


def _verifySplitHandConfidences(rawNotes: list[RawPianoNote]) -> None:
    assert all(rn.confidence is not None for rn in rawNotes)
    _assertVariedConfidences([float(rn.confidence or 0.0) for rn in rawNotes])
    splitNotes = splitPianoHandsDp(rawNotes, rhId="piano_rh", lhId="piano_lh")
    assert len(splitNotes) == len(rawNotes)
    _assertVariedConfidences([n.confidence for n in splitNotes])
    assert not all(abs(n.confidence - 0.92) < 1e-6 for n in splitNotes)
    assert not all(abs(n.confidence - 0.88) < 1e-6 for n in splitNotes)


def _verifyCalibratedConfidenceFlow(excerpt: np.ndarray) -> None:
    rawNotes, _ = transcribePianoRawTranskun(excerpt, sampleRate=44100)
    _verifySplitHandConfidences(rawNotes)
    pianoSpec = loadPreset("solo_piano").instruments[0].model_copy(update={"id": "piano_single"})
    singlePreset = InstrumentationPreset(
        name="solo_clavichord_test",
        description="Solo Test",
        instruments=[pianoSpec],
    )
    struct = StructureMap(
        sourcePath="kissin_bar5_10s.m4a", sampleRate=44100, durationSec=10.0, globalTempoBpm=120.0, segments=[]
    )
    singleGraph, _ = transcribeSoloPianoNeural(excerpt, struct, singlePreset, sampleRate=44100)
    assert len(singleGraph.notes) == len(rawNotes)
    assert not all(abs(n.confidence - 0.92) < 1e-6 for n in singleGraph.notes)


@pytest.mark.live_weights
@pytest.mark.live_assets
def test_transkun_pre_up_parity_hook_cleanup_cache_key_and_b2_calibrated_confidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verify:
      1. Cache key `(ckpt_sha256, adapter_sha256, device)` + `useGradientCheckpoint == False`.
      2. `Delta S = 0` parity `< 1e-5` vs `model.transcribe()` AND `reconstructScoresFromPreUp` `< 1e-5`.
      3. `try...finally: hook.remove()` leaves 0 hooks on `upConv1dSkip` even on exception.
      4. B2 fixed: calibrated `P_onset(+-1)` replaces static `0.92/0.88` in `NeuralPiano` & `PianoHandSplitter`.
    """
    origCached, origCachedKey = npMod._CACHED_TRANSKUN, npMod._CACHED_TRANSKUN_KEY
    try:
        model, fs = _loadTranskunModel(device="cpu")
        assert fs == 44100 and model.backbone.useGradientCheckpoint is False
        cacheKey = getCachedTranskunKey()
        assert cacheKey is not None and len(cacheKey) == 3
        assert len(cacheKey[0]) == 64 and cacheKey[1] == "" and cacheKey[2] == "cpu"

        model = _verifyAdapterCacheKey(model, cacheKey, tmp_path)
        excerpt, x = _loadKissinExcerpt()
        parityRoot = tmp_path / "parity_scratch"
        parityRoot.mkdir()
        frames0 = _verifyPreUpSegmentParity(model, x, parityRoot)

        def _boom(_frames):
            raise RuntimeError("simulated_forward_failure")

        with monkeypatch.context() as mp:
            mp.setattr(model, "processFramesBatch", _boom)
            with pytest.raises(RuntimeError, match="simulated_forward_failure"):
                extractSegmentWithPreUpCache(model, frames0)
            assert len(model.backbone.upConv1dSkip._forward_pre_hooks) == 0

        _verifyCalibratedConfidenceFlow(excerpt)
    finally:
        npMod._CACHED_TRANSKUN = origCached
        npMod._CACHED_TRANSKUN_KEY = origCachedKey


def test_r3_orchestration_prior_wired_into_transcribe_solo_piano(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify R3: `transcribeSoloPianoNeural` forwards `prior` into `splitPianoHandsDp` & honors `description`."""
    rawNotes = [
        RawPianoNote(midiPitch=58, onsetSec=0.0, offsetSec=0.5, velocity=80, confidence=0.97),
        RawPianoNote(midiPitch=60, onsetSec=0.4, offsetSec=0.9, velocity=80, confidence=0.95),
    ]
    prior = OrchestrationPrior(presetName="solo_piano")
    seenCalls: list[tuple[str, str, OrchestrationPrior | None]] = []
    realSplit = npMod.splitPianoHandsDp

    def spySplit(
        notes: list[RawPianoNote],
        rhId: str = "piano_rh",
        lhId: str = "piano_lh",
        prior: OrchestrationPrior | None = None,
        **kwargs,
    ) -> list[NoteEvent]:
        seenCalls.append((rhId, lhId, prior))
        return realSplit(notes, rhId=rhId, lhId=lhId, prior=prior, **kwargs)

    monkeypatch.setattr(npMod, "transcribePianoRawTranskun", lambda **kwargs: (rawNotes, []))
    monkeypatch.setattr(npMod, "splitPianoHandsDp", spySplit)

    struct = StructureMap(
        sourcePath="r3_unit.wav", sampleRate=44100, durationSec=2.0, globalTempoBpm=120.0, segments=[]
    )
    graph, pedals = transcribeSoloPianoNeural(
        audio=np.zeros(4096, dtype=np.float32),
        structure=struct,
        preset=loadPreset("solo_piano"),
        sampleRate=44100,
        prior=prior,
    )
    assert pedals == []
    assert seenCalls == [("piano_rh", "piano_lh", prior)], f"R3 prior was not forwarded: {seenCalls}"
    assert [n.confidence for n in graph.notes] == [0.97, 0.95]

    # Single-staff preset schema uses `description` (extra='forbid' rejects fictitious `displayName`)
    pianoSpec = loadPreset("solo_piano").instruments[0].model_copy(update={"id": "piano_single"})
    singlePreset = InstrumentationPreset(
        name="solo_clavichord_test",
        description="Solo Test",
        instruments=[pianoSpec],
    )
    singleGraph, _ = transcribeSoloPianoNeural(
        audio=np.zeros(4096, dtype=np.float32),
        structure=struct,
        preset=singlePreset,
        sampleRate=44100,
        prior=prior,
    )
    assert [n.confidence for n in singleGraph.notes] == [0.97, 0.95]

    # Verify default manual RawPianoNote (confidence=None) uses neutral 0.5, NOT hardcoded 0.92
    manualSplit = realSplit(
        [RawPianoNote(midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80)],
        rhId="piano_rh",
        lhId="piano_lh",
    )
    assert manualSplit[0].confidence == 0.5


@dataclass(frozen=True)
class _RobTestCtx:
    baseBar1: list[NoteEvent]
    cleanBar1: list[NoteEvent]
    bar2Notes: list[NoteEvent]
    nC4: NoteEvent
    nG4: NoteEvent
    vObs1: np.ndarray
    vObs2: np.ndarray
    weights: np.ndarray
    calOnes: np.ndarray
    hotDb: object
    multiBasis: MultiDynamicBasis
    ecfg: EngineConfig
    hallProf: HallAcousticProfile
    busCfg: DualClockBusConfig
    frozen1: object
    frozen2: object
    s0Map: dict[tuple[int, int], float]
    preset: InstrumentationPreset


def _buildRobTestCtx(tmp_path: Path) -> _RobTestCtx:
    ecfg = EngineConfig()
    preset = loadPreset("solo_piano")
    multiBasis = _buildSyntheticPianoBasis(tmp_path / "rob_cal.sqlite", ecfg.cqt)
    sr = ecfg.cqt.sampleRate
    t = np.arange(int(4.0 * sr), dtype=np.float64) / float(sr)
    y = np.zeros_like(t)
    for pitch, t0, t1 in ((60, 0.0, 1.8), (67, 0.0, 1.8), (60, 2.0, 3.8)):
        f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        mask = (t >= t0) & (t < t1)
        env = np.exp(-1.2 * np.maximum(0.0, t[mask] - t0))
        y[mask] += 0.25 * env * (np.sin(2 * math.pi * f0 * t[mask]) + 0.4 * np.sin(4 * math.pi * f0 * t[mask]))
    hallProf = HallAcousticProfile(rt60Sec=1.5, hfDampingRatio=0.70, wetDryRatio=0.35, hallClass="concert_hall")
    hotDb = buildHotSpectralDb(y.astype(np.float32), ecfg.cqt, hallProfile=hallProf)
    F = hotDb.vCqt.shape[0]
    weights, calOnes = np.ones(F, dtype=np.float64), np.ones(F, dtype=np.float64)
    fsec = ecfg.cqt.frameDurationSec
    fBar1End = int(round(2.0 / fsec))
    fBar2End = min(hotDb.vCqt.shape[1], int(round(4.0 / fsec)))
    vObs1, vObs2 = hotDb.vCqt[:, :fBar1End], hotDb.vCqt[:, fBar1End:fBar2End]

    nC4 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.8, velocity=86, confidence=0.99)
    nG4 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.0, offsetSec=1.8, velocity=86, confidence=0.99)
    nGhost = NoteEvent(instrumentId="piano_rh", midiPitch=78, onsetSec=0.1, offsetSec=1.6, velocity=95, confidence=0.45)
    baseBar1, cleanBar1 = [nC4, nG4, nGhost], [nC4, nG4]
    bar2Notes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=2.0, offsetSec=3.8, velocity=86, confidence=0.99)]

    busCfg = DualClockBusConfig(enableDiscreteRefinement=False, enableEqTilt=False, enableOuterMs4=False)
    solve1 = _solveInnerKrasnoselskiiMann(
        baseBar1, 0.0, vObs1, np.zeros(F), weights, calOnes, multiBasis, ecfg.cqt, hallProf, busCfg
    )
    frozen1 = captureFrozenBarNuisance(1, 0.0, 2.0, solve1, np.zeros(F), calOnes)
    solve2 = _solveInnerKrasnoselskiiMann(
        bar2Notes, 2.0, vObs2, frozen1.carryOut, weights, calOnes, multiBasis, ecfg.cqt, hallProf, busCfg
    )
    frozen2 = captureFrozenBarNuisance(2, 2.0, 4.0, solve2, frozen1.carryOut, calOnes)
    s0Map = {(60, 0): 4.5, (67, 0): 4.2, (78, 4): -2.5, (85, 20): -8.5}
    return _RobTestCtx(
        baseBar1, cleanBar1, bar2Notes, nC4, nG4, vObs1, vObs2, weights, calOnes,
        hotDb, multiBasis, ecfg, hallProf, busCfg, frozen1, frozen2, s0Map, preset,
    )


def _verifyG1AndG2Gates(ctx: _RobTestCtx) -> None:
    rA, _, _ = evaluateFrozenNuisanceResidual(ctx.baseBar1, 0.0, ctx.vObs1, ctx.weights, ctx.multiBasis, ctx.ecfg.cqt, ctx.hallProf, ctx.frozen1)
    rB, _, _ = evaluateFrozenNuisanceResidual(ctx.cleanBar1, 0.0, ctx.vObs1, ctx.weights, ctx.multiBasis, ctx.ecfg.cqt, ctx.hallProf, ctx.frozen1)
    assert rB < rA
    verdictOk, _ = evaluateRob4Gate(
        ctx.baseBar1, ctx.cleanBar1, 0.0, 2.0, ctx.vObs1, ctx.weights, ctx.hotDb, ctx.multiBasis, ctx.ecfg.cqt, ctx.hallProf, ctx.frozen1,
        s0ByNoteKey=ctx.s0Map, preset=ctx.preset, nextBarContext=(ctx.bar2Notes, ctx.vObs2, ctx.frozen2),
    )
    assert verdictOk.committed and verdictOk.g1GlobalPass and verdictOk.g2NarrowbandPass
    assert verdictOk.g3PlayabilityPass and verdictOk.g4CarryInPass
    vExtrap, _ = evaluateRob4Gate(
        ctx.baseBar1, ctx.cleanBar1, 0.0, 2.0, ctx.vObs1, ctx.weights, ctx.hotDb, ctx.multiBasis, ctx.ecfg.cqt, ctx.hallProf, ctx.frozen1,
        s0ByNoteKey=ctx.s0Map, preset=ctx.preset, robCfg=RobConfig(extrapolatedPitches=(78,)),
    )
    assert not vExtrap.committed and not vExtrap.g2NarrowbandPass and "extrapolated" in vExtrap.rejectReason
    nHigh = NoteEvent(instrumentId="piano_rh", midiPitch=108, onsetSec=0.2, offsetSec=1.2, velocity=70)
    vHighFbw, _ = evaluateRob4Gate(
        ctx.cleanBar1 + [nHigh], ctx.cleanBar1, 0.0, 2.0, ctx.vObs1, ctx.weights, ctx.hotDb, ctx.multiBasis, ctx.ecfg.cqt, ctx.hallProf, ctx.frozen1,
        robCfg=RobConfig(codecBandwidthHz=3000.0),
    )
    assert not vHighFbw.committed and not vHighFbw.g2NarrowbandPass and "codec_fbw" in vHighFbw.rejectReason
    nLowS0 = NoteEvent(instrumentId="piano_rh", midiPitch=85, onsetSec=0.5, offsetSec=1.0, velocity=70)
    vLowS0, _ = evaluateRob4Gate(
        ctx.cleanBar1, ctx.cleanBar1 + [nLowS0], 0.0, 2.0, ctx.vObs1, ctx.weights, ctx.hotDb, ctx.multiBasis, ctx.ecfg.cqt, ctx.hallProf, ctx.frozen1,
        s0ByNoteKey=ctx.s0Map, preset=ctx.preset,
    )
    assert not vLowS0.committed and not vLowS0.g2NarrowbandPass


def _verifyG4AndG3Rejections(ctx: _RobTestCtx) -> None:
    F = len(ctx.weights)
    nLateTail = NoteEvent(instrumentId="piano_rh", midiPitch=78, onsetSec=1.55, offsetSec=2.0, velocity=105, confidence=0.45)
    baseBar1Late = [ctx.nC4, ctx.nG4, nLateTail]
    solve1Late = _solveInnerKrasnoselskiiMann(
        baseBar1Late, 0.0, ctx.vObs1, np.zeros(F), ctx.weights, ctx.calOnes, ctx.multiBasis, ctx.ecfg.cqt, ctx.hallProf, ctx.busCfg
    )
    frozen1Late = captureFrozenBarNuisance(1, 0.0, 2.0, solve1Late, np.zeros(F), ctx.calOnes)
    frozen2Carry = replace(ctx.frozen2, betaCarry=1.0)
    _, vHat2WithCarry, _ = evaluateFrozenNuisanceResidual(
        [], 2.0, ctx.vObs2, ctx.weights, ctx.multiBasis, ctx.ecfg.cqt, ctx.hallProf, frozen2Carry, carryVecOverride=frozen1Late.carryOut
    )
    verdictG4, _ = evaluateRob4Gate(
        baseBar1Late, ctx.cleanBar1, 0.0, 2.0, ctx.vObs1, ctx.weights, ctx.hotDb, ctx.multiBasis, ctx.ecfg.cqt, ctx.hallProf, frozen1Late,
        s0ByNoteKey=ctx.s0Map, preset=ctx.preset, nextBarContext=([], vHat2WithCarry, frozen2Carry),
        robCfg=RobConfig(carryRt60Min=0.8),
    )
    assert not verdictG4.committed and not verdictG4.g4CarryInPass
    assert verdictG4.nextBarRegression > 0.0 and "g4_next_bar_carry_regressed" in verdictG4.rejectReason

    nWide = NoteEvent(instrumentId="piano_rh", midiPitch=90, onsetSec=0.0, offsetSec=1.0, velocity=80)
    vSpan, _ = evaluateRob4Gate(
        ctx.cleanBar1, ctx.cleanBar1 + [nWide], 0.0, 2.0, ctx.vObs1, ctx.weights, ctx.hotDb, ctx.multiBasis, ctx.ecfg.cqt, ctx.hallProf, ctx.frozen1,
        preset=ctx.preset,
    )
    assert not vSpan.committed and not vSpan.g3PlayabilityPass and "hand_span" in vSpan.rejectReason

    nFragA = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.60, velocity=86)
    nFragB = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.61, offsetSec=1.80, velocity=86)
    vFrag, _ = evaluateRob4Gate(
        ctx.cleanBar1, [nFragA, nFragB, ctx.nG4], 0.0, 2.0, ctx.vObs1, ctx.weights, ctx.hotDb, ctx.multiBasis, ctx.ecfg.cqt, ctx.hallProf, ctx.frozen1,
        preset=ctx.preset,
    )
    assert not vFrag.committed and not vFrag.g3PlayabilityPass and "fragmented" in vFrag.rejectReason


def test_4gate_frozen_nuisance_rob_gates_and_cycle_guard(tmp_path: Path) -> None:
    """
    Verify all 4 Frozen-Nuisance ROB gates (G1, G2, G3, G4), strict anchoring to un-gated `S_0`,
    frozen `diag_0`, `seenHashes` cycle detection, `bestCandidate` register, and `R_max <= 3`.
    """
    with pytest.raises(ValidationError):
        RobConfig(maxRounds=4)
    ctx = _buildRobTestCtx(tmp_path)
    assert ctx.frozen1.diag0.shape == (len(ctx.weights),)
    _verifyG1AndG2Gates(ctx)
    _verifyG4AndG3Rejections(ctx)

    def _oscillatingProposer(cur: list[NoteEvent], rIdx: int) -> list[NoteEvent]:
        return ctx.cleanBar1 if rIdx == 1 else ctx.baseBar1

    loopRes = runCycleSafeRobBar(
        ctx.baseBar1, _oscillatingProposer, 0.0, 2.0, ctx.vObs1, ctx.weights, ctx.hotDb, ctx.multiBasis,
        ctx.ecfg.cqt, ctx.hallProf, ctx.frozen1, s0ByNoteKey=ctx.s0Map, preset=ctx.preset,
        nextBarContext=(ctx.bar2Notes, ctx.vObs2, ctx.frozen2), robCfg=RobConfig(maxRounds=3),
    )
    assert loopRes.cycleDetected is True and loopRes.roundsExecuted == 1
    assert hashBarNotes(loopRes.committedNotes) == hashBarNotes(ctx.cleanBar1)
    assert loopRes.verdict.committed is True
