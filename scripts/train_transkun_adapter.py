"""Train & CPU-preflight the Transkun V2 `downConvSkip (8,4)` + encoder[4..5] LoRA adapter (`Wave T5a/T5b`)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from engine.Config import resolveFfmpegPath
from engine.coupled.StateTensor import StateTensor
from engine.coupled.TranskunCacheBridge import reconstructScoresFromPreUp, transcribeWithCacheAndPosteriors
from engine.dna.CorpusCatalog import isHeldOutPath
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import HallAcousticProfile, applyHallConvolution
from engine.neural.transkun.CRF.NeuralSemiCRFInterval import NeuralSemiCRFInterval
from engine.neural.transkun.Data import Note, parseMIDIFile, resolveOverlapping
from engine.neural.transkun.ModelTransformer import _MIN_NORM_STD, _applyPedalMask, _prepareBatchIntervals
from engine.neural.transkun.Util import makeFrame
from engine.spectral.NeuralPiano import _loadTranskunModel
from engine.spectral.TranskunAdapter import (
    attachTranskunTrainableAdapter,
    extractTranskunAdapterStateDict,
)

HOLDOUT_TOKENS: tuple[str, ...] = (
    "bwv_846", "bwv_856", "bwv_866", "beethoven_14_3", "beethoven_piano_sonatas_14_3",
    "moonlight", "op_27_2", "pour_le_piano", "winter_wind", "25_11", "volodos",
    "turkish_march", "k331", "yuja", "bumblebee", "mozart_12_1", "mozart_12_2", "mozart_12_3",
    "mozart_piano_sonatas_12_", "k332", "ballades_1", "ballade_1", "op_23", "kissin",
)
AUDIO_EXTS: frozenset[str] = frozenset({".wav", ".flac", ".mp3", ".m4a", ".ogg"})


@dataclass(frozen=True)
class PairedTrackEntry:
    audioPath: Path
    midiPath: Path
    hasRealPedal: bool
    sourceTag: str


def isTranskunHoldoutPath(pathOrName: str) -> bool:
    """Strict holdout barrier combining `CorpusCatalog.isHeldOutPath` and virtuoso/benchmark tokens."""
    low = str(pathOrName).lower().replace("-", "_").replace(" ", "_")
    return bool(isHeldOutPath(str(pathOrName)) or any(tok in low for tok in HOLDOUT_TOKENS))


def _applyBiquadShelf(audio: np.ndarray, sampleRate: int, cutoffHz: float, gainDb: float, highShelf: bool) -> np.ndarray:
    if abs(gainDb) < 0.25 or audio.size == 0:
        return audio
    nyq = 0.5 * float(sampleRate)
    normCut = float(np.clip(cutoffHz / max(nyq, 1.0), 0.01, 0.90))
    sos = butter(2, normCut, btype="highpass" if highShelf else "lowpass", output="sos")
    band = sosfilt(sos, audio.astype(np.float64))
    scale = (10.0 ** (gainDb / 20.0)) - 1.0
    return (audio.astype(np.float64) + scale * band).astype(np.float32)


def _applyCodecPass(audio: np.ndarray, sampleRate: int, bitrateKbps: int) -> np.ndarray:
    import soundfile as sf
    ffmpeg = resolveFfmpegPath()
    with tempfile.TemporaryDirectory() as tmp:
        inWav = Path(tmp) / "in.wav"
        encOpus = Path(tmp) / "enc.ogg"
        sf.write(str(inWav), np.clip(audio, -1.0, 1.0).astype(np.float32), int(sampleRate), subtype="PCM_16")
        cmd = [str(ffmpeg), "-y", "-nostdin", "-v", "error", "-i", str(inWav), "-c:a", "libopus", "-b:a", f"{int(bitrateKbps)}k", str(encOpus)]
        subprocess.run(cmd, check=True, timeout=60)
        dec, _ = decodeAudio(encOpus, sampleRate=sampleRate)
    if dec.size >= audio.size:
        return dec[: audio.size].astype(np.float32)
    out = np.zeros(audio.size, dtype=np.float32)
    out[: dec.size] = dec
    return out


def _applyPitchShift(y: np.ndarray, augNotes: list[Note], sampleRate: int, rng: np.random.Generator, maxCents: float) -> np.ndarray:
    cents = float(rng.uniform(-maxCents, maxCents))
    if abs(cents) < 2.0:
        return y
    ratio = 2.0 ** (cents / 1200.0)
    out = soxr.resample(y, float(sampleRate) * ratio, float(sampleRate), quality="HQ").astype(np.float32)
    invRatio = 1.0 / ratio
    for n in augNotes:
        n.start = max(0.0, float(n.start) * invRatio)
        n.end = max(n.start + 1e-3, float(n.end) * invRatio)
    return out


def _applyAdditiveNoise(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    snrDb = float(rng.uniform(24.0, 44.0))
    sigRms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-8)
    noiseRms = sigRms / (10.0 ** (snrDb / 20.0))
    noise = rng.standard_normal(y.size).astype(np.float32)
    if rng.random() < 0.5:
        sos = butter(1, 0.15, btype="lowpass", output="sos")
        noise = sosfilt(sos, noise).astype(np.float32)
    noise = noise * (noiseRms / float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)) + 1e-8))
    return (y + noise).astype(np.float32)


def augmentPianoAudioAndNotes(
    audio: np.ndarray,
    notes: list[Note],
    sampleRate: int,
    rng: np.random.Generator,
    *,
    maxPitchShiftCents: float = 25.0,
    enableHallRir: bool = True,
    enableEq: bool = True,
    enableNoise: bool = True,
    enableCodecAug: bool = False,
) -> tuple[np.ndarray, list[Note]]:
    """Pure `soxr` + `scipy` + `HallReverb` augmentation keeping note timestamps aligned under pitch resampling."""
    y = np.asarray(audio, dtype=np.float32).copy()
    augNotes = [Note(n.start, n.end, n.pitch, n.velocity, n.hasOnset, n.hasOffset) for n in notes]
    if y.size == 0:
        return y, augNotes
    if maxPitchShiftCents > 0.0 and rng.random() < 0.75:
        y = _applyPitchShift(y, augNotes, sampleRate, rng, maxPitchShiftCents)
        augNotes = resolveOverlapping(augNotes)
    if enableEq and rng.random() < 0.75:
        y = _applyBiquadShelf(y, sampleRate, float(rng.uniform(120.0, 320.0)), float(rng.uniform(-4.5, 4.5)), highShelf=False)
        y = _applyBiquadShelf(y, sampleRate, float(rng.uniform(2200.0, 5200.0)), float(rng.uniform(-5.5, 4.5)), highShelf=True)
    if enableHallRir and rng.random() < 0.80:
        prof = HallAcousticProfile(
            rt60Sec=float(rng.uniform(0.45, 2.35)), preDelayMs=float(rng.uniform(8.0, 34.0)),
            wetDryRatio=float(rng.uniform(0.14, 0.52)), hfDampingRatio=float(rng.uniform(0.45, 0.85)),
        )
        y = applyHallConvolution(y, prof, sampleRate=sampleRate).astype(np.float32)
    if enableNoise and rng.random() < 0.75:
        y = _applyAdditiveNoise(y, rng)
    if enableCodecAug and rng.random() < 0.25:
        y = _applyCodecPass(y, sampleRate, int(rng.choice([64, 96, 128])))
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.98:
        y = (y * (0.95 / peak)).astype(np.float32)
    return y, augNotes


def collectMaestroEntries(maestroDir: Path, split: str = "train") -> list[PairedTrackEntry]:
    csvPath = maestroDir / "maestro-v3.0.0.csv"
    if not csvPath.is_file():
        raise FileNotFoundError(f"MAESTRO metadata CSV missing at {csvPath}")
    out: list[PairedTrackEntry] = []
    with csvPath.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("split", "")).strip() != split:
                continue
            aud = maestroDir / str(row["audio_filename"])
            mid = maestroDir / str(row["midi_filename"])
            tag = f"{row.get('canonical_composer', '')} {row.get('canonical_title', '')} {aud.name}"
            if isTranskunHoldoutPath(tag) or not (aud.is_file() and mid.is_file()):
                continue
            out.append(PairedTrackEntry(audioPath=aud, midiPath=mid, hasRealPedal=True, sourceTag="maestro"))
    return out


def collectSyntheticPairedEntries(pairedDir: Path) -> list[PairedTrackEntry]:
    if not pairedDir.is_dir():
        raise FileNotFoundError(f"Synthetic paired directory missing at {pairedDir}")
    out: list[PairedTrackEntry] = []
    for mid in sorted(pairedDir.rglob("*.mid")):
        if isTranskunHoldoutPath(str(mid)):
            continue
        aud = next((mid.with_suffix(ext) for ext in AUDIO_EXTS if mid.with_suffix(ext).is_file()), None)
        if aud is not None:
            out.append(PairedTrackEntry(audioPath=aud, midiPath=mid, hasRealPedal=False, sourceTag="synthetic"))
    return out


def _extractClipNotes(notes: list[Note], startSec: float, endSec: float) -> list[Note]:
    out: list[Note] = []
    for n in notes:
        if n.end <= startSec or n.start >= endSec:
            continue
        s = max(0.0, float(n.start) - startSec)
        e = min(endSec - startSec, float(n.end) - startSec)
        if e - s < 0.015:
            continue
        hasOn = bool(n.hasOnset and n.start >= startSec - 1e-4)
        hasOff = bool(n.hasOffset and n.end <= endSec + 1e-4)
        out.append(Note(s, e, int(n.pitch), int(n.velocity), hasOn, hasOff))
    out.sort(key=lambda x: (x.start, x.end, x.pitch))
    return resolveOverlapping(out)


def computeAdapterBatchLoss(
    model: Any,
    xBatch: torch.Tensor,
    notesBatch: list[list[Note]],
    pedalMask: torch.Tensor,
    *,
    useBf16: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run `fp32` STFT -> optional `bf16` Backbone (`A-F3`) -> exact `fp32` Semi-CRF (`A-F4`) + `pedalMask` (`H-15`)."""
    nBatch = int(xBatch.shape[0])
    device = xBatch.device
    deviceType = "cuda" if device.type == "cuda" else "cpu"

    xT = xBatch.transpose(-1, -2).float()
    framesBatch = makeFrame(xT, model.hopSize, model.windowSize)
    if framesBatch.ndim == 3:
        framesBatch = framesBatch.unsqueeze(1)
    nFrame = int(framesBatch.shape[-2])
    mean = torch.mean(framesBatch, dim=[1, 2, 3], keepdim=True)
    std = torch.std(framesBatch, dim=[1, 2, 3], keepdim=True)
    framesNorm = (framesBatch - mean) / torch.clamp(std, min=_MIN_NORM_STD)
    features = model.framewiseFeatureExtractor(framesNorm).contiguous()
    nCh = int(features.shape[1])
    featuresFlat = features.reshape(nBatch * nCh, *features.shape[-3:])
    targetIdx = torch.tensor(model.targetMIDIPitch, device=device)

    with torch.amp.autocast(device_type=deviceType, dtype=torch.bfloat16, enabled=bool(useBf16)):
        ctxRaw = model.backbone(featuresFlat, outputIndices=targetIdx)

    with torch.amp.autocast(device_type=deviceType, enabled=False):
        ctxBatch = ctxRaw.float()
        sBatch, sSkipBatch = model.scorer(ctxBatch)
        crfBatch = NeuralSemiCRFInterval(sBatch.flatten(-2, -1), sSkipBatch.flatten(-2, -1))
        intervalsBatch, intervalsFlat, velocityBatch, ofRefGT, ofPresGT = _prepareBatchIntervals(
            notesBatch, float(model.hopSize) / float(model.fs), model.targetMIDIPitch, nFrame - 1
        )
        logProb = (crfBatch.evalPath(intervalsFlat) - crfBatch.computeLogZ()).reshape(nBatch, -1)
        if sum(len(t) for t in intervalsFlat) > 0:
            ctxA, ctxB, symIdx, scatterIdx = model.fetchIntervalFeaturesBatch(ctxBatch, intervalsBatch)
            attrIn = torch.cat([ctxA, ctxB, ctxA * ctxB], dim=-1)
            logitsVel = F.log_softmax(model.velocityPredictor(attrIn), dim=-1)
            velT = torch.tensor(velocityBatch, dtype=torch.long, device=device).clamp(0, 127)
            lpVel = torch.gather(logitsVel, dim=-1, index=velT.unsqueeze(-1)).squeeze(-1)
            tpT = torch.tensor(model.targetMIDIPitch, dtype=torch.long, device=device)
            lpVel = lpVel * (tpT[symIdx] >= 0).to(dtype=lpVel.dtype)
            ofRefT = torch.tensor(ofRefGT, device=device, dtype=torch.float32).clamp(-0.5, 0.5) * 0.99 + 0.5
            ofPresT = torch.tensor(ofPresGT, device=device, dtype=torch.float32)
            ofVal, ofPres = model.refinedOFPredictor(attrIn).chunk(2, dim=-1)
            lpOf = torch.distributions.ContinuousBernoulli(logits=ofVal).log_prob(ofRefT).sum(-1)
            lpPres = torch.distributions.Bernoulli(logits=ofPres).log_prob(ofPresT).sum(-1)
            logProb = logProb.reshape(-1).scatter_add(-1, scatterIdx, (lpVel + lpOf + lpPres).to(dtype=logProb.dtype))
        logProb = _applyPedalMask(logProb.reshape(nBatch, -1), model.targetMIDIPitch, pedalMask)
        loss = -logProb.mean()
    return loss, {"loss": float(loss.detach().item()), "nFrames": float(nFrame)}


def synthesizeSmokeClip(
    durationSec: float, sampleRate: int, noteSpecs: list[tuple[float, float, int, int]], withPedal: bool = False,
) -> tuple[np.ndarray, list[Note]]:
    nSamp = int(round(durationSec * sampleRate))
    y = np.zeros(nSamp, dtype=np.float64)
    notes: list[Note] = []
    for t0, t1, pitch, vel in noteSpecs:
        i0, i1 = max(0, int(round(t0 * sampleRate))), min(nSamp, int(round(t1 * sampleRate)))
        if i1 <= i0 + 64:
            continue
        t = np.arange(i1 - i0, dtype=np.float64) / float(sampleRate)
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        amp = 0.25 * (float(vel) / 127.0)
        env = np.minimum(1.0, t / 0.008) * np.exp(-t * 3.5)
        sig = amp * env * (np.sin(2.0 * np.pi * f0 * t) + 0.35 * np.sin(4.0 * np.pi * f0 * t))
        y[i0:i1] += sig
        notes.append(Note(t0, t1, int(pitch), int(vel), True, True))
    if withPedal:
        notes.append(Note(0.15, max(0.6, durationSec - 0.3), -64, 100, True, True))
    notes.sort(key=lambda x: (x.start, x.end, x.pitch))
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.9:
        y = y * (0.85 / peak)
    return y.astype(np.float32), notes


def _auditGradientIsolation(model: Any) -> dict[str, float]:
    frozenWithGrad = [name for name, p in model.named_parameters() if (not p.requires_grad) and (p.grad is not None)]
    if frozenWithGrad:
        raise RuntimeError(f"Frozen parameters unexpectedly received gradients: {frozenWithGrad[:5]}")
    downSkipGrad = float(model.backbone.downConvSkip.weight.grad.abs().sum().item())
    if not (math.isfinite(downSkipGrad) and downSkipGrad > 0.0):
        raise RuntimeError(f"downConvSkip weight grad is non-finite or zero: {downSkipGrad}")
    loraGrads: list[float] = []
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None and ".lora_" in name:
            loraGrads.append(float(p.grad.abs().sum().item()))
    if not loraGrads or not all(math.isfinite(g) for g in loraGrads) or max(loraGrads) <= 0.0:
        raise RuntimeError(f"Encoder[4..5] LoRA gradients missing or zero: {loraGrads[:6]}")
    return {"downSkipGradSum": downSkipGrad, "maxLoraGradSum": max(loraGrads), "nLoraTensorsWithGrad": float(len(loraGrads))}


def _runTwoSmokeTrainSteps(
    trainModel: Any, xPair: torch.Tensor, notesBatch: list[list[Note]], useBf16: bool,
) -> tuple[list[float], dict[str, float]]:
    trainModel.train()
    trainModel.backbone.useGradientCheckpoint = True
    params = [p for p in trainModel.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-2)
    pedalMask = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
    losses: list[float] = []
    gradAudit: dict[str, float] = {}
    for _step in range(2):
        opt.zero_grad(set_to_none=True)
        loss, _ = computeAdapterBatchLoss(trainModel, xPair, notesBatch, pedalMask, useBf16=useBf16)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Non-finite training loss: {loss}")
        loss.backward()
        gradAudit = _auditGradientIsolation(trainModel)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach().item()))
    return losses, gradAudit


def _verifyReloadedCacheBridge(reloadedModel: Any, clip: np.ndarray, sr: int) -> tuple[int, int]:
    with tempfile.TemporaryDirectory() as tmp:
        with StateTensor.openRun("t5a_smoke", sampleRate=sr, durationSec=2.5, scratchRoot=Path(tmp)) as z:
            decoded, posteriors = transcribeWithCacheAndPosteriors(
                model=reloadedModel, x=torch.from_numpy(clip).unsqueeze(-1), stateTensor=z, computeMarginals=True,
            )
            seg0 = z.loadTranskunPreUp(0)
            sSub, sSkip, _ = reconstructScoresFromPreUp(reloadedModel, seg0, z.transkunSegments[0].nFrames)
            hookCount = len(reloadedModel.backbone.upConv1dSkip._forward_pre_hooks)
            if hookCount != 0 or not bool(torch.isfinite(sSub).all()) or not bool(torch.isfinite(sSkip).all()):
                raise RuntimeError(f"Post-reload cache bridge integrity failed: hooks={hookCount}")
    return len(decoded), len(posteriors)


def runCpuPreflightSmokeTest(outAdapterPath: Path, *, useBf16: bool = False) -> dict[str, Any]:
    """`$0` CPU pre-flight: zero-init parity, 2-step gradient audit, save/reload `.safetensors`, and Segment-0 hook check."""
    import copy
    t0 = time.perf_counter()
    baseModel, sr = _loadTranskunModel(device="cpu")
    clipA, notesA = synthesizeSmokeClip(
        2.5, sr, [(0.20, 0.65, 60, 84), (0.35, 0.80, 64, 88), (0.50, 0.95, 67, 86), (1.10, 1.70, 72, 92)], withPedal=False,
    )
    clipB, notesB = synthesizeSmokeClip(
        2.5, sr, [(0.25, 0.70, 48, 82), (0.45, 1.00, 55, 85), (0.85, 1.40, 60, 88), (1.30, 1.90, 64, 90)], withPedal=True,
    )
    xPair = torch.from_numpy(np.stack([clipA, clipB], axis=0)).unsqueeze(-1)
    with torch.no_grad():
        frames0 = makeFrame(xPair[:1].transpose(-1, -2), baseModel.hopSize, baseModel.windowSize)
        baseScore0 = baseModel.processFramesBatch(frames0)[0].score.detach().clone()

    trainModel = copy.deepcopy(baseModel)
    paramStats = attachTranskunTrainableAdapter(trainModel, loraRank=8, loraAlpha=16.0, loraLayerIndices=(4, 5))
    trainModel.eval()
    with torch.no_grad():
        zeroInitDiff = float((trainModel.processFramesBatch(frames0)[0].score - baseScore0).abs().max().item())
    if zeroInitDiff > 1e-6:
        raise RuntimeError(f"Zero-init adapter parity violated: max_abs_diff={zeroInitDiff}")

    losses, gradAudit = _runTwoSmokeTrainSteps(trainModel, xPair, [notesA, notesB], useBf16=useBf16)
    trainModel.eval()
    trainModel.backbone.useGradientCheckpoint = False
    with torch.no_grad():
        trainEvalCrf, trainEvalCtx = trainModel.processFramesBatch(frames0)
        trainEvalScore = trainEvalCrf.score.detach().clone()
        trainEvalCtx = trainEvalCtx.detach().clone()

    outAdapterPath.parent.mkdir(parents=True, exist_ok=True)
    save_file(extractTranskunAdapterStateDict(trainModel, s0Temperature=1.05, s0Bias=-0.02), str(outAdapterPath))
    reloadedModel, _ = _loadTranskunModel(device="cpu", adapterPath=outAdapterPath)
    with torch.no_grad():
        relCrf, relCtx = reloadedModel.processFramesBatch(frames0)
        ctxParityDiff = float((relCtx - trainEvalCtx).abs().max().item())
        scoreAbsDiff = float((relCrf.score - trainEvalScore).abs().max().item())
        scoreScale = max(1.0, float(trainEvalScore.abs().max().item()))
        scoreRelDiff = scoreAbsDiff / scoreScale
    if ctxParityDiff > 1e-4 or scoreRelDiff > 1e-5:
        raise RuntimeError(
            f"Train-vs-merged inference parity failed: ctx_diff={ctxParityDiff}, score_abs={scoreAbsDiff}, score_rel={scoreRelDiff}"
        )

    nDec, nPost = _verifyReloadedCacheBridge(reloadedModel, clipA, sr)
    return {
        "status": "ok",
        "elapsedSec": round(time.perf_counter() - t0, 2),
        "paramStats": paramStats,
        "adapterBytes": int(outAdapterPath.stat().st_size),
        "zeroInitMaxAbsDiff": zeroInitDiff,
        "losses": losses,
        "gradAudit": gradAudit,
        "mergeCtxMaxAbsDiff": ctxParityDiff,
        "mergeScoreMaxAbsDiff": scoreAbsDiff,
        "mergeScoreRelDiff": scoreRelDiff,
        "decodedEvents": nDec,
        "posteriors": nPost,
    }


def _readAudioSliceFast(audioPath: Path, tStart: float, clipSec: float, sampleRate: int) -> np.ndarray:
    targetLen = int(round(clipSec * sampleRate))
    try:
        with sf.SoundFile(str(audioPath)) as f:
            fileSr = int(f.samplerate)
            nFrames = int(f.frames)
            f0 = max(0, min(nFrames, int(round(tStart * fileSr))))
            needSrc = max(1, int(math.ceil(clipSec * fileSr)) + 64)
            f.seek(f0)
            raw = f.read(min(needSrc, max(0, nFrames - f0)), dtype="float32", always_2d=False)
        if raw.ndim == 2:
            raw = np.mean(raw, axis=1, dtype=np.float32)
        if fileSr != sampleRate and raw.size > 0:
            raw = soxr.resample(raw, float(fileSr), float(sampleRate), quality="HQ").astype(np.float32)
    except (RuntimeError, OSError, ValueError):
        yFull, _ = decodeAudio(audioPath, sampleRate=sampleRate)
        i0 = max(0, int(round(tStart * sampleRate)))
        raw = yFull[i0 : i0 + targetLen]
    if raw.size >= targetLen:
        return raw[:targetLen].astype(np.float32, copy=False)
    return np.pad(raw.astype(np.float32, copy=False), (0, targetLen - raw.size))


def _probeAudioDurationSec(audioPath: Path, sampleRate: int, durCache: dict[str, float]) -> float:
    key = str(audioPath)
    if key in durCache:
        return durCache[key]
    try:
        info = sf.info(key)
        dur = float(info.duration) if info.duration and info.duration > 0 else 0.0
    except (RuntimeError, OSError, ValueError):
        yFull, _ = decodeAudio(audioPath, sampleRate=sampleRate)
        dur = float(yFull.size) / float(sampleRate)
    durCache[key] = dur
    return dur


def _loadCachedMidiNotes(ent: PairedTrackEntry, midiCache: dict[tuple[str, bool], list[Note]]) -> list[Note]:
    key = (str(ent.midiPath), bool(ent.hasRealPedal))
    if key not in midiCache:
        midiCache[key] = parseMIDIFile(str(ent.midiPath), extendSustainPedal=bool(ent.hasRealPedal))
    return midiCache[key]


def _setAdapterTrainModes(model: Any) -> None:
    model.eval()
    for mod in model.modules():
        if any(p.requires_grad for p in mod.parameters(recurse=False)):
            mod.train()


def _computeStepLr(step: int, totalSteps: int, warmupSteps: int, baseLr: float) -> float:
    if warmupSteps > 0 and step <= warmupSteps:
        return baseLr * (float(step) / float(max(1, warmupSteps)))
    prog = float(step - warmupSteps) / float(max(1, totalSteps - warmupSteps))
    return baseLr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog)))))


def _sampleBatchFromEntries(
    entries: list[PairedTrackEntry], batchSize: int, clipSec: float, sampleRate: int, rng: np.random.Generator,
    enableCodecAug: bool, midiCache: dict[tuple[str, bool], list[Note]] | None = None,
    durCache: dict[str, float] | None = None, augment: bool = True,
) -> tuple[torch.Tensor, list[list[Note]], torch.Tensor]:
    wavs: list[np.ndarray] = []
    notesBatch: list[list[Note]] = []
    pMasks: list[float] = []
    targetLen = int(round(clipSec * sampleRate))
    mCache = {} if midiCache is None else midiCache
    dCache = {} if durCache is None else durCache
    for _ in range(batchSize):
        ent = entries[int(rng.integers(0, len(entries)))]
        allNotes = _loadCachedMidiNotes(ent, mCache)
        durSec = _probeAudioDurationSec(ent.audioPath, sampleRate, dCache)
        tStart = float(rng.uniform(0.0, max(0.0, durSec - clipSec))) if durSec > clipSec else 0.0
        clip = _readAudioSliceFast(ent.audioPath, tStart, clipSec, sampleRate)
        clipNotes = _extractClipNotes(allNotes, tStart, tStart + clipSec)
        if augment:
            augClip, augNotes = augmentPianoAudioAndNotes(clip, clipNotes, sampleRate, rng, enableCodecAug=enableCodecAug)
        else:
            augClip, augNotes = clip, clipNotes
        augClip = augClip[:targetLen] if augClip.size >= targetLen else np.pad(augClip, (0, targetLen - augClip.size))
        wavs.append(augClip)
        notesBatch.append(_extractClipNotes(augNotes, 0.0, clipSec))
        pMasks.append(1.0 if ent.hasRealPedal else 0.0)
    xBatch = torch.from_numpy(np.stack(wavs, axis=0)).unsqueeze(-1)
    return xBatch, notesBatch, torch.tensor(pMasks, dtype=torch.float32).unsqueeze(-1)


def _calibrateS0OnValidation(
    model: Any, valEntries: list[PairedTrackEntry], clipSec: float, sr: int, device: str,
    midiCache: dict[tuple[str, bool], list[Note]], durCache: dict[str, float],
) -> tuple[float, float]:
    if not valEntries:
        return 1.0, 0.0
    model.eval()
    rng = np.random.default_rng(777)
    s0Vals: list[np.ndarray] = []
    tgtVals: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(min(4, len(valEntries))):
            xB, notesB, _ = _sampleBatchFromEntries(valEntries, 1, clipSec, sr, rng, False, midiCache, durCache, augment=False)
            xT = xB.to(device).transpose(-1, -2).float()
            fr = makeFrame(xT, model.hopSize, model.windowSize)
            if fr.ndim == 3:
                fr = fr.unsqueeze(1)
            frNorm = (fr - fr.mean(dim=[1, 2, 3], keepdim=True)) / torch.clamp(fr.std(dim=[1, 2, 3], keepdim=True), min=_MIN_NORM_STD)
            ctx = model.backbone(model.framewiseFeatureExtractor(frNorm).contiguous(), model.targetMIDIPitch.to(device))
            ctx = ctx[:, :88, :, :]
            s0 = model.scorer(ctx)[0].diagonal(dim1=0, dim2=1).permute(1, 2, 0).detach().cpu().numpy()
            nT = int(s0.shape[-1])
            frameDur = float(model.hopSize) / float(sr)
            yGrid = np.zeros((88, nT), dtype=np.float32)
            for nt in notesB[0]:
                if 21 <= int(nt.pitch) <= 108:
                    i0 = max(0, min(nT - 1, int(round(nt.start / frameDur))))
                    i1 = max(i0 + 1, min(nT, int(round(nt.end / frameDur))))
                    yGrid[int(nt.pitch) - 21, i0:i1] = 1.0
            s0Vals.append(s0[0].reshape(-1))
            tgtVals.append(yGrid.reshape(-1))
    if not s0Vals:
        return 1.0, 0.0
    logits = torch.tensor(np.concatenate(s0Vals), dtype=torch.float32)
    targets = torch.tensor(np.concatenate(tgtVals), dtype=torch.float32)
    logT = torch.zeros((), requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    calOpt = torch.optim.LBFGS([logT, bias], lr=0.25, max_iter=25)
    def _closure() -> torch.Tensor:
        calOpt.zero_grad()
        tEff = torch.exp(torch.clamp(logT, -1.0, 1.5))
        lossC = torch.nn.functional.binary_cross_entropy_with_logits((logits / tEff) + bias, targets)
        lossC.backward()
        return lossC
    calOpt.step(_closure)
    return round(float(torch.exp(torch.clamp(logT.detach(), -1.0, 1.5)).item()), 4), round(float(torch.clamp(bias.detach(), -4.0, 4.0).item()), 4)


def runFullTraining(args: argparse.Namespace) -> dict[str, Any]:
    entries: list[PairedTrackEntry] = []
    valEntries: list[PairedTrackEntry] = []
    if args.maestro_dir:
        entries.extend(collectMaestroEntries(Path(args.maestro_dir), split="train"))
        valEntries.extend(collectMaestroEntries(Path(args.maestro_dir), split="validation"))
    if args.synthetic_dir:
        entries.extend(collectSyntheticPairedEntries(Path(args.synthetic_dir)))
    if not entries:
        raise ValueError("Provide at least one non-empty --maestro-dir or --synthetic-dir (or pass --smoke-test)")
    if not valEntries and len(entries) >= 4:
        valEntries = entries[-max(1, len(entries) // 10) :]
        entries = entries[: -len(valEntries)]

    device = str(args.device)
    model, sr = _loadTranskunModel(device=device)
    paramStats = attachTranskunTrainableAdapter(model, loraRank=args.lora_rank, loraAlpha=args.lora_alpha, loraLayerIndices=(4, 5))
    _setAdapterTrainModes(model)
    model.backbone.useGradientCheckpoint = True
    trainParams = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainParams, lr=args.lr, weight_decay=1e-2)
    rng = np.random.default_rng(args.seed)
    valRng = np.random.default_rng(args.seed + 1000)
    useBf16 = bool(args.bf16 and (device.startswith("cuda") or args.allow_cpu_bf16))
    midiCache: dict[tuple[str, bool], list[Note]] = {}
    durCache: dict[str, float] = {}
    outPath = Path(args.output)
    outPath.parent.mkdir(parents=True, exist_ok=True)
    warmupSteps = max(1, int(args.warmup_steps))
    valEvery = max(1, int(args.val_every))
    saveEvery = max(1, int(args.save_every))

    history: list[float] = []
    bestValLoss = float("inf")
    skippedNan = 0
    for step in range(1, args.steps + 1):
        stepLr = _computeStepLr(step, args.steps, warmupSteps, float(args.lr))
        for pg in opt.param_groups:
            pg["lr"] = stepLr
        _setAdapterTrainModes(model)
        xBatch, notesBatch, pMask = _sampleBatchFromEntries(entries, args.batch_size, args.clip_sec, sr, rng, args.codec_aug, midiCache, durCache)
        opt.zero_grad(set_to_none=True)
        loss, _ = computeAdapterBatchLoss(model, xBatch.to(device), notesBatch, pMask.to(device), useBf16=useBf16)
        if not bool(torch.isfinite(loss)):
            skippedNan += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainParams, 1.0)
        opt.step()
        val = float(loss.detach().item())
        history.append(val)
        if step == 1 or step % max(1, args.log_every) == 0 or step == args.steps:
            print(f"[T5] step={step}/{args.steps} lr={stepLr:.2e} loss={val:.4f} nanSkip={skippedNan}", flush=True)
        if valEntries and (step % valEvery == 0 or step == args.steps):
            model.eval()
            with torch.no_grad():
                vX, vN, vM = _sampleBatchFromEntries(valEntries, min(args.batch_size, len(valEntries)), args.clip_sec, sr, valRng, False, midiCache, durCache, augment=False)
                vLoss, _ = computeAdapterBatchLoss(model, vX.to(device), vN, vM.to(device), useBf16=useBf16)
            vVal = float(vLoss.detach().item())
            if math.isfinite(vVal) and vVal < bestValLoss:
                bestValLoss = vVal
                save_file(extractTranskunAdapterStateDict(model), str(outPath.with_suffix(".best.safetensors")))
        if step % saveEvery == 0:
            save_file(extractTranskunAdapterStateDict(model), str(outPath))

    s0Temp, s0Bias = _calibrateS0OnValidation(model, valEntries, args.clip_sec, sr, device, midiCache, durCache)
    save_file(extractTranskunAdapterStateDict(model, s0Temperature=s0Temp, s0Bias=s0Bias), str(outPath))
    return {
        "status": "ok", "steps": args.steps, "entries": len(entries), "valEntries": len(valEntries),
        "paramStats": paramStats, "finalLoss": history[-1] if history else float("nan"),
        "bestValLoss": bestValLoss, "skippedNanSteps": skippedNan,
        "s0Temperature": s0Temp, "s0Bias": s0Bias, "output": str(outPath),
    }


def buildArgParser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train or CPU-preflight Transkun V2 downConvSkip + LoRA adapter.")
    p.add_argument("--smoke-test", action="store_true", help="Run $0 CPU 2-step pre-flight verification and exit.")
    p.add_argument("--maestro-dir", type=str, default="", help="Root directory containing MAESTRO v3.0.0.")
    p.add_argument("--synthetic-dir", type=str, default="", help="Root directory containing paired synthetic audio/MIDI.")
    p.add_argument("--output", type=str, default="data/models/transkun/t5_adapter_v1.safetensors", help="Output .safetensors path.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--clip-sec", type=float, default=16.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--allow-cpu-bf16", action="store_true")
    p.add_argument("--codec-aug", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=25)
    return p


def main() -> None:
    args = buildArgParser().parse_args()
    if args.smoke_test:
        with tempfile.TemporaryDirectory() as tmp:
            outPath = Path(tmp) / "smoke_adapter.safetensors"
            rep = runCpuPreflightSmokeTest(outPath, useBf16=bool(args.allow_cpu_bf16))
        print(json.dumps(rep, indent=2))
        return
    rep = runFullTraining(args)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
