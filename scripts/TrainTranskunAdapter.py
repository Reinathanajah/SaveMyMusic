"""Train & CPU-preflight the Transkun V2 centered `downConvSkip (9,5)` + encoder[4..5] LoRA adapter (`Wave T5a/T5b`)."""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import csv
import importlib
import json
import math
import os
import re
import signal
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
from safetensors.torch import load_file, save_file

from engine.Config import loadPreset, resolveFfmpegPath
from engine.coupled.StateTensor import StateTensor
from engine.coupled.TranskunCacheBridge import (
    _extractSegmentFrameMarginS0,
    transcribeWithCacheAndPosteriors,
)
from engine.dna.CorpusCatalog import isHeldOutPath
from engine.dna.ScoreParsers import parseExternalMusicxmlToGraph
from engine.ingress.FFmpegLoader import decodeAudio
from engine.neural.transkun.CRF.NeuralSemiCRFInterval import (
    NeuralSemiCRFInterval,
    computeLogZFasterGrad,
    forward_backward,
)
from engine.neural.transkun.Data import Note, parseMIDIFile, resolveOverlapping
from engine.neural.transkun.ModelTransformer import _MIN_NORM_STD, _applyPedalMask, _prepareBatchIntervals
from engine.neural.transkun.Util import makeFrame
from engine.spectral.NeuralPiano import _loadTranskunModel
from engine.spectral.TranskunAdapter import (
    LoraLinear,
    LoraMatrixDelta,
    attachTranskunTrainableAdapter,
    extractTranskunAdapterStateDict,
)

HOLDOUT_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bbwv\s*8[456]6\b"),
    re.compile(r"\b(?:beethoven.*14\s+3|op(?:us)?\s*27\s+(?:no\s+)?2|moonlight)\b"),
    re.compile(r"\bpour\s+le\s+piano\b"),
    re.compile(r"\b(?:winter\s+wind|op(?:us)?\s*25\s+(?:no\s+)?11|25\s+11)\b"),
    re.compile(r"\b(?:volodos|turkish\s+march|k\s*331)\b"),
    re.compile(r"\b(?:yuja|bumblebee)\b"),
    re.compile(r"\b(?:mozart.*12\s+[123]|k\s*332)\b"),
    re.compile(r"\b(?:ballades?\s+(?:no\s+)?1|chopin.*op(?:us)?\s*23)\b"),
    re.compile(r"\bkissin\b"),
)
AUDIO_EXTS: frozenset[str] = frozenset({".wav", ".flac", ".mp3", ".m4a", ".ogg"})


@dataclass(frozen=True)
class PairedTrackEntry:
    audioPath: Path
    midiPath: Path
    hasRealPedal: bool
    sourceTag: str


def isTranskunHoldoutPath(pathOrName: str) -> bool:
    """Strict holdout barrier handling MAESTRO CSV punctuation (`Op. 27, No. 2`, `K. 332`) & ASAP slash paths."""
    norm = re.sub(r"[^a-z0-9]+", " ", str(pathOrName).lower()).strip()
    if isHeldOutPath(str(pathOrName)) or isHeldOutPath(norm.replace(" ", "_")):
        return True
    return any(pat.search(norm) is not None for pat in HOLDOUT_REGEXES)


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


def _applyQuietContrastEnvelope(
    y: np.ndarray,
    augNotes: list[Note],
    sampleRate: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Attenuate a contiguous sub-window (`-12..-26 dB`) so `framesNorm` trains on `ppp`-beside-`fff` contrast."""
    nSamp = int(y.size)
    if nSamp < sampleRate or sampleRate <= 0:
        return y
    winLen = max(sampleRate // 2, int(round(float(rng.uniform(0.30, 0.55)) * nSamp)))
    winLen = min(winLen, nSamp)
    maxStart = max(0, nSamp - winLen)
    i0 = int(rng.integers(0, maxStart + 1)) if maxStart > 0 else 0
    i1 = i0 + winLen
    attenDb = float(rng.uniform(12.0, 26.0))
    gain = float(10.0 ** (-attenDb / 20.0))
    env = np.ones(nSamp, dtype=np.float32)
    fade = min(winLen // 4, max(1, int(round(0.050 * sampleRate))))
    env[i0:i1] = gain
    if fade > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32)))
        env[i0 : i0 + fade] = gain + (1.0 - gain) * ramp
        env[i1 - fade : i1] = gain + (1.0 - gain) * ramp[::-1]
    for n in augNotes:
        if int(n.pitch) < 0:
            continue
        idx = max(0, min(nSamp - 1, int(round(float(n.start) * sampleRate))))
        localGain = float(env[idx])
        if localGain < 0.75:
            n.velocity = max(8, min(127, int(round(float(n.velocity) * (localGain ** 0.35)))))
    return (y * env).astype(np.float32)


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
    enableQuietContrast: bool = True,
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
        rt60 = float(rng.uniform(0.45, 2.35))
        preDelaySamp = max(1, int(round(float(rng.uniform(8.0, 34.0)) * 1e-3 * sampleRate)))
        wet = float(rng.uniform(0.14, 0.52))
        nTail = min(int(round(min(rt60, 1.5) * sampleRate)), max(256, y.size))
        tArr = np.arange(nTail, dtype=np.float64) / float(max(1, sampleRate))
        rir = rng.standard_normal(nTail) * np.exp(-6.907755 * tArr / max(0.15, rt60))
        rir /= float(np.linalg.norm(rir)) + 1e-9
        from scipy.signal import fftconvolve
        rev = fftconvolve(y.astype(np.float64), rir, mode="full")[: y.size]
        shifted = np.zeros_like(rev)
        if preDelaySamp < rev.size:
            shifted[preDelaySamp:] = rev[:-preDelaySamp]
        y = ((1.0 - wet) * y.astype(np.float64) + wet * shifted).astype(np.float32)
    if enableQuietContrast and rng.random() < 0.30:
        y = _applyQuietContrastEnvelope(y, augNotes, sampleRate, rng)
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
            aud = aud if aud.is_file() else aud.with_suffix(".flac")
            mid = maestroDir / str(row["midi_filename"])
            tag = f"{row.get('canonical_composer', '')} {row.get('canonical_title', '')} {aud.name}"
            if isTranskunHoldoutPath(tag) or not (aud.is_file() and mid.is_file()):
                continue
            out.append(PairedTrackEntry(audioPath=aud, midiPath=mid, hasRealPedal=True, sourceTag="maestro"))
    return out


def _resolveSyntheticScorePath(audPath: Path) -> Path | None:
    for ext in (".mid", ".midi", ".musicxml", ".xml", ".mxl"):
        cand = audPath.with_suffix(ext)
        if cand.is_file():
            return cand
    gtJson = audPath.with_name(f"{audPath.stem}_gt.json")
    if gtJson.is_file():
        meta = json.loads(gtJson.read_text(encoding="utf-8"))
        scoreRaw = str(meta.get("score_path", "")).strip()
        if scoreRaw:
            scorePath = Path(scoreRaw)
            if scorePath.is_file():
                return scorePath
    return None


def collectSyntheticPairedEntries(pairedDir: Path) -> list[PairedTrackEntry]:
    if not pairedDir.is_dir():
        raise FileNotFoundError(f"Synthetic paired directory missing at {pairedDir}")
    out: list[PairedTrackEntry] = []
    seenAud: set[Path] = set()
    for aud in sorted(pairedDir.rglob("*")):
        if not aud.is_file() or aud.suffix.lower() not in AUDIO_EXTS or isTranskunHoldoutPath(str(aud)):
            continue
        scorePath = _resolveSyntheticScorePath(aud)
        if scorePath is None or isTranskunHoldoutPath(str(scorePath)) or aud in seenAud:
            continue
        seenAud.add(aud)
        out.append(PairedTrackEntry(audioPath=aud, midiPath=scorePath, hasRealPedal=False, sourceTag="synthetic"))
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


def snapshotBaseReferenceWeights(model: Any) -> dict[str, torch.Tensor]:
    """Snapshot frozen pre-training weights of direct trainable modules (`upConv1dSkip`, `scorer`) for exact KL anchoring."""
    snap: dict[str, torch.Tensor] = {}
    for prefix, mod in (("backbone.upConv1dSkip", getattr(model.backbone, "upConv1dSkip", None)), ("scorer", getattr(model, "scorer", None))):
        if mod is None:
            continue
        for name, p in mod.named_parameters():
            snap[f"{prefix}.{name}"] = p.detach().cpu().clone()
    return snap


@contextmanager
def _adapterDisabled(model: Any, baseRefSnap: dict[str, torch.Tensor] | None = None) -> Iterator[None]:
    savedSkip = getattr(model.backbone, "downConvSkip", None)
    savedAlphas: list[tuple[Any, float]] = []
    savedDirect: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    model.backbone.downConvSkip = None
    for mod in model.modules():
        if isinstance(mod, (LoraLinear, LoraMatrixDelta)):
            savedAlphas.append((mod, float(mod.alpha)))
            mod.alpha = 0.0
    if baseRefSnap:
        namedParams = dict(model.named_parameters())
        with torch.no_grad():
            for key, refTensor in baseRefSnap.items():
                p = namedParams.get(key)
                if p is not None:
                    savedDirect.append((p, p.data.clone()))
                    p.data.copy_(refTensor.to(device=p.device, dtype=p.dtype))
    try:
        yield
    finally:
        model.backbone.downConvSkip = savedSkip
        for mod, alpha in savedAlphas:
            mod.alpha = alpha
        if savedDirect:
            with torch.no_grad():
                for p, origData in savedDirect:
                    p.data.copy_(origData)


def _extractFramesAndBackboneCtx(model: Any, xBatch: torch.Tensor, useBf16: bool) -> tuple[torch.Tensor, int]:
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
    return ctxRaw, nFrame


def _computeSingleDpForwardKlAnchor(
    model: Any,
    xCleanBatch: torch.Tensor,
    useBf16: bool,
    baseRefSnap: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact single-DP full-sequence Semi-CRF Forward KL `D_KL(P_ref || P_cur)` over all O(T^2) intervals."""
    deviceType = "cuda" if xCleanBatch.device.type == "cuda" else "cpu"
    wasTrain = [(m, bool(m.training)) for m in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            with _adapterDisabled(model, baseRefSnap=baseRefSnap):
                refCtxRaw, _ = _extractFramesAndBackboneCtx(model, xCleanBatch, useBf16=useBf16)
                with torch.amp.autocast(device_type=deviceType, enabled=False):
                    sRef, sSkipRef = model.scorer(refCtxRaw.float())
                    sRefFlat = sRef.flatten(-2, -1)
                    sSkipRefFlat = sSkipRef.flatten(-2, -1)
                    tLen = int(sRefFlat.shape[0])
                    trilMask = torch.ones((tLen, tLen), dtype=torch.bool, device=sRefFlat.device).tril().unsqueeze(-1)
                    sRefMasked = torch.where(trilMask, sRefFlat, torch.zeros_like(sRefFlat))
                    logZRef, muRef, nuRef = forward_backward(sRefMasked, sSkipRefFlat)
        curCtxRaw, _ = _extractFramesAndBackboneCtx(model, xCleanBatch, useBf16=useBf16)
        with torch.amp.autocast(device_type=deviceType, enabled=False):
            sCur, sSkipCur = model.scorer(curCtxRaw.float())
            sCurFlat = sCur.flatten(-2, -1)
            sSkipCurFlat = sSkipCur.flatten(-2, -1)
            sCurMasked = torch.where(trilMask, sCurFlat, torch.zeros_like(sCurFlat))
            logZCur = computeLogZFasterGrad(sCurMasked, sSkipCurFlat)
            deltaPhi = (muRef * (sRefMasked - sCurMasked)).sum(dim=(0, 1)) + (nuRef * (sSkipRefFlat - sSkipCurFlat)).sum(dim=0)
            klPerTrack = torch.clamp(deltaPhi + (logZCur - logZRef), min=0.0)
            return klPerTrack.mean()
    finally:
        for m, isTr in wasTrain:
            m.train(isTr)


def computeAdapterBatchLoss(
    model: Any,
    xBatch: torch.Tensor,
    notesBatch: list[list[Note]],
    pedalMask: torch.Tensor,
    *,
    useBf16: bool = False,
    klWeight: float = 0.0,
    xCleanBatch: torch.Tensor | None = None,
    baseRefSnap: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run `fp32` STFT -> optional `bf16` Backbone (`A-F3`) -> exact `fp32` Semi-CRF (`A-F4`) + `pedalMask` (`H-15`) + KL anchor."""
    nBatch = int(xBatch.shape[0])
    device = xBatch.device
    deviceType = "cuda" if device.type == "cuda" else "cpu"
    ctxRaw, nFrame = _extractFramesAndBackboneCtx(model, xBatch, useBf16=useBf16)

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
        nPedalTracks = sum(1 for mp in model.targetMIDIPitch if int(mp) < 0)
        nNoteTracks = len(model.targetMIDIPitch) - nPedalTracks
        pmFloat = pedalMask.to(device=device, dtype=logProb.dtype).reshape(nBatch, -1)
        pedActive = pmFloat[:, :nPedalTracks].sum() if pmFloat.shape[1] >= nPedalTracks else (pmFloat[:, 0].sum() * float(nPedalTracks))
        activeTracks = torch.clamp(torch.tensor(float(nBatch * nNoteTracks), device=device, dtype=logProb.dtype) + pedActive, min=1.0)
        nllLoss = -logProb.sum() / activeTracks
        klVal = 0.0
        if klWeight > 0.0 and xCleanBatch is not None:
            klLoss = _computeSingleDpForwardKlAnchor(model, xCleanBatch, useBf16=useBf16, baseRefSnap=baseRefSnap)
            klVal = float(klLoss.detach().item())
            loss = nllLoss + float(klWeight) * klLoss
        else:
            loss = nllLoss
    return loss, {"loss": float(loss.detach().item()), "kl": klVal, "nFrames": float(nFrame)}


def synthesizeSmokeClip(
    durationSec: float, sampleRate: int, noteSpecs: list[tuple[float, float, int, int]], withPedal: bool = False,
) -> tuple[np.ndarray, list[Note]]:
    nSamp = int(round(durationSec * sampleRate))
    y = np.zeros(nSamp, dtype=np.float64)
    notes: list[Note] = []
    for t0, t1, pitch, vel in noteSpecs:
        i0 = max(0, int(round(t0 * sampleRate)))
        i1 = min(nSamp, int(round(t1 * sampleRate)))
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
    with StateTensor.openRun("t5a_smoke", sampleRate=sr, durationSec=2.5) as z:
        decoded, posteriors = transcribeWithCacheAndPosteriors(
            model=reloadedModel, x=torch.from_numpy(clip).unsqueeze(-1), stateTensor=z, computeMarginals=True,
        )
        hookCount = len(reloadedModel.backbone.upConv1dSkip._forward_pre_hooks)
        if hookCount != 0 or (z.transkunFrameS0 is not None and not bool(np.all(np.isfinite(z.transkunFrameS0)))):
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

    import engine.spectral.NeuralPiano as npMod

    outAdapterPath.parent.mkdir(parents=True, exist_ok=True)
    save_file(extractTranskunAdapterStateDict(trainModel, s0Temperature=1.05, s0Bias=-0.02), str(outAdapterPath))
    prevCachedModel = getattr(npMod, "_CACHED_TRANSKUN", None)
    prevCachedKey = getattr(npMod, "_CACHED_TRANSKUN_KEY", None)
    try:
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
    finally:
        npMod._CACHED_TRANSKUN = prevCachedModel
        npMod._CACHED_TRANSKUN_KEY = prevCachedKey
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


def _parseMusicxmlToTranskunNotes(xmlPath: Path) -> list[Note]:
    graph = parseExternalMusicxmlToGraph(xmlPath, loadPreset("solo_piano"), maxBars=4096)
    if graph is None:
        raise ValueError(f"Failed to parse MusicXML training target: {xmlPath}")
    notes = [
        Note(float(n.onsetSec), max(float(n.onsetSec) + 0.015, float(n.offsetSec)), int(n.midiPitch), int(n.velocity), True, True)
        for n in graph.notes
        if 21 <= int(n.midiPitch) <= 108
    ]
    notes.sort(key=lambda x: (x.start, x.end, x.pitch))
    return resolveOverlapping(notes)


def _loadCachedMidiNotes(ent: PairedTrackEntry, midiCache: dict[str, list[Note]]) -> list[Note]:
    key = str(ent.midiPath)
    if key not in midiCache:
        sfx = ent.midiPath.suffix.lower()
        if sfx in (".musicxml", ".xml", ".mxl"):
            midiCache[key] = _parseMusicxmlToTranskunNotes(ent.midiPath)
        else:
            midiCache[key] = parseMIDIFile(str(ent.midiPath), extendSustainPedal=False)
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
    enableCodecAug: bool, midiCache: dict[str, list[Note]] | None = None,
    durCache: dict[str, float] | None = None, augment: bool = True,
) -> tuple[torch.Tensor, list[list[Note]], torch.Tensor]:
    wavs: list[np.ndarray] = []
    notesBatch: list[list[Note]] = []
    pMasks: list[float] = []
    targetLen = int(round(clipSec * sampleRate))
    mCache: dict[str, list[Note]] = {} if midiCache is None else midiCache
    dCache = {} if durCache is None else durCache
    for _ in range(batchSize):
        ent = entries[int(rng.integers(0, len(entries)))]
        allNotes = _loadCachedMidiNotes(ent, mCache)
        durSec = _probeAudioDurationSec(ent.audioPath, sampleRate, dCache)
        if durSec > clipSec:
            noteOnsets = [float(n.start) for n in allNotes if int(n.pitch) >= 21]
            noteOffsets = [float(n.end) for n in allNotes if int(n.pitch) >= 21]
            if noteOnsets and noteOffsets:
                loT = max(0.0, min(durSec - clipSec, min(noteOnsets) - 0.5))
                hiT = max(loT, min(durSec - clipSec, max(noteOffsets) - clipSec + 0.5))
            else:
                loT = 0.0
                hiT = durSec - clipSec
            tStart = float(rng.uniform(loT, hiT)) if hiT > loT else loT
        else:
            tStart = 0.0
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


def _restoreAdapterPayload(model: Any, payload: dict[str, torch.Tensor]) -> None:
    modelState = model.state_dict()
    loraKeyMap: dict[str, str] = {}
    for modName, mod in model.named_modules():
        if isinstance(mod, LoraMatrixDelta) and ".loraAdapters." in modName:
            basePref = modName.replace(".loraAdapters.", ".")
            loraKeyMap[f"{basePref}.lora_A"] = f"{modName}.lora_A"
            loraKeyMap[f"{basePref}.lora_B"] = f"{modName}.lora_B"
    with torch.no_grad():
        for k, tensor in payload.items():
            if k in ("s0_temperature", "s0_bias") or k.endswith(".lora_alpha"):
                continue
            dstKey = loraKeyMap.get(k, k)
            if dstKey not in modelState:
                raise KeyError(f"Checkpoint key '{k}' (mapped '{dstKey}') missing from live model")
            dst = modelState[dstKey]
            dst.copy_(tensor.to(device=dst.device, dtype=dst.dtype))


def _restoreBestTrainableAdapter(model: Any, bestPath: Path) -> bool:
    if not bestPath.is_file():
        return False
    _restoreAdapterPayload(model, load_file(str(bestPath), device="cpu"))
    return True


def _calibrateS0OnValidation(
    model: Any, valEntries: list[PairedTrackEntry], clipSec: float, sr: int, device: str,
    midiCache: dict[str, list[Note]], durCache: dict[str, float],
    nValClips: int = 32,
    baseRefSnap: dict[str, torch.Tensor] | None = None,
) -> tuple[float, float]:
    """Calibrate `(s0Temperature, s0Bias)` matching exact `normalizeCalibratedS0 = (rawS0 - bias) / temp`."""
    if not valEntries:
        return 1.0, 0.0
    model.eval()
    rng = np.random.default_rng(777)
    s0CurVals: list[np.ndarray] = []
    s0RefVals: list[np.ndarray] = []
    tgtVals: list[np.ndarray] = []
    nDraws = max(1, min(int(nValClips), max(len(valEntries), 1)))
    with torch.no_grad():
        for _ in range(nDraws):
            xB, notesB, _ = _sampleBatchFromEntries(valEntries, 1, clipSec, sr, rng, False, midiCache, durCache, augment=False)
            xDev = xB.to(device)
            ctxCur, _ = _extractFramesAndBackboneCtx(model, xDev, useBf16=False)
            sCur, sSkipCur = model.scorer(ctxCur.float())
            s0Cur = _extractSegmentFrameMarginS0(model, sCur.flatten(-2, -1), sSkipCur.flatten(-2, -1)).astype(np.float32)
            if baseRefSnap is not None:
                with _adapterDisabled(model, baseRefSnap=baseRefSnap):
                    ctxRef, _ = _extractFramesAndBackboneCtx(model, xDev, useBf16=False)
                    sRef, sSkipRef = model.scorer(ctxRef.float())
                    s0Ref = _extractSegmentFrameMarginS0(model, sRef.flatten(-2, -1), sSkipRef.flatten(-2, -1)).astype(np.float32)
                activeMask = (s0Ref > -29.0) & (s0Cur > -29.0)
                if bool(np.any(activeMask)):
                    s0CurVals.append(s0Cur[activeMask])
                    s0RefVals.append(s0Ref[activeMask])
                continue
            nT = int(s0Cur.shape[1])
            s0Pad = np.pad(s0Cur, ((0, 0), (1, 1)), mode="edge")
            s0Pool = np.maximum(s0Pad[:, :-2], np.maximum(s0Pad[:, 1:-1], s0Pad[:, 2:]))
            frameDur = float(model.hopSize) / float(sr)
            yGrid = np.zeros((88, nT), dtype=np.float32)
            for nt in notesB[0]:
                if 21 <= int(nt.pitch) <= 108:
                    i0 = max(0, min(nT - 1, int(round(nt.start / frameDur))))
                    yGrid[int(nt.pitch) - 21, i0] = 1.0
            s0CurVals.append(s0Pool.reshape(-1))
            tgtVals.append(yGrid.reshape(-1))
    if not s0CurVals:
        return 1.0, 0.0
    logits = torch.tensor(np.concatenate(s0CurVals), dtype=torch.float32)
    if not bool(torch.isfinite(logits).all()):
        raise RuntimeError("Non-finite S0 logits encountered during S0 temperature calibration")
    logT = torch.zeros((), requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    calOpt = torch.optim.LBFGS([logT, bias], lr=0.25, max_iter=35)
    if baseRefSnap is not None and s0RefVals:
        refT = torch.tensor(np.concatenate(s0RefVals), dtype=torch.float32)
        if not bool(torch.isfinite(refT).all()):
            raise RuntimeError("Non-finite reference S0 encountered during S0 alignment calibration")
        def _alignClosure() -> torch.Tensor:
            calOpt.zero_grad()
            tEff = torch.exp(torch.clamp(logT, -1.0, 1.5))
            normCur = (logits - bias) / tEff
            lossC = F.huber_loss(normCur, refT, delta=2.0)
            lossC.backward()
            return lossC
        calOpt.step(_alignClosure)
    else:
        targets = torch.tensor(np.concatenate(tgtVals), dtype=torch.float32)
        if not bool(torch.isfinite(targets).all()):
            raise RuntimeError("Non-finite targets encountered during S0 calibration")
        nPos = float(targets.sum().item())
        nNeg = float(targets.numel()) - nPos
        posW = torch.tensor(max(1.0, min(200.0, nNeg / max(1.0, nPos))), dtype=torch.float32)
        def _bceClosure() -> torch.Tensor:
            calOpt.zero_grad()
            tEff = torch.exp(torch.clamp(logT, -1.0, 1.5))
            lossC = F.binary_cross_entropy_with_logits((logits - bias) / tEff, targets, pos_weight=posW)
            lossC.backward()
            return lossC
        calOpt.step(_bceClosure)
    tRaw = float(logT.detach().item())
    bRaw = float(bias.detach().item())
    if not (math.isfinite(tRaw) and math.isfinite(bRaw)):
        raise RuntimeError(f"Non-finite LBFGS S0 calibration result: logT={tRaw!r}, bias={bRaw!r}")
    return round(float(math.exp(max(-1.0, min(1.5, tRaw)))), 4), round(float(max(-4.0, min(4.0, bRaw))), 4)


def _evaluateFixedValidationSet(
    model: Any,
    fixedValBatches: list[tuple[torch.Tensor, list[list[Note]], torch.Tensor]],
    device: str,
    useBf16: bool,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for vX, vN, vM in fixedValBatches:
            vLoss, _ = computeAdapterBatchLoss(model, vX.to(device), vN, vM.to(device), useBf16=useBf16)
            vVal = float(vLoss.detach().item())
            if not math.isfinite(vVal):
                raise RuntimeError(f"Non-finite validation loss on fixed val set: {vVal!r}")
            losses.append(vVal)
    return float(np.mean(losses)) if losses else float("inf")


_STOP_REQUESTED: bool = False
DEFAULT_QUOTA_LEDGER_PATH: str = "/content/drive/MyDrive/SaveMyMusic_GPU_Checkpoints/quota_ledger.json"


def _handleStopSignal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[T5-QUOTA] Signal {signum} received; stopping cleanly after current step.", flush=True)


def resolveEffectiveBf16(
    requested: bool,
    deviceStr: str,
    allowCpuBf16: bool = False,
    bf16Supported: bool | None = None,
) -> bool:
    if not requested:
        return False
    if str(deviceStr).startswith("cuda"):
        if bf16Supported is not None:
            return bool(bf16Supported)
        return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    return bool(allowCpuBf16)


def _atomicSaveSafetensors(stateDict: dict[str, torch.Tensor], outPath: Path) -> None:
    outPath.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = outPath.with_name(f"{outPath.name}.tmp")
    save_file(stateDict, str(tmpPath))
    os.replace(str(tmpPath), str(outPath))


def _atomicSaveTorchCheckpoint(payload: dict[str, Any], ckptPath: Path) -> None:
    ckptPath.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = ckptPath.with_name(f"{ckptPath.name}.tmp")
    torch.save(payload, str(tmpPath))
    os.replace(str(tmpPath), str(ckptPath))


def _checkQuotaOrStop(
    tStart: float, maxWallSec: float, stopFile: str, maxUnits: float, burnRate: float,
) -> str | None:
    if _STOP_REQUESTED:
        return "signal"
    if stopFile and Path(stopFile).exists():
        return "stop_file"
    elapsed = time.perf_counter() - tStart
    if maxWallSec > 0.0 and elapsed >= maxWallSec:
        return "max_wall_minutes"
    usedUnits = (elapsed / 3600.0) * max(0.0, burnRate)
    if maxUnits > 0.0 and usedUnits >= maxUnits:
        return "max_compute_units"
    return None


def _updateQuotaLedger(
    ledgerPath: str, runId: str, elapsedSec: float, burnRatePerHour: float, status: str, metrics: dict[str, Any],
) -> None:
    if not ledgerPath:
        return
    p = Path(ledgerPath)
    p.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"runs": [], "total_units": 0.0}
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
    usedUnits = round((elapsedSec / 3600.0) * max(0.0, float(burnRatePerHour)), 4)
    runs = list(data.get("runs", []))
    runs.append({"run_id": runId, "elapsed_sec": round(elapsedSec, 2), "units_used": usedUnits, "status": status, "metrics": metrics})
    data["runs"] = runs
    data["total_units"] = round(sum(float(r.get("units_used", 0.0)) for r in runs), 4)
    tmp = p.with_name(f"{p.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(p))


def _unassignColabRuntime() -> None:
    if importlib.util.find_spec("google") is None or importlib.util.find_spec("google.colab") is None:
        return
    if importlib.util.find_spec("google.colab.runtime") is None or importlib.util.find_spec("IPython") is None:
        return
    getIpy = getattr(importlib.import_module("IPython"), "get_ipython", None)
    if not callable(getIpy) or getIpy() is None:
        print("[COLAB-UNASSIGN] Subprocess has no IPython kernel; trigger runtime.unassign() from notebook cell.", flush=True)
        return
    mod = importlib.import_module("google.colab.runtime")
    unassignFn = getattr(mod, "unassign", None)
    if callable(unassignFn):
        unassignFn()


def runFullTraining(args: argparse.Namespace) -> dict[str, Any]:
    global _STOP_REQUESTED
    _STOP_REQUESTED = False
    signal.signal(signal.SIGTERM, _handleStopSignal)
    signal.signal(signal.SIGINT, _handleStopSignal)
    tStart = time.perf_counter()
    maxUnits = float(getattr(args, "max_compute_units", 0.0))
    burnRate = float(getattr(args, "unit_burn_rate", 2.0))
    maxWallMin = float(getattr(args, "max_wall_minutes", 0.0))
    if maxWallMin > 0.0:
        maxWallSec = maxWallMin * 60.0
    elif maxUnits > 0.0:
        maxWallSec = (maxUnits / max(1e-4, burnRate)) * 3600.0
    else:
        maxWallSec = 0.0
    stopFile = str(getattr(args, "stop_file", "") or "")
    resumeCkpt = str(getattr(args, "resume_checkpoint", "") or "")
    quotaLedger = str(getattr(args, "quota_ledger", "") or "")
    noUnassign = bool(getattr(args, "no_unassign", False))
    status = "ok"
    report: dict[str, Any] = {}
    try:
        entries: list[PairedTrackEntry] = []
        valEntries: list[PairedTrackEntry] = []
        if args.maestro_dir:
            mTrain = collectMaestroEntries(Path(args.maestro_dir), split="train")
            mVal = collectMaestroEntries(Path(args.maestro_dir), split="validation")
            if not mTrain:
                raise ValueError(f"--maestro-dir={args.maestro_dir!r} yielded 0 valid non-holdout train tracks")
            entries.extend(mTrain)
            valEntries.extend(mVal)
        if args.synthetic_dir:
            entries.extend(collectSyntheticPairedEntries(Path(args.synthetic_dir)))
        if not entries:
            raise ValueError("Provide at least one non-empty --maestro-dir or --synthetic-dir (or pass --smoke-test)")
        if not valEntries and len(entries) >= 4:
            splitRng = np.random.default_rng(args.seed + 17)
            perm = splitRng.permutation(len(entries))
            nValSplit = max(1, len(entries) // 10)
            valSet = set(int(i) for i in perm[:nValSplit])
            valEntries = [entries[i] for i in range(len(entries)) if i in valSet]
            entries = [entries[i] for i in range(len(entries)) if i not in valSet]

        maestroReplay = [e for e in entries if e.sourceTag == "maestro"] or entries
        device = str(args.device)
        model, sr = _loadTranskunModel(device=device)
        baseRefSnap = snapshotBaseReferenceWeights(model)
        unfreezeHeads = bool(getattr(args, "unfreeze_heads", False))
        paramStats = attachTranskunTrainableAdapter(
            model, loraRank=args.lora_rank, loraAlpha=args.lora_alpha, loraLayerIndices=(4, 5),
            trainScorer=unfreezeHeads, trainVelocity=unfreezeHeads,
        )
        _setAdapterTrainModes(model)
        model.backbone.useGradientCheckpoint = True
        trainParams = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainParams, lr=args.lr, weight_decay=1e-2)
        rng = np.random.default_rng(args.seed)
        valRng = np.random.default_rng(args.seed + 1000)
        valAugRng = np.random.default_rng(args.seed + 2000)
        useBf16 = resolveEffectiveBf16(bool(args.bf16), device, allowCpuBf16=bool(args.allow_cpu_bf16))
        klWeight = float(getattr(args, "kl_weight", 0.35))
        midiCache: dict[str, list[Note]] = {}
        durCache: dict[str, float] = {}
        fixedValBatches: list[tuple[torch.Tensor, list[list[Note]], torch.Tensor]] = []
        fixedAugValBatches: list[tuple[torch.Tensor, list[list[Note]], torch.Tensor]] = []
        if valEntries:
            nFixedVal = max(1, min(8, (32 + args.batch_size - 1) // max(1, args.batch_size)))
            vBs = min(args.batch_size, len(valEntries))
            for _ in range(nFixedVal):
                fixedValBatches.append(
                    _sampleBatchFromEntries(valEntries, vBs, args.clip_sec, sr, valRng, False, midiCache, durCache, augment=False)
                )
                fixedAugValBatches.append(
                    _sampleBatchFromEntries(valEntries, vBs, args.clip_sec, sr, valAugRng, False, midiCache, durCache, augment=True)
                )
        outPath = Path(args.output)
        outPath.parent.mkdir(parents=True, exist_ok=True)
        bestPath = outPath.with_suffix(".best.safetensors")
        warmupSteps = max(1, int(args.warmup_steps))
        valEvery = max(1, int(args.val_every))
        saveEvery = max(1, int(args.save_every))
        maxTotalNan = max(20, int(0.05 * args.steps))

        history: list[float] = []
        bestValLoss = float("inf")
        bestSaved = False
        skippedNan = 0
        consecNan = 0
        startStep = 1
        if resumeCkpt and Path(resumeCkpt).is_file():
            ckpt = torch.load(resumeCkpt, map_location=device, weights_only=True)
            _restoreAdapterPayload(model, ckpt["adapter"])
            opt.load_state_dict(ckpt["opt"])
            startStep = int(ckpt.get("step", 0)) + 1
            bestValLoss = float(ckpt.get("bestValLoss", float("inf")))
            bestSaved = bool(bestPath.is_file())
        lastCompletedStep = startStep - 1
        for step in range(startStep, args.steps + 1):
            reason = _checkQuotaOrStop(tStart, maxWallSec, stopFile, maxUnits, burnRate)
            if reason is not None:
                status = f"early_stop:{reason}"
                print(f"[T5-QUOTA] Early stop triggered ({reason}) at step {step}/{args.steps}", flush=True)
                if resumeCkpt and lastCompletedStep >= startStep and (lastCompletedStep % saveEvery != 0):
                    _atomicSaveTorchCheckpoint(
                        {
                            "step": lastCompletedStep,
                            "adapter": extractTranskunAdapterStateDict(model),
                            "opt": opt.state_dict(),
                            "bestValLoss": bestValLoss,
                        },
                        Path(resumeCkpt),
                    )
                break
            stepLr = _computeStepLr(step, args.steps, warmupSteps, float(args.lr))
            for pg in opt.param_groups:
                pg["lr"] = stepLr
            _setAdapterTrainModes(model)
            xBatch, notesBatch, pMask = _sampleBatchFromEntries(entries, args.batch_size, args.clip_sec, sr, rng, args.codec_aug, midiCache, durCache)
            xClean = None
            if klWeight > 0.0:
                xClean, _, _ = _sampleBatchFromEntries(maestroReplay, 1, args.clip_sec, sr, rng, False, midiCache, durCache, augment=False)
                xClean = xClean.to(device)
            opt.zero_grad(set_to_none=True)
            loss, _ = computeAdapterBatchLoss(
                model, xBatch.to(device), notesBatch, pMask.to(device),
                useBf16=useBf16, klWeight=klWeight, xCleanBatch=xClean, baseRefSnap=baseRefSnap,
            )
            if not bool(torch.isfinite(loss)):
                skippedNan += 1
                consecNan += 1
                print(f"[T5] step={step}/{args.steps} NON-FINITE LOSS skipped (consec={consecNan}, total={skippedNan})", flush=True)
                if consecNan > 10 or skippedNan > maxTotalNan:
                    raise RuntimeError(f"Aborted T5 training due to runaway non-finite losses: consec={consecNan}, total={skippedNan}")
                continue
            loss.backward()
            totalNorm = torch.nn.utils.clip_grad_norm_(trainParams, 1.0)
            if not bool(torch.isfinite(totalNorm)):
                opt.zero_grad(set_to_none=True)
                skippedNan += 1
                consecNan += 1
                print(f"[T5] step={step}/{args.steps} NON-FINITE GRAD skipped (consec={consecNan}, total={skippedNan})", flush=True)
                if consecNan > 10 or skippedNan > maxTotalNan:
                    raise RuntimeError(f"Aborted T5 training due to runaway non-finite gradients: consec={consecNan}, total={skippedNan}")
                continue
            opt.step()
            lastCompletedStep = step
            consecNan = 0
            val = float(loss.detach().item())
            history.append(val)
            if step == 1 or step % max(1, args.log_every) == 0 or step == args.steps:
                print(f"[T5] step={step}/{args.steps} lr={stepLr:.2e} loss={val:.4f} nanSkip={skippedNan}", flush=True)
            if fixedValBatches and (step % valEvery == 0 or step == args.steps):
                vClean = _evaluateFixedValidationSet(model, fixedValBatches, device, useBf16)
                vAug = _evaluateFixedValidationSet(model, fixedAugValBatches, device, useBf16) if fixedAugValBatches else vClean
                vComp = 0.5 * vClean + 0.5 * vAug
                print(f"[T5-VAL] step={step}/{args.steps} clean={vClean:.4f} aug={vAug:.4f} composite={vComp:.4f}", flush=True)
                if vComp < bestValLoss:
                    bestValLoss = vComp
                    _atomicSaveSafetensors(extractTranskunAdapterStateDict(model), bestPath)
                    bestSaved = True
            if step % saveEvery == 0:
                _atomicSaveSafetensors(extractTranskunAdapterStateDict(model), outPath)
                if resumeCkpt:
                    _atomicSaveTorchCheckpoint(
                        {"step": step, "adapter": extractTranskunAdapterStateDict(model), "opt": opt.state_dict(), "bestValLoss": bestValLoss},
                        Path(resumeCkpt),
                    )

        restored = _restoreBestTrainableAdapter(model, bestPath) if bestSaved else False
        if fixedValBatches and not restored and status == "ok":
            raise RuntimeError(f"Expected best validation checkpoint at {bestPath}, but none was saved")
        s0Temp, s0Bias = _calibrateS0OnValidation(
            model, valEntries, args.clip_sec, sr, device, midiCache, durCache, baseRefSnap=baseRefSnap,
        )
        _atomicSaveSafetensors(extractTranskunAdapterStateDict(model, s0Temperature=s0Temp, s0Bias=s0Bias), outPath)
        report = {
            "status": status, "steps": args.steps, "entries": len(entries), "valEntries": len(valEntries),
            "paramStats": paramStats, "finalLoss": history[-1] if history else float("nan"),
            "bestValLoss": bestValLoss, "skippedNanSteps": skippedNan,
            "s0Temperature": s0Temp, "s0Bias": s0Bias, "output": str(outPath),
        }
        return report
    finally:
        elapsed = time.perf_counter() - tStart
        if quotaLedger:
            try:
                _updateQuotaLedger(quotaLedger, f"w5a_t5_{int(time.time())}", elapsed, burnRate, status, {"bestValLoss": report.get("bestValLoss")})
            except OSError as exc:
                print(f"[T5-QUOTA] Quota ledger write skipped ({exc})", flush=True)
        if not noUnassign:
            _unassignColabRuntime()


def buildArgParser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train or CPU-preflight Transkun V2 centered (9,5) downConvSkip + LoRA adapter.")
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
    p.add_argument("--kl-weight", type=float, default=0.35)
    p.add_argument("--unfreeze-heads", action="store_true", default=False)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--allow-cpu-bf16", action="store_true")
    p.add_argument("--codec-aug", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--max-compute-units", type=float, default=100.0)
    p.add_argument("--unit-burn-rate", type=float, default=5.5)
    p.add_argument("--quota-ledger", type=str, default=DEFAULT_QUOTA_LEDGER_PATH)
    p.add_argument("--max-wall-minutes", type=float, default=0.0)
    p.add_argument("--stop-file", type=str, default="")
    p.add_argument("--resume-checkpoint", type=str, default="")
    p.add_argument("--no-unassign", action="store_true")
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
