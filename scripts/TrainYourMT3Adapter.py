"""Train, bundle, and CPU-preflight the YourMT3+ Pure-LoRA Solo Cello adapter (`mc13_full_plus_256`)."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import importlib
import importlib.util
import json
import math
import os
import re
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mido
import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt
import soundfile as sf
import soxr
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from engine.Config import loadPreset
from engine.coupled.YourMT3CacheBridge import computeFileSha256, transcribeYourmt3WithCache
from engine.coupled.YourMT3LogitController import CodecTokenLayout
from engine.dna.CorpusCatalog import isHeldOutPath, verifyDatasetHoldoutFirewall
from engine.ingress.FFmpegLoader import decodeAudio, toMonoFiniteFloat32
from engine.neural.yourmt3.inference_loader import load_model_for_inference
from engine.neural.yourmt3.YourMT3Runner import YourMT3NativeRunner, resolveYourmt3TaskName
from engine.spectral.TranskunAdapter import LoraLinear

DEFAULT_YOURMT3_CKPT_REL = Path(
    "data/models/yourmt3/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2/model.ckpt"
)
SOLO_CELLO_GM_PROGRAM: int = 42
SOLO_CELLO_CHANNEL: int = 5
SOLO_CELLO_TRAIN_CHANNELS: tuple[int, ...] = (0, 4, 5, 7, 8, 11, 12)
SAMPLE_RATE_16K: int = 16000
SEGMENT_FRAMES: int = 32767
SEGMENT_DUR_SEC: float = SEGMENT_FRAMES / float(SAMPLE_RATE_16K)
TPS: int = 100
MIN_CELLO_NOTE_DUR_SEC: float = 0.035
_PAD_IGNORE_INDEX: int = -100
DEFAULT_QUOTA_LEDGER_PATH: str = "/content/drive/MyDrive/SaveMyMusic_GPU_Checkpoints/quota_ledger_cello.json"

DEFAULT_REGIME_WEIGHTS: dict[str, float] = {
    "arco_real_musicnet": 0.26,
    "arco_dry_urmp": 0.16,
    "scordatura_low_b1": 0.14,
    "multistop_rolled_chords": 0.16,
    "pizzicato_solo_and_chords": 0.14,
    "high_register_detache_staccato": 0.14,
}
_AUDIO_EXTS: tuple[str, ...] = (".flac", ".wav", ".aif", ".aiff")
_NOTE_BASE_PC: dict[str, int] = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_TINYSOL_RX = re.compile(r"^Vc-[^-]+-([A-Ga-g][#b]?-?\d+)-[a-z]+-([1-4]c)-", re.IGNORECASE)
_UIOWA_RX = re.compile(r"^Cello\.(pizz|arco)\.[a-z]+\.sul([CGDA])\.([A-Ga-g][b#]?\d+)\.", re.IGNORECASE)
_TINYSOL_STRING_MAP: dict[str, str] = {"4c": "C", "3c": "G", "2c": "D", "1c": "A"}
_STOP_REQUESTED: bool = False


@dataclass(frozen=True)
class CelloNote:
    onsetSec: float
    offsetSec: float
    midiPitch: int
    gmProgram: int = SOLO_CELLO_GM_PROGRAM


@dataclass(frozen=True)
class ContinuousTrackEntry:
    trackId: str
    source: str
    audioPath: Path
    labelPath: Path
    labelKind: str
    isDry: bool


@dataclass(frozen=True)
class IsolatedSampleEntry:
    sampleId: str
    source: str
    audioPath: Path
    technique: str
    midiPitch: int
    stringName: str
    activeStartSec: float
    activeEndSec: float


@dataclass
class CelloCorpusSplit:
    musicnet: list[ContinuousTrackEntry]
    urmp: list[ContinuousTrackEntry]
    arcoSamples: list[IsolatedSampleEntry]
    pizzSamples: list[IsolatedSampleEntry]


# ---------------------------------------------------------------------------
# Pure-LoRA Attachment, Mode Guard, & Channel-Sliced Weighted Loss
# ---------------------------------------------------------------------------

def _isTargetAttentionLinear(moduleName: str) -> bool:
    if moduleName == "pre_decoder.0.linear":
        return True
    if moduleName.startswith("encoder.blocks."):
        return (
            ".spectral_cross_attention." in moduleName
            or (".local_transformer." in moduleName and ".attention." in moduleName)
            or (".temporal_transformer." in moduleName and ".attention." in moduleName)
        )
    if moduleName.startswith("decoder.decoder.block."):
        return ".SelfAttention." in moduleName or ".EncDecAttention." in moduleName
    return False


def discoverYourmt3LoraTargetNames(model: nn.Module) -> list[str]:
    targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and _isTargetAttentionLinear(n)]
    if not targets:
        raise ValueError("No eligible YourMT3+ Attention nn.Linear targets discovered for LoRA attachment")
    return targets


def _replaceSubmoduleByPath(root: nn.Module, dottedPath: str, replacement: nn.Module) -> None:
    if "." not in dottedPath:
        setattr(root, dottedPath, replacement)
        return
    parentPath, leafName = dottedPath.rsplit(".", 1)
    setattr(root.get_submodule(parentPath), leafName, replacement)


def attachYourmt3TrainableLora(model: Any, *, loraRank: int = 8, loraAlpha: float = 16.0) -> dict[str, int]:
    """Freeze all base weights and attach zero-init `LoraLinear` on Encoder/Decoder Attention + `pre_decoder`."""
    if getattr(model, "_smmYourmt3LoraAttached", False):
        raise RuntimeError("YourMT3+ trainable LoRA is already attached to this model")
    for p in model.parameters():
        p.requires_grad = False
    targets = discoverYourmt3LoraTargetNames(model)
    for dottedName in targets:
        baseLinear = model.get_submodule(dottedName)
        if not isinstance(baseLinear, nn.Linear):
            raise TypeError(f"Expected nn.Linear at '{dottedName}', got {type(baseLinear).__name__}")
        wrapped = LoraLinear(baseLinear, rank=loraRank, alpha=loraAlpha).to(
            device=baseLinear.weight.device, dtype=baseLinear.weight.dtype
        )
        _replaceSubmoduleByPath(model, dottedName, wrapped)
    setattr(model, "_smmYourmt3LoraAttached", True)
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    frozen = sum(int(p.numel()) for p in model.parameters() if not p.requires_grad)
    return {"targetLayers": len(targets), "trainableParams": trainable, "frozenParams": frozen, "totalParams": trainable + frozen}


def setYourmt3AdapterTrainModes(model: nn.Module) -> None:
    """Keep base model `.eval()` (avoids `@torch.compile` & freezes `pre_encoder` BN); train ONLY `LoraLinear`."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, LoraLinear):
            mod.train()


def extractYourmt3AdapterStateDict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract strict `inference_loader._apply_adapter_weights`-compatible cloned CPU fp32 LoRA tensors."""
    out: dict[str, torch.Tensor] = {}
    for modName, mod in model.named_modules():
        if not isinstance(mod, LoraLinear):
            continue
        aT = mod.lora_A.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
        bT = mod.lora_B.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
        if not (bool(torch.isfinite(aT).all().item()) and bool(torch.isfinite(bT).all().item())):
            raise ValueError(f"Non-finite LoRA weights detected in '{modName}'")
        out[f"{modName}.lora_A"] = aT
        out[f"{modName}.lora_B"] = bT
        out[f"{modName}.lora_alpha"] = torch.tensor(float(mod.alpha), dtype=torch.float32)
    if not out:
        raise ValueError("No LoraLinear modules found when extracting YourMT3+ adapter state dict")
    return out


def restoreYourmt3AdapterStateDict(model: nn.Module, payload: dict[str, torch.Tensor]) -> int:
    restored = 0
    for modName, mod in model.named_modules():
        if not isinstance(mod, LoraLinear):
            continue
        aKey = f"{modName}.lora_A"
        bKey = f"{modName}.lora_B"
        alphaKey = f"{modName}.lora_alpha"
        if aKey not in payload or bKey not in payload:
            raise KeyError(f"Missing LoRA keys for '{modName}' in adapter payload")
        aVal = payload[aKey]
        bVal = payload[bKey]
        if tuple(aVal.shape) != tuple(mod.lora_A.shape) or tuple(bVal.shape) != tuple(mod.lora_B.shape):
            raise ValueError(f"LoRA shape mismatch for '{modName}': got A={tuple(aVal.shape)}, B={tuple(bVal.shape)}")
        if not (bool(torch.isfinite(aVal).all().item()) and bool(torch.isfinite(bVal).all().item())):
            raise ValueError(f"Non-finite LoRA tensor in payload for '{modName}'")
        with torch.no_grad():
            mod.lora_A.copy_(aVal.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.copy_(bVal.to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
        if alphaKey in payload:
            alphaVal = float(payload[alphaKey].item())
            if not math.isfinite(alphaVal) or alphaVal < 0.0:
                raise ValueError(f"Invalid alpha={alphaVal} for '{modName}'")
            mod.alpha = alphaVal
        restored += 1
    if restored == 0:
        raise ValueError("No LoraLinear modules found on model when restoring YourMT3+ adapter")
    return restored


def forwardYourmt3ChannelSlicedLogits(
    model: Any,
    xBatch: torch.FloatTensor,
    targetTokens: torch.LongTensor,
    activeChannels: Sequence[int],
    *,
    useBf16: bool = False,
) -> tuple[torch.FloatTensor, torch.LongTensor]:
    if xBatch.ndim != 3 or targetTokens.ndim != 3:
        raise ValueError(f"Expected 3D xBatch/targetTokens, got {tuple(xBatch.shape)} / {tuple(targetTokens.shape)}")
    chList = [int(c) for c in activeChannels]
    if not chList or len(chList) != int(targetTokens.shape[1]):
        raise ValueError(f"activeChannels len ({len(chList)}) != targetTokens dim 1 ({int(targetTokens.shape[1])})")

    layout = CodecTokenLayout.fromTaskManager(model.task_manager)
    nz = torch.nonzero((targetTokens != layout.padId).any(dim=(0, 1)), as_tuple=False)
    if nz.numel() == 0:
        raise ValueError("Target token batch contains 100% PAD tokens")
    trimmed = targetTokens[:, :, : int(nz[-1].item()) + 1].contiguous()
    ampDevice = "cuda" if xBatch.device.type == "cuda" else "cpu"

    with torch.no_grad():
        specFeat = model.pre_encoder(model.spectrogram(xBatch))
    if not bool(torch.isfinite(specFeat).all().item()):
        raise RuntimeError("Non-finite spectrogram/pre_encoder features encountered")

    with torch.amp.autocast(device_type=ampDevice, dtype=torch.bfloat16, enabled=bool(useBf16)):
        encRaw = model.encoder(inputs_embeds=specFeat)["last_hidden_state"]
        encHs = model.project_enc_raw(encRaw, active_channels=chList)
        decEmbeds = model.embed_tokens(model.shift_right_fn(trimmed))
        decHs, _ = model.decoder(inputs_embeds=decEmbeds, encoder_hidden_states=encHs, return_dict=False)
        if bool(model.model_cfg.get("tie_word_embeddings", True)):
            dModel = int(model.model_cfg["decoder"][model.decoder_type]["d_model"])
            decHs = decHs * (float(dModel) ** -0.5)
        logits = model.lm_head(decHs)
    return logits, trimmed


def computeYourmt3ChannelSlicedLoss(
    model: Any,
    xBatch: torch.FloatTensor,
    targetTokens: torch.LongTensor,
    activeChannels: Sequence[int],
    *,
    primaryChannelId: int = SOLO_CELLO_CHANNEL,
    useBf16: bool = False,
    distractorWeight: float = 0.15,
    tieOffWeight: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    chList = [int(c) for c in activeChannels]
    if int(primaryChannelId) not in chList:
        raise ValueError(f"primaryChannelId={primaryChannelId} missing from activeChannels={chList}")
    if not math.isfinite(distractorWeight) or distractorWeight < 0.0:
        raise ValueError(f"Invalid distractorWeight={distractorWeight}")
    if not math.isfinite(tieOffWeight) or tieOffWeight <= 0.0:
        raise ValueError(f"Invalid tieOffWeight={tieOffWeight}")

    layout = CodecTokenLayout.fromTaskManager(model.task_manager)
    logits, labels = forwardYourmt3ChannelSlicedLogits(model, xBatch, targetTokens, chList, useBf16=useBf16)
    logits32 = logits.float()
    maskedLabels = labels.masked_fill(labels == layout.padId, _PAD_IGNORE_INDEX)
    perTok = F.cross_entropy(
        logits32.reshape(-1, int(logits32.shape[-1])),
        maskedLabels.reshape(-1),
        ignore_index=_PAD_IGNORE_INDEX,
        reduction="none",
    ).reshape(labels.shape)

    validMask = labels != layout.padId
    primaryPos = chList.index(int(primaryChannelId))
    weights = torch.full_like(perTok, float(distractorWeight))
    primBoost = (labels[:, primaryPos, :] == layout.tieId) | (labels[:, primaryPos, :] == layout.velOffId)
    weights[:, primaryPos, :] = torch.where(primBoost, float(tieOffWeight), 1.0)
    weights = weights * validMask.float()
    weightSum = weights.sum()
    if float(weightSum.detach().item()) <= 0.0:
        raise RuntimeError("Zero active loss weight across channel-sliced YourMT3+ batch")
    totalLoss = (perTok * weights).sum() / weightSum

    with torch.no_grad():
        primValid = validMask[:, primaryPos, :]
        primDenom = max(1.0, float(primValid.sum().item()))
        primAcc = float(((logits32[:, primaryPos, :, :].argmax(dim=-1) == labels[:, primaryPos, :]) & primValid).sum().item() / primDenom)
    return totalLoss, {"loss": float(totalLoss.detach().item()), "primaryAcc": primAcc, "trimLen": float(labels.shape[2])}


# ---------------------------------------------------------------------------
# FastCodec Exact 2.0479s Segment Tokenizer & Corpus Parsers
# ---------------------------------------------------------------------------

def parseScientificPitchName(name: str) -> int:
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d+)", name.strip())
    if m is None:
        raise ValueError(f"Unparseable pitch token: {name!r}")
    pc = _NOTE_BASE_PC[m.group(1).lower()] + (1 if m.group(2) == "#" else (-1 if m.group(2) == "b" else 0))
    midi = (int(m.group(3)) + 1) * 12 + pc
    if not (0 <= midi <= 127):
        raise ValueError(f"Parsed MIDI pitch out of range [0, 127]: {name!r} -> {midi}")
    return midi


def trimOverlappingSamePitch(notes: list[CelloNote], *, minDurSec: float = 0.01) -> list[CelloNote]:
    if not notes:
        return []
    grouped: dict[tuple[int, int], list[CelloNote]] = {}
    for n in notes:
        if not (0 <= int(n.midiPitch) <= 127 and math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec)):
            continue
        onset = max(0.0, float(n.onsetSec))
        offset = float(n.offsetSec)
        if offset > onset:
            grouped.setdefault((int(n.gmProgram), int(n.midiPitch)), []).append(
                CelloNote(onset, offset, int(n.midiPitch), int(n.gmProgram))
            )
    cleaned: list[CelloNote] = []
    for keyNotes in grouped.values():
        keyNotes.sort(key=lambda item: (item.onsetSec, item.offsetSec))
        for idx, cur in enumerate(keyNotes):
            effOff = min(cur.offsetSec, keyNotes[idx + 1].onsetSec) if idx + 1 < len(keyNotes) else cur.offsetSec
            if effOff - cur.onsetSec >= minDurSec:
                cleaned.append(CelloNote(cur.onsetSec, effOff, cur.midiPitch, cur.gmProgram))
    cleaned.sort(key=lambda item: (item.onsetSec, item.gmProgram, item.midiPitch, item.offsetSec))
    return cleaned


def encodeSoloCelloSegmentTokens(
    notes: list[CelloNote],
    segStartSec: float,
    segDurSec: float,
    layout: CodecTokenLayout,
    *,
    activeChannels: tuple[int, ...] | list[int] = SOLO_CELLO_TRAIN_CHANNELS,
    primaryChannelId: int = SOLO_CELLO_CHANNEL,
    maxTokenLen: int = 256,
    tps: int = TPS,
    minNoteDurSec: float = MIN_CELLO_NOTE_DUR_SEC,
) -> np.ndarray:
    """Exact 2.0479s FastCodec tokenizer fixing vendored `note2event.py:313-317` full-window tie drop."""
    chList = [int(c) for c in activeChannels]
    if int(primaryChannelId) not in chList or segDurSec <= 0.0 or maxTokenLen < 4 or tps <= 0:
        raise ValueError(f"Invalid segment tokenizer arguments: primary={primaryChannelId}, segDur={segDurSec}")

    out = np.full((len(chList), int(maxTokenLen)), int(layout.padId), dtype=np.int64)
    primaryPos = chList.index(int(primaryChannelId))
    for idx in range(len(chList)):
        if idx != primaryPos:
            out[idx, 0] = int(layout.tieId)
            out[idx, 1] = int(layout.eosId)

    floored = [
        CelloNote(max(0.0, float(n.onsetSec)), max(float(n.offsetSec), max(0.0, float(n.onsetSec)) + float(minNoteDurSec)), int(n.midiPitch), int(n.gmProgram))
        for n in notes
        if 0 <= int(n.midiPitch) <= 127 and math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec)
    ]
    cleanNotes = trimOverlappingSamePitch(floored, minDurSec=0.01)

    segStart = float(segStartSec)
    segEnd = segStart + float(segDurSec)
    maxShift = int(layout.shiftEnd - layout.shiftStart)
    tieByKey: dict[tuple[int, int], CelloNote] = {}
    eventsByTick: list[tuple[int, int, int, int]] = []
    for n in cleanNotes:
        if n.onsetSec < segStart and n.offsetSec > segStart + 0.005:
            tieByKey[(n.gmProgram, n.midiPitch)] = n
            if n.offsetSec < segEnd:
                offTick = max(1, min(maxShift, int(round((n.offsetSec - segStart) * tps))))
                eventsByTick.append((offTick, 0, n.gmProgram, n.midiPitch))
        elif segStart <= n.onsetSec < segEnd - 0.005:
            onTick = max(0, min(maxShift, int(round((n.onsetSec - segStart) * tps))))
            eventsByTick.append((onTick, 1, n.gmProgram, n.midiPitch))
            if n.offsetSec < segEnd:
                offTick = max(0, min(maxShift, int(round((n.offsetSec - segStart) * tps))))
                if offTick <= onTick:
                    if onTick < maxShift:
                        offTick = onTick + 1
                    else:
                        continue
                eventsByTick.append((offTick, 0, n.gmProgram, n.midiPitch))

    eventsByTick.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    toks: list[int] = []
    progState: int | None = None
    activePairs: set[tuple[int, int]] = set()
    for tn in sorted(tieByKey.values(), key=lambda item: (item.gmProgram, item.midiPitch)):
        if tn.gmProgram != progState:
            toks.append(int(layout.progStart + tn.gmProgram))
            progState = tn.gmProgram
        toks.append(int(layout.pitchStart + tn.midiPitch))
        activePairs.add((tn.gmProgram, tn.midiPitch))
    toks.append(int(layout.tieId))

    curTick = 0
    velState: int | None = None
    for relTick, vel, prog, pitch in eventsByTick:
        pair = (prog, pitch)
        if vel == 0 and pair not in activePairs:
            continue
        if relTick > curTick:
            toks.append(int(layout.shiftStart + relTick))
            curTick = relTick
        if prog != progState:
            toks.append(int(layout.progStart + prog))
            progState = prog
        if vel != velState:
            toks.append(int(layout.velOnId if vel == 1 else layout.velOffId))
            velState = vel
        toks.append(int(layout.pitchStart + pitch))
        if vel == 1:
            activePairs.add(pair)
        else:
            activePairs.discard(pair)

    toks.append(int(layout.eosId))
    if len(toks) > maxTokenLen:
        toks = toks[: maxTokenLen - 1] + [int(layout.eosId)]
    out[primaryPos, : len(toks)] = toks
    return out


def parseMidiToCelloNotes(midiPath: Path, *, gmProgram: int = SOLO_CELLO_GM_PROGRAM) -> list[CelloNote]:
    mid = mido.MidiFile(str(midiPath))
    tempoUs = 500000
    tpb = max(1, int(mid.ticks_per_beat))
    curSec = 0.0
    active: dict[tuple[int, int], list[float]] = {}
    notes: list[CelloNote] = []
    for msg in mido.merge_tracks(mid.tracks):
        if msg.time > 0:
            curSec += float(mido.tick2second(msg.time, tpb, tempoUs))
        if msg.type == "set_tempo":
            tempoUs = int(msg.tempo)
        elif msg.type in ("note_on", "note_off") and getattr(msg, "channel", 0) != 9:
            key = (int(msg.channel), int(msg.note))
            if msg.type == "note_on" and int(msg.velocity) > 0:
                active.setdefault(key, []).append(curSec)
            else:
                starts = active.get(key)
                if starts:
                    onset = starts.pop(0)
                    if curSec > onset:
                        notes.append(CelloNote(onset, curSec, int(msg.note), gmProgram))
    for (_, pitch), starts in active.items():
        for onset in starts:
            if curSec > onset + 0.01:
                notes.append(CelloNote(onset, curSec, int(pitch), gmProgram))
    return trimOverlappingSamePitch(notes, minDurSec=0.01)


def parseUrmpNotesTxt(notesTxtPath: Path, *, gmProgram: int = SOLO_CELLO_GM_PROGRAM) -> list[CelloNote]:
    notes: list[CelloNote] = []
    for rawLine in notesTxtPath.read_text(encoding="utf-8").splitlines():
        parts = rawLine.strip().split()
        if len(parts) < 3:
            continue
        onset = float(parts[0])
        hz = float(parts[1])
        dur = float(parts[2])
        if not (math.isfinite(onset) and math.isfinite(hz) and math.isfinite(dur)) or hz <= 20.0 or dur <= 0.0:
            continue
        midiPitch = int(round(69.0 + 12.0 * math.log2(hz / 440.0)))
        if 21 <= midiPitch <= 108:
            notes.append(CelloNote(max(0.0, onset), max(0.0, onset) + dur, midiPitch, gmProgram))
    return trimOverlappingSamePitch(notes, minDurSec=0.01)


def detectActiveSampleBounds(audio: np.ndarray, sr: int, *, isPizz: bool) -> tuple[float, float]:
    y = toMonoFiniteFloat32(audio)
    if y.size == 0 or sr <= 0:
        return 0.0, 0.0
    win = max(64, int(round(0.010 * sr)))
    hop = max(32, win // 2)
    if y.size < win or float(np.max(np.abs(y))) < 1e-6:
        return 0.0, float(y.size) / float(sr)
    nFrames = 1 + (y.size - win) // hop
    csum = np.concatenate(([0.0], np.cumsum(y.astype(np.float64) ** 2)))
    starts = np.arange(nFrames) * hop
    rms = np.sqrt(np.maximum((csum[starts + win] - csum[starts]) / float(win), 0.0))
    rmsPeak = float(np.max(rms))
    if rmsPeak < 1e-7:
        return 0.0, float(y.size) / float(sr)
    onIdx = np.flatnonzero(rms >= rmsPeak * (10.0 ** (-34.0 / 20.0)))
    offIdx = np.flatnonzero(rms >= rmsPeak * (10.0 ** (-30.0 / 20.0)))
    tStart = max(0.0, (int(onIdx[0]) * hop) / float(sr) - (0.008 if isPizz else 0.015)) if onIdx.size else 0.0
    tEndRaw = ((int(offIdx[-1]) * hop + win) / float(sr)) if offIdx.size else (float(y.size) / float(sr))
    tEnd = min(float(y.size) / float(sr), max(tStart + (0.060 if isPizz else 0.140), tEndRaw))
    return round(tStart, 4), round(tEnd, 4)


def _loadAudio16kMono(audioPath: Path) -> np.ndarray:
    if audioPath.suffix.lower() in (".flac", ".wav"):
        try:
            info = sf.info(str(audioPath))
            if int(info.samplerate) == SAMPLE_RATE_16K and 1 <= int(info.channels) <= 2:
                data, _ = sf.read(str(audioPath), dtype="float32", always_2d=True)
                return np.ascontiguousarray(data.mean(axis=1, dtype=np.float32), dtype=np.float32)
        except (sf.LibsndfileError, OSError):
            pass
    y, _ = decodeAudio(audioPath, sampleRate=SAMPLE_RATE_16K)
    return y


def _discoverRawSoloCelloAssets(datasetRoot: Path) -> CelloCorpusSplit:
    if not datasetRoot.is_dir():
        raise FileNotFoundError(f"Solo cello dataset root not found: {datasetRoot}")
    musicnet: list[ContinuousTrackEntry] = []
    urmp: list[ContinuousTrackEntry] = []
    arcoSamples: list[IsolatedSampleEntry] = []
    pizzSamples: list[IsolatedSampleEntry] = []

    mnDir = datasetRoot / "musicnet_solo_cello"
    if mnDir.is_dir():
        for midPath in sorted(mnDir.glob("*_em.mid")):
            trackId = midPath.stem[:-3]
            if isHeldOutPath(f"musicnet {trackId}") or isHeldOutPath(str(midPath)):
                raise ValueError(f"Holdout track detected in musicnet_solo_cello: {midPath}")
            audPath = next((mnDir / f"{trackId}{ext}" for ext in _AUDIO_EXTS if (mnDir / f"{trackId}{ext}").is_file()), None)
            if audPath is None:
                raise FileNotFoundError(f"Missing audio file for MusicNet track {trackId} in {mnDir}")
            musicnet.append(ContinuousTrackEntry(f"musicnet_{trackId}", "musicnet", audPath, midPath, "midi", False))

    urmpDir = datasetRoot / "urmp_cello_train"
    if urmpDir.is_dir():
        for pieceDir in sorted(p for p in urmpDir.iterdir() if p.is_dir()):
            if isHeldOutPath(f"urmp {pieceDir.name}") or isHeldOutPath(str(pieceDir)):
                raise ValueError(f"Holdout piece detected in urmp_cello_train: {pieceDir}")
            notesTxts = sorted(pieceDir.glob("Notes_*_vc_*.txt"))
            audCands = [p for ext in _AUDIO_EXTS for p in sorted(pieceDir.glob(f"AuSep_*_vc_*{ext}"))]
            if not notesTxts or not audCands:
                raise FileNotFoundError(f"Incomplete URMP cello directory: {pieceDir}")
            urmp.append(ContinuousTrackEntry(f"urmp_{pieceDir.name}", "urmp", audCands[0], notesTxts[0], "urmp_notes", True))

    tsDir = datasetRoot / "tinysol_cello"
    if tsDir.is_dir():
        for audPath in sorted(p for p in tsDir.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_EXTS):
            if isHeldOutPath(str(audPath)):
                raise ValueError(f"Holdout file detected in tinysol_cello: {audPath}")
            m = _TINYSOL_RX.match(audPath.name)
            if m is None:
                raise ValueError(f"Unrecognized TinySOL cello filename: {audPath.name}")
            t0, t1 = detectActiveSampleBounds(_loadAudio16kMono(audPath), SAMPLE_RATE_16K, isPizz=False)
            arcoSamples.append(
                IsolatedSampleEntry(
                    f"tinysol_{audPath.stem}", "tinysol", audPath, "arco",
                    parseScientificPitchName(m.group(1)), _TINYSOL_STRING_MAP[m.group(2).lower()], t0, t1,
                )
            )

    for folderName in ("uiowa_cello_pizz", "uiowa_cello_arco"):
        uDir = datasetRoot / folderName
        if not uDir.is_dir():
            continue
        for audPath in sorted(p for p in uDir.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_EXTS):
            if isHeldOutPath(str(audPath)):
                raise ValueError(f"Holdout file detected in {folderName}: {audPath}")
            m = _UIOWA_RX.match(audPath.name)
            if m is None:
                raise ValueError(f"Unrecognized UIowa cello filename: {audPath.name}")
            tech = m.group(1).lower()
            t0, t1 = detectActiveSampleBounds(_loadAudio16kMono(audPath), SAMPLE_RATE_16K, isPizz=(tech == "pizz"))
            entry = IsolatedSampleEntry(
                f"uiowa_{tech}_{audPath.stem}", f"uiowa_{tech}", audPath, tech,
                parseScientificPitchName(m.group(3)), m.group(2).upper(), t0, t1,
            )
            (pizzSamples if tech == "pizz" else arcoSamples).append(entry)

    return CelloCorpusSplit(musicnet=musicnet, urmp=urmp, arcoSamples=arcoSamples, pizzSamples=pizzSamples)


def _atomicWriteJson(payload: dict[str, Any], outPath: Path) -> None:
    outPath.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = outPath.with_name(f"{outPath.name}.tmp")
    tmpPath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(str(tmpPath), str(outPath))


def buildColabBundle(datasetRoot: Path, bundleDir: Path) -> dict[str, Any]:
    """Convert raw 5-corpus cello dataset to compact 16 kHz mono FLAC + firewall-verified manifest."""
    assets = _discoverRawSoloCelloAssets(datasetRoot)
    if not (assets.musicnet or assets.urmp or assets.arcoSamples or assets.pizzSamples):
        raise ValueError(f"No valid solo cello training assets found under {datasetRoot}")

    bundleDir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    def _exportFlac(srcPath: Path, relDest: Path) -> str:
        dst = bundleDir / relDest
        dst.parent.mkdir(parents=True, exist_ok=True)
        y = _loadAudio16kMono(srcPath)
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 0.99:
            y = (y * (0.98 / peak)).astype(np.float32)
        tmpPath = dst.with_name(f"{dst.stem}.tmp.flac")
        sf.write(str(tmpPath), np.clip(y, -1.0, 1.0), SAMPLE_RATE_16K, format="FLAC", subtype="PCM_16")
        os.replace(str(tmpPath), str(dst))
        return computeFileSha256(dst)

    for tr in [*assets.musicnet, *assets.urmp]:
        relAud = Path("continuous") / tr.source / f"{tr.trackId}.flac"
        relLbl = Path("continuous") / tr.source / f"{tr.trackId}{tr.labelPath.suffix.lower()}"
        sha = _exportFlac(tr.audioPath, relAud)
        lblDst = bundleDir / relLbl
        lblDst.parent.mkdir(parents=True, exist_ok=True)
        lblDst.write_bytes(tr.labelPath.read_bytes())
        rows.append({
            "kind": "continuous", "piece_id": tr.trackId, "dataset": tr.source, "split": "train",
            "audio_path": relAud.as_posix(), "label_path": relLbl.as_posix(),
            "label_kind": tr.labelKind, "is_dry": tr.isDry, "audio_sha256": sha,
        })

    for smp in [*assets.arcoSamples, *assets.pizzSamples]:
        relAud = Path("samples") / smp.source / f"{smp.sampleId}.flac"
        sha = _exportFlac(smp.audioPath, relAud)
        rows.append({
            "kind": "isolated_sample", "piece_id": smp.sampleId, "dataset": smp.source, "split": "train",
            "technique": smp.technique, "midi_pitch": smp.midiPitch, "string_name": smp.stringName,
            "active_start_sec": smp.activeStartSec, "active_end_sec": smp.activeEndSec,
            "audio_path": relAud.as_posix(), "audio_sha256": sha,
        })

    manifestPath = bundleDir / "manifest.json"
    _atomicWriteJson({"schema_version": 1, "sample_rate": SAMPLE_RATE_16K, "items": rows}, manifestPath)
    firewallRes = verifyDatasetHoldoutFirewall(manifestPath)
    totalBytes = sum(p.stat().st_size for p in bundleDir.rglob("*") if p.is_file())
    return {
        "status": "ok", "bundleDir": str(bundleDir), "manifestPath": str(manifestPath),
        "musicnetCount": len(assets.musicnet), "urmpCount": len(assets.urmp),
        "arcoSampleCount": len(assets.arcoSamples), "pizzSampleCount": len(assets.pizzSamples),
        "totalBundleMb": round(totalBytes / (1024.0 * 1024.0), 2), "firewall": firewallRes,
    }


def loadCelloCorpus(dataDir: Path) -> CelloCorpusSplit:
    manifestPath = dataDir / "manifest.json"
    if not manifestPath.is_file():
        return _discoverRawSoloCelloAssets(dataDir)
    verifyDatasetHoldoutFirewall(manifestPath)
    items = json.loads(manifestPath.read_text(encoding="utf-8")).get("items", [])
    if not isinstance(items, list) or not items:
        raise ValueError(f"Empty solo cello manifest at {manifestPath}")

    musicnet: list[ContinuousTrackEntry] = []
    urmp: list[ContinuousTrackEntry] = []
    arcoSamples: list[IsolatedSampleEntry] = []
    pizzSamples: list[IsolatedSampleEntry] = []
    for row in items:
        kind = str(row["kind"])
        audPath = dataDir / str(row["audio_path"])
        if not audPath.is_file():
            raise FileNotFoundError(f"Bundle audio missing: {audPath}")
        if kind == "continuous":
            lblPath = dataDir / str(row["label_path"])
            if not lblPath.is_file():
                raise FileNotFoundError(f"Bundle label missing: {lblPath}")
            tr = ContinuousTrackEntry(
                str(row["piece_id"]), str(row["dataset"]), audPath, lblPath, str(row["label_kind"]), bool(row["is_dry"])
            )
            (musicnet if tr.source == "musicnet" else urmp).append(tr)
        elif kind == "isolated_sample":
            smp = IsolatedSampleEntry(
                str(row["piece_id"]), str(row["dataset"]), audPath, str(row["technique"]),
                int(row["midi_pitch"]), str(row["string_name"]),
                float(row["active_start_sec"]), float(row["active_end_sec"]),
            )
            (pizzSamples if smp.technique == "pizz" else arcoSamples).append(smp)
        else:
            raise ValueError(f"Unknown manifest row kind: {kind!r}")
    return CelloCorpusSplit(musicnet=musicnet, urmp=urmp, arcoSamples=arcoSamples, pizzSamples=pizzSamples)


def splitTrainAndValCorpus(full: CelloCorpusSplit) -> tuple[CelloCorpusSplit, CelloCorpusSplit]:
    def _tailSplit(items: list[Any], valMax: int) -> tuple[list[Any], list[Any]]:
        if len(items) < 2:
            return list(items), []
        nVal = min(valMax, max(1, len(items) // 5))
        return list(items[:-nVal]), list(items[-nVal:])

    def _strideSplit(samples: list[IsolatedSampleEntry]) -> tuple[list[IsolatedSampleEntry], list[IsolatedSampleEntry]]:
        if len(samples) < 6:
            return list(samples), []
        return [s for i, s in enumerate(samples) if i % 10 != 9], [s for i, s in enumerate(samples) if i % 10 == 9]

    mnTr, mnVa = _tailSplit(full.musicnet, 2)
    urTr, urVa = _tailSplit(full.urmp, 1)
    arTr, arVa = _strideSplit(full.arcoSamples)
    pzTr, pzVa = _strideSplit(full.pizzSamples)
    return CelloCorpusSplit(mnTr, urTr, arTr, pzTr), CelloCorpusSplit(mnVa, urVa, arVa, pzVa)


# ---------------------------------------------------------------------------
# Pre-Crop Cello DSP Augmentation & 6 Balanced Technique Regimes
# ---------------------------------------------------------------------------

def _applyBiquadShelf(audio: np.ndarray, sr: int, cutoffHz: float, gainDb: float, *, highShelf: bool) -> np.ndarray:
    if abs(gainDb) < 0.25 or audio.size == 0:
        return audio
    sos = butter(2, float(np.clip(cutoffHz / max(0.5 * sr, 1.0), 0.01, 0.90)), btype="highpass" if highShelf else "lowpass", output="sos")
    band = sosfilt(sos, audio.astype(np.float64))
    return (audio.astype(np.float64) + ((10.0 ** (gainDb / 20.0)) - 1.0) * band).astype(np.float32)


def _applyHallRir(audio: np.ndarray, sr: int, rng: np.random.Generator, *, rtRange: tuple[float, float], wetRange: tuple[float, float]) -> np.ndarray:
    if audio.size < 256:
        return audio
    rt60 = float(rng.uniform(rtRange[0], rtRange[1]))
    preDelay = max(1, int(round(float(rng.uniform(6.0, 32.0)) * 1e-3 * sr)))
    wet = float(rng.uniform(wetRange[0], wetRange[1]))
    nTail = min(int(round(min(rt60, 1.6) * sr)), max(256, audio.size))
    tArr = np.arange(nTail, dtype=np.float64) / float(sr)
    rir = rng.standard_normal(nTail) * np.exp(-6.907755 * tArr / max(0.15, rt60))
    rir /= float(np.linalg.norm(rir)) + 1e-9
    rev = fftconvolve(audio.astype(np.float64), rir, mode="full")[: audio.size]
    shifted = np.zeros_like(rev)
    if preDelay < rev.size:
        shifted[preDelay:] = rev[:-preDelay]
    return ((1.0 - wet) * audio.astype(np.float64) + wet * shifted).astype(np.float32)


def _applyResamplePitchShift(
    audio: np.ndarray, notes: list[CelloNote], sr: int, semitones: float, *, shiftLabels: int = 0, minPitch: int = 35, maxPitch: int = 96
) -> tuple[np.ndarray, list[CelloNote]]:
    if abs(semitones) < 1e-3 or audio.size == 0:
        return audio, list(notes)
    ratio = 2.0 ** (float(semitones) / 12.0)
    outAud = soxr.resample(audio.astype(np.float32), float(sr) * ratio, float(sr), quality="HQ").astype(np.float32)
    invRatio = 1.0 / ratio
    shifted = [
        CelloNote(max(0.0, n.onsetSec * invRatio), max(n.onsetSec * invRatio + 0.01, n.offsetSec * invRatio), n.midiPitch + shiftLabels, n.gmProgram)
        for n in notes
        if minPitch <= (n.midiPitch + shiftLabels) <= maxPitch
    ]
    return outAud, trimOverlappingSamePitch(shifted, minDurSec=0.01)


def _applySubWindowDynamicRamp(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if audio.size < 256:
        return audio
    db0 = float(rng.uniform(-12.0, 0.0))
    db1 = float(rng.uniform(-12.0, 0.0))
    if abs(db1 - db0) < 3.0:
        db1 = max(-14.0, min(0.0, db0 + float(rng.choice([-8.0, 8.0]))))
    ramp = np.linspace(10.0 ** (db0 / 20.0), 10.0 ** (db1 / 20.0), audio.size, dtype=np.float32)
    return (audio * ramp).astype(np.float32)


def _applyAdditiveNoise(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    snrDb = float(rng.uniform(24.0, 44.0))
    sigRms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)) + 1e-8)
    noise = rng.standard_normal(audio.size).astype(np.float32)
    if rng.random() < 0.5:
        noise = sosfilt(butter(1, 0.15, btype="lowpass", output="sos"), noise).astype(np.float32)
    noise *= (sigRms / (10.0 ** (snrDb / 20.0))) / float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)) + 1e-8)
    return (audio + noise).astype(np.float32)


class CelloAudioCache:
    """In-memory 16 kHz mono audio & note cache for zero-I/O training steps."""

    def __init__(self) -> None:
        self._audioByPath: dict[Path, np.ndarray] = {}
        self._notesByTrack: dict[str, list[CelloNote]] = {}

    def getAudio(self, path: Path) -> np.ndarray:
        cached = self._audioByPath.get(path)
        if cached is None:
            cached = _loadAudio16kMono(path)
            self._audioByPath[path] = cached
        return cached

    def getTrackNotes(self, tr: ContinuousTrackEntry) -> list[CelloNote]:
        cached = self._notesByTrack.get(tr.trackId)
        if cached is None:
            if tr.labelKind == "midi":
                cached = parseMidiToCelloNotes(tr.labelPath)
            elif tr.labelKind == "urmp_notes":
                cached = parseUrmpNotesTxt(tr.labelPath)
            else:
                raise ValueError(f"Unsupported labelKind: {tr.labelKind!r}")
            self._notesByTrack[tr.trackId] = cached
        return cached

    def getActiveSampleSlice(self, smp: IsolatedSampleEntry) -> np.ndarray:
        full = self.getAudio(smp.audioPath)
        i0 = max(0, min(full.size, int(round(smp.activeStartSec * SAMPLE_RATE_16K))))
        i1 = max(i0 + 1, min(full.size, int(round(smp.activeEndSec * SAMPLE_RATE_16K))))
        slc = full[i0:i1].copy()
        peak = float(np.max(np.abs(slc))) if slc.size else 0.0
        return (slc / peak).astype(np.float32) if peak > 1e-6 else slc


def _extractParentClip(
    tr: ContinuousTrackEntry, cache: CelloAudioCache, rng: np.random.Generator, *, parentSec: float = 6.0, preferLow: bool = False
) -> tuple[np.ndarray, list[CelloNote]]:
    fullAud = cache.getAudio(tr.audioPath)
    fullNotes = cache.getTrackNotes(tr)
    durSec = float(fullAud.size) / float(SAMPLE_RATE_16K)
    if durSec <= parentSec + 0.05:
        pStart, pEnd = 0.0, durSec
    else:
        cands = [n for n in fullNotes if n.midiPitch <= 43] if preferLow else fullNotes
        if cands and rng.random() < 0.80:
            anchor = cands[int(rng.integers(0, len(cands)))]
            pStart = float(np.clip(anchor.onsetSec - float(rng.uniform(0.5, max(0.6, parentSec - 1.5))), 0.0, max(0.0, durSec - parentSec)))
        else:
            pStart = float(rng.uniform(0.0, max(0.0, durSec - parentSec)))
        pEnd = min(durSec, pStart + parentSec)

    s0 = int(round(pStart * SAMPLE_RATE_16K))
    s1 = min(fullAud.size, int(round(pEnd * SAMPLE_RATE_16K)))
    clipNotes = [
        CelloNote(max(0.0, n.onsetSec - pStart), min(pEnd - pStart, n.offsetSec - pStart), n.midiPitch, n.gmProgram)
        for n in fullNotes
        if n.offsetSec > pStart and n.onsetSec < pEnd
    ]
    return fullAud[s0:s1].copy(), trimOverlappingSamePitch(clipNotes, minDurSec=0.01)


def _cropAugmentedParent(
    parentAud: np.ndarray, parentNotes: list[CelloNote], rng: np.random.Generator, *, forceRir: bool, augment: bool
) -> tuple[np.ndarray, list[CelloNote], float]:
    y = parentAud.copy()
    notes = list(parentNotes)
    if augment:
        if rng.random() < 0.70:
            y, notes = _applyResamplePitchShift(y, notes, SAMPLE_RATE_16K, float(rng.uniform(-20.0, 20.0)) / 100.0)
        if rng.random() < 0.65:
            y = _applyBiquadShelf(y, SAMPLE_RATE_16K, float(rng.uniform(110.0, 300.0)), float(rng.uniform(-4.5, 4.5)), highShelf=False)
            y = _applyBiquadShelf(y, SAMPLE_RATE_16K, float(rng.uniform(1800.0, 4800.0)), float(rng.uniform(-5.0, 4.5)), highShelf=True)
        if forceRir or rng.random() < 0.45:
            y = _applyHallRir(y, SAMPLE_RATE_16K, rng, rtRange=(0.35, 2.35) if forceRir else (0.30, 1.45), wetRange=(0.16, 0.52) if forceRir else (0.08, 0.28))
        if rng.random() < 0.40:
            y = _applySubWindowDynamicRamp(y, rng)
        if rng.random() < 0.65:
            y = _applyAdditiveNoise(y, rng)
    elif forceRir:
        y = _applyHallRir(y, SAMPLE_RATE_16K, rng, rtRange=(0.75, 0.85), wetRange=(0.24, 0.26))

    maxCrop = max(0.0, float(y.size) / float(SAMPLE_RATE_16K) - SEGMENT_DUR_SEC)
    if maxCrop <= 0.01:
        cropStart = 0.0
    elif notes and rng.random() < 0.55:
        anchor = notes[int(rng.integers(0, len(notes)))]
        cropStart = float(np.clip(0.5 * (anchor.onsetSec + anchor.offsetSec) - float(rng.uniform(0.0, 0.45)), 0.0, maxCrop))
    else:
        cropStart = float(rng.uniform(0.0, maxCrop))

    c0 = int(round(cropStart * SAMPLE_RATE_16K))
    seg = y[c0 : c0 + SEGMENT_FRAMES].astype(np.float32, copy=False)
    if seg.size < SEGMENT_FRAMES:
        padded = np.zeros(SEGMENT_FRAMES, dtype=np.float32)
        padded[: seg.size] = seg
        seg = padded
    peak = float(np.max(np.abs(seg)))
    if peak > 1e-6:
        if augment:
            seg = (seg * (float(rng.uniform(0.08, 0.92)) / peak)).astype(np.float32)
        elif peak > 0.95:
            seg = (seg * (0.90 / peak)).astype(np.float32)
    return np.ascontiguousarray(np.clip(seg, -1.0, 1.0), dtype=np.float32), notes, cropStart


def _mixSample(
    buf: np.ndarray, aud: np.ndarray, onsetSec: float, durSec: float, gain: float, *, isPizz: bool, bowSwellDip: bool = False
) -> float:
    i0 = max(0, int(round(onsetSec * SAMPLE_RATE_16K)))
    want = max(int(round(MIN_CELLO_NOTE_DUR_SEC * SAMPLE_RATE_16K)), int(round(durSec * SAMPLE_RATE_16K)))
    useLen = min(want, aud.size, buf.size - i0)
    if i0 >= buf.size or useLen < 32:
        return onsetSec
    seg = aud[:useLen].astype(np.float32, copy=True)
    fadeIn = min(useLen // 5, int(round((0.004 if isPizz else 0.014) * SAMPLE_RATE_16K)))
    fadeOut = min(useLen // 3, int(round((0.025 if isPizz else 0.045) * SAMPLE_RATE_16K)))
    if fadeIn > 1:
        seg[:fadeIn] *= np.linspace(0.0, 1.0, fadeIn, dtype=np.float32)
    if fadeOut > 1:
        seg[-fadeOut:] *= np.linspace(1.0, 0.0, fadeOut, dtype=np.float32)
    if bowSwellDip and useLen > int(0.45 * SAMPLE_RATE_16K):
        t = np.linspace(0.0, 1.0, useLen, dtype=np.float32)
        seg *= (1.0 - 0.58 * np.exp(-0.5 * ((t - 0.5) / 0.14) ** 2)).astype(np.float32)
    buf[i0 : i0 + useLen] += seg * float(gain)
    return float(i0 + useLen) / float(SAMPLE_RATE_16K)


def _maybeShiftScordatura(
    buf: np.ndarray, notes: list[CelloNote], rng: np.random.Generator, *, prob: float, augment: bool
) -> tuple[np.ndarray, list[CelloNote]]:
    if augment and rng.random() < prob:
        st = int(rng.choice([-1, -2]))
        return _applyResamplePitchShift(buf, notes, SAMPLE_RATE_16K, float(st), shiftLabels=st, minPitch=35, maxPitch=91)
    return buf, notes


def _composeMultistopRolledClip(
    arcoSamples: list[IsolatedSampleEntry], cache: CelloAudioCache, rng: np.random.Generator, *, augment: bool
) -> tuple[np.ndarray, list[CelloNote], float]:
    parentSec = 4.6
    buf = np.zeros(int(round(parentSec * SAMPLE_RATE_16K)), dtype=np.float32)
    byStr: dict[str, list[IsolatedSampleEntry]] = {"C": [], "G": [], "D": [], "A": []}
    for s in arcoSamples:
        if s.stringName in byStr:
            byStr[s.stringName].append(s)
    avail = [st for st in ("C", "G", "D", "A") if byStr[st]]
    notes: list[CelloNote] = []
    cursor = float(rng.uniform(0.15, 0.70))
    for _ in range(int(rng.integers(2, 5))):
        if cursor >= parentSec - 0.55:
            break
        nV = int(rng.choice([2, 3, 4], p=[0.35, 0.35, 0.30]))
        isRolled = bool(rng.random() < 0.70)
        if len(avail) >= nV:
            s0 = int(rng.integers(0, len(avail) - nV + 1))
            chosen = avail[s0 : s0 + nV]
        else:
            chosen = [avail[i % len(avail)] for i in range(nV)]
        picked: list[IsolatedSampleEntry] = []
        used: set[int] = set()
        for stName in chosen:
            cand = byStr[stName][int(rng.integers(0, len(byStr[stName])))]
            if cand.midiPitch not in used:
                picked.append(cand)
                used.add(cand.midiPitch)
        picked.sort(key=lambda item: item.midiPitch)
        spread = float(rng.uniform(0.028, 0.095)) if isRolled else float(rng.uniform(0.0, 0.015))
        baseDur = float(rng.uniform(0.55, 1.55))
        for vIdx, smp in enumerate(picked):
            onset = cursor + vIdx * spread
            dur = float(rng.uniform(0.22, 0.55)) if (isRolled and len(picked) >= 3 and vIdx < len(picked) - 2) else baseDur
            endSec = _mixSample(buf, cache.getActiveSampleSlice(smp), onset, dur, float(rng.uniform(0.45, 0.90)), isPizz=False)
            if endSec - onset >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(onset, endSec, smp.midiPitch))
        cursor += float(rng.uniform(0.65, 1.35))
    buf, notes = _maybeShiftScordatura(buf, notes, rng, prob=0.35, augment=augment)
    return _cropAugmentedParent(buf, notes, rng, forceRir=True, augment=augment)


def _composePizzicatoClip(
    pizzSamples: list[IsolatedSampleEntry], arcoSamples: list[IsolatedSampleEntry], cache: CelloAudioCache, rng: np.random.Generator, *, augment: bool
) -> tuple[np.ndarray, list[CelloNote], float]:
    parentSec = 4.6
    buf = np.zeros(int(round(parentSec * SAMPLE_RATE_16K)), dtype=np.float32)
    notes: list[CelloNote] = []
    cursor = float(rng.uniform(0.10, 0.55))
    mixArco = bool(arcoSamples) and bool(rng.random() < 0.30)
    while cursor < parentSec - 0.35:
        if mixArco and rng.random() < 0.25:
            smp = arcoSamples[int(rng.integers(0, len(arcoSamples)))]
            endSec = _mixSample(buf, cache.getActiveSampleSlice(smp), cursor, float(rng.uniform(0.28, 0.85)), float(rng.uniform(0.5, 0.9)), isPizz=False)
            if endSec - cursor >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(cursor, endSec, smp.midiPitch))
            cursor += float(rng.uniform(0.32, 0.78))
            continue
        isChord = bool(rng.random() < 0.42)
        nPlucks = int(rng.choice([2, 3, 4], p=[0.45, 0.35, 0.20])) if isChord else 1
        spread = float(rng.uniform(0.0, 0.040)) if isChord else 0.0
        used: set[int] = set()
        for k in range(nPlucks):
            smp = pizzSamples[int(rng.integers(0, len(pizzSamples)))]
            if smp.midiPitch in used:
                continue
            used.add(smp.midiPitch)
            onset = cursor + k * spread
            endSec = _mixSample(buf, cache.getActiveSampleSlice(smp), onset, float(rng.uniform(0.12, 0.45)), float(rng.uniform(0.50, 0.95)), isPizz=True)
            if endSec - onset >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(onset, endSec, smp.midiPitch))
        cursor += float(rng.uniform(0.14, 0.52))
    buf, notes = _maybeShiftScordatura(buf, notes, rng, prob=0.25, augment=augment)
    return _cropAugmentedParent(buf, notes, rng, forceRir=True, augment=augment)


def _composeHighDetacheOrSwellClip(
    arcoSamples: list[IsolatedSampleEntry], cache: CelloAudioCache, rng: np.random.Generator, *, augment: bool
) -> tuple[np.ndarray, list[CelloNote], float]:
    parentSec = 4.6
    buf = np.zeros(int(round(parentSec * SAMPLE_RATE_16K)), dtype=np.float32)
    notes: list[CelloNote] = []
    mode = str(rng.choice(["high_harmonics", "rapid_detache", "sustained_swell"], p=[0.36, 0.36, 0.28]))
    if mode == "high_harmonics":
        highPool = [s for s in arcoSamples if s.midiPitch >= 67] or arcoSamples
        cursor = float(rng.uniform(0.10, 0.50))
        while cursor < parentSec - 0.40:
            smp = highPool[int(rng.integers(0, len(highPool)))]
            aud = cache.getActiveSampleSlice(smp)
            pitch = smp.midiPitch
            if pitch >= 74 and rng.random() < 0.45:
                upSt = int(rng.integers(1, min(8, 92 - pitch)))
                if upSt > 0:
                    aud = soxr.resample(aud, float(SAMPLE_RATE_16K) * (2.0 ** (upSt / 12.0)), float(SAMPLE_RATE_16K), quality="HQ").astype(np.float32)
                    pitch += upSt
            if rng.random() < 0.35:
                aud = _applyBiquadShelf(aud, SAMPLE_RATE_16K, 2400.0, -7.5, highShelf=True)
            endSec = _mixSample(buf, aud, cursor, float(rng.uniform(0.22, 0.95)), float(rng.uniform(0.45, 0.90)), isPizz=False)
            if endSec - cursor >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(cursor, endSec, pitch))
            cursor += float(rng.uniform(0.24, 0.72))
    elif mode == "rapid_detache":
        cursor = float(rng.uniform(0.15, 0.55))
        baseSmp = arcoSamples[int(rng.integers(0, len(arcoSamples)))]
        ioi = float(rng.uniform(0.085, 0.165))
        samePitch = bool(rng.random() < 0.50)
        for _ in range(int(rng.integers(8, 22))):
            if cursor >= parentSec - 0.25:
                break
            smp = baseSmp if samePitch else arcoSamples[int(rng.integers(0, len(arcoSamples)))]
            dur = min(ioi * float(rng.uniform(0.55, 0.88)), max(MIN_CELLO_NOTE_DUR_SEC, ioi - 0.015))
            endSec = _mixSample(buf, cache.getActiveSampleSlice(smp), cursor, dur, float(rng.uniform(0.48, 0.92)), isPizz=False)
            if endSec - cursor >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(cursor, endSec, smp.midiPitch))
            cursor += ioi
    else:
        cursor = float(rng.uniform(0.10, 0.45))
        while cursor < parentSec - 0.85:
            smp = arcoSamples[int(rng.integers(0, len(arcoSamples)))]
            endSec = _mixSample(buf, cache.getActiveSampleSlice(smp), cursor, float(rng.uniform(1.05, 2.35)), float(rng.uniform(0.55, 0.92)), isPizz=False, bowSwellDip=True)
            if endSec - cursor >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(cursor, endSec, smp.midiPitch))
            cursor = endSec + float(rng.uniform(0.02, 0.18))
    return _cropAugmentedParent(buf, notes, rng, forceRir=True, augment=augment)


def _sampleRegimeExample(
    regime: str, corpus: CelloCorpusSplit, cache: CelloAudioCache, rng: np.random.Generator, *, augment: bool
) -> tuple[np.ndarray, list[CelloNote], float]:
    if regime == "arco_real_musicnet":
        pool = corpus.musicnet or corpus.urmp
        tr = pool[int(rng.integers(0, len(pool)))]
        return _cropAugmentedParent(*_extractParentClip(tr, cache, rng), rng, forceRir=tr.isDry, augment=augment)
    if regime == "arco_dry_urmp":
        pool = corpus.urmp or corpus.musicnet
        tr = pool[int(rng.integers(0, len(pool)))]
        return _cropAugmentedParent(*_extractParentClip(tr, cache, rng), rng, forceRir=True, augment=augment)
    if regime == "scordatura_low_b1":
        shiftSt = int(rng.choice([-1, -2]))
        if (corpus.musicnet or corpus.urmp) and (not corpus.arcoSamples or rng.random() < 0.60):
            pool = [*corpus.musicnet, *corpus.urmp]
            pAud, pNotes = _extractParentClip(pool[int(rng.integers(0, len(pool)))], cache, rng, parentSec=6.2, preferLow=True)
            pAud, pNotes = _applyResamplePitchShift(pAud, pNotes, SAMPLE_RATE_16K, float(shiftSt), shiftLabels=shiftSt, minPitch=35, maxPitch=91)
            return _cropAugmentedParent(pAud, pNotes, rng, forceRir=True, augment=augment)
        lowPool = [s for s in corpus.arcoSamples if s.midiPitch <= 48] or corpus.arcoSamples
        buf = np.zeros(int(round(4.6 * SAMPLE_RATE_16K)), dtype=np.float32)
        notes: list[CelloNote] = []
        cursor = float(rng.uniform(0.10, 0.45))
        while cursor < 4.10:
            smp = lowPool[int(rng.integers(0, len(lowPool)))]
            endSec = _mixSample(buf, cache.getActiveSampleSlice(smp), cursor, float(rng.uniform(0.45, 1.35)), float(rng.uniform(0.55, 0.92)), isPizz=False)
            if endSec - cursor >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(cursor, endSec, smp.midiPitch))
            cursor += float(rng.uniform(0.40, 0.95))
        buf, notes = _applyResamplePitchShift(buf, notes, SAMPLE_RATE_16K, float(shiftSt), shiftLabels=shiftSt, minPitch=35, maxPitch=91)
        return _cropAugmentedParent(buf, notes, rng, forceRir=True, augment=augment)
    if regime == "multistop_rolled_chords":
        return _composeMultistopRolledClip(corpus.arcoSamples, cache, rng, augment=augment)
    if regime == "pizzicato_solo_and_chords":
        return _composePizzicatoClip(corpus.pizzSamples, corpus.arcoSamples, cache, rng, augment=augment)
    if regime == "high_register_detache_staccato":
        return _composeHighDetacheOrSwellClip(corpus.arcoSamples, cache, rng, augment=augment)
    raise ValueError(f"Unknown cello training regime: {regime!r}")


def _resolveAvailableRegimeWeights(corpus: CelloCorpusSplit, requested: dict[str, float]) -> tuple[list[str], np.ndarray]:
    hasCont = bool(corpus.musicnet or corpus.urmp)
    eligible = {
        "arco_real_musicnet": hasCont,
        "arco_dry_urmp": hasCont,
        "scordatura_low_b1": hasCont or bool(corpus.arcoSamples),
        "multistop_rolled_chords": bool(corpus.arcoSamples),
        "pizzicato_solo_and_chords": bool(corpus.pizzSamples),
        "high_register_detache_staccato": bool(corpus.arcoSamples),
    }
    avail = [reg for reg, w in requested.items() if w > 0.0 and eligible.get(reg, False)]
    if not avail:
        raise ValueError("No eligible cello training regimes available for the provided corpus")
    probs = np.asarray([float(requested[reg]) for reg in avail], dtype=np.float64)
    return avail, probs / float(np.sum(probs))


def sampleCelloBatch(
    corpus: CelloCorpusSplit,
    cache: CelloAudioCache,
    layout: CodecTokenLayout,
    batchSize: int,
    rng: np.random.Generator,
    *,
    regimeWeights: dict[str, float],
    activeChannels: tuple[int, ...] = SOLO_CELLO_TRAIN_CHANNELS,
    maxTokenLen: int = 256,
    augment: bool = True,
    forcedRegime: str | None = None,
) -> tuple[torch.FloatTensor, torch.LongTensor]:
    regNames, regProbs = _resolveAvailableRegimeWeights(corpus, regimeWeights)
    xList: list[np.ndarray] = []
    yList: list[np.ndarray] = []
    for _ in range(int(batchSize)):
        regime = forcedRegime if forcedRegime is not None else str(rng.choice(regNames, p=regProbs))
        segAud, parentNotes, cropStart = _sampleRegimeExample(regime, corpus, cache, rng, augment=augment)
        toks = encodeSoloCelloSegmentTokens(
            parentNotes, cropStart, SEGMENT_DUR_SEC, layout,
            activeChannels=activeChannels, primaryChannelId=SOLO_CELLO_CHANNEL, maxTokenLen=maxTokenLen,
        )
        xList.append(segAud[np.newaxis, :])
        yList.append(toks)
    return torch.from_numpy(np.stack(xList, axis=0)).float(), torch.from_numpy(np.stack(yList, axis=0)).long()


# ---------------------------------------------------------------------------
# Quota Guard, Preflight Smoke Test, & Training Loop
# ---------------------------------------------------------------------------

def _handleStopSignal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[YMT3-CELLO-QUOTA] Signal {signum} received; stopping cleanly after current step.", flush=True)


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


def _computeStepLr(step: int, totalSteps: int, warmupSteps: int, baseLr: float) -> float:
    if step <= warmupSteps:
        return baseLr * float(step) / float(max(1, warmupSteps))
    prog = min(1.0, max(0.0, float(step - warmupSteps) / float(max(1, totalSteps - warmupSteps))))
    return baseLr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _checkQuotaOrStop(tStart: float, maxWallSec: float, stopFile: str, maxUnits: float, burnRate: float) -> str | None:
    if _STOP_REQUESTED:
        return "signal"
    if stopFile and Path(stopFile).exists():
        return "stop_file"
    elapsed = time.perf_counter() - tStart
    if maxWallSec > 0.0 and elapsed >= maxWallSec:
        return "max_wall_minutes"
    if maxUnits > 0.0 and (elapsed / 3600.0) * max(0.0, burnRate) >= maxUnits:
        return "max_compute_units"
    return None


def _updateQuotaLedger(ledgerPath: str, runId: str, elapsedSec: float, burnRate: float, status: str, metrics: dict[str, Any]) -> None:
    if not ledgerPath:
        return
    p = Path(ledgerPath)
    data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"runs": [], "total_units": 0.0}
    runs = list(data.get("runs", []))
    runs.append({"run_id": runId, "elapsed_sec": round(elapsedSec, 2), "units_used": round((elapsedSec / 3600.0) * max(0.0, burnRate), 4), "status": status, "metrics": metrics})
    data["runs"] = runs
    data["total_units"] = round(sum(float(r.get("units_used", 0.0)) for r in runs), 4)
    _atomicWriteJson(data, p)


def _unassignColabRuntime() -> None:
    if importlib.util.find_spec("google") is None or importlib.util.find_spec("google.colab") is None:
        return
    if importlib.util.find_spec("google.colab.runtime") is None or importlib.util.find_spec("IPython") is None:
        return
    getIpy = getattr(importlib.import_module("IPython"), "get_ipython", None)
    if not callable(getIpy) or getIpy() is None:
        print("[COLAB-UNASSIGN] Subprocess has no IPython kernel; trigger runtime.unassign() from notebook cell.", flush=True)
        return
    unassignFn = getattr(importlib.import_module("google.colab.runtime"), "unassign", None)
    if callable(unassignFn):
        unassignFn()


def _snapshotPreEncoderBnStats(model: nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    preEnc = getattr(model, "pre_encoder", None)
    if preEnc is None:
        return {}
    return {
        name: (mod.running_mean.detach().cpu().clone(), mod.running_var.detach().cpu().clone())
        for name, mod in preEnc.named_modules()
        if isinstance(mod, nn.BatchNorm2d)
    }


def runCpuPreflightSmokeTest(
    checkpointPath: Path, outAdapterPath: Path, *, loraRank: int = 8, loraAlpha: float = 16.0, useBf16: bool = False
) -> dict[str, Any]:
    """$0 CPU preflight verifying zero-init parity, BN freeze, grad isolation, save/reload merge parity & [5] FSM."""
    ckpt = Path(checkpointPath)
    if not ckpt.is_file():
        raise FileNotFoundError(f"YourMT3+ checkpoint missing for preflight: {ckpt}")
    taskName = resolveYourmt3TaskName(ckpt)
    model = load_model_for_inference(ckpt, device="cpu", task_name=taskName)
    layout = CodecTokenLayout.fromTaskManager(model.task_manager)

    tArr = np.arange(SEGMENT_FRAMES, dtype=np.float32) / float(SAMPLE_RATE_16K)
    synthWave = (
        0.25 * np.sin(2.0 * math.pi * 61.74 * tArr)
        + 0.20 * np.sin(2.0 * math.pi * 123.47 * tArr)
        + 0.15 * np.sin(2.0 * math.pi * 185.00 * tArr)
        + 0.15 * np.sin(2.0 * math.pi * 293.66 * tArr)
    ).astype(np.float32)
    synthNotes = [CelloNote(0.0, 3.5, 50), CelloNote(0.60, 1.80, 35), CelloNote(0.66, 1.85, 42)]
    tokArr = encodeSoloCelloSegmentTokens(
        synthNotes, 0.50, SEGMENT_DUR_SEC, layout,
        activeChannels=SOLO_CELLO_TRAIN_CHANNELS, primaryChannelId=SOLO_CELLO_CHANNEL, maxTokenLen=int(model.max_total_token_length),
    )
    primPos = SOLO_CELLO_TRAIN_CHANNELS.index(SOLO_CELLO_CHANNEL)
    _, decTies, _, decErr = model.task_manager.detokenize(tokArr[primPos].tolist(), start_time=0.50)
    if sum(int(v) for v in decErr.values()) != 0 or not any(int(t.pitch) == 50 and int(t.program) == SOLO_CELLO_GM_PROGRAM for t in decTies):
        raise RuntimeError(f"Segment tokenizer round-trip failed: err={dict(decErr)}")

    xBatch = torch.from_numpy(synthWave[np.newaxis, np.newaxis, :]).float()
    yBatch = torch.from_numpy(tokArr[np.newaxis, :, :]).long()
    with torch.no_grad():
        baseLogits, _ = forwardYourmt3ChannelSlicedLogits(model, xBatch, yBatch, SOLO_CELLO_TRAIN_CHANNELS, useBf16=False)

    paramStats = attachYourmt3TrainableLora(model, loraRank=loraRank, loraAlpha=loraAlpha)
    setYourmt3AdapterTrainModes(model)
    if model.training or model.encoder.training or model.decoder.training:
        raise RuntimeError("Base YourMT3+ modules must stay in eval() to disable @torch.compile and freeze BN")

    bnBefore = _snapshotPreEncoderBnStats(model)
    with torch.no_grad():
        zeroLogits, _ = forwardYourmt3ChannelSlicedLogits(model, xBatch, yBatch, SOLO_CELLO_TRAIN_CHANNELS, useBf16=False)
    zeroInitMaxDiff = float((baseLogits.float() - zeroLogits.float()).abs().max().item())
    if zeroInitMaxDiff > 1e-5:
        raise RuntimeError(f"Zero-init LoRA parity failed: maxDiff={zeroInitMaxDiff}")

    trainParams = [p for p in model.parameters() if p.requires_grad]
    frozenParams = [p for p in model.parameters() if not p.requires_grad]
    opt = torch.optim.AdamW(trainParams, lr=1e-3, weight_decay=0.0)
    losses: list[float] = []
    gradALayers = 0
    gradBLayers = 0
    for stepIdx in range(2):
        setYourmt3AdapterTrainModes(model)
        opt.zero_grad(set_to_none=True)
        loss, _ = computeYourmt3ChannelSlicedLoss(model, xBatch, yBatch, SOLO_CELLO_TRAIN_CHANNELS, useBf16=useBf16)
        lossVal = float(loss.detach().item())
        if not math.isfinite(lossVal):
            raise RuntimeError(f"Non-finite smoke-test loss at step {stepIdx + 1}: {lossVal!r}")
        loss.backward()
        if any(p.grad is not None for p in frozenParams):
            raise RuntimeError("Frozen base parameter unexpectedly received gradient")
        if stepIdx == 1:
            for mod in model.modules():
                if isinstance(mod, LoraLinear):
                    if mod.lora_A.grad is not None and bool(torch.isfinite(mod.lora_A.grad).all().item()) and float(mod.lora_A.grad.abs().sum().item()) > 0.0:
                        gradALayers += 1
                    if mod.lora_B.grad is not None and bool(torch.isfinite(mod.lora_B.grad).all().item()) and float(mod.lora_B.grad.abs().sum().item()) > 0.0:
                        gradBLayers += 1
        opt.step()
        losses.append(lossVal)

    bnAfter = _snapshotPreEncoderBnStats(model)
    maxBnDrift = max(
        (max(float((m0 - bnAfter[n][0]).abs().max().item()), float((v0 - bnAfter[n][1]).abs().max().item())) for n, (m0, v0) in bnBefore.items()),
        default=0.0,
    )
    if maxBnDrift > 0.0:
        raise RuntimeError(f"pre_encoder BatchNorm2d running stats mutated: maxDrift={maxBnDrift}")

    stateDict = extractYourmt3AdapterStateDict(model)
    _atomicSaveSafetensors(stateDict, outAdapterPath)
    model.eval()
    with torch.no_grad():
        trainAfter, _ = forwardYourmt3ChannelSlicedLogits(model, xBatch, yBatch, SOLO_CELLO_TRAIN_CHANNELS, useBf16=False)

    reloaded = load_model_for_inference(ckpt, device="cpu", task_name=taskName, adapter_path=outAdapterPath)
    with torch.no_grad():
        mergedAfter, _ = forwardYourmt3ChannelSlicedLogits(reloaded, xBatch, yBatch, SOLO_CELLO_TRAIN_CHANNELS, useBf16=False)
    mergeMaxDiff = float((trainAfter.float() - mergedAfter.float()).abs().max().item())
    if mergeMaxDiff > 1e-4:
        raise RuntimeError(f"Train-vs-merged LoRA logit parity failed: maxDiff={mergeMaxDiff}")

    runner = YourMT3NativeRunner(model=reloaded, device="cpu", batchSize=1, adapterPath=outAdapterPath)
    decodeRes = transcribeYourmt3WithCache(
        runner=runner, audio16k=synthWave, sr=SAMPLE_RATE_16K, preset=loadPreset("solo_cello"), useFsm=True, soloOverlapStride=False
    )
    if decodeRes.activeChannels != [SOLO_CELLO_CHANNEL]:
        raise RuntimeError(f"Expected adapted solo_cello activeChannels=[5], got {decodeRes.activeChannels}")

    return {
        "status": "ok", "taskName": taskName, "paramStats": paramStats,
        "adapterKeyCount": len(stateDict), "adapterBytes": int(outAdapterPath.stat().st_size),
        "zeroInitMaxDiff": zeroInitMaxDiff, "mergeMaxDiff": mergeMaxDiff, "maxBnDrift": maxBnDrift,
        "gradALayers": gradALayers, "gradBLayers": gradBLayers, "losses": [round(v, 5) for v in losses],
        "decodedActiveChannels": decodeRes.activeChannels, "decodedNotesCount": len(decodeRes.notes),
    }


def _evaluateBalancedValidation(
    model: Any, valBatchesByRegime: dict[str, list[tuple[torch.FloatTensor, torch.LongTensor]]],
    device: str, useBf16: bool, distractorWeight: float, tieOffWeight: float,
) -> tuple[float, dict[str, float]]:
    model.eval()
    perRegime: dict[str, float] = {}
    with torch.no_grad():
        for regName, batches in valBatchesByRegime.items():
            vals: list[float] = []
            for xB, yB in batches:
                loss, _ = computeYourmt3ChannelSlicedLoss(
                    model, xB.to(device), yB.to(device), SOLO_CELLO_TRAIN_CHANNELS,
                    useBf16=useBf16, distractorWeight=distractorWeight, tieOffWeight=tieOffWeight,
                )
                v = float(loss.detach().item())
                if not math.isfinite(v):
                    raise RuntimeError(f"Non-finite validation loss in regime '{regName}': {v!r}")
                vals.append(v)
            if vals:
                perRegime[regName] = float(np.mean(vals))
    return (float(np.mean(list(perRegime.values()))) if perRegime else float("inf")), perRegime


def runFullTraining(args: argparse.Namespace) -> dict[str, Any]:
    global _STOP_REQUESTED
    _STOP_REQUESTED = False
    signal.signal(signal.SIGTERM, _handleStopSignal)
    signal.signal(signal.SIGINT, _handleStopSignal)
    tStart = time.perf_counter()

    maxUnits = float(args.max_compute_units)
    burnRate = float(args.unit_burn_rate)
    if float(args.max_wall_minutes) > 0.0:
        maxWallSec = float(args.max_wall_minutes) * 60.0
    elif maxUnits > 0.0:
        maxWallSec = (maxUnits / max(1e-4, burnRate)) * 3600.0
    else:
        maxWallSec = 0.0
    status = "ok"
    report: dict[str, Any] = {}
    try:
        trainCorpus, valCorpus = splitTrainAndValCorpus(loadCelloCorpus(Path(args.data_dir)))
        regimeWeights = dict(DEFAULT_REGIME_WEIGHTS)
        if args.regime_weights:
            parsed = json.loads(str(args.regime_weights))
            unknown = sorted(set(parsed.keys()) - set(DEFAULT_REGIME_WEIGHTS.keys()))
            if not isinstance(parsed, dict) or not parsed or unknown:
                raise ValueError(f"Invalid --regime-weights (unknown={unknown})")
            regimeWeights = {k: float(parsed.get(k, 0.0)) for k in DEFAULT_REGIME_WEIGHTS}

        ckptPath = Path(args.checkpoint)
        taskName = resolveYourmt3TaskName(ckptPath)
        baseCkptSha = computeFileSha256(ckptPath)
        device = str(args.device)
        model = load_model_for_inference(ckptPath, device=device, task_name=taskName)
        paramStats = attachYourmt3TrainableLora(model, loraRank=int(args.lora_rank), loraAlpha=float(args.lora_alpha))
        setYourmt3AdapterTrainModes(model)

        trainParams = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainParams, lr=float(args.lr), weight_decay=float(args.weight_decay))
        useBf16 = bool(args.bf16) and ((torch.cuda.is_available() and torch.cuda.is_bf16_supported()) if device.startswith("cuda") else bool(args.allow_cpu_bf16))
        layout = CodecTokenLayout.fromTaskManager(model.task_manager)
        cache = CelloAudioCache()
        rng = np.random.default_rng(int(args.seed))
        valRng = np.random.default_rng(int(args.seed) + 777)

        valRegNames, _ = _resolveAvailableRegimeWeights(valCorpus, regimeWeights)
        valBs = max(1, min(int(args.batch_size), 8))
        valBatchesByRegime = {
            regName: [
                sampleCelloBatch(valCorpus, cache, layout, valBs, valRng, regimeWeights=regimeWeights, maxTokenLen=int(model.max_total_token_length), augment=(regName != "arco_real_musicnet"), forcedRegime=regName)
                for _ in range(int(args.val_batches_per_regime))
            ]
            for regName in valRegNames
        }

        outPath = Path(args.output)
        outPath.parent.mkdir(parents=True, exist_ok=True)
        bestPath = outPath.with_suffix(".best.safetensors")
        resumeCkpt = str(args.resume_checkpoint or "")
        startStep = 1
        bestValLoss = float("inf")
        bestSaved = False
        bestPerRegime: dict[str, float] = {}
        if resumeCkpt and Path(resumeCkpt).is_file():
            ckptState = torch.load(resumeCkpt, map_location=device, weights_only=True)
            restoreYourmt3AdapterStateDict(model, ckptState["adapter"])
            opt.load_state_dict(ckptState["opt"])
            startStep = int(ckptState.get("step", 0)) + 1
            bestValLoss = float(ckptState.get("bestValLoss", float("inf")))
            bestSaved = bestPath.is_file()

        gradAccum = max(1, int(args.grad_accum))
        warmupSteps = max(1, int(args.warmup_steps))
        valEvery = max(1, int(args.val_every))
        saveEvery = max(1, int(args.save_every))
        maxTotalNan = max(20, int(0.05 * int(args.steps)))
        skippedNan = 0
        consecNan = 0
        lastCompletedStep = startStep - 1
        history: list[float] = []

        for step in range(startStep, int(args.steps) + 1):
            reason = _checkQuotaOrStop(tStart, maxWallSec, str(args.stop_file or ""), maxUnits, burnRate)
            if reason is not None:
                status = f"early_stop:{reason}"
                print(f"[YMT3-CELLO-QUOTA] Early stop ({reason}) at step {step}/{args.steps}", flush=True)
                if resumeCkpt and lastCompletedStep >= startStep and (lastCompletedStep % saveEvery != 0):
                    _atomicSaveTorchCheckpoint({"step": lastCompletedStep, "adapter": extractYourmt3AdapterStateDict(model), "opt": opt.state_dict(), "bestValLoss": bestValLoss}, Path(resumeCkpt))
                break

            stepLr = _computeStepLr(step, int(args.steps), warmupSteps, float(args.lr))
            for pg in opt.param_groups:
                pg["lr"] = stepLr

            setYourmt3AdapterTrainModes(model)
            opt.zero_grad(set_to_none=True)
            accumLoss = 0.0
            accumAcc = 0.0
            badStep = False
            for _ in range(gradAccum):
                xB, yB = sampleCelloBatch(trainCorpus, cache, layout, int(args.batch_size), rng, regimeWeights=regimeWeights, maxTokenLen=int(model.max_total_token_length), augment=True)
                loss, stepMetrics = computeYourmt3ChannelSlicedLoss(
                    model, xB.to(device), yB.to(device), SOLO_CELLO_TRAIN_CHANNELS,
                    useBf16=useBf16, distractorWeight=float(args.distractor_weight), tieOffWeight=float(args.tie_off_weight),
                )
                if not bool(torch.isfinite(loss)):
                    badStep = True
                    break
                (loss / float(gradAccum)).backward()
                accumLoss += stepMetrics["loss"] / float(gradAccum)
                accumAcc += stepMetrics["primaryAcc"] / float(gradAccum)

            if badStep or not bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(trainParams, float(args.grad_clip)))):
                opt.zero_grad(set_to_none=True)
                skippedNan += 1
                consecNan += 1
                if consecNan > 10 or skippedNan > maxTotalNan:
                    raise RuntimeError(f"Aborted YourMT3+ Cello training on runaway NaN (consec={consecNan}, total={skippedNan})")
                continue

            opt.step()
            lastCompletedStep = step
            consecNan = 0
            history.append(accumLoss)
            if step == 1 or step % max(1, int(args.log_every)) == 0 or step == int(args.steps):
                print(f"[YMT3-CELLO] step={step}/{args.steps} lr={stepLr:.2e} loss={accumLoss:.4f} primAcc={accumAcc:.3f} nanSkip={skippedNan}", flush=True)

            if valBatchesByRegime and (step % valEvery == 0 or step == int(args.steps)):
                vComp, vPerReg = _evaluateBalancedValidation(model, valBatchesByRegime, device, useBf16, float(args.distractor_weight), float(args.tie_off_weight))
                regStr = " ".join(f"{k}={v:.3f}" for k, v in sorted(vPerReg.items()))
                print(f"[YMT3-CELLO-VAL] step={step}/{args.steps} comp={vComp:.4f} ({regStr})", flush=True)
                if vComp < bestValLoss:
                    bestValLoss = vComp
                    bestPerRegime = dict(vPerReg)
                    _atomicSaveSafetensors(extractYourmt3AdapterStateDict(model), bestPath)
                    bestSaved = True

            if step == 50 or step % saveEvery == 0:
                _atomicSaveSafetensors(extractYourmt3AdapterStateDict(model), outPath)
                if resumeCkpt:
                    _atomicSaveTorchCheckpoint({"step": step, "adapter": extractYourmt3AdapterStateDict(model), "opt": opt.state_dict(), "bestValLoss": bestValLoss}, Path(resumeCkpt))

        if bestSaved and bestPath.is_file():
            restoreYourmt3AdapterStateDict(model, load_file(str(bestPath), device="cpu"))
        _atomicSaveSafetensors(extractYourmt3AdapterStateDict(model), outPath)
        metaPath = outPath.with_suffix(".meta.json")
        _atomicWriteJson(
            {
                "preset_scope": "solo_cello", "base_ckpt_sha256": baseCkptSha, "base_ckpt_name": ckptPath.name,
                "task_name": taskName, "lora_rank": int(args.lora_rank), "lora_alpha": float(args.lora_alpha),
                "target_layers": paramStats["targetLayers"], "trainable_params": paramStats["trainableParams"],
                "steps_completed": lastCompletedStep, "regime_weights": regimeWeights,
                "best_val_loss": bestValLoss, "best_val_per_regime": bestPerRegime, "status": status,
            },
            metaPath,
        )
        report = {
            "status": status, "stepsCompleted": lastCompletedStep, "paramStats": paramStats,
            "finalLoss": history[-1] if history else float("nan"), "bestValLoss": bestValLoss,
            "bestValPerRegime": bestPerRegime, "skippedNanSteps": skippedNan, "output": str(outPath), "meta": str(metaPath),
        }
        return report
    finally:
        elapsed = time.perf_counter() - tStart
        if args.quota_ledger:
            try:
                _updateQuotaLedger(str(args.quota_ledger), f"ymt3_cello_{int(time.time())}", elapsed, burnRate, status, {"bestValLoss": report.get("bestValLoss"), "stepsCompleted": report.get("stepsCompleted")})
            except OSError as exc:
                print(f"[YMT3-CELLO-QUOTA] Quota ledger write skipped ({exc})", flush=True)
        if not bool(args.no_unassign):
            _unassignColabRuntime()


def buildArgParser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train, bundle, or CPU-preflight YourMT3+ Solo Cello Pure-LoRA adapter.")
    p.add_argument("--smoke-test", action="store_true", help="Run $0 CPU 2-step preflight against real YourMT3+ checkpoint.")
    p.add_argument("--build-colab-bundle", action="store_true", help="Build compact 16 kHz FLAC + manifest bundle for Colab.")
    p.add_argument("--dataset-root", type=str, default=r"D:\SaveMyMusicDatasets\solo_cello_train")
    p.add_argument("--bundle-dir", type=str, default=r"D:\SaveMyMusicDatasets\cello_colab_bundle")
    p.add_argument("--data-dir", type=str, default="")
    p.add_argument("--checkpoint", type=str, default=str(ROOT / DEFAULT_YOURMT3_CKPT_REL))
    p.add_argument("--output", type=str, default="data/models/yourmt3/solo_cello_lora_v1.safetensors")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--val-every", type=int, default=400)
    p.add_argument("--val-batches-per-regime", type=int, default=2)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--distractor-weight", type=float, default=0.15)
    p.add_argument("--tie-off-weight", type=float, default=1.5)
    p.add_argument("--regime-weights", type=str, default="")
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--allow-cpu-bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--max-compute-units", type=float, default=20.0)
    p.add_argument("--unit-burn-rate", type=float, default=5.5)
    p.add_argument("--quota-ledger", type=str, default=DEFAULT_QUOTA_LEDGER_PATH)
    p.add_argument("--max-wall-minutes", type=float, default=0.0)
    p.add_argument("--stop-file", type=str, default="")
    p.add_argument("--resume-checkpoint", type=str, default="")
    p.add_argument("--no-unassign", action="store_true")
    return p


def main() -> None:
    args = buildArgParser().parse_args()
    if args.build_colab_bundle:
        print(json.dumps(buildColabBundle(Path(args.dataset_root), Path(args.bundle_dir)), indent=2))
        return
    if args.smoke_test:
        with tempfile.TemporaryDirectory() as tmp:
            rep = runCpuPreflightSmokeTest(
                Path(args.checkpoint), Path(tmp) / "smoke_solo_cello_lora.safetensors",
                loraRank=int(args.lora_rank), loraAlpha=float(args.lora_alpha), useBf16=bool(args.allow_cpu_bf16),
            )
        print(json.dumps(rep, indent=2))
        return
    if not str(args.data_dir).strip():
        raise ValueError("Provide --data-dir (or pass --smoke-test / --build-colab-bundle)")
    print(json.dumps(runFullTraining(args), indent=2))


if __name__ == "__main__":
    main()
