"""YourMT3+ fp16 `enc_raw` cache bridge, MoE entropy hook `H[B, T]`, 50% solo stride & FSM decode."""
from __future__ import annotations

import hashlib
import math
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.coupled.YourMT3LogitController import (
    CodecTokenLayout, SlotConstraint, YourMT3GrammarFsmController,
    buildCodecMetadataVersion, buildPresetSlotConstraints, selectActiveChannelsForPreset, validateCodecMetadataVersion,
)
from engine.neural.yourmt3.YourMT3Runner import DecodedMT3Note, YourMT3NativeRunner
from engine.Schema import InstrumentationPreset

_SHA256_LOCK = threading.Lock()
_SHA256_STAT_CACHE: dict[tuple[str, int, int], str] = {}
_SHA256_CACHE_MAX = 256
_LOG_EPS = 1.0e-12
_FP16_SAFE_MAX = float(np.finfo(np.float16).max)
_SEG_INPUT_FRAMES = 32767
_TICKS_PER_SEC = 100


@dataclass
class YourMT3DecodeResult:
    """Full WP-N4 YourMT3+ decode output: 35-trained direct notes, FSM errors, MoE entropy `H[N, T]`."""

    notes: list[DecodedMT3Note]
    errCounter: Counter[str]
    activeChannels: list[int]
    startSecs: list[float]
    hopFraction: float
    moeEntropy: np.ndarray  # [N_seg, T] float32
    encRawBySeg: list[np.ndarray]  # [1, T, groupSz*C_active, 128] float16 (empty if stored in StateTensor)


def computeFileSha256(path: Path | None) -> str:
    """Compute streamed SHA-256 digest cached safely by `(resolvedPath, size, mtime_ns)`."""
    if path is None:
        return ""
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Checkpoint/adapter file not found: {resolved}")
    if not resolved.is_file():
        raise IsADirectoryError(f"Expected file path, got non-file: {resolved}")
    st = resolved.stat()
    statKey = (str(resolved), int(st.st_size), int(st.st_mtime_ns))
    with _SHA256_LOCK:
        cached = _SHA256_STAT_CACHE.get(statKey)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with resolved.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    digest = h.hexdigest()
    with _SHA256_LOCK:
        if len(_SHA256_STAT_CACHE) >= _SHA256_CACHE_MAX:
            _SHA256_STAT_CACHE.clear()
        _SHA256_STAT_CACHE[statKey] = digest
    return digest


def buildYourmt3CacheKey(ckptPath: Path, device: str, adapterPath: Path | None = None) -> tuple[str, str, str]:
    """Immutable `(ckptSha256, adapterSha256, normalizedDevice)` cache key preventing stale collisions."""
    devStr = str(device).strip()
    devNorm = "cuda:0" if devStr == "cuda" else devStr
    return (
        computeFileSha256(ckptPath),
        computeFileSha256(adapterPath) if adapterPath is not None else "",
        devNorm,
    )


def _resolveMoeBlockClass() -> type | None:
    try:
        from engine.neural.yourmt3.model.ff_layer import MixtralSparseMoeBlock
        return MixtralSparseMoeBlock
    except ImportError:
        return None


def _findTemporalMoeBlocks(model: Any) -> list[Any]:
    encoder = getattr(model, "encoder", None)
    if encoder is None or not hasattr(encoder, "named_modules"):
        return []
    moeCls = _resolveMoeBlockClass()
    return [
        mod
        for name, mod in encoder.named_modules()
        if "temporal_transformer" in name
        and ((moeCls is not None and isinstance(mod, moeCls)) or type(mod).__name__ == "MixtralSparseMoeBlock")
    ]


def _computeSafeMoeEntropyFrame(routerLogits: torch.Tensor, hiddenIn: torch.Tensor, numLatents: int) -> np.ndarray | None:
    if hiddenIn.ndim < 2 or routerLogits.numel() == 0:
        return None
    tLen = int(hiddenIn.shape[1])
    nExp = int(routerLogits.shape[-1])
    if tLen < 1 or nExp < 1:
        return None
    totalRows = int(routerLogits.numel()) // nExp
    if totalRows % (numLatents * tLen) == 0:
        bsz, latDim = totalRows // (numLatents * tLen), numLatents
    elif totalRows % tLen == 0:
        bsz, latDim = totalRows // tLen, 1
    else:
        return None
    raw4 = routerLogits.detach().float().reshape(bsz, latDim, tLen, nExp)
    finiteRow = torch.all(torch.isfinite(raw4), dim=-1)
    clean4 = torch.nan_to_num(raw4, nan=0.0, posinf=50.0, neginf=-50.0)
    probs = F.softmax(clean4, dim=-1)
    rowEnt = -(probs * torch.log(probs.clamp_min(_LOG_EPS))).sum(dim=-1)
    maxEnt = math.log(float(nExp)) if nExp > 1 else 0.0
    safeEnt = torch.where(finiteRow, rowEnt, torch.full_like(rowEnt, maxEnt)).mean(dim=1)
    return safeEnt.cpu().numpy().astype(np.float32, copy=False)


@contextmanager
def captureTemporalMoeEntropy(model: Any) -> Iterator[list[np.ndarray]]:
    """Attach read-only MoE entropy hooks on temporal blocks, guarding NaN/layout and always removing hooks."""
    moeBlocks = _findTemporalMoeBlocks(model)
    encCfg = getattr(getattr(model, "encoder", None), "config", None)
    numLatents = max(1, int(getattr(encCfg, "num_latents", 26)))
    collected: list[np.ndarray] = []
    handles: list[Any] = []

    def _hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> None:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return
        if not isinstance(output, tuple) or len(output) < 2 or not isinstance(output[1], torch.Tensor):
            return
        ent = _computeSafeMoeEntropyFrame(output[1], inputs[0], numLatents)
        if ent is not None:
            collected.append(ent)

    try:
        for blk in moeBlocks:
            handles.append(blk.register_forward_hook(_hook))
        yield collected
    finally:
        for h in handles:
            h.remove()


def _sliceActiveEncRawLatents(encRaw: torch.FloatTensor, activeChannels: list[int], groupSize: int = 2) -> torch.FloatTensor:
    """Slice pre-`pre_decoder` `[B, T, K, D]` to `[B, T, groupSize*C_active, D]` with strict bounds validation."""
    if encRaw.ndim != 4 or groupSize < 1 or not activeChannels:
        raise ValueError(f"Invalid encRaw/activeChannels: shape={tuple(encRaw.shape)}, active={activeChannels}, group={groupSize}")
    maxCh = int(encRaw.shape[2]) // int(groupSize)
    latentIdx: list[int] = []
    for ch in activeChannels:
        cInt = int(ch)
        if cInt < 0 or cInt >= maxCh:
            raise ValueError(f"activeChannel {cInt} out of bounds [0, {maxCh}) for encRaw shape {tuple(encRaw.shape)}")
        latentIdx.extend(range(cInt * groupSize, (cInt + 1) * groupSize))
    return encRaw.index_select(dim=2, index=torch.tensor(latentIdx, dtype=torch.long, device=encRaw.device))


def _groupSizeForModel(model: Any) -> int:
    preDec = getattr(model, "pre_decoder", [])
    if len(preDec) == 1 and hasattr(preDec[0], "in_ch_per_group"):
        return int(preDec[0].in_ch_per_group)
    return 2


def _encodeBatchWithMoeEntropyPair(
    model: Any, batchAudio: torch.FloatTensor, activeChannels: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with torch.inference_mode():
        with captureTemporalMoeEntropy(model) as layerEnts:
            encRawFull = model.encode_audio(batchAudio)
        encActive = _sliceActiveEncRawLatents(encRawFull, activeChannels, groupSize=_groupSizeForModel(model))
        encSafe = torch.nan_to_num(encActive.detach().float(), nan=0.0, posinf=_FP16_SAFE_MAX, neginf=-_FP16_SAFE_MAX)
        encClamped = encSafe.clamp(-_FP16_SAFE_MAX, _FP16_SAFE_MAX)
        encFp32 = encClamped.cpu().numpy().astype(np.float32, copy=False)
        encFp16 = encClamped.cpu().to(torch.float16).numpy()

    if layerEnts:
        batchEnt = np.mean(np.stack(layerEnts, axis=0), axis=0).astype(np.float32, copy=False)
    else:
        batchEnt = np.zeros((int(batchAudio.shape[0]), int(encFp16.shape[1])), dtype=np.float32)
    return encFp32, encFp16, batchEnt


def encodeBatchWithMoeEntropy(
    model: Any, batchAudio: torch.FloatTensor, activeChannels: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Encode one batch `[B, 1, inputFrames]` -> `(encRawActiveFp16 [B, T, 2*C_act, 128], H [B, T])`."""
    _, encFp16, batchEnt = _encodeBatchWithMoeEntropyPair(model, batchAudio, activeChannels)
    return encFp16, batchEnt


def _reindexEncHsToSlots(
    encHs: torch.Tensor,
    activeChannels: list[int],
    slotConstraints: list[SlotConstraint] | None,
    device: torch.device,
) -> torch.Tensor:
    """Align 4D `[B, C_act, T, D]` encoder hidden states to `slotConstraints` order/fan-out; no-op on 3D `t5`."""
    if slotConstraints is None or encHs.ndim != 4:
        return encHs
    chToPos = {int(c): idx for idx, c in enumerate(activeChannels)}
    fanIdx: list[int] = []
    for sc in slotConstraints:
        cid = int(sc.channelId)
        if cid not in chToPos:
            raise ValueError(f"SlotConstraint channelId {cid} not in activeChannels {activeChannels}")
        fanIdx.append(chToPos[cid])
    if fanIdx != list(range(int(encHs.shape[1]))):
        return encHs.index_select(dim=1, index=torch.tensor(fanIdx, dtype=torch.long, device=device))
    return encHs


def _mergeSlotConstraintsFor3d(slots: list[SlotConstraint]) -> list[SlotConstraint]:
    if len(slots) <= 1:
        return list(slots)
    return [
        SlotConstraint(
            channelId=int(slots[0].channelId),
            allowedPrograms=frozenset().union(*(s.allowedPrograms for s in slots)),
            pitchMin=min(int(s.pitchMin) for s in slots),
            pitchMax=max(int(s.pitchMax) for s in slots),
            allowDrum=any(bool(s.allowDrum) for s in slots),
        )
    ]


def _audioSampleLength(audio: np.ndarray) -> int:
    arr = np.asarray(audio)
    if arr.size == 0:
        return 0
    if arr.ndim == 1:
        return int(arr.shape[0])
    if arr.ndim == 2:
        return int(arr.shape[1]) if (arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]) else int(arr.shape[0])
    raise ValueError(f"Expected 1D mono or 2D stereo audio, got shape {arr.shape}")


def _resolveSegDurSec(model: Any) -> float:
    cfg = getattr(model, "audio_cfg", None)
    if isinstance(cfg, dict):
        frames = float(cfg.get("input_frames", _SEG_INPUT_FRAMES))
        modelSr = float(cfg.get("sample_rate", 16000))
        if frames > 0.0 and modelSr > 0.0:
            return frames / modelSr
    return float(_SEG_INPUT_FRAMES) / 16000.0


def decodeFromCachedEncRaw(
    runner: YourMT3NativeRunner,
    encRawActiveFp16: np.ndarray,
    activeChannels: list[int],
    slotConstraints: list[SlotConstraint] | None = None,
    useFsm: bool = True,
    applyTiedScaling: bool = True,
    acousticBias: dict[tuple[int, int, int], float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct `encHs` from cached active `encRaw`, align channel->slot order, and decode with optional FSM."""
    model = runner.model
    device = runner.device
    encArr = np.asarray(encRawActiveFp16, dtype=np.float32)
    if not bool(np.all(np.isfinite(encArr))):
        raise ValueError("encRawActiveFp16 contains non-finite values (NaN or Inf)")
    encTensor = torch.from_numpy(encArr).to(device)
    with torch.inference_mode():
        encHs = _reindexEncHsToSlots(model.project_enc_raw(encTensor, active_channels=None), activeChannels, slotConstraints, device)
        logitProc, onStep = None, None
        if useFsm:
            layout = CodecTokenLayout.fromTaskManager(model.task_manager)
            resolvedSlots = (
                slotConstraints if slotConstraints is not None else buildPresetSlotConstraints(None, model.task_manager, activeChannels)
            )
            if encHs.ndim == 3:
                resolvedSlots = _mergeSlotConstraintsFor3d(resolvedSlots)
            fsm = YourMT3GrammarFsmController(
                layout=layout, slotConstraints=resolvedSlots, batchSize=int(encHs.shape[0]),
                maxLength=int(model.max_total_token_length), acousticBias=acousticBias,
                logitTemp=float(getattr(model, "logitTemp", 1.0)),
            )
            logitProc, onStep = fsm.processLogits, fsm.updateState

        predIds, predLogProbs = model.decode_from_enc_hs(
            enc_hs=encHs, logit_processor=logitProc, on_step_selected=onStep,
            return_token_log_probs=True, apply_tied_scaling=applyTiedScaling,
        )
    return predIds.detach().cpu().numpy(), predLogProbs.detach().cpu().numpy().astype(np.float32, copy=False)


def _pickConfidenceWinner(a: DecodedMT3Note, b: DecodedMT3Note) -> tuple[DecodedMT3Note, float | None]:
    lpA = float(a.tokenLogProb) if (a.tokenLogProb is not None and math.isfinite(a.tokenLogProb)) else None
    lpB = float(b.tokenLogProb) if (b.tokenLogProb is not None and math.isfinite(b.tokenLogProb)) else None
    if lpA is not None and lpB is not None:
        return (b, lpB) if lpB > lpA else (a, lpA)
    if lpA is not None:
        return a, lpA
    if lpB is not None:
        return b, lpB
    return (b if (b.offsetSec - b.onsetSec) > (a.offsetSec - a.onsetSec) else a), None


def _tryMergeStrideNotePair(prev: DecodedMT3Note, cur: DecodedMT3Note, mergeWindowSec: float) -> DecodedMT3Note | None:
    if prev.isDrum != cur.isDrum or prev.gmProgram != cur.gmProgram or prev.midiPitch != cur.midiPitch:
        return None
    nearOnsetDup = cur.onsetSec < prev.offsetSec and abs(cur.onsetSec - prev.onsetSec) <= mergeWindowSec
    boundaryGhost = (prev.onsetSec + mergeWindowSec) < cur.onsetSec < (prev.offsetSec - 0.005) and abs(cur.offsetSec - prev.offsetSec) <= 0.08
    if not (nearOnsetDup or boundaryGhost):
        return None
    winner, bestLp = _pickConfidenceWinner(prev, cur)
    return DecodedMT3Note(
        gmProgram=winner.gmProgram, isDrum=winner.isDrum, midiPitch=winner.midiPitch,
        onsetSec=prev.onsetSec if boundaryGhost else winner.onsetSec,
        offsetSec=max(prev.offsetSec, cur.offsetSec), channelId=winner.channelId, tokenLogProb=bestLp,
    )


def _mergeOverlappingStrideNotes(notes: list[DecodedMT3Note], mergeWindowSec: float = 0.045) -> list[DecodedMT3Note]:
    """Merge duplicate cross-window hits per `(isDrum, gmProgram, midiPitch)`, preserving unisons, trills, and ties."""
    valid = [n for n in notes if math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec) and n.offsetSec > n.onsetSec]
    if not valid:
        return []
    ordered = sorted(valid, key=lambda n: (n.isDrum, n.gmProgram, n.midiPitch, n.onsetSec, n.offsetSec, n.channelId))
    merged: list[DecodedMT3Note] = []
    for n in ordered:
        combined = _tryMergeStrideNotePair(merged[-1], n, mergeWindowSec) if merged else None
        if combined is not None:
            merged[-1] = combined
        else:
            merged.append(n)
    merged.sort(key=lambda n: (n.onsetSec, n.isDrum, n.gmProgram, n.midiPitch, n.offsetSec, n.channelId))
    return merged


def _recordYourmt3Posteriors(stateTensor: StateTensor, notes: list[DecodedMT3Note]) -> None:
    for n in notes:
        if n.isDrum or not (21 <= n.midiPitch <= 108) or n.offsetSec <= n.onsetSec:
            continue
        hasLp = n.tokenLogProb is not None and math.isfinite(n.tokenLogProb)
        pTok = float(math.exp(max(-20.0, min(0.0, float(n.tokenLogProb))))) if hasLp else 0.5
        stateTensor.posteriors.append(
            NotePosteriorRecord(
                midiPitch=int(n.midiPitch), onsetSec=float(n.onsetSec), offsetSec=float(n.offsetSec),
                acousticOffsetSec=float(n.offsetSec), notatedOffsetSec=float(n.offsetSec),
                pOnset=pTok, pActive=pTok, hBound=0.0 if hasLp else 1.0,
                s0Nat=float(n.tokenLogProb) if hasLp else -1.0, velocityMean=80.0,
            )
        )


def _padAndConcatTokenBatches(
    predTokenBatches: list[np.ndarray], predLpBatches: list[np.ndarray], padId: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad variable-length EOS-stopped token/logprob batches along axis 2 to `maxL` before concatenation."""
    if not predTokenBatches:
        return np.zeros((0, 1, 1), dtype=np.int64), np.zeros((0, 1, 1), dtype=np.float32)
    maxL = max(int(arr.shape[2]) for arr in predTokenBatches)
    paddedTok = [
        np.pad(arr, ((0, 0), (0, 0), (0, maxL - int(arr.shape[2]))), mode="constant", constant_values=padId)
        if int(arr.shape[2]) < maxL
        else arr
        for arr in predTokenBatches
    ]
    paddedLp = [
        np.pad(arr, ((0, 0), (0, 0), (0, maxL - int(arr.shape[2]))), mode="constant", constant_values=0.0)
        if int(arr.shape[2]) < maxL
        else arr
        for arr in predLpBatches
    ]
    return np.concatenate(paddedTok, axis=0), np.concatenate(paddedLp, axis=0)


def _decodeEvenOddOverlapGrids(
    runner: YourMT3NativeRunner,
    predTokenBatches: list[np.ndarray],
    predLpBatches: list[np.ndarray],
    startSecs: list[float],
    slotChannelIds: list[int],
    audioEndSec: float,
    hopFraction: float = 0.5,
) -> tuple[list[DecodedMT3Note], Counter[str]]:
    """Decode overlapping stride as continuous non-overlapping parity grids after padding variable-L batches."""
    allTok, allLp = _padAndConcatTokenBatches(predTokenBatches, predLpBatches)
    nGrids = max(2, int(round(1.0 / max(0.1, float(hopFraction)))))
    combinedNotes: list[DecodedMT3Note] = []
    errCounter: Counter[str] = Counter()
    for parity in range(nGrids):
        idx = list(range(parity, int(allTok.shape[0]), nGrids))
        if not idx:
            continue
        subNotes, subErr = runner.decodeDirect(
            predTokenArr=[allTok[idx]], startSecs=[startSecs[i] for i in idx],
            channelIds=slotChannelIds, tokenLogProbs=[allLp[idx]], audioEndSec=audioEndSec,
        )
        combinedNotes.extend(subNotes)
        errCounter += subErr
    return _mergeOverlappingStrideNotes(combinedNotes), errCounter


def _isSoloPreset(preset: InstrumentationPreset | None) -> bool:
    if preset is None or not preset.instruments:
        return False
    if len(preset.instruments) == 1 or preset.name.strip().lower() == "solo_piano":
        return True
    ids = {inst.id for inst in preset.instruments}
    if len(preset.instruments) == 2 and ids == {"piano_rh", "piano_lh"}:
        return True
    return len(preset.instruments) <= 2 and all(i.family == "keyboard" for i in preset.instruments) and len({i.midiProgram for i in preset.instruments}) == 1


def _sliceAcousticBiasForSegment(
    acousticBias: dict[Any, Any] | None, segIdx: int, startSec: float, segDurSec: float,
) -> dict[tuple[int, int, int], float] | None:
    """Slice global `(ch, globalTick, pitch)` or segment-keyed `acousticBias` into 2.048s segment-local ticks."""
    if not acousticBias:
        return None
    firstKey = next(iter(acousticBias.keys()))
    if isinstance(firstKey, int):
        segMap = acousticBias.get(int(segIdx))
        return dict(segMap) if segMap else None
    startTick = int(round(startSec * _TICKS_PER_SEC))
    maxLocalTick = int(math.ceil(segDurSec * _TICKS_PER_SEC))
    sliced: dict[tuple[int, int, int], float] = {}
    for (ch, tick, pitch), val in acousticBias.items():
        localTick = int(tick) - startTick
        if 0 <= localTick <= maxLocalTick and math.isfinite(float(val)):
            sliced[(int(ch), localTick, int(pitch))] = float(val)
    return sliced


def _decodeBatchSegments(
    runner: YourMT3NativeRunner,
    encFp32: np.ndarray,
    activeChannels: list[int],
    slotConstraints: list[SlotConstraint],
    startIdx: int,
    startSecs: list[float],
    segDurSec: float,
    useFsm: bool,
    acousticBias: dict[Any, Any] | None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if not acousticBias:
        pIds, pLps = decodeFromCachedEncRaw(
            runner, encFp32, activeChannels, slotConstraints=slotConstraints, useFsm=useFsm, applyTiedScaling=True, acousticBias=None
        )
        return [pIds], [pLps]
    tokOut, lpOut = [], []
    for localIdx in range(int(encFp32.shape[0])):
        segIdx = startIdx + localIdx
        segBias = _sliceAcousticBiasForSegment(acousticBias, segIdx, startSecs[segIdx], segDurSec)
        pIds, pLps = decodeFromCachedEncRaw(
            runner, encFp32[localIdx : localIdx + 1], activeChannels,
            slotConstraints=slotConstraints, useFsm=useFsm, applyTiedScaling=True, acousticBias=segBias,
        )
        tokOut.append(pIds)
        lpOut.append(pLps)
    return tokOut, lpOut


def _commitYourmt3State(
    stateTensor: StateTensor | None, decodedNotes: list[DecodedMT3Note],
    activeChannels: list[int], startSecs: list[float], hopFraction: float, moeEntropy: np.ndarray,
) -> None:
    if stateTensor is None:
        return
    _recordYourmt3Posteriors(stateTensor, decodedNotes)
    if "yourmt3Cache" not in stateTensor.slots:
        cachePayload = {"activeChannels": activeChannels, "startSecs": startSecs, "hopFraction": hopFraction, "moeEntropyShape": tuple(int(d) for d in moeEntropy.shape), "moeEntropy": moeEntropy}
        stateTensor.commitSlot("yourmt3Cache", "YourMT3CacheBridge", cachePayload)


def _syncAndValidateCodecMeta(model: Any, stateTensor: StateTensor | None) -> None:
    tok = getattr(getattr(model, "task_manager", None), "tokenizer", None)
    if tok is None or not hasattr(tok, "codec"):
        return
    codecMeta = validateCodecMetadataVersion(
        buildCodecMetadataVersion(model.task_manager, logitTemp=float(getattr(model, "logitTemp", 1.0))),
        getattr(model, "adapterCodecMeta", None),
    )
    if stateTensor is not None:
        stateTensor.yourmt3CodecMeta = codecMeta


def transcribeYourmt3WithCache(
    runner: YourMT3NativeRunner, audio16k: np.ndarray, sr: int = 16000,
    preset: InstrumentationPreset | None = None, stateTensor: StateTensor | None = None,
    useFsm: bool = True, soloOverlapStride: bool | None = None,
    activeChannelsOverride: list[int] | None = None, customSlots: list[SlotConstraint] | None = None,
    acousticBias: dict[tuple[int, int, int], float] | None = None, preNormalized: bool = False,
) -> YourMT3DecodeResult:
    """Full WP-N4 YourMT3+ transcription with solo stride, fp16 `encRaw` cache, MoE entropy, and FSM decoding."""
    if int(sr) <= 0:
        raise ValueError(f"Sample rate sr must be > 0, got {sr}")
    model = runner.model
    _syncAndValidateCodecMeta(model, stateTensor)
    numCh = int(model.task_manager.num_decoding_channels)
    useSoloStride = _isSoloPreset(preset) if soloOverlapStride is None else bool(soloOverlapStride)
    hopFraction = 0.5 if useSoloStride else 1.0
    activeChannels = list(activeChannelsOverride) if activeChannelsOverride is not None else selectActiveChannelsForPreset(preset, numChannels=numCh)
    nSamples = _audioSampleLength(audio16k)
    if nSamples == 0:
        return YourMT3DecodeResult([], Counter(), activeChannels, [], hopFraction, np.zeros((0, 110), dtype=np.float32), [])
    slotConstraints = buildPresetSlotConstraints(preset, model.task_manager, activeChannels, customSlots=customSlots)
    slotChannelIds = [int(sc.channelId) for sc in slotConstraints]
    prepKw = {"applyQuietGain": False} if preNormalized else {}
    feats, startSecs = runner.preprocessWithStride(audio16k, sr=sr, hopFraction=hopFraction, **prepKw)
    audioEndSec = float(nSamples) / float(sr)
    segDurSec = _resolveSegDurSec(model)
    nItems, bsz = int(feats.shape[0]), max(1, int(runner.batchSize))

    predTokenBatches, predLpBatches, entBatches, encRawKept = [], [], [], []
    for startIdx in range(0, nItems, bsz):
        batchX = feats[startIdx : min(nItems, startIdx + bsz)].to(runner.device)
        encFp32, encFp16, batchEnt = _encodeBatchWithMoeEntropyPair(model, batchX, activeChannels)
        entBatches.append(batchEnt)
        for localIdx in range(int(encFp16.shape[0])):
            segSlice = encFp16[localIdx : localIdx + 1]
            if stateTensor is not None:
                stateTensor.storeYourmt3EncRaw(startIdx + localIdx, segSlice)
            else:
                encRawKept.append(segSlice)
        bTok, bLp = _decodeBatchSegments(
            runner, encFp32, activeChannels, slotConstraints, startIdx, startSecs, segDurSec, useFsm, acousticBias
        )
        predTokenBatches.extend(bTok)
        predLpBatches.extend(bLp)

    moeEntropy = np.concatenate(entBatches, axis=0) if entBatches else np.zeros((0, 110), dtype=np.float32)
    if hopFraction < 1.0:
        decodedNotes, errCounter = _decodeEvenOddOverlapGrids(runner, predTokenBatches, predLpBatches, startSecs, slotChannelIds, audioEndSec, hopFraction=hopFraction)
    else:
        decodedNotes, errCounter = runner.decodeDirect(predTokenArr=predTokenBatches, startSecs=startSecs, channelIds=slotChannelIds, tokenLogProbs=predLpBatches, audioEndSec=audioEndSec)

    _commitYourmt3State(stateTensor, decodedNotes, activeChannels, startSecs, hopFraction, moeEntropy)
    return YourMT3DecodeResult(decodedNotes, errCounter, activeChannels, startSecs, hopFraction, moeEntropy, encRawKept)
