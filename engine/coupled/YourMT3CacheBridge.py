"""YourMT3+ fp16 `enc_raw` cache bridge, MoE entropy hook `H[B, 110]`, 50% solo stride & FSM decode."""
from __future__ import annotations

import hashlib
import math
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
    CodecTokenLayout,
    SlotConstraint,
    YourMT3GrammarFsmController,
    buildPresetSlotConstraints,
    selectActiveChannelsForPreset,
)
from engine.neural.yourmt3.model.ff_layer import MixtralSparseMoeBlock
from engine.neural.yourmt3.YourMT3Runner import DecodedMT3Note, YourMT3NativeRunner
from engine.Schema import InstrumentationPreset

_SHA256_STAT_CACHE: dict[tuple[str, int, int], str] = {}
_LOG_EPS = 1.0e-12


@dataclass
class YourMT3DecodeResult:
    """Full WP-N4 YourMT3+ decode output: 35-trained direct notes, FSM errors, MoE entropy `H[N, 110]`."""

    notes: list[DecodedMT3Note]
    errCounter: Counter[str]
    activeChannels: list[int]
    startSecs: list[float]
    hopFraction: float
    moeEntropy: np.ndarray  # [N_seg, 110] float32
    encRawBySeg: list[np.ndarray]  # [1, 110, 2*C_active, 128] float16 (empty if stored in StateTensor)


def computeFileSha256(path: Path | None) -> str:
    """Compute streamed SHA-256 digest cached by `(resolvedPath, size, mtime_ns)`."""
    if path is None:
        return ""
    resolved = path.resolve()
    st = resolved.stat()
    statKey = (str(resolved), int(st.st_size), int(st.st_mtime_ns))
    cached = _SHA256_STAT_CACHE.get(statKey)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with resolved.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    _SHA256_STAT_CACHE[statKey] = digest
    return digest


def buildYourmt3CacheKey(
    ckptPath: Path,
    device: str,
    adapterPath: Path | None = None,
) -> tuple[str, str, str]:
    """Immutable `(ckpt_sha256, adapter_sha256, device)` cache key preventing stale checkpoint collisions."""
    return (
        computeFileSha256(ckptPath),
        computeFileSha256(adapterPath) if adapterPath is not None else "",
        str(device),
    )


def _findTemporalMoeBlocks(model: Any) -> list[MixtralSparseMoeBlock]:
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        return []
    return [
        mod
        for name, mod in encoder.named_modules()
        if isinstance(mod, MixtralSparseMoeBlock) and "temporal_transformer" in name
    ]


@contextmanager
def captureTemporalMoeEntropy(model: Any) -> Iterator[list[np.ndarray]]:
    """
    Attach read-only `register_forward_hook` on the temporal `MixtralSparseMoeBlock` layers,
    reducing `[B*K*T, E]` router logits immediately to scalar frame routing entropy `H[B, 110]`
    (`float32`, `440 B/seg`) and ALWAYS removing hooks in `try...finally:`.
    """
    moeBlocks = _findTemporalMoeBlocks(model)
    numLatents = int(getattr(getattr(model, "encoder", None), "config", None).num_latents) if moeBlocks else 26
    collected: list[np.ndarray] = []
    handles: list[Any] = []

    def _hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> None:
        if not isinstance(output, tuple) or len(output) < 2:
            return
        routerLogits = output[1]
        if routerLogits is None or not isinstance(routerLogits, torch.Tensor):
            return
        hiddenIn = inputs[0]
        tLen = int(hiddenIn.shape[1])
        bsz = max(1, int(hiddenIn.shape[0]) // max(1, numLatents))
        nExp = int(routerLogits.shape[-1])
        logits4 = routerLogits.detach().float().view(bsz, numLatents, tLen, nExp)
        probs = F.softmax(logits4, dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(_LOG_EPS))).sum(dim=-1).mean(dim=1)  # [B, T=110]
        collected.append(ent.cpu().numpy().astype(np.float32, copy=False))

    try:
        for blk in moeBlocks:
            handles.append(blk.register_forward_hook(_hook))
        yield collected
    finally:
        for h in handles:
            h.remove()


def _sliceActiveEncRawLatents(
    encRaw: torch.FloatTensor,
    activeChannels: list[int],
    groupSize: int = 2,
) -> torch.FloatTensor:
    """Slice pre-`pre_decoder` `[B, T=110, K=26, D=128]` to `[B, 110, 2*C_active, 128]`."""
    latentIdx: list[int] = []
    for ch in activeChannels:
        latentIdx.extend(range(int(ch) * groupSize, (int(ch) + 1) * groupSize))
    idxTensor = torch.tensor(latentIdx, dtype=torch.long, device=encRaw.device)
    return encRaw.index_select(dim=2, index=idxTensor)


def _groupSizeForModel(model: Any) -> int:
    if len(getattr(model, "pre_decoder", [])) == 1 and hasattr(model.pre_decoder[0], "in_ch_per_group"):
        return int(model.pre_decoder[0].in_ch_per_group)
    return 2


def encodeBatchWithMoeEntropy(
    model: Any,
    batchAudio: torch.FloatTensor,
    activeChannels: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Encode one batch `[B, 1, input_frames]` -> `(encRawActiveFp16 [B, 110, 2*C_act, 128], H [B, 110])`.
    Hooks are guaranteed removed in `try...finally:` even on exception.
    """
    with torch.inference_mode():
        with captureTemporalMoeEntropy(model) as layerEnts:
            encRawFull = model.encode_audio(batchAudio)
        groupSz = _groupSizeForModel(model)
        encActive = _sliceActiveEncRawLatents(encRawFull, activeChannels, groupSize=groupSz)
        encActiveFp16 = encActive.detach().cpu().to(torch.float16).numpy()

    if layerEnts:
        stacked = np.stack(layerEnts, axis=0)  # [nLayers, B, 110]
        batchEnt = np.mean(stacked, axis=0).astype(np.float32, copy=False)
    else:
        batchEnt = np.zeros((int(batchAudio.shape[0]), int(encActiveFp16.shape[1])), dtype=np.float32)
    return encActiveFp16, batchEnt


def decodeFromCachedEncRaw(
    runner: YourMT3NativeRunner,
    encRawActiveFp16: np.ndarray,
    activeChannels: list[int],
    slotConstraints: list[SlotConstraint] | None = None,
    useFsm: bool = True,
    applyTiedScaling: bool = True,
    acousticBias: dict[tuple[int, int, int], float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct `enc_hs` from cached `fp16` active `enc_raw` (`[B, 110, 2*C_act, 128]`),
    apply calibrated `512**-0.5` scaling + optional per-`(b, c)` Token Grammar FSM (`L86/L109`),
    and return `(predIds [B, C_slots, L], tokenLogProbs [B, C_slots, L])`.
    """
    model = runner.model
    device = runner.device
    encTensor = torch.from_numpy(np.asarray(encRawActiveFp16, dtype=np.float32)).to(device)
    with torch.inference_mode():
        encHs = model.project_enc_raw(encTensor, active_channels=None)
        if slotConstraints is not None and len(slotConstraints) != int(encHs.shape[1]):
            chToPos = {int(c): idx for idx, c in enumerate(activeChannels)}
            fanIdx = [chToPos[int(sc.channelId)] for sc in slotConstraints]
            encHs = encHs.index_select(dim=1, index=torch.tensor(fanIdx, dtype=torch.long, device=device))

        logitProc = None
        onStep = None
        if useFsm:
            layout = CodecTokenLayout.fromTaskManager(model.task_manager)
            resolvedSlots = (
                slotConstraints
                if slotConstraints is not None
                else buildPresetSlotConstraints(None, model.task_manager, activeChannels)
            )
            fsm = YourMT3GrammarFsmController(
                layout=layout,
                slotConstraints=resolvedSlots,
                batchSize=int(encHs.shape[0]),
                maxLength=int(model.max_total_token_length),
                acousticBias=acousticBias,
            )
            logitProc = fsm.processLogits
            onStep = fsm.updateState

        predIds, predLogProbs = model.decode_from_enc_hs(
            enc_hs=encHs,
            logit_processor=logitProc,
            on_step_selected=onStep,
            return_token_log_probs=True,
            apply_tied_scaling=applyTiedScaling,
        )
    return predIds.detach().cpu().numpy(), predLogProbs.detach().cpu().numpy().astype(np.float32, copy=False)


def _mergeOverlappingStrideNotes(
    notes: list[DecodedMT3Note],
    mergeWindowSec: float = 0.045,
) -> list[DecodedMT3Note]:
    """Merge duplicate cross-window / cross-channel pitch hits produced by 50% overlapping solo stride."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.isDrum, n.midiPitch, n.onsetSec))
    merged: list[DecodedMT3Note] = []
    for n in ordered:
        prev = merged[-1] if merged else None
        if (
            prev is not None
            and prev.isDrum == n.isDrum
            and prev.midiPitch == n.midiPitch
            and abs(n.onsetSec - prev.onsetSec) <= mergeWindowSec
        ):
            prevLp = prev.tokenLogProb if prev.tokenLogProb is not None else -10.0
            curLp = n.tokenLogProb if n.tokenLogProb is not None else -10.0
            winner = n if curLp > prevLp else prev
            merged[-1] = DecodedMT3Note(
                gmProgram=winner.gmProgram,
                isDrum=winner.isDrum,
                midiPitch=winner.midiPitch,
                onsetSec=min(prev.onsetSec, n.onsetSec),
                offsetSec=max(prev.offsetSec, n.offsetSec),
                channelId=winner.channelId,
                tokenLogProb=max(prevLp, curLp) if (prev.tokenLogProb is not None or n.tokenLogProb is not None) else None,
            )
            continue
        merged.append(n)
    merged.sort(key=lambda n: (n.onsetSec, n.isDrum, n.gmProgram, n.midiPitch))
    return merged


def _recordYourmt3Posteriors(stateTensor: StateTensor, notes: list[DecodedMT3Note]) -> None:
    for n in notes:
        if n.isDrum or not (21 <= n.midiPitch <= 108):
            continue
        pTok = float(math.exp(max(-20.0, min(0.0, n.tokenLogProb)))) if n.tokenLogProb is not None else 0.5
        stateTensor.posteriors.append(
            NotePosteriorRecord(
                midiPitch=int(n.midiPitch),
                onsetSec=float(n.onsetSec),
                offsetSec=float(n.offsetSec),
                acousticOffsetSec=float(n.offsetSec),
                notatedOffsetSec=float(n.offsetSec),
                pOnset=pTok,
                pActive=pTok,
                hBound=0.0,
                s0Nat=float(n.tokenLogProb) if n.tokenLogProb is not None else 0.0,
                velocityMean=80.0,
            )
        )


def _decodeEvenOddOverlapGrids(
    runner: YourMT3NativeRunner,
    predTokenBatches: list[np.ndarray],
    predLpBatches: list[np.ndarray],
    startSecs: list[float],
    slotChannelIds: list[int],
    audioEndSec: float,
) -> tuple[list[DecodedMT3Note], Counter[str]]:
    """
    Decode 50% overlapping stride (`hopFraction=0.5`) as two continuous non-overlapping 2.048s grids
    (Even `[0, 2, 4, ...]` and Odd `[1, 3, 5, ...]`) so multi-segment ties remain intact across
    boundaries, then merge duplicate pitch hits across the two shifted grids.
    """
    allTok = np.concatenate(predTokenBatches, axis=0) if predTokenBatches else np.zeros((0, 1, 1), dtype=np.int64)
    allLp = np.concatenate(predLpBatches, axis=0) if predLpBatches else np.zeros((0, 1, 1), dtype=np.float32)
    combinedNotes: list[DecodedMT3Note] = []
    errCounter: Counter[str] = Counter()
    for parity in (0, 1):
        idx = list(range(parity, int(allTok.shape[0]), 2))
        if not idx:
            continue
        subTok = [allTok[idx]]
        subLp = [allLp[idx]]
        subStarts = [startSecs[i] for i in idx]
        subNotes, subErr = runner.decodeDirect(
            predTokenArr=subTok,
            startSecs=subStarts,
            channelIds=slotChannelIds,
            tokenLogProbs=subLp,
            audioEndSec=audioEndSec,
        )
        combinedNotes.extend(subNotes)
        errCounter += subErr
    return _mergeOverlappingStrideNotes(combinedNotes), errCounter


def transcribeYourmt3WithCache(
    runner: YourMT3NativeRunner,
    audio16k: np.ndarray,
    sr: int = 16000,
    preset: InstrumentationPreset | None = None,
    stateTensor: StateTensor | None = None,
    useFsm: bool = True,
    soloOverlapStride: bool | None = None,
    activeChannelsOverride: list[int] | None = None,
    customSlots: list[SlotConstraint] | None = None,
    acousticBias: dict[tuple[int, int, int], float] | None = None,
) -> YourMT3DecodeResult:
    """
    Full WP-N4 YourMT3+ transcription:
      1. `50%` overlapping stride (`1.024s`) when solo (`len(preset.instruments) == 1`) or requested.
      2. Pre-`pre_decoder` `enc_raw` sliced to active channels and cached in `fp16` (`StateTensor`).
      3. Temporal MoE routing entropy `H[B, 110]` via `try...finally: hook.remove()`.
      4. Calibrated `512**-0.5` logits + per-`(b, c)` Token Grammar FSM (`L86/L109`) + `tokenLogProb`.
      5. Direct 35-trained `MT3_FULL_PLUS` detokenization (bypassing `gm_ext_plus` MIDI collapse).
    """
    model = runner.model
    numCh = int(model.task_manager.num_decoding_channels)
    isSolo = bool(preset is not None and len(preset.instruments) == 1)
    useSoloStride = isSolo if soloOverlapStride is None else bool(soloOverlapStride)
    hopFraction = 0.5 if useSoloStride else 1.0

    activeChannels = (
        list(activeChannelsOverride)
        if activeChannelsOverride is not None
        else selectActiveChannelsForPreset(preset, numChannels=numCh)
    )
    slotConstraints = buildPresetSlotConstraints(preset, model.task_manager, activeChannels, customSlots=customSlots)
    slotChannelIds = [int(sc.channelId) for sc in slotConstraints]

    feats, startSecs = runner.preprocessWithStride(audio16k, sr=sr, hopFraction=hopFraction)
    audioEndSec = float(len(audio16k)) / float(sr)
    nItems = int(feats.shape[0])
    bsz = max(1, int(runner.batchSize))

    predTokenBatches: list[np.ndarray] = []
    predLpBatches: list[np.ndarray] = []
    entBatches: list[np.ndarray] = []
    encRawKept: list[np.ndarray] = []

    for startIdx in range(0, nItems, bsz):
        batchX = feats[startIdx : min(nItems, startIdx + bsz)].to(runner.device)
        encFp16, batchEnt = encodeBatchWithMoeEntropy(model, batchX, activeChannels)
        entBatches.append(batchEnt)

        for localIdx in range(int(encFp16.shape[0])):
            segSlice = encFp16[localIdx : localIdx + 1]
            if stateTensor is not None:
                stateTensor.storeYourmt3EncRaw(startIdx + localIdx, segSlice)
            else:
                encRawKept.append(segSlice)

        predIds, predLps = decodeFromCachedEncRaw(
            runner=runner,
            encRawActiveFp16=encFp16,
            activeChannels=activeChannels,
            slotConstraints=slotConstraints,
            useFsm=useFsm,
            applyTiedScaling=True,
            acousticBias=acousticBias,
        )
        predTokenBatches.append(predIds)
        predLpBatches.append(predLps)

    moeEntropy = np.concatenate(entBatches, axis=0) if entBatches else np.zeros((0, 110), dtype=np.float32)

    if hopFraction < 1.0:
        decodedNotes, errCounter = _decodeEvenOddOverlapGrids(
            runner=runner,
            predTokenBatches=predTokenBatches,
            predLpBatches=predLpBatches,
            startSecs=startSecs,
            slotChannelIds=slotChannelIds,
            audioEndSec=audioEndSec,
        )
    else:
        decodedNotes, errCounter = runner.decodeDirect(
            predTokenArr=predTokenBatches,
            startSecs=startSecs,
            channelIds=slotChannelIds,
            tokenLogProbs=predLpBatches,
            audioEndSec=audioEndSec,
        )

    if stateTensor is not None:
        _recordYourmt3Posteriors(stateTensor, decodedNotes)
        if "yourmt3Cache" not in stateTensor.slots:
            stateTensor.commitSlot(
                "yourmt3Cache",
                "YourMT3CacheBridge",
                {
                    "activeChannels": activeChannels,
                    "startSecs": startSecs,
                    "hopFraction": hopFraction,
                    "moeEntropyShape": tuple(int(d) for d in moeEntropy.shape),
                    "moeEntropy": moeEntropy,
                },
            )

    return YourMT3DecodeResult(
        notes=decodedNotes,
        errCounter=errCounter,
        activeChannels=activeChannels,
        startSecs=startSecs,
        hopFraction=hopFraction,
        moeEntropy=moeEntropy,
        encRawBySeg=encRawKept,
    )
