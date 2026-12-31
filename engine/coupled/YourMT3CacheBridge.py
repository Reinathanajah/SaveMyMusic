"""Lean YourMT3+ cache bridge: active channel selection, 50% solo stride & FSM decode."""
from __future__ import annotations

import hashlib
import math
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.coupled.YourMT3LogitController import (
    CodecTokenLayout,
    SlotConstraint,
    YourMT3GrammarFsmController,
    _isSoloPreset,
    buildPresetSlotConstraints,
    selectActiveChannelsForPreset,
)
from engine.neural.yourmt3.YourMT3Runner import DecodedMT3Note, YourMT3NativeRunner
from engine.Schema import InstrumentationPreset

_SHA256_LOCK = threading.Lock()
_SHA256_STAT_CACHE: dict[tuple[str, int, int], str] = {}


@dataclass
class YourMT3DecodeResult:
    notes: list[DecodedMT3Note]
    errCounter: Counter[str]
    activeChannels: list[int]
    startSecs: list[float]
    hopFraction: float


def computeFileSha256(path: Path | None) -> str:
    if path is None:
        return ""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Checkpoint/adapter file not found: {resolved}")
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
        if len(_SHA256_STAT_CACHE) >= 256:
            _SHA256_STAT_CACHE.clear()
        _SHA256_STAT_CACHE[statKey] = digest
    return digest


def buildYourmt3CacheKey(ckptPath: Path, device: str, adapterPath: Path | None = None) -> tuple[str, str, str]:
    devStr = str(device).strip()
    return (computeFileSha256(ckptPath), computeFileSha256(adapterPath) if adapterPath is not None else "", "cuda:0" if devStr == "cuda" else devStr)


def _sliceActiveEncRawLatents(encRaw: torch.FloatTensor, activeChannels: list[int], groupSize: int = 2) -> torch.FloatTensor:
    if encRaw.ndim != 4 or groupSize < 1 or not activeChannels:
        raise ValueError(f"Invalid encRaw/activeChannels: shape={tuple(encRaw.shape)}, active={activeChannels}")
    maxCh = int(encRaw.shape[2]) // int(groupSize)
    latentIdx: list[int] = []
    for ch in activeChannels:
        cInt = int(ch)
        if cInt < 0 or cInt >= maxCh:
            raise ValueError(f"activeChannel {cInt} out of bounds [0, {maxCh})")
        latentIdx.extend(range(cInt * groupSize, (cInt + 1) * groupSize))
    return encRaw.index_select(dim=2, index=torch.tensor(latentIdx, dtype=torch.long, device=encRaw.device))


def _reindexEncHsToSlots(
    encHs: torch.Tensor, activeChannels: list[int], slotConstraints: list[SlotConstraint] | None, device: torch.device,
) -> torch.Tensor:
    if slotConstraints is None or encHs.ndim != 4:
        return encHs
    chToPos = {int(c): idx for idx, c in enumerate(activeChannels)}
    missing = [int(sc.channelId) for sc in slotConstraints if int(sc.channelId) not in chToPos]
    if missing:
        raise ValueError(f"slotConstraints channelIds {missing} not in activeChannels {activeChannels}")
    fanIdx = [chToPos[int(sc.channelId)] for sc in slotConstraints]
    if fanIdx != list(range(int(encHs.shape[1]))):
        return encHs.index_select(dim=1, index=torch.tensor(fanIdx, dtype=torch.long, device=device))
    return encHs


def decodeFromCachedEncRaw(
    runner: YourMT3NativeRunner,
    encRawActive: np.ndarray,
    activeChannels: list[int],
    slotConstraints: list[SlotConstraint] | None = None,
    useFsm: bool = True,
    applyTiedScaling: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    model = runner.model
    device = runner.device
    encArr = np.asarray(encRawActive, dtype=np.float32)
    if not bool(np.all(np.isfinite(encArr))):
        raise ValueError("encRawActive contains non-finite values")
    with torch.inference_mode():
        encHs = _reindexEncHsToSlots(
            model.project_enc_raw(torch.from_numpy(encArr).to(device), active_channels=None),
            activeChannels, slotConstraints, device,
        )
        logitProc: Any = None
        onStep: Any = None
        if useFsm:
            layout = CodecTokenLayout.fromTaskManager(model.task_manager)
            resolvedSlots = slotConstraints if slotConstraints is not None else buildPresetSlotConstraints(None, model.task_manager, activeChannels)
            if encHs.ndim == 3 and len(resolvedSlots) > 1:
                resolvedSlots = [SlotConstraint(
                    channelId=int(resolvedSlots[0].channelId),
                    allowedPrograms=frozenset().union(*(s.allowedPrograms for s in resolvedSlots)),
                    pitchMin=min(int(s.pitchMin) for s in resolvedSlots),
                    pitchMax=max(int(s.pitchMax) for s in resolvedSlots),
                    allowDrum=any(bool(s.allowDrum) for s in resolvedSlots),
                )]
            fsm = YourMT3GrammarFsmController(
                layout=layout, slotConstraints=resolvedSlots, batchSize=int(encHs.shape[0]),
                maxLength=int(model.max_total_token_length), logitTemp=float(getattr(model, "logitTemp", 1.0)),
            )
            logitProc = fsm.processLogits
            onStep = fsm.updateState
        predIds, predLogProbs = model.decode_from_enc_hs(
            enc_hs=encHs, logit_processor=logitProc, on_step_selected=onStep,
            return_token_log_probs=True, apply_tied_scaling=applyTiedScaling,
        )
    return predIds.detach().cpu().numpy(), predLogProbs.detach().cpu().numpy().astype(np.float32, copy=False)


def _mergeOverlappingStrideNotes(notes: list[DecodedMT3Note], mergeWindowSec: float = 0.045) -> list[DecodedMT3Note]:
    valid = [n for n in notes if math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec) and n.offsetSec > n.onsetSec]
    if not valid:
        return []
    ordered = sorted(valid, key=lambda n: (n.isDrum, n.gmProgram, n.midiPitch, n.onsetSec, n.offsetSec, n.channelId))
    merged: list[DecodedMT3Note] = []
    for cur in ordered:
        if merged:
            prev = merged[-1]
            same = prev.isDrum == cur.isDrum and prev.gmProgram == cur.gmProgram and prev.midiPitch == cur.midiPitch
            nearDup = same and cur.onsetSec < prev.offsetSec and abs(cur.onsetSec - prev.onsetSec) <= mergeWindowSec
            ghost = same and (prev.onsetSec + mergeWindowSec) < cur.onsetSec < (prev.offsetSec - 0.005) and abs(cur.offsetSec - prev.offsetSec) <= 0.08
            if nearDup or ghost:
                lpA = prev.tokenLogProb if (prev.tokenLogProb is not None and math.isfinite(prev.tokenLogProb)) else -1e9
                lpB = cur.tokenLogProb if (cur.tokenLogProb is not None and math.isfinite(cur.tokenLogProb)) else -1e9
                win = cur if lpB > lpA else prev
                merged[-1] = DecodedMT3Note(
                    gmProgram=win.gmProgram, isDrum=win.isDrum, midiPitch=win.midiPitch,
                    onsetSec=prev.onsetSec if ghost else win.onsetSec,
                    offsetSec=max(prev.offsetSec, cur.offsetSec), channelId=win.channelId,
                    tokenLogProb=(win.tokenLogProb if win.tokenLogProb is not None and math.isfinite(win.tokenLogProb) else None),
                )
                continue
        merged.append(cur)
    merged.sort(key=lambda n: (n.onsetSec, n.isDrum, n.gmProgram, n.midiPitch, n.offsetSec, n.channelId))
    return merged


def _decodeEvenOddOverlapGrids(
    runner: YourMT3NativeRunner, predTokenBatches: list[np.ndarray], predLpBatches: list[np.ndarray],
    startSecs: list[float], slotChannelIds: list[int], audioEndSec: float, hopFraction: float = 0.5,
) -> tuple[list[DecodedMT3Note], Counter[str]]:
    if not predTokenBatches:
        return [], Counter()
    maxL = max(int(arr.shape[2]) for arr in predTokenBatches)
    paddedTok = [
        np.pad(arr, ((0, 0), (0, 0), (0, maxL - arr.shape[2]))) if arr.shape[2] < maxL else arr
        for arr in predTokenBatches
    ]
    paddedLp = [
        np.pad(arr, ((0, 0), (0, 0), (0, maxL - arr.shape[2]))) if arr.shape[2] < maxL else arr
        for arr in predLpBatches
    ]
    allTok = np.concatenate(paddedTok, axis=0)
    allLp = np.concatenate(paddedLp, axis=0)
    nGrids = max(2, int(round(1.0 / max(0.1, float(hopFraction)))))
    combined: list[DecodedMT3Note] = []
    errCounter: Counter[str] = Counter()
    for parity in range(nGrids):
        idx = list(range(parity, int(allTok.shape[0]), nGrids))
        if not idx:
            continue
        subNotes, subErr = runner.decodeDirect(
            predTokenArr=[allTok[idx]], startSecs=[startSecs[i] for i in idx],
            channelIds=slotChannelIds, tokenLogProbs=[allLp[idx]], audioEndSec=audioEndSec,
        )
        combined.extend(subNotes)
        errCounter += subErr
    return _mergeOverlappingStrideNotes(combined), errCounter


def transcribeYourmt3WithCache(
    runner: YourMT3NativeRunner, audio16k: np.ndarray, sr: int = 16000,
    preset: InstrumentationPreset | None = None, stateTensor: StateTensor | None = None,
    useFsm: bool = True, soloOverlapStride: bool | None = None,
    activeChannelsOverride: list[int] | None = None, customSlots: list[SlotConstraint] | None = None,
    preNormalized: bool = False,
) -> YourMT3DecodeResult:
    if int(sr) <= 0:
        raise ValueError(f"Sample rate sr must be > 0, got {sr}")
    model = runner.model
    numCh = int(model.task_manager.num_decoding_channels)
    if soloOverlapStride is not None:
        useOverlapStride = bool(soloOverlapStride)
    elif preset is not None:
        useOverlapStride = True
    else:
        useOverlapStride = False
    hopFraction = 0.5 if useOverlapStride else 1.0
    isAdaptedSoloString = (
        runner.adapterPath is not None
        and preset is not None
        and _isSoloPreset(preset)
        and len(preset.instruments) == 1
        and preset.instruments[0].family == "strings"
    )
    if activeChannelsOverride is not None:
        activeChannels = list(activeChannelsOverride)
    elif isAdaptedSoloString:
        activeChannels = [5]
    else:
        activeChannels = selectActiveChannelsForPreset(preset, numChannels=numCh)
    arr = np.asarray(audio16k)
    if arr.ndim == 1:
        nSamples = int(arr.shape[0])
    elif arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            nSamples = int(arr.shape[1])
        else:
            nSamples = int(arr.shape[0])
    else:
        nSamples = 0
    if nSamples == 0:
        return YourMT3DecodeResult([], Counter(), activeChannels, [], hopFraction)

    if customSlots is None and isAdaptedSoloString and activeChannelsOverride is None and preset is not None:
        soloInst = preset.instruments[0]
        gm0 = max(0, min(127, int(soloInst.midiProgram) - 1))
        slotConstraints = [
            SlotConstraint(
                channelId=5,
                allowedPrograms=frozenset({gm0}),
                pitchMin=max(0, min(127, int(soloInst.midiMin))),
                pitchMax=max(0, min(127, int(soloInst.midiMax))),
                allowDrum=False,
            )
        ]
    else:
        slotConstraints = buildPresetSlotConstraints(preset, model.task_manager, activeChannels, customSlots=customSlots)
    slotChannelIds = [int(sc.channelId) for sc in slotConstraints]
    feats, startSecs = runner.preprocessWithStride(audio16k, sr=sr, hopFraction=hopFraction, applyQuietGain=(not preNormalized))
    audioEndSec = float(nSamples) / float(sr)
    preDec = getattr(model, "pre_decoder", [])
    groupSize = int(preDec[0].in_ch_per_group) if (len(preDec) == 1 and hasattr(preDec[0], "in_ch_per_group")) else 2
    nItems = int(feats.shape[0])
    bsz = max(1, int(runner.batchSize))

    predTokenBatches: list[np.ndarray] = []
    predLpBatches: list[np.ndarray] = []
    for startIdx in range(0, nItems, bsz):
        batchX = feats[startIdx : min(nItems, startIdx + bsz)].to(runner.device)
        with torch.inference_mode():
            encRawFull = model.encode_audio(batchX)
            encActive = _sliceActiveEncRawLatents(encRawFull, activeChannels, groupSize=groupSize)
            encTensor = encActive.detach().float()
            if not bool(torch.isfinite(encTensor).all()):
                raise ValueError("YourMT3 encoder produced non-finite latents")
            encFp32 = encTensor.cpu().numpy()
        pIds, pLps = decodeFromCachedEncRaw(runner, encFp32, activeChannels, slotConstraints=slotConstraints, useFsm=useFsm, applyTiedScaling=True)
        predTokenBatches.append(pIds)
        predLpBatches.append(pLps)

    if hopFraction < 1.0:
        decodedNotes, errCounter = _decodeEvenOddOverlapGrids(runner, predTokenBatches, predLpBatches, startSecs, slotChannelIds, audioEndSec, hopFraction=hopFraction)
    else:
        decodedNotes, errCounter = runner.decodeDirect(predTokenArr=predTokenBatches, startSecs=startSecs, channelIds=slotChannelIds, tokenLogProbs=predLpBatches, audioEndSec=audioEndSec)

    if stateTensor is not None:
        for n in decodedNotes:
            if n.isDrum or not (21 <= n.midiPitch <= 108) or n.offsetSec <= n.onsetSec:
                continue
            hasLp = n.tokenLogProb is not None and math.isfinite(n.tokenLogProb)
            pTok = float(math.exp(max(-20.0, min(0.0, float(n.tokenLogProb))))) if hasLp else 0.5
            stateTensor.posteriors.append(NotePosteriorRecord(
                midiPitch=int(n.midiPitch), onsetSec=float(n.onsetSec), offsetSec=float(n.offsetSec),
                acousticOffsetSec=float(n.offsetSec), notatedOffsetSec=float(n.offsetSec),
                pOnset=pTok, pActive=pTok, hBound=0.0 if hasLp else 1.0,
                s0Nat=float(n.tokenLogProb) if hasLp else -1.0, velocityMean=80.0,
            ))
    return YourMT3DecodeResult(decodedNotes, errCounter, activeChannels, startSecs, hopFraction)
