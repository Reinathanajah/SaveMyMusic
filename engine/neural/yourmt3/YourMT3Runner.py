"""Native PyTorch inference runner for in-repo vendored YourMT3+ (`engine.neural.yourmt3`)."""
from __future__ import annotations

import math
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from engine.ingress.FFmpegLoader import prepareAudio16kForYourmt3
from engine.neural.yourmt3.utils.audio import slice_padded_array
from engine.neural.yourmt3.utils.event2note import merge_zipped_note_events_and_ties_to_notes

_LogProbKey = tuple[bool, int, int, int]
load_model_for_inference: Any = None


@dataclass(frozen=True)
class DecodedMT3Note:
    gmProgram: int
    isDrum: bool
    midiPitch: int
    onsetSec: float
    offsetSec: float
    channelId: int
    tokenLogProb: float | None = None


def _isTorchArchiveFile(ckpt: Path) -> bool:
    if not ckpt.is_file() or ckpt.stat().st_size < 16:
        return False
    if zipfile.is_zipfile(ckpt):
        return True
    with ckpt.open("rb") as fh:
        head = fh.read(2)
    return len(head) == 2 and head[0] == 0x80 and 2 <= head[1] <= 5


def resolveYourmt3TaskName(checkpointPath: Path) -> str:
    ckpt = Path(checkpointPath)
    if _isTorchArchiveFile(ckpt):
        from engine.neural.yourmt3.inference_loader import _checkpoint_unpickling_module_alias

        with _checkpoint_unpickling_module_alias():
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and isinstance(payload.get("hyper_parameters"), dict):
            hp = payload["hyper_parameters"]
            if isinstance(hp.get("task_name"), str) and hp["task_name"].strip():
                return hp["task_name"].strip()
            mcfg = hp.get("model_cfg")
            if isinstance(mcfg, dict):
                decType = str(mcfg.get("decoder_type") or "").strip().lower()
                mt5 = (mcfg.get("decoder") or {}).get("multi-t5") if isinstance(mcfg.get("decoder"), dict) else {}
                if decType == "multi-t5" or (isinstance(mt5, dict) and int(mt5.get("num_channels", 0) or 0) == 13):
                    return "mc13_full_plus_256"
    return "mt3_full_plus"


def _findTieBodyStart(tokens: np.ndarray, nTok: int, codec: Any) -> tuple[int, int | None]:
    progState: int | None = None
    for i in range(nTok):
        ev = codec.decode_event_index(int(tokens[i]))
        if ev.type in ("EOS", "shift"):
            return -1, None
        if ev.type == "tie":
            return i + 1, progState
        if ev.type == "program":
            progState = int(ev.value)
    return -1, None


def _recordOnsetToken(
    ev: Any, lpVal: float, curSec: float, tps: int, velState: int | None, progState: int | None,
    out: dict[_LogProbKey, tuple[float, float]],
) -> None:
    if not math.isfinite(lpVal):
        return
    if ev.type == "drum":
        out[(True, 128, int(ev.value), round(curSec * tps))] = (curSec, lpVal)
    elif ev.type == "pitch" and velState and progState is not None:
        out[(False, progState, int(ev.value), round(curSec * tps))] = (curSec, lpVal)


def _extractOnsetLogProbs(
    tokens: np.ndarray, logProbs: np.ndarray, codec: Any, startSec: float, tps: int = 100,
) -> dict[_LogProbKey, tuple[float, float]]:
    if int(tps) <= 0 or not math.isfinite(float(startSec)):
        raise ValueError(f"Invalid startSec/tps: {startSec}/{tps}")
    nTok = min(len(tokens), len(logProbs))
    bodyIdx, progState = _findTieBodyStart(tokens, nTok, codec)
    if bodyIdx < 0:
        return {}
    loS, hiS = codec.event_type_range("shift") if callable(getattr(codec, "event_type_range", None)) else (0, 10000)
    maxShift = max(1, int(hiS) - int(loS))
    out: dict[_LogProbKey, tuple[float, float]] = {}
    curSec = float(startSec)
    velState: int | None = None
    for i in range(bodyIdx, nTok):
        ev = codec.decode_event_index(int(tokens[i]))
        if ev.type == "EOS":
            break
        if ev.type == "shift" and 0 < int(ev.value) <= maxShift:
            curSec = float(startSec) + int(ev.value) / float(tps)
        elif ev.type == "program":
            progState = int(ev.value)
        elif ev.type == "velocity":
            velState = int(ev.value)
        else:
            _recordOnsetToken(ev, float(logProbs[i]), curSec, tps, velState, progState, out)
    return out


def _collectChannelLogProbs(
    chTokens: list[np.ndarray], chLogProbs: list[np.ndarray] | None, startSecs: list[float], codec: Any, tps: int = 100,
) -> dict[_LogProbKey, list[tuple[float, float]]]:
    if not chLogProbs:
        return {}
    if len(chTokens) != len(chLogProbs):
        raise ValueError(f"chTokens ({len(chTokens)}) and chLogProbs ({len(chLogProbs)}) batch counts must match")
    lpMap: dict[_LogProbKey, list[tuple[float, float]]] = {}
    segIdx = 0
    for tokArr, lpArr in zip(chTokens, chLogProbs):
        for rowTok, rowLp in zip(tokArr, lpArr):
            for key, pair in _extractOnsetLogProbs(rowTok, rowLp, codec, float(startSecs[segIdx]), tps=tps).items():
                lpMap.setdefault(key, []).append(pair)
            segIdx += 1
    return lpMap


class YourMT3NativeRunner:
    """In-repo PyTorch inference wrapper around `engine.neural.yourmt3.model.ymt3.YourMT3`."""

    def __init__(self, model: Any, device: str = "cpu", batchSize: int = 8, adapterPath: Path | None = None) -> None:
        if int(batchSize) <= 0:
            raise ValueError(f"batchSize must be >= 1, got {batchSize}")
        self.model = model
        self.device = device
        self.batchSize = int(batchSize)
        self.adapterPath = Path(adapterPath) if adapterPath is not None else None

    @torch.inference_mode()
    def preprocessWithStride(
        self, audio: np.ndarray, sr: int, hopFraction: float = 1.0, applyQuietGain: bool = True,
    ) -> tuple[torch.Tensor, list[float]]:
        if int(sr) <= 0 or not math.isfinite(float(hopFraction)) or not (0.0 < float(hopFraction) <= 1.0):
            raise ValueError(f"Invalid preprocess args: sr={sr}, hopFraction={hopFraction}")
        targetSr = int(self.model.audio_cfg["sample_rate"])
        inputFrames = int(self.model.audio_cfg["input_frames"])
        mono = prepareAudio16kForYourmt3(audio, sampleRate=int(sr), targetSr=targetSr, applyQuietGain=applyQuietGain)
        if mono.size == 0:
            return torch.zeros((0, 1, inputFrames), dtype=torch.float32), []
        hopFrames = max(1, int(round(inputFrames * float(hopFraction))))
        arr = mono[np.newaxis, :]
        if arr.shape[1] < inputFrames:
            arr = np.hstack((arr, np.zeros((1, inputFrames - arr.shape[1]), dtype=np.float32)))
        segments = slice_padded_array(arr, inputFrames, hopFrames, pad=True)
        startSecs = [hopFrames * i / float(targetSr) for i in range(int(segments.shape[0]))]
        return torch.from_numpy(np.ascontiguousarray(segments, dtype=np.float32)).unsqueeze(1), startSecs

    def decodeDirect(
        self, predTokenArr: list[np.ndarray], startSecs: list[float] | None = None,
        channelIds: list[int] | None = None, tokenLogProbs: list[np.ndarray] | None = None,
        audioEndSec: float | None = None,
    ) -> tuple[list[DecodedMT3Note], Counter[str]]:
        normToks: list[np.ndarray] = []
        normLps: list[np.ndarray] | None = [] if tokenLogProbs is not None else None
        for idx, arr in enumerate(predTokenArr):
            a = np.asarray(arr)
            a = a[:, np.newaxis, :] if a.ndim == 2 else a
            if a.shape[0] == 0:
                continue
            normToks.append(a)
            if normLps is not None and tokenLogProbs is not None:
                lp = np.asarray(tokenLogProbs[idx])
                normLps.append(lp[:, np.newaxis, :] if lp.ndim == 2 else lp)
        totalSegments = sum(int(a.shape[0]) for a in normToks)
        if totalSegments == 0:
            return [], Counter()

        nSlots = int(normToks[0].shape[1])
        codec = self.model.task_manager.tokenizer.codec
        tps = int(self.model.task_manager.tokenizer.tps)
        inputFrames = int(self.model.audio_cfg["input_frames"])
        sampleRate = int(self.model.audio_cfg["sample_rate"])
        resolvedStarts = list(startSecs) if startSecs is not None else [inputFrames * i / float(sampleRate) for i in range(totalSegments)]
        if len(resolvedStarts) != totalSegments:
            raise ValueError(f"startSecs length ({len(resolvedStarts)}) != totalSegments ({totalSegments})")
        endSec = audioEndSec if audioEndSec is not None else (resolvedStarts[-1] + inputFrames / float(sampleRate))
        resolvedChIds = list(channelIds) if channelIds is not None else list(range(nSlots))

        outNotes: list[DecodedMT3Note] = []
        errCounter: Counter[str] = Counter()
        for slotIdx in range(nSlots):
            chId = int(resolvedChIds[slotIdx])
            chTokens = [a[:, slotIdx, :] for a in normToks]
            chLps = [lp[:, slotIdx, :] for lp in normLps] if normLps is not None else None
            lpMap = _collectChannelLogProbs(chTokens, chLps, resolvedStarts, codec, tps=tps)
            zippedEvents, _, neErr = self.model.task_manager.detokenize_list_batches(chTokens, resolvedStarts, return_events=True)
            notesCh, chErr = merge_zipped_note_events_and_ties_to_notes(zippedEvents, end_time=endSec)
            for k, v in neErr.items():
                errCounter[str(k)] += int(v)
            for k, v in chErr.items():
                errCounter[str(k)] += int(v)
            for note in notesCh:
                onsetF = float(note.onset)
                entries = lpMap.get((bool(note.is_drum), int(note.program), int(note.pitch), round(onsetF * tps)))
                if entries:
                    bestEntryIdx = min(range(len(entries)), key=lambda i: abs(entries[i][0] - onsetF))
                    lpVal: float | None = entries.pop(bestEntryIdx)[1]
                else:
                    lpVal = None
                outNotes.append(DecodedMT3Note(
                    gmProgram=int(note.program), isDrum=bool(note.is_drum), midiPitch=int(note.pitch),
                    onsetSec=onsetF, offsetSec=float(note.offset), channelId=chId, tokenLogProb=lpVal,
                ))
        outNotes.sort(key=lambda n: (n.onsetSec, n.isDrum, n.gmProgram, n.midiPitch))
        return outNotes, errCounter


def loadYourmt3Native(
    checkpointPath: Path, device: str = "cpu", taskName: str | None = None,
    batchSize: int = 8, adapterPath: Path | None = None,
) -> YourMT3NativeRunner:
    resolvedDevice = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    resolvedTask = taskName or resolveYourmt3TaskName(checkpointPath)
    loaderFn = load_model_for_inference
    if loaderFn is None:
        from engine.neural.yourmt3.inference_loader import load_model_for_inference as loaderFn
    loadKw: dict[str, Any] = {"checkpoint_path": str(checkpointPath), "device": resolvedDevice, "task_name": resolvedTask}
    if adapterPath is not None:
        loadKw["adapter_path"] = adapterPath
    model = loaderFn(**loadKw)
    return YourMT3NativeRunner(model=model, device=resolvedDevice, batchSize=batchSize, adapterPath=adapterPath)
