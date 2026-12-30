"""
SaveMyMusic native inference runner for in-repo vendored YourMT3+ (`engine.neural.yourmt3`).
Bypasses external `mt3_infer` and `gm_ext_plus` MIDI collapse completely, exposing direct access
to `YourMT3` 35-trained `MT3_FULL_PLUS` notes, encoder/decoder modules, TaskManager, and
calibrated `tokenLogProb` predictions for 3-Way Bus control.
"""
from __future__ import annotations

import math
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    import mido

from engine.ingress.FFmpegLoader import prepareAudio16kForYourmt3
from engine.neural.yourmt3.config.vocabulary import program_vocab_presets
from engine.neural.yourmt3.utils.audio import slice_padded_array
from engine.neural.yourmt3.utils.event2note import merge_zipped_note_events_and_ties_to_notes
from engine.neural.yourmt3.utils.note2event import mix_notes

_LogProbKey = tuple[bool, int, int, int]
load_model_for_inference: Any = None


@dataclass(frozen=True)
class DecodedMT3Note:
    """Direct 35-trained `MT3_FULL_PLUS` note preserving channel identity and onset `tokenLogProb`."""

    gmProgram: int
    isDrum: bool
    midiPitch: int
    onsetSec: float
    offsetSec: float
    channelId: int
    tokenLogProb: float | None = None


def _taskNameFromHyperParams(hparams: dict[str, Any]) -> str | None:
    explicit = hparams.get("task_name")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    mcfg = hparams.get("model_cfg")
    if not isinstance(mcfg, dict):
        return None
    decType = str(mcfg.get("decoder_type") or "").strip().lower()
    decMap = mcfg.get("decoder") if isinstance(mcfg.get("decoder"), dict) else {}
    mt5 = decMap.get("multi-t5") if isinstance(decMap.get("multi-t5"), dict) else {}
    numCh = int(mt5.get("num_channels", 0) or 0)
    if decType == "multi-t5" or numCh == 13:
        return "mc13_full_plus_256"
    if decType == "t5":
        return "mt3_full_plus"
    return None


def _isTorchArchiveFile(ckpt: Path) -> bool:
    if not ckpt.is_file() or ckpt.stat().st_size < 16:
        return False
    if zipfile.is_zipfile(ckpt):
        return True
    with ckpt.open("rb") as fh:
        head = fh.read(2)
    return len(head) == 2 and head[0] == 0x80 and 2 <= head[1] <= 5


def resolveYourmt3TaskName(checkpointPath: Path) -> str:
    """Resolve YourMT3+ task configuration directly from `.ckpt` `hyper_parameters`."""
    ckpt = Path(checkpointPath)
    if _isTorchArchiveFile(ckpt):
        from engine.neural.yourmt3.inference_loader import _checkpoint_unpickling_module_alias

        with _checkpoint_unpickling_module_alias():
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and isinstance(payload.get("hyper_parameters"), dict):
            resolved = _taskNameFromHyperParams(payload["hyper_parameters"])
            if resolved is not None:
                return resolved
    return "mt3_full_plus"


def _scanTieSection(tokens: np.ndarray, nTok: int, codec: Any) -> tuple[int, int | None]:
    """Advance past tie section; return `(-1, None)` if malformed (shift before tie or EOS)."""
    progState: int | None = None
    for i in range(nTok):
        ev = codec.decode_event_index(int(tokens[i]))
        if ev.type == "EOS" or ev.type == "shift":
            return -1, None
        if ev.type == "tie":
            return i + 1, progState
        if ev.type == "program":
            progState = int(ev.value)
    return -1, None


def _recordOnsetLogProb(
    ev: Any,
    lp: float,
    curSec: float,
    tps: int,
    progState: int | None,
    velState: int | None,
    out: dict[_LogProbKey, tuple[float, float]],
) -> None:
    if not math.isfinite(lp):
        return
    tick = round(curSec * tps)
    if ev.type == "drum":
        out[(True, 128, int(ev.value), tick)] = (curSec, lp)
    elif velState is not None and velState > 0 and progState is not None:
        out[(False, progState, int(ev.value), tick)] = (curSec, lp)


def _codecMaxShiftTicks(codec: Any) -> int | None:
    rangeFn = getattr(codec, "event_type_range", None)
    if not callable(rangeFn):
        return None
    lo, hi = rangeFn("shift")
    return max(1, int(hi) - int(lo))


def _isValidShiftTick(val: int, maxShift: int | None) -> bool:
    return val > 0 and (maxShift is None or val <= maxShift)


def _extractOnsetLogProbs(
    tokens: np.ndarray,
    logProbs: np.ndarray,
    codec: Any,
    startSec: float,
    tps: int = 100,
) -> dict[_LogProbKey, tuple[float, float]]:
    """Map `(isDrum, program, pitch, onsetTick)` -> `(curSec, logProb)`."""
    if tps <= 0:
        raise ValueError(f"tps must be > 0, got {tps}")
    nTok = min(len(tokens), len(logProbs))
    bodyIdx, progState = _scanTieSection(tokens, nTok, codec)
    if bodyIdx < 0:
        return {}

    maxShift = _codecMaxShiftTicks(codec)
    out: dict[_LogProbKey, tuple[float, float]] = {}
    curSec = float(startSec)
    velState: int | None = None
    for i in range(bodyIdx, nTok):
        ev = codec.decode_event_index(int(tokens[i]))
        if ev.type == "EOS":
            break
        if ev.type == "shift" and _isValidShiftTick(int(ev.value), maxShift):
            curSec = float(startSec) + int(ev.value) / float(tps)
        elif ev.type == "program":
            progState = int(ev.value)
        elif ev.type == "velocity":
            velState = int(ev.value)
        elif ev.type in ("drum", "pitch"):
            _recordOnsetLogProb(ev, float(logProbs[i]), curSec, tps, progState, velState, out)
    return out


def _collectChannelLogProbs(
    chTokens: list[np.ndarray],
    chLogProbs: list[np.ndarray] | None,
    startSecs: list[float],
    codec: Any,
    tps: int = 100,
) -> dict[_LogProbKey, list[tuple[float, float]]]:
    if not chLogProbs:
        return {}
    if len(chTokens) != len(chLogProbs):
        raise ValueError(f"tokenLogProbs batch count ({len(chLogProbs)}) != predTokenArr count ({len(chTokens)})")
    totalSegs = sum(int(arr.shape[0]) for arr in chTokens)
    if len(startSecs) < totalSegs:
        raise ValueError(f"startSecs length ({len(startSecs)}) < total segments ({totalSegs})")

    lpMap: dict[_LogProbKey, list[tuple[float, float]]] = {}
    segIdx = 0
    for tokArr, lpArr in zip(chTokens, chLogProbs):
        if int(tokArr.shape[0]) != int(lpArr.shape[0]):
            raise ValueError(f"Segment count mismatch between tokens ({tokArr.shape[0]}) and logProbs ({lpArr.shape[0]})")
        for rowTok, rowLp in zip(tokArr, lpArr):
            segStart = float(startSecs[segIdx])
            segMap = _extractOnsetLogProbs(rowTok, rowLp, codec, segStart, tps=tps)
            for key, (curSec, lpVal) in segMap.items():
                lpMap.setdefault(key, []).append((curSec, lpVal))
            segIdx += 1
    return lpMap


def _popBestLogProb(
    lpMap: dict[_LogProbKey, list[tuple[float, float]]],
    key: _LogProbKey,
    onsetSec: float,
) -> float | None:
    entries = lpMap.get(key)
    if not entries:
        return None
    bestIdx = min(range(len(entries)), key=lambda i: abs(entries[i][0] - onsetSec))
    return entries.pop(bestIdx)[1]


def _toMonoContiguousFloat32(audio: np.ndarray) -> np.ndarray:
    raw = np.asarray(audio, dtype=np.float32)
    if raw.ndim == 2:
        if raw.shape[0] <= 8 and raw.shape[1] > raw.shape[0]:
            raw = raw.mean(axis=0, dtype=np.float32)
        else:
            raw = raw.mean(axis=1, dtype=np.float32)
    elif raw.ndim != 1:
        raise ValueError(f"Expected 1D mono or 2D stereo audio, got shape {raw.shape}")
    if raw.size > 0 and not np.all(np.isfinite(raw)):
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(raw, dtype=np.float32)


def _normalizeTokenBatches(
    predTokenArr: list[np.ndarray],
    tokenLogProbs: list[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    if tokenLogProbs is not None and len(tokenLogProbs) != len(predTokenArr):
        raise ValueError(f"tokenLogProbs length ({len(tokenLogProbs)}) != predTokenArr length ({len(predTokenArr)})")
    normToks: list[np.ndarray] = []
    normLps: list[np.ndarray] | None = [] if tokenLogProbs is not None else None
    for idx, arr in enumerate(predTokenArr):
        a = np.asarray(arr)
        if a.ndim == 2:
            a = a[:, np.newaxis, :]
        elif a.ndim != 3:
            raise ValueError(f"Expected 2D (B, L) or 3D (B, C, L) token array, got shape {a.shape}")
        if a.shape[0] == 0:
            continue
        normToks.append(a)
        if normLps is not None and tokenLogProbs is not None:
            lp = np.asarray(tokenLogProbs[idx])
            if lp.ndim == 2:
                lp = lp[:, np.newaxis, :]
            if lp.shape[:2] != a.shape[:2]:
                raise ValueError(f"tokenLogProbs shape {lp.shape} incompatible with tokens {a.shape}")
            normLps.append(lp)
    return normToks, normLps


def _addIntCounts(dst: Counter[str], src: Any) -> None:
    for k, v in src.items():
        dst[str(k)] += int(v)


def _resolveDecodeMeta(
    audioCfg: dict[str, Any],
    startSecs: list[float] | None,
    audioEndSec: float | None,
    totalSegments: int,
    channelIds: list[int] | None,
    nSlots: int,
    tps: int,
) -> tuple[list[float], float, list[int]]:
    inputFrames = int(audioCfg["input_frames"])
    sampleRate = int(audioCfg["sample_rate"])
    if inputFrames <= 0 or sampleRate <= 0 or tps <= 0:
        raise ValueError(f"Invalid decode metadata: sample_rate={sampleRate}, input_frames={inputFrames}, tps={tps}")
    resolvedStarts = (
        list(startSecs) if startSecs is not None else [inputFrames * i / float(sampleRate) for i in range(totalSegments)]
    )
    if len(resolvedStarts) != totalSegments:
        raise ValueError(f"startSecs length ({len(resolvedStarts)}) != total segments ({totalSegments})")
    endSec = audioEndSec if audioEndSec is not None else (resolvedStarts[-1] + inputFrames / float(sampleRate))
    resolvedChIds = list(channelIds) if channelIds is not None else list(range(nSlots))
    if len(resolvedChIds) < nSlots:
        raise ValueError(f"channelIds length ({len(resolvedChIds)}) < nSlots ({nSlots})")
    return resolvedStarts, endSec, resolvedChIds


class YourMT3NativeRunner:
    """In-repo PyTorch inference wrapper around `engine.neural.yourmt3.model.ymt3.YourMT3`."""

    def __init__(
        self,
        model: Any,
        device: str = "cpu",
        batchSize: int = 8,
        adapterPath: Path | None = None,
    ) -> None:
        if int(batchSize) <= 0:
            raise ValueError(f"batchSize must be >= 1, got {batchSize}")
        self.model = model
        self.device = device
        self.batchSize = int(batchSize)
        self.adapterPath = Path(adapterPath) if adapterPath is not None else None

    @torch.inference_mode()
    def preprocessWithStride(
        self,
        audio: np.ndarray,
        sr: int,
        hopFraction: float = 1.0,
        applyQuietGain: bool = True,
    ) -> tuple[torch.Tensor, list[float]]:
        """Resample mono/stereo audio to model `sample_rate` via shared parity helper and slice at `hopFraction * input_frames`."""
        if int(sr) <= 0:
            raise ValueError(f"Sample rate sr must be > 0, got {sr}")
        hf = float(hopFraction)
        if not math.isfinite(hf) or hf <= 0.0 or hf > 1.0:
            raise ValueError(f"hopFraction must be finite in (0, 1], got {hopFraction}")

        targetSr = int(self.model.audio_cfg["sample_rate"])
        inputFrames = int(self.model.audio_cfg["input_frames"])
        if targetSr <= 0 or inputFrames <= 0:
            raise ValueError(f"Invalid model audio_cfg: sample_rate={targetSr}, input_frames={inputFrames}")

        mono = prepareAudio16kForYourmt3(audio, sampleRate=int(sr), targetSr=targetSr, applyQuietGain=applyQuietGain)
        if mono.size == 0:
            return torch.zeros((0, 1, inputFrames), dtype=torch.float32), []

        hopFrames = int(round(inputFrames * hf))
        if hopFrames < 1:
            raise ValueError(f"Computed hopFrames < 1 for hopFraction={hopFraction} and inputFrames={inputFrames}")

        arr = mono[np.newaxis, :]
        if arr.shape[1] < inputFrames:
            pad = np.zeros((1, inputFrames - arr.shape[1]), dtype=np.float32)
            arr = np.hstack((arr, pad))
        segments = slice_padded_array(arr, inputFrames, hopFrames, pad=True)
        startSecs = [hopFrames * i / float(targetSr) for i in range(int(segments.shape[0]))]
        return torch.from_numpy(np.ascontiguousarray(segments, dtype=np.float32)).unsqueeze(1), startSecs

    @torch.inference_mode()
    def preprocess(self, audio: np.ndarray, sr: int) -> torch.Tensor:
        """Resample audio to model `sample_rate` and slice into fixed `input_frames` segments."""
        feats, _ = self.preprocessWithStride(audio, sr=sr, hopFraction=1.0)
        return feats

    @torch.inference_mode()
    def forward(self, features: torch.Tensor) -> list[np.ndarray]:
        """Run batched autoregressive YourMT3+ MoE decoding over segmented audio tensors."""
        result = self.model.inference_file(
            bsz=self.batchSize,
            audio_segments=features,
        )
        return result[0] if isinstance(result, tuple) else result

    def decodeDirect(
        self,
        predTokenArr: list[np.ndarray],
        startSecs: list[float] | None = None,
        channelIds: list[int] | None = None,
        tokenLogProbs: list[np.ndarray] | None = None,
        audioEndSec: float | None = None,
    ) -> tuple[list[DecodedMT3Note], Counter[str]]:
        """
        Directly detokenize multi-channel YourMT3+ predictions into 35-trained `MT3_FULL_PLUS` notes
        (bypassing `gm_ext_plus` MIDI collapse) with exact `channelId` and onset `tokenLogProb`.
        """
        normToks, normLps = _normalizeTokenBatches(predTokenArr, tokenLogProbs)
        totalSegments = sum(int(arr.shape[0]) for arr in normToks)
        if totalSegments == 0:
            return [], Counter()

        nSlots = int(normToks[0].shape[1])
        codec = self.model.task_manager.tokenizer.codec
        tps = int(self.model.task_manager.tokenizer.tps)
        resolvedStarts, endSec, resolvedChIds = _resolveDecodeMeta(
            self.model.audio_cfg, startSecs, audioEndSec, totalSegments, channelIds, nSlots, tps
        )

        outNotes: list[DecodedMT3Note] = []
        errCounter: Counter[str] = Counter()
        for slotIdx in range(nSlots):
            chId = int(resolvedChIds[slotIdx])
            chTokens = [arr[:, slotIdx, :] for arr in normToks]
            chLps = [lp[:, slotIdx, :] for lp in normLps] if normLps is not None else None
            lpMap = _collectChannelLogProbs(chTokens, chLps, resolvedStarts, codec, tps=tps)
            zippedEvents, _listEvents, neErr = self.model.task_manager.detokenize_list_batches(
                chTokens, resolvedStarts, return_events=True
            )
            notesCh, chErr = merge_zipped_note_events_and_ties_to_notes(zippedEvents, end_time=endSec)
            _addIntCounts(errCounter, neErr)
            _addIntCounts(errCounter, chErr)
            for note in notesCh:
                onsetF = float(note.onset)
                key = (bool(note.is_drum), int(note.program), int(note.pitch), round(onsetF * tps))
                outNotes.append(
                    DecodedMT3Note(
                        gmProgram=int(note.program),
                        isDrum=bool(note.is_drum),
                        midiPitch=int(note.pitch),
                        onsetSec=onsetF,
                        offsetSec=float(note.offset),
                        channelId=chId,
                        tokenLogProb=_popBestLogProb(lpMap, key, onsetF),
                    )
                )

        outNotes.sort(key=lambda n: (n.onsetSec, n.isDrum, n.gmProgram, n.midiPitch))
        return outNotes, errCounter

    def decode(self, predTokenArr: list[np.ndarray]) -> mido.MidiFile:
        """Detokenize multi-channel YourMT3+ predictions into a multi-track `mido.MidiFile` (`MT3_FULL_PLUS`)."""
        import mido
        from engine.neural.yourmt3.utils.utils import create_inverse_vocab, write_model_output_as_midi

        normToks, _ = _normalizeTokenBatches(predTokenArr)
        totalSegments = sum(int(arr.shape[0]) for arr in normToks)
        if totalSegments == 0:
            return mido.MidiFile()

        inputFrames = int(self.model.audio_cfg["input_frames"])
        sampleRate = int(self.model.audio_cfg["sample_rate"])
        startSecs = [inputFrames * i / float(sampleRate) for i in range(totalSegments)]
        endSec = startSecs[-1] + inputFrames / float(sampleRate)

        nSlots = int(normToks[0].shape[1])
        predNotesByChannel: list[Any] = []
        for ch in range(nSlots):
            chTokens = [arr[:, ch, :] for arr in normToks]
            zippedEvents, _listEvents, _neErr = self.model.task_manager.detokenize_list_batches(
                chTokens, startSecs, return_events=True
            )
            notesCh, _chErr = merge_zipped_note_events_and_ties_to_notes(zippedEvents, end_time=endSec)
            predNotesByChannel.append(notesCh)

        mixedNotes = mix_notes(predNotesByChannel)
        mt3InvVocab = create_inverse_vocab(program_vocab_presets["mt3_full_plus"])
        with tempfile.TemporaryDirectory() as tmpdir:
            trackName = "yourmt3_native_output"
            write_model_output_as_midi(mixedNotes, tmpdir, trackName, mt3InvVocab)
            midiPath = Path(tmpdir) / "model_output" / f"{trackName}.mid"
            if not midiPath.exists():
                raise RuntimeError(f"YourMT3+ native decoder did not write MIDI at {midiPath}")
            return mido.MidiFile(str(midiPath))

    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> mido.MidiFile:
        """End-to-end audio -> segmented tensor -> YourMT3+ forward -> decoded `mido.MidiFile`."""
        feats = self.preprocess(audio, sr=sr)
        outputs = self.forward(feats)
        return self.decode(outputs)


def loadYourmt3Native(
    checkpointPath: Path,
    device: str = "cpu",
    taskName: str | None = None,
    batchSize: int = 8,
    adapterPath: Path | None = None,
) -> YourMT3NativeRunner:
    """Load an in-repo `YourMT3` model from local `.ckpt` using `engine.neural.yourmt3`."""
    if adapterPath is not None and not Path(adapterPath).is_file():
        raise FileNotFoundError(f"YourMT3 adapter not found: {adapterPath}")
    resolvedDevice = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    resolvedTask = taskName or resolveYourmt3TaskName(checkpointPath)
    loadKwargs: dict[str, Any] = {
        "checkpoint_path": str(checkpointPath),
        "device": resolvedDevice,
        "task_name": resolvedTask,
    }
    if adapterPath is not None:
        loadKwargs["adapter_path"] = str(adapterPath)
    loaderFn = load_model_for_inference
    if loaderFn is None:
        from engine.neural.yourmt3.inference_loader import load_model_for_inference as loaderFn

    model = loaderFn(**loadKwargs)
    return YourMT3NativeRunner(
        model=model,
        device=resolvedDevice,
        batchSize=batchSize,
        adapterPath=Path(adapterPath) if adapterPath is not None else None,
    )
