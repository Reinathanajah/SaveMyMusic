"""
SaveMyMusic native inference runner for in-repo vendored YourMT3+ (`engine.neural.yourmt3`).
Bypasses external `mt3_infer` and `gm_ext_plus` MIDI collapse completely, exposing direct access
to `YourMT3` 35-trained `MT3_FULL_PLUS` notes, encoder/decoder modules, TaskManager, and
calibrated `tokenLogProb` predictions for 3-Way Bus control.
"""
from __future__ import annotations

import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mido
import numpy as np
import torch

from engine.neural.yourmt3.config.vocabulary import program_vocab_presets
from engine.neural.yourmt3.inference_loader import load_model_for_inference
from engine.neural.yourmt3.utils.audio import slice_padded_array
from engine.neural.yourmt3.utils.event2note import merge_zipped_note_events_and_ties_to_notes
from engine.neural.yourmt3.utils.note2event import mix_notes
from engine.neural.yourmt3.utils.utils import create_inverse_vocab, write_model_output_as_midi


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


def resolveYourmt3TaskName(checkpointPath: Path) -> str:
    """Infer YourMT3+ task configuration name directly from checkpoint path."""
    pathStr = str(checkpointPath).lower()
    if "mc13_256" in pathStr or "mc13_full_plus_256" in pathStr:
        return "mc13_full_plus_256"
    return "mt3_full_plus"


def _extractOnsetLogProbs(
    tokens: np.ndarray,
    logProbs: np.ndarray,
    codec: Any,
    startSec: float,
    tps: int = 100,
) -> dict[tuple[bool, int, int, int], float]:
    """Map `(isDrum, program, pitch, onsetTick)` -> onset pitch/drum token log-probability."""
    out: dict[tuple[bool, int, int, int], float] = {}
    startTick = round(startSec * tps)
    tickState = startTick
    progState: int | None = None
    velState: int | None = None
    inTie = True
    nTok = min(len(tokens), len(logProbs))
    for i in range(nTok):
        ev = codec.decode_event_index(int(tokens[i]))
        if ev.type == "EOS":
            break
        if inTie:
            if ev.type == "tie":
                inTie = False
            elif ev.type == "program":
                progState = int(ev.value)
            continue
        if ev.type == "shift" and 0 < int(ev.value) <= 1000:
            tickState = startTick + int(ev.value)
        elif ev.type == "program":
            progState = int(ev.value)
        elif ev.type == "velocity":
            velState = int(ev.value)
        elif ev.type == "drum":
            out[(True, 128, int(ev.value), tickState)] = float(logProbs[i])
        elif ev.type == "pitch" and velState == 1 and progState is not None:
            out[(False, progState, int(ev.value), tickState)] = float(logProbs[i])
    return out


def _collectChannelLogProbs(
    chTokens: list[np.ndarray],
    chLogProbs: list[np.ndarray] | None,
    startSecs: list[float],
    codec: Any,
    tps: int = 100,
) -> dict[tuple[bool, int, int, int], float]:
    if not chLogProbs:
        return {}
    lpMap: dict[tuple[bool, int, int, int], float] = {}
    segIdx = 0
    for tokArr, lpArr in zip(chTokens, chLogProbs):
        for rowTok, rowLp in zip(tokArr, lpArr):
            lpMap.update(_extractOnsetLogProbs(rowTok, rowLp, codec, startSecs[segIdx], tps=tps))
            segIdx += 1
    return lpMap


class YourMT3NativeRunner:
    """In-repo PyTorch inference wrapper around `engine.neural.yourmt3.model.ymt3.YourMT3`."""

    def __init__(self, model: Any, device: str = "cpu", batchSize: int = 8) -> None:
        self.model = model
        self.device = device
        self.batchSize = int(batchSize)

    @torch.inference_mode()
    def preprocessWithStride(
        self,
        audio: np.ndarray,
        sr: int,
        hopFraction: float = 1.0,
    ) -> tuple[torch.Tensor, list[float]]:
        """Resample mono audio to model `sample_rate` and slice at `hopFraction * input_frames`."""
        audioTensor = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
        targetSr = int(self.model.audio_cfg["sample_rate"])
        if int(sr) != targetSr:
            import torchaudio

            audioTensor = torchaudio.functional.resample(audioTensor, int(sr), targetSr)
        inputFrames = int(self.model.audio_cfg["input_frames"])
        hopFrames = max(1, int(round(inputFrames * float(hopFraction))))
        arr = audioTensor.numpy()
        if arr.shape[1] < inputFrames:
            pad = np.zeros((arr.shape[0], inputFrames - arr.shape[1]), dtype=np.float32)
            arr = np.hstack((arr, pad))
        segments = slice_padded_array(arr, inputFrames, hopFrames, pad=True)
        startSecs = [hopFrames * i / float(targetSr) for i in range(int(segments.shape[0]))]
        return torch.from_numpy(segments.astype("float32")).unsqueeze(1), startSecs

    @torch.inference_mode()
    def preprocess(self, audio: np.ndarray, sr: int) -> torch.Tensor:
        """Resample mono audio to model `sample_rate` and slice into fixed `input_frames` segments."""
        feats, _ = self.preprocessWithStride(audio, sr=sr, hopFraction=1.0)
        return feats

    @torch.inference_mode()
    def forward(self, features: torch.Tensor) -> list[np.ndarray]:
        """Run batched autoregressive YourMT3+ MoE decoding over segmented audio tensors."""
        result = self.model.inference_file(
            bsz=self.batchSize,
            audio_segments=features.to(self.device),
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
        totalSegments = sum(int(arr.shape[0]) for arr in predTokenArr)
        if totalSegments == 0:
            return [], Counter()
        inputFrames = int(self.model.audio_cfg["input_frames"])
        sampleRate = int(self.model.audio_cfg["sample_rate"])
        resolvedStarts = startSecs if startSecs is not None else [inputFrames * i / sampleRate for i in range(totalSegments)]
        endSec = audioEndSec if audioEndSec is not None else (resolvedStarts[-1] + inputFrames / float(sampleRate))

        nSlots = int(predTokenArr[0].shape[1])
        resolvedChIds = list(channelIds) if channelIds is not None else list(range(nSlots))
        codec = self.model.task_manager.tokenizer.codec
        tps = int(self.model.task_manager.tokenizer.tps)

        outNotes: list[DecodedMT3Note] = []
        errCounter: Counter[str] = Counter()
        for slotIdx in range(nSlots):
            chId = int(resolvedChIds[slotIdx])
            chTokens = [arr[:, slotIdx, :] for arr in predTokenArr]
            chLps = [lp[:, slotIdx, :] for lp in tokenLogProbs] if tokenLogProbs is not None else None
            lpMap = _collectChannelLogProbs(chTokens, chLps, resolvedStarts, codec, tps=tps)
            zippedEvents, _listEvents, neErr = self.model.task_manager.detokenize_list_batches(
                chTokens, resolvedStarts, return_events=True
            )
            notesCh, chErr = merge_zipped_note_events_and_ties_to_notes(zippedEvents, end_time=endSec)
            errCounter += neErr
            errCounter += chErr
            for note in notesCh:
                tick = round(float(note.onset) * tps)
                lp = lpMap.get((bool(note.is_drum), int(note.program), int(note.pitch), tick))
                outNotes.append(
                    DecodedMT3Note(
                        gmProgram=int(note.program),
                        isDrum=bool(note.is_drum),
                        midiPitch=int(note.pitch),
                        onsetSec=float(note.onset),
                        offsetSec=float(note.offset),
                        channelId=chId,
                        tokenLogProb=lp,
                    )
                )

        outNotes.sort(key=lambda n: (n.onsetSec, n.isDrum, n.gmProgram, n.midiPitch))
        return outNotes, errCounter

    def decode(self, predTokenArr: list[np.ndarray]) -> mido.MidiFile:
        """Detokenize multi-channel YourMT3+ predictions into a multi-track `mido.MidiFile` (`MT3_FULL_PLUS`)."""
        totalSegments = sum(int(arr.shape[0]) for arr in predTokenArr)
        inputFrames = int(self.model.audio_cfg["input_frames"])
        sampleRate = int(self.model.audio_cfg["sample_rate"])
        startSecs = [inputFrames * i / sampleRate for i in range(totalSegments)]

        nSlots = int(predTokenArr[0].shape[1]) if predTokenArr else int(self.model.task_manager.num_decoding_channels)
        predNotesByChannel: list[Any] = []
        errCounter: Counter[str] = Counter()
        for ch in range(nSlots):
            chTokens = [arr[:, ch, :] for arr in predTokenArr]
            zippedEvents, _listEvents, _neErr = self.model.task_manager.detokenize_list_batches(
                chTokens, startSecs, return_events=True
            )
            notesCh, chErr = merge_zipped_note_events_and_ties_to_notes(zippedEvents)
            predNotesByChannel.append(notesCh)
            errCounter += chErr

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
) -> YourMT3NativeRunner:
    """Load an in-repo `YourMT3` model from local `.ckpt` using `engine.neural.yourmt3`."""
    resolvedDevice = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    resolvedTask = taskName or resolveYourmt3TaskName(checkpointPath)
    model = load_model_for_inference(
        checkpoint_path=str(checkpointPath),
        device=resolvedDevice,
        task_name=resolvedTask,
    )
    return YourMT3NativeRunner(model=model, device=resolvedDevice, batchSize=batchSize)
