"""
SaveMyMusic native inference runner for in-repo vendored YourMT3+ (`engine.neural.yourmt3`).
Bypasses external `mt3_infer` completely and exposes direct access to `YourMT3` model
weights, encoder/decoder modules, TaskManager, and token predictions for future 3-Way Bus control.
"""
from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import mido
import numpy as np
import torch

from engine.neural.yourmt3.inference_loader import load_model_for_inference
from engine.neural.yourmt3.utils.audio import slice_padded_array
from engine.neural.yourmt3.utils.event2note import merge_zipped_note_events_and_ties_to_notes
from engine.neural.yourmt3.utils.note2event import mix_notes
from engine.neural.yourmt3.utils.utils import write_model_output_as_midi


def resolveYourmt3TaskName(checkpointPath: Path) -> str:
    """Infer YourMT3+ task configuration name directly from checkpoint path."""
    pathStr = str(checkpointPath).lower()
    if "mc13_256" in pathStr or "mc13_full_plus_256" in pathStr:
        return "mc13_full_plus_256"
    return "mt3_full_plus"


class YourMT3NativeRunner:
    """In-repo PyTorch inference wrapper around `engine.neural.yourmt3.model.ymt3.YourMT3`."""

    def __init__(self, model: Any, device: str = "cpu", batchSize: int = 8) -> None:
        self.model = model
        self.device = device
        self.batchSize = int(batchSize)

    @torch.inference_mode()
    def preprocess(self, audio: np.ndarray, sr: int) -> torch.Tensor:
        """Resample mono audio to model `sample_rate` and slice into fixed `input_frames` segments."""
        audioTensor = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
        targetSr = int(self.model.audio_cfg["sample_rate"])
        if int(sr) != targetSr:
            import torchaudio

            audioTensor = torchaudio.functional.resample(audioTensor, int(sr), targetSr)
        inputFrames = int(self.model.audio_cfg["input_frames"])
        segments = slice_padded_array(audioTensor.numpy(), inputFrames, inputFrames)
        return torch.from_numpy(segments.astype("float32")).unsqueeze(1)

    @torch.inference_mode()
    def forward(self, features: torch.Tensor) -> list[np.ndarray]:
        """Run batched autoregressive YourMT3+ MoE decoding over segmented audio tensors."""
        result = self.model.inference_file(
            bsz=self.batchSize,
            audio_segments=features.to(self.device),
        )
        return result[0] if isinstance(result, tuple) else result

    def decode(self, predTokenArr: list[np.ndarray]) -> mido.MidiFile:
        """Detokenize multi-channel YourMT3+ predictions into a multi-track `mido.MidiFile`."""
        totalSegments = sum(int(arr.shape[0]) for arr in predTokenArr)
        inputFrames = int(self.model.audio_cfg["input_frames"])
        sampleRate = int(self.model.audio_cfg["sample_rate"])
        startSecs = [inputFrames * i / sampleRate for i in range(totalSegments)]

        numChannels = int(self.model.task_manager.num_decoding_channels)
        predNotesByChannel: list[Any] = []
        errCounter: Counter[str] = Counter()

        for ch in range(numChannels):
            chTokens = [arr[:, ch, :] for arr in predTokenArr]
            zippedEvents, _listEvents, _neErr = self.model.task_manager.detokenize_list_batches(
                chTokens,
                startSecs,
                return_events=True,
            )
            notesCh, chErr = merge_zipped_note_events_and_ties_to_notes(zippedEvents)
            predNotesByChannel.append(notesCh)
            errCounter += chErr

        mixedNotes = mix_notes(predNotesByChannel)
        with tempfile.TemporaryDirectory() as tmpdir:
            trackName = "yourmt3_native_output"
            write_model_output_as_midi(
                mixedNotes,
                tmpdir,
                trackName,
                self.model.midi_output_inverse_vocab,
            )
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
