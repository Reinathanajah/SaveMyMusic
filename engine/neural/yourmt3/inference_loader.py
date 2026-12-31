"""Inference-only checkpoint loader for vendored YourMT3+."""
from __future__ import annotations

import contextlib
import copy
import math
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

from engine.neural.yourmt3.model.ymt3 import YourMT3
from engine.neural.yourmt3.utils.task_manager import TaskManager

_UNPICKLE_ALIAS_LOCK = threading.Lock()
_WRAPPER_PREFIXES = ("module.", "_orig_mod.")


@contextlib.contextmanager
def _checkpoint_unpickling_module_alias() -> Iterator[None]:
    """Thread-safely alias `utils` -> `engine.neural.yourmt3.utils` while unpickling legacy checkpoints."""
    with _UNPICKLE_ALIAS_LOCK:
        import engine.neural.yourmt3.utils as _utils_pkg

        prev_utils = {name: mod for name, mod in sys.modules.items() if name == "utils" or name.startswith("utils.")}
        for name in prev_utils:
            sys.modules.pop(name, None)
        sys.modules["utils"] = _utils_pkg
        try:
            yield
        finally:
            current_utils = {name for name in list(sys.modules) if name == "utils" or name.startswith("utils.")}
            for name in current_utils | set(prev_utils):
                if name in prev_utils:
                    sys.modules[name] = prev_utils[name]
                else:
                    sys.modules.pop(name, None)


def strip_training_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned: dict[str, torch.Tensor] = {}
    for raw_key, tensor in state_dict.items():
        key = str(raw_key)
        changed = True
        while changed:
            changed = False
            for prefix in _WRAPPER_PREFIXES:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
        if not key.startswith("pitchshift."):
            cleaned[key] = tensor
    return cleaned


def _apply_adapter_weights(model: YourMT3, adapter_path: str | Path) -> None:
    path = Path(adapter_path)
    if not path.is_file():
        raise FileNotFoundError(f"YourMT3 adapter not found: {path}")
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(path), device="cpu")
    else:
        raw = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"YourMT3 adapter is empty or invalid: {path}")
    params = dict(model.named_parameters())
    loraBases: dict[str, dict[str, Any]] = {}
    directKeys: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
            raise ValueError(f"Adapter tensor '{k}' contains non-finite values")
        for suffix, tag in ((".lora_A.weight", "A"), (".lora_A", "A"), (".lora_B.weight", "B"), (".lora_B", "B"), (".lora_alpha", "alpha")):
            if k.endswith(suffix):
                loraBases.setdefault(k[: -len(suffix)], {})[tag] = v
                break
        else:
            if k not in params:
                raise KeyError(f"Unknown YourMT3 adapter weight key: {k}")
            if not isinstance(v, torch.Tensor) or tuple(v.shape) != tuple(params[k].shape):
                raise ValueError(f"Direct adapter delta shape mismatch for '{k}': {getattr(v, 'shape', type(v))} vs {tuple(params[k].shape)}")
            directKeys[k] = v
    loraTargetKeys: set[str] = set()
    for base, parts in loraBases.items():
        if "A" not in parts or "B" not in parts:
            raise ValueError(f"Incomplete LoRA pair for '{base}'")
        wKey = f"{base}.weight" if f"{base}.weight" in params else base
        if wKey not in params:
            raise KeyError(f"Unknown YourMT3 LoRA target key: {wKey}")
        if wKey in directKeys:
            raise ValueError(f"Conflicting LoRA and direct delta for '{wKey}' in {path}")
        aT = parts["A"].float()
        bT = parts["B"].float()
        if aT.ndim != 2 or bT.ndim != 2 or int(aT.shape[0]) <= 0 or int(bT.shape[1]) != int(aT.shape[0]):
            raise ValueError(f"Invalid LoRA dims for '{base}': A={tuple(aT.shape)}, B={tuple(bT.shape)}")
        rank = int(aT.shape[0])
        alphaRaw = parts.get("alpha", rank)
        alpha = float(alphaRaw.item() if isinstance(alphaRaw, torch.Tensor) else alphaRaw)
        if not math.isfinite(alpha) or alpha < 0.0:
            raise ValueError(f"Invalid LoRA alpha={alpha} for '{base}'")
        delta = bT @ aT * (alpha / float(rank))
        if tuple(delta.shape) != tuple(params[wKey].shape):
            raise ValueError(f"LoRA merged shape mismatch for '{wKey}': {tuple(delta.shape)} vs {tuple(params[wKey].shape)}")
        loraTargetKeys.add(wKey)
        with torch.no_grad():
            params[wKey].add_(delta.to(device=params[wKey].device, dtype=params[wKey].dtype))
    for k, v in directKeys.items():
        with torch.no_grad():
            params[k].add_(v.to(device=params[k].device, dtype=params[k].dtype))


def _init_output_vocab(model: YourMT3, write_output_vocab: object) -> None:
    if hasattr(model, "midi_output_inverse_vocab") and hasattr(model, "midi_output_vocab"):
        return
    from engine.neural.yourmt3.config.vocabulary import program_vocab_presets
    from engine.neural.yourmt3.utils.utils import create_inverse_vocab

    if write_output_vocab is None:
        vocab = program_vocab_presets["mt3_full_plus"]
    elif isinstance(write_output_vocab, dict) and write_output_vocab:
        vocab = copy.deepcopy(write_output_vocab)
    elif isinstance(write_output_vocab, str) and write_output_vocab in program_vocab_presets:
        vocab = program_vocab_presets[write_output_vocab]
    else:
        raise ValueError(f"Unsupported write_output_vocab: {write_output_vocab!r}")
    model.midi_output_vocab = vocab
    model.midi_output_inverse_vocab = create_inverse_vocab(vocab)


def load_model_for_inference(
    checkpoint_path: str | Path,
    device: str = "cpu",
    task_name: str = "mt3_full_plus",
    adapter_path: str | Path | None = None,
) -> YourMT3:
    """Load a YourMT3+ `.ckpt` checkpoint directly for inference with `strict=True` and `eval()`."""
    ckpt_path = Path(checkpoint_path)
    if not str(checkpoint_path).strip() or not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    with _checkpoint_unpickling_module_alias():
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("hyper_parameters"), dict) or not isinstance(checkpoint.get("state_dict"), dict):
        raise ValueError(f"Invalid YourMT3 checkpoint structure (missing hyper_parameters/state_dict) in {ckpt_path}")

    hparams = checkpoint["hyper_parameters"]
    write_vocab = copy.deepcopy(hparams.get("write_output_vocab"))
    task_manager = TaskManager(task_name=task_name)
    model = YourMT3(
        audio_cfg=copy.deepcopy(hparams.get("audio_cfg")),
        model_cfg=copy.deepcopy(hparams.get("model_cfg")),
        shared_cfg=copy.deepcopy(hparams.get("shared_cfg")),
        task_manager=task_manager,
        eval_vocab=hparams.get("eval_vocab"),
        eval_drum_vocab=hparams.get("eval_drum_vocab"),
        eval_subtask_key=hparams.get("eval_subtask_key", "default"),
        onset_tolerance=hparams.get("onset_tolerance", 0.05),
        write_output_vocab=write_vocab,
    )
    state_dict = strip_training_state_dict_keys(checkpoint["state_dict"])
    for key, tensor in state_dict.items():
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point() and not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"Checkpoint contains non-finite weight tensor: {key}")
    model.load_state_dict(state_dict, strict=True)
    _init_output_vocab(model, write_vocab)
    del state_dict
    del checkpoint
    if adapter_path is not None:
        _apply_adapter_weights(model, adapter_path)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model
