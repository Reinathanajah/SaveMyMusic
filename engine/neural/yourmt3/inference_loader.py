"""
Inference-only model loader for YourMT3.

Bypasses the training infrastructure (initialize_trainer, update_config,
etc.) and directly loads a YourMT3 checkpoint for inference: torch.load()s
the pytorch_lightning-shaped .ckpt, builds a YourMT3 from its
hyper_parameters, and loads the state_dict.
_checkpoint_unpickling_module_alias() below handles the one remaining
wrinkle -- old checkpoints unpickle a `utils.task_manager.TaskManager` by
that pre-refactor module path.

Reads: model/ymt3.py, utils/task_manager.py.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import logging
import math
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import torch

from engine.neural.yourmt3.model.ymt3 import YourMT3
from engine.neural.yourmt3.utils.task_manager import TaskManager

_LOGGER = logging.getLogger(__name__)
_UNPICKLE_ALIAS_LOCK = threading.Lock()
_WRAPPER_PREFIXES = ("module.", "_orig_mod.")


@contextlib.contextmanager
def _checkpoint_unpickling_module_alias() -> Iterator[None]:
    """Thread-safely alias 'utils' -> engine.neural.yourmt3.utils for unpickling and clean all `utils.*` leaks."""
    with _UNPICKLE_ALIAS_LOCK:
        import engine.neural.yourmt3.utils as _utils_pkg

        prev_utils = {
            name: mod
            for name, mod in sys.modules.items()
            if name == "utils" or name.startswith("utils.")
        }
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
    """Strip DDP (`module.`), `torch.compile` (`_orig_mod.`), and training-only `pitchshift.*` keys."""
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
        if key.startswith("pitchshift."):
            continue
        cleaned[key] = tensor
    return cleaned


def _verify_sha256(path: Path, expected_sha256: str) -> None:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
    actual = hasher.hexdigest().lower()
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def _validate_finite_weights(state_dict: dict[str, torch.Tensor]) -> None:
    for key, tensor in state_dict.items():
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"Checkpoint contains non-finite weight tensor: {key}")


def _init_output_vocab(model: YourMT3, write_output_vocab: object) -> None:
    if hasattr(model, "midi_output_inverse_vocab"):
        return
    from engine.neural.yourmt3.config.vocabulary import program_vocab_presets
    from engine.neural.yourmt3.utils.utils import create_inverse_vocab

    if isinstance(write_output_vocab, dict) and write_output_vocab:
        vocab = copy.deepcopy(write_output_vocab)
    elif isinstance(write_output_vocab, str) and write_output_vocab in program_vocab_presets:
        vocab = program_vocab_presets[write_output_vocab]
    else:
        vocab = program_vocab_presets["mt3_full_plus"]
    model.midi_output_vocab = vocab
    model.midi_output_inverse_vocab = create_inverse_vocab(vocab)
    _LOGGER.debug("Initialized MIDI output vocabulary (%d entries)", len(vocab))


def _load_adapter_payload(adapter_path: Path, device: str) -> dict[str, object]:
    if not adapter_path.is_file():
        raise FileNotFoundError(f"YourMT3 adapter not found: {adapter_path}")
    if adapter_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        raw: object = load_file(str(adapter_path), device=str(device))
    else:
        raw = torch.load(adapter_path, map_location=device, weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Adapter payload must be a dict in {adapter_path}, got {type(raw).__name__}")
    if isinstance(raw.get("best_state_dict"), dict):
        payload = raw["best_state_dict"]
    elif isinstance(raw.get("state_dict"), dict):
        payload = raw["state_dict"]
    else:
        payload = raw
    if not payload:
        raise ValueError(f"Adapter payload is empty in {adapter_path}")
    return {str(k): v for k, v in payload.items()}


def _extract_lora_alpha(raw_alpha: object, rank: int, pref: str) -> float:
    if isinstance(raw_alpha, torch.Tensor):
        if raw_alpha.numel() != 1:
            raise ValueError(f"Invalid lora_alpha tensor shape for '{pref}': {tuple(raw_alpha.shape)}")
        val = float(raw_alpha.item())
    elif isinstance(raw_alpha, (int, float)) and not isinstance(raw_alpha, bool):
        val = float(raw_alpha)
    else:
        raise ValueError(f"Invalid lora_alpha type for '{pref}': {type(raw_alpha).__name__}")
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Non-finite or negative lora_alpha for '{pref}': {val}")
    return val


def _resolve_lora_matrices(
    pref: str,
    payload: dict[str, object],
    tgt: torch.Tensor,
    adapter_path: Path,
) -> tuple[torch.Tensor, torch.Tensor, str, str]:
    k_a = f"{pref}.lora_A.weight" if f"{pref}.lora_A.weight" in payload else f"{pref}.lora_A"
    k_b = f"{pref}.lora_B.weight" if f"{pref}.lora_B.weight" in payload else f"{pref}.lora_B"
    mat_a_raw, mat_b_raw = payload.get(k_a), payload.get(k_b)
    if not isinstance(mat_a_raw, torch.Tensor) or not isinstance(mat_b_raw, torch.Tensor):
        raise ValueError(f"Incomplete LoRA pair for '{pref}' in {adapter_path}")
    mat_a = mat_a_raw.to(device=tgt.device, dtype=tgt.dtype)
    mat_b = mat_b_raw.to(device=tgt.device, dtype=tgt.dtype)
    if mat_a.ndim != 2 or mat_b.ndim != 2 or mat_a.shape[0] != mat_b.shape[1] or mat_a.shape[0] <= 0:
        raise ValueError(f"Invalid LoRA shapes for '{pref}': A={tuple(mat_a.shape)}, B={tuple(mat_b.shape)}")
    if not (bool(torch.isfinite(mat_a).all()) and bool(torch.isfinite(mat_b).all())):
        raise ValueError(f"Non-finite LoRA tensor for '{pref}' in {adapter_path}")
    return mat_a, mat_b, k_a, k_b


def _merge_one_lora_pair(
    pref: str,
    payload: dict[str, object],
    model_state: dict[str, torch.Tensor],
    adapter_path: Path,
) -> tuple[set[str], str]:
    k_alpha = f"{pref}.lora_alpha"
    target_key = f"{pref}.weight"
    if target_key not in model_state:
        raise KeyError(f"Unknown YourMT3 LoRA target '{target_key}' in {adapter_path}")
    tgt = model_state[target_key]
    mat_a, mat_b, k_a, k_b = _resolve_lora_matrices(pref, payload, tgt, adapter_path)
    rank = int(mat_a.shape[0])
    alpha = _extract_lora_alpha(payload[k_alpha], rank, pref) if k_alpha in payload else float(rank)
    delta = (alpha / float(rank)) * (mat_b @ mat_a)
    if tgt.ndim > 2 and tuple(delta.shape) == (int(tgt.shape[0]), int(tgt[0].numel())):
        delta = delta.reshape(tgt.shape)
    if tuple(delta.shape) != tuple(tgt.shape) or not bool(torch.isfinite(delta).all()):
        raise ValueError(f"LoRA shape/finiteness mismatch for '{target_key}' in {adapter_path}")
    tgt.add_(delta)
    return {k_a, k_b, k_alpha}, target_key


def _apply_yourmt3_adapter_meta(model: torch.nn.Module, payload: dict[str, object], device: str) -> set[str]:
    consumed: set[str] = set()
    for meta_key in ("codec_meta", "adapter_codec_meta"):
        if meta_key in payload:
            setattr(model, "adapterCodecMeta", payload[meta_key])
            consumed.add(meta_key)
    for temp_key in ("logit_temp", "logitTemp"):
        if temp_key in payload:
            raw_t = payload[temp_key]
            t_val = float(raw_t.item()) if isinstance(raw_t, torch.Tensor) else float(raw_t)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"Invalid YourMT3 adapter {temp_key}={t_val}")
            setattr(model, "logitTemp", t_val)
            consumed.add(temp_key)
    if "enable_channel_residual" in payload:
        consumed.add("enable_channel_residual")
    wants_res = bool(payload.get("enable_channel_residual")) or any(
        str(k).startswith("pre_decoder.0.channel_residual.") for k in payload
    )
    pre_dec = getattr(model, "pre_decoder", None)
    if wants_res and pre_dec is not None and len(pre_dec) > 0 and hasattr(pre_dec[0], "attach_channel_residual"):
        pre_dec[0].attach_channel_residual().to(device)
    return consumed


def _apply_yourmt3_adapter(model: torch.nn.Module, adapter_path: str | Path, device: str) -> None:
    resolved = Path(adapter_path)
    payload = _load_adapter_payload(resolved, device)
    consumed: set[str] = _apply_yourmt3_adapter_meta(model, payload, device)
    model_state = model.state_dict()
    sfx_list = (".lora_A.weight", ".lora_B.weight", ".lora_A", ".lora_B")
    lora_prefixes = {k[: -len(sfx)] for k in payload for sfx in sfx_list if k.endswith(sfx)}
    lora_targets: set[str] = set()

    with torch.no_grad():
        for pref in sorted(lora_prefixes):
            keys_used, target_key = _merge_one_lora_pair(pref, payload, model_state, resolved)
            consumed.update(keys_used)
            lora_targets.add(target_key)
        for k, tensor in payload.items():
            if k in consumed:
                continue
            if k in lora_targets:
                raise ValueError(f"Conflicting LoRA and direct weight override for '{k}' in {resolved}")
            if k not in model_state:
                raise KeyError(f"Unknown YourMT3 adapter key '{k}' in {resolved}")
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != tuple(model_state[k].shape):
                raise ValueError(f"Adapter tensor shape mismatch for '{k}' in {resolved}")
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"Non-finite adapter tensor for '{k}' in {resolved}")
            model_state[k].copy_(tensor.to(device=model_state[k].device, dtype=model_state[k].dtype))


def load_model_for_inference(
    checkpoint_path: str | Path,
    device: str = "cpu",
    task_name: str = "mt3_full_plus",
    expected_sha256: str | None = None,
    adapter_path: str | Path | None = None,
) -> YourMT3:
    """
    Load YourMT3 model from checkpoint for inference only.

    Validates checkpoint file & optional SHA-256, deep-copies mutable configs,
    strips training-only prefixes, checks finite weights under `strict=True`,
    frees checkpoint RAM before device transfer, and freezes `eval()` mode.
    """
    raw_str = str(checkpoint_path).strip()
    if not raw_str:
        raise FileNotFoundError("Checkpoint path must be a non-empty file path")
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if expected_sha256 is not None:
        _verify_sha256(ckpt_path, expected_sha256)

    _LOGGER.info("Loading checkpoint from %s", ckpt_path)
    with _checkpoint_unpickling_module_alias():
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint payload must be a dict, got {type(checkpoint).__name__}")
    hparams = checkpoint.get("hyper_parameters")
    if not isinstance(hparams, dict):
        raise ValueError("Checkpoint does not contain a valid 'hyper_parameters' dict")
    raw_state_dict = checkpoint.get("state_dict")
    if not isinstance(raw_state_dict, dict):
        raise ValueError("Checkpoint does not contain a valid 'state_dict' dict")

    task_manager = TaskManager(task_name=task_name)
    write_vocab = copy.deepcopy(hparams.get("write_output_vocab"))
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

    state_dict = strip_training_state_dict_keys(raw_state_dict)
    _validate_finite_weights(state_dict)
    model.load_state_dict(state_dict, strict=True)
    del state_dict, raw_state_dict
    del checkpoint
    _LOGGER.debug("Loaded model state dict cleanly")
    if adapter_path is not None:
        _apply_yourmt3_adapter(model, adapter_path, "cpu")

    _init_output_vocab(model, write_vocab)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()
    model.requires_grad_(False)
    _LOGGER.info("Model loaded successfully on %s", device)
    return model
