"""lightning_shim.py -- inference-only replacement for pytorch_lightning.LightningModule.

YourMT3 (see ymt3.py) was originally trained as a pytorch_lightning.LightningModule.
All training hooks were stripped for this inference-only build; ymt3.py relies on
the `nn.Module` contract plus live `.device` and `.dtype` properties across `.to()`,
`.cuda()`, `.cpu()`, parent `nn.Module.to()`, and `to_empty()` transitions.

Properties derive dynamically from live parameters/buffers with an atomic fallback
state updated only after `super().to()` / `super().cuda()` / `super().cpu()` succeeds,
without relying on private `torch._C` C++ bindings.

Read by: model/ymt3.py (YourMT3's base class).
"""
from __future__ import annotations

from typing import Any, Self

import torch
import torch.nn as nn


def _resolve_device(device_arg: Any) -> torch.device | None:
    if device_arg is None:
        return None
    resolved = torch.device(device_arg)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _extract_to_targets(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[torch.device | None, torch.dtype | None]:
    """Parse device and dtype from standard `nn.Module.to(*args, **kwargs)` arguments."""
    device_arg: Any = kwargs.get("device")
    dtype_arg: Any = kwargs.get("dtype")
    other: Any = kwargs.get("tensor", kwargs.get("other"))
    if isinstance(other, torch.Tensor):
        device_arg, dtype_arg = other.device, other.dtype
    for arg in args:
        if isinstance(arg, torch.Tensor):
            device_arg, dtype_arg = arg.device, arg.dtype
        elif isinstance(arg, torch.dtype):
            dtype_arg = arg
        elif not isinstance(arg, bool) and isinstance(arg, (torch.device, str, int)):
            device_arg = arg
    resolved_dtype = dtype_arg if isinstance(dtype_arg, torch.dtype) else None
    return _resolve_device(device_arg), resolved_dtype


def _normalize_cuda_device(device: torch.device | int | str | None) -> torch.device:
    """Validate and resolve a CUDA target device before delegating to `super().cuda()`."""
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, int) and not isinstance(device, bool):
        if device < 0:
            raise ValueError(f"CUDA device index must be non-negative, got {device}")
        return torch.device("cuda", index=device)
    if isinstance(device, (str, torch.device)):
        resolved = torch.device(device)
        if resolved.type != "cuda":
            raise ValueError(f"Expected a CUDA device, got {resolved}")
        return _resolve_device(resolved) or resolved
    raise TypeError(f"Invalid device argument for cuda(): {type(device).__name__}")


class LightningModuleShim(nn.Module):
    """Minimal drop-in base class replacing pytorch_lightning.LightningModule.

    Derives `.device` and `.dtype` dynamically from live parameters/buffers so
    parent `nn.Module` moves, `to_empty()`, `_apply()`, and dynamically added
    submodules stay synchronized, with atomic fallback state for empty modules.
    """

    def __init__(self) -> None:
        super().__init__()
        self._device: torch.device = torch.device("cpu")
        self._dtype: torch.dtype = torch.get_default_dtype()

    def _first_live_tensor(self) -> torch.Tensor | None:
        for param in self.parameters():
            return param
        for buf in self.buffers():
            return buf
        return None

    @property
    def device(self) -> torch.device:
        first = self._first_live_tensor()
        if first is not None:
            return first.device
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        for param in self.parameters():
            return param.dtype
        for buf in self.buffers():
            if buf.is_floating_point():
                return buf.dtype
        return self._dtype

    def to(self, *args: Any, **kwargs: Any) -> Self:
        result = super().to(*args, **kwargs)
        first = self._first_live_tensor()
        if first is not None:
            self._device = first.device
            self._dtype = self.dtype
        else:
            target_device, target_dtype = _extract_to_targets(args, kwargs)
            if target_device is not None:
                self._device = target_device
            if target_dtype is not None:
                self._dtype = target_dtype
        return result

    def cuda(self, device: torch.device | int | str | None = None) -> Self:
        target = _normalize_cuda_device(device)
        result = super().cuda(device=target)
        first = self._first_live_tensor()
        self._device = first.device if first is not None else target
        return result

    def cpu(self) -> Self:
        result = super().cpu()
        self._device = torch.device("cpu")
        return result
