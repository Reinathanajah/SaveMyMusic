from __future__ import annotations

import ast
import inspect
import pathlib

import pytest
import torch
import torch.nn as nn

from engine.neural.yourmt3.model.lightning_shim import LightningModuleShim


class _DummyShimModel(LightningModuleShim):
    def __init__(self, with_param: bool = True) -> None:
        super().__init__()
        if with_param:
            self.proj = nn.Linear(4, 2)


class _BufferOnlyShimModel(LightningModuleShim):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("buf", torch.zeros(3, dtype=torch.float32))


def test_fx80_device_tracks_parent_module_to_empty_and_new_submodule() -> None:
    """[FX80.1 / F-01, H-02] .device derives dynamically from live params/buffers across parent.to(), to_empty(), and new submodules."""
    child = _DummyShimModel()
    parent = nn.Sequential(child)

    parent.to("meta")
    assert child.device == torch.device("meta"), f"Stale child.device after parent.to('meta'): {child.device}"

    child.to_empty(device="cpu")
    assert child.device == torch.device("cpu"), f"Stale child.device after to_empty('cpu'): {child.device}"

    # Buffer-only module also tracks parent.to()
    bufChild = _BufferOnlyShimModel()
    bufParent = nn.ModuleList([bufChild])
    bufParent.to("meta")
    assert bufChild.device == torch.device("meta")

    # Submodule added after .to('meta') on initially empty module is detected dynamically
    emptyModel = _DummyShimModel(with_param=False)
    emptyModel.to("meta")
    assert emptyModel.device == torch.device("meta")
    emptyModel.late_layer = nn.Linear(2, 2)
    assert emptyModel.device == torch.device("cpu"), "New CPU submodule added after .to('meta') was not detected!"


def test_fx80_atomic_device_on_failed_moves_and_cuda_validation() -> None:
    """[FX80.2 / F-02, F-03] Failed .to/.cpu/.cuda never corrupts .device, and .cuda(invalid/str) never causes @property AttributeError."""
    # 1) Failed .to(bad_device) preserves existing .device
    model = _DummyShimModel()
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        model.to("nonexistent_device_xyz")
    assert model.device == torch.device("cpu")

    # 2) Failed .cpu() from meta (NotImplementedError) must NOT corrupt .device or _device to cpu
    metaModel = _DummyShimModel().to("meta")
    assert metaModel.device == torch.device("meta")
    with pytest.raises(NotImplementedError):
        metaModel.cpu()
    assert metaModel.device == torch.device("meta"), "Failed .cpu() mutated _device prematurely!"
    assert metaModel._device == torch.device("meta"), "_device mutated before super().cpu() succeeded!"

    # 3) Failed .to("cpu") from meta also preserves meta (and _device)
    with pytest.raises(NotImplementedError):
        metaModel.to("cpu")
    assert metaModel.device == torch.device("meta")
    assert metaModel._device == torch.device("meta")

    # 3b) Empty module failed .to(bad_device) preserves fallback _device
    emptyModel = _DummyShimModel(with_param=False).to("meta")
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        emptyModel.to("nonexistent_device_xyz")
    assert emptyModel.device == torch.device("meta")

    # 4) .cuda("cpu"), .cuda(torch.device("cpu")), .cuda(-1) fail clearly (not cryptic AttributeError)
    for badArg in ("cpu", torch.device("cpu"), -1):
        with pytest.raises((ValueError, RuntimeError)):
            model.cuda(badArg)
        assert model.device == torch.device("cpu")

    # 5) .cuda("cuda:0") on CPU-only or simulated failure must NEVER store raw str and break model.device with AttributeError
    if not torch.cuda.is_available():
        with pytest.raises((RuntimeError, AssertionError)):
            model.cuda("cuda:0")
        assert model.device == torch.device("cpu")


def test_fx80_dtype_property_annotations_and_no_private_parse_to() -> None:
    """[FX80.2 & FX80.3 / H-01, H-03, M-02, L-01] Live .dtype property, future annotations + return hints, and zero torch._C._nn._parse_to."""
    model = _DummyShimModel()
    assert hasattr(model, "dtype"), "Missing .dtype property on LightningModuleShim"
    assert model.dtype == torch.float32

    parent = nn.Sequential(model)
    parent.to(dtype=torch.float64)
    assert model.dtype == torch.float64

    model.half()
    assert model.dtype == torch.float16

    # Buffer-only module exposes buffer dtype
    bufModel = _BufferOnlyShimModel()
    bufModel.to(dtype=torch.float64)
    assert bufModel.dtype == torch.float64

    # No private C++ API `_parse_to` anywhere in lightning_shim.py
    src = pathlib.Path("engine/neural/yourmt3/model/lightning_shim.py").read_text(encoding="utf-8")
    assert "_parse_to" not in src, "Forbidden private PyTorch C++ API _parse_to still referenced!"

    # Must use `from __future__ import annotations`
    tree = ast.parse(src)
    hasFutureAnnotations = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    )
    assert hasFutureAnnotations, "Missing `from __future__ import annotations`"

    # Return type annotations present on to(), cuda(), cpu()
    for methodName in ("to", "cuda", "cpu"):
        sig = inspect.signature(getattr(LightningModuleShim, methodName))
        assert sig.return_annotation is not inspect.Signature.empty, f"Missing return type hint on {methodName}()"
