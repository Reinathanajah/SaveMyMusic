from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from engine.neural.yourmt3 import inference_loader as il
from engine.neural.yourmt3.YourMT3Runner import loadYourmt3Native
from engine.spectral import NeuralOrchestra as no


class _TinyYourMT3(nn.Module):
    """Minimal real nn.Module stand-in exercising `load_state_dict(..., strict=True)` in `inference_loader`."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.initKwargs = kwargs
        self.proj = nn.Linear(2, 2)
        self.midi_output_inverse_vocab: dict[int, int] = {}


def _setupYourmt3CacheStubs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[Path, Path, Path, Path, list[Any], list[tuple[str, str, str | None, int]], dict[str, bool]]:
    ckptDefault = tmp_path / "default_b80.ckpt"
    ckptA = tmp_path / "b36_nops.ckpt"
    ckptB = tmp_path / "b80_ps2.ckpt"
    adapterFile = tmp_path / "adapter.pt"
    ckptDefault.write_bytes(b"default_weights")
    ckptA.write_bytes(b"a_v1")
    ckptB.write_bytes(b"b_v1")
    adapterFile.write_bytes(b"adapter_v1")

    ensureArgs: list[Any] = []
    loads: list[tuple[str, str, str | None, int]] = []
    failNextLoad = {"flag": False}

    def fakeEnsure(ckptPath: Path | None = no.DEFAULT_YOURMT3_CKPT) -> Path:
        ensureArgs.append(ckptPath)
        if ckptPath is None:
            raise ValueError("ckptPath must be a valid Path, got None")
        return ckptDefault if ckptPath == no.DEFAULT_YOURMT3_CKPT else ckptPath

    def fakeLoad(checkpointPath: Path, device: str = "cpu", taskName: str | None = None, batchSize: int = 8):
        if failNextLoad["flag"]:
            failNextLoad["flag"] = False
            raise RuntimeError("Simulated native YourMT3 load failure")
        rec = (str(checkpointPath.resolve()), str(device), taskName, batchSize)
        loads.append(rec)
        return SimpleNamespace(tag=rec)

    monkeypatch.setattr(no, "ensureYourmt3Checkpoint", fakeEnsure)
    monkeypatch.setattr("engine.neural.yourmt3.YourMT3Runner.loadYourmt3Native", fakeLoad)
    monkeypatch.setattr(no, "_CACHED_YOURMT3", None)
    monkeypatch.setattr(no, "_CACHED_YOURMT3_KEY", None)
    return ckptDefault, ckptA, ckptB, adapterFile, ensureArgs, loads, failNextLoad


def test_yourmt3_cache_invalidates_on_ckpt_or_device(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify `_loadYourmt3Model` cache hit/miss across ckptA, ckptB, device, content overwrite, and adapterPath."""
    sig = inspect.signature(loadYourmt3Native)
    assert {"checkpointPath", "device", "taskName", "batchSize"} <= set(sig.parameters)
    _, ckptA, ckptB, adapterFile, _, loads, _ = _setupYourmt3CacheStubs(monkeypatch, tmp_path)

    mA1 = no._loadYourmt3Model(device="cpu", ckptPath=ckptA)
    mA2 = no._loadYourmt3Model(device="cpu", ckptPath=ckptA)
    assert mA1 is mA2 and len(loads) == 1 and loads[0] == (str(ckptA.resolve()), "cpu", None, 8)

    mB = no._loadYourmt3Model(device="cpu", ckptPath=ckptB)
    assert mB is not mA1 and len(loads) == 2 and loads[-1][0] == str(ckptB.resolve())

    mBDev = no._loadYourmt3Model(device="cuda", ckptPath=ckptB)
    assert mBDev is not mB and len(loads) == 3 and loads[-1][1] == "cuda"

    # Overwriting file content at the same path invalidates SHA-256 cache key
    ckptB.write_bytes(b"b_v2_modified")
    mBUpdated = no._loadYourmt3Model(device="cuda", ckptPath=ckptB)
    assert mBUpdated is not mBDev and len(loads) == 4

    # Switching adapterPath invalidates cache key
    mBAdapter = no._loadYourmt3Model(device="cuda", ckptPath=ckptB, adapterPath=adapterFile)
    assert mBAdapter is not mBUpdated and len(loads) == 5


def test_yourmt3_cache_default_none_and_load_failure_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[RF19 / R8-06] Default ckpt resolution, real None path in _loadYourmt3Model, and clean failure recovery."""
    origEnsure = no.ensureYourmt3Checkpoint
    _, ckptA, _, _, ensureArgs, loads, failNextLoad = _setupYourmt3CacheStubs(monkeypatch, tmp_path)

    # 1. Default ckptPath omission resolves DEFAULT_YOURMT3_CKPT cleanly
    mDef = no._loadYourmt3Model(device="cpu")
    assert ensureArgs[-1] == no.DEFAULT_YOURMT3_CKPT and mDef is not None and len(loads) == 1

    # 2. Real ensureYourmt3Checkpoint(None) path via both direct call and _loadYourmt3Model fails loud
    with pytest.raises((AttributeError, ValueError, TypeError)):
        origEnsure(None)  # type: ignore[arg-type]
    with monkeypatch.context() as mp:
        mp.setattr(no, "ensureYourmt3Checkpoint", origEnsure)
        with pytest.raises((AttributeError, ValueError, TypeError)):
            no._loadYourmt3Model(device="cpu", ckptPath=None)  # type: ignore[arg-type]

    # 3. Native load failure propagates cleanly, leaves _CACHED_YOURMT3 cleared, and allows recovery
    failNextLoad["flag"] = True
    with pytest.raises(RuntimeError, match="Simulated native YourMT3 load failure"):
        no._loadYourmt3Model(device="cpu", ckptPath=ckptA)
    assert no._CACHED_YOURMT3 is None, "Cache must stay empty after failed loadYourmt3Native"

    mRecovered = no._loadYourmt3Model(device="cpu", ckptPath=ckptA)
    assert mRecovered is not None and len(loads) == 2


def test_inference_loader_strips_training_pitchshift_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify real `load_model_for_inference` strips `pitchshift.*` while enforcing `strict=True` on foreign keys."""
    seenTasks: list[str] = []

    def fakeTaskManager(task_name: str = "mt3_full_plus") -> SimpleNamespace:
        seenTasks.append(task_name)
        return SimpleNamespace(task_name=task_name)

    monkeypatch.setattr(il, "YourMT3", _TinyYourMT3)
    monkeypatch.setattr(il, "TaskManager", fakeTaskManager)

    wExpected = torch.tensor([[1.5, -2.0], [0.25, 3.0]], dtype=torch.float32)
    bExpected = torch.tensor([0.5, -0.75], dtype=torch.float32)

    # 1. Valid weights + training-only `pitchshift.*` keys -> stripped & loaded strictly
    validCkpt = tmp_path / "valid_ps2.ckpt"
    torch.save(
        {
            "hyper_parameters": {"audio_cfg": {"sample_rate": 16000}},
            "state_dict": {
                "proj.weight": wExpected,
                "proj.bias": bExpected,
                "pitchshift.phase": torch.ones(8, dtype=torch.float32),
                "pitchshift.window": torch.zeros(8, dtype=torch.float32),
            },
        },
        validCkpt,
    )
    model = il.load_model_for_inference(str(validCkpt), device="cpu", task_name="mc13_full_plus_256")
    assert isinstance(model, _TinyYourMT3)
    assert torch.equal(model.proj.weight.detach(), wExpected)
    assert torch.equal(model.proj.bias.detach(), bExpected)
    assert not model.training, "Loaded inference model must be switched to eval() mode"
    assert seenTasks == ["mc13_full_plus_256"]

    # 2. Foreign unexpected non-pitchshift key MUST fail under strict=True
    foreignCkpt = tmp_path / "foreign_key.ckpt"
    torch.save(
        {
            "hyper_parameters": {"audio_cfg": {"sample_rate": 16000}},
            "state_dict": {
                "proj.weight": wExpected,
                "proj.bias": bExpected,
                "pitchshift.phase": torch.ones(4, dtype=torch.float32),
                "foreign.unexpected_weight": torch.ones(2, dtype=torch.float32),
            },
        },
        foreignCkpt,
    )
    with pytest.raises(RuntimeError, match="Unexpected key"):
        il.load_model_for_inference(str(foreignCkpt), device="cpu")

    # 3. Missing checkpoint file and missing required checkpoint sections fail loud
    with pytest.raises(FileNotFoundError):
        il.load_model_for_inference(str(tmp_path / "missing.ckpt"), device="cpu")

    noStateCkpt = tmp_path / "no_state.ckpt"
    torch.save({"hyper_parameters": {}}, noStateCkpt)
    with pytest.raises(ValueError, match="state_dict"):
        il.load_model_for_inference(str(noStateCkpt), device="cpu")
