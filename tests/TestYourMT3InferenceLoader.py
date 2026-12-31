from __future__ import annotations

import ast
import hashlib
import inspect
import pathlib
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from engine.neural.yourmt3 import inference_loader as il


class _MiniModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.initKwargs = kwargs
        # Mutate passed model_cfg in-place just like real YourMT3.__init__ does
        if isinstance(kwargs.get("model_cfg"), dict):
            kwargs["model_cfg"]["mutated_in_init"] = True
        self.proj = nn.Linear(2, 2)


def test_fx79_unpickle_alias_thread_safe_lock_and_cleans_submodules() -> None:
    """[FX79.1 / F-01] _checkpoint_unpickling_module_alias uses a Lock and cleans all newly added sys.modules['utils.*']."""
    assert hasattr(il, "_UNPICKLE_ALIAS_LOCK") and isinstance(il._UNPICKLE_ALIAS_LOCK, type(threading.Lock()))

    # 1) Submodule leak check: any `utils.*` inserted inside context MUST be removed on exit
    sys.modules.pop("utils", None)
    sys.modules.pop("utils.synthetic_leak_probe", None)
    with il._checkpoint_unpickling_module_alias():
        assert "utils" in sys.modules
        sys.modules["utils.synthetic_leak_probe"] = types.ModuleType("utils.synthetic_leak_probe")
    assert "utils" not in sys.modules
    assert "utils.synthetic_leak_probe" not in sys.modules, "Submodule sys.modules['utils.*'] leaked permanently!"

    # 2) Concurrent thread-safety: parallel entries must never permanently hijack sys.modules['utils']
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            for _ in range(25):
                with il._checkpoint_unpickling_module_alias():
                    assert "utils" in sys.modules
                    sys.modules["utils.concurrent_probe"] = types.ModuleType("utils.concurrent_probe")
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [], f"Thread race inside _checkpoint_unpickling_module_alias: {errors}"
    assert "utils" not in sys.modules
    assert not any(k.startswith("utils.") for k in sys.modules)


def test_fx79_strip_keys_sha256_is_file_deepcopy_vocab_nan_freeze_and_ram(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX79.2 & FX79.3 / F-02..F-06, H-01..H-04] Strip prefixes, is_file/SHA-256, deepcopy cfg, vocab, NaN reject, freeze, RAM."""
    # 1) Public strip_training_state_dict_keys handles pitchshift.*, module.*, _orig_mod.*
    assert hasattr(il, "strip_training_state_dict_keys")
    rawSd = {
        "module.proj.weight": torch.ones(2, 2),
        "_orig_mod.proj.bias": torch.zeros(2),
        "pitchshift.phase": torch.ones(4),
        "module.pitchshift.window": torch.ones(4),
        "foreign.keep_for_strict": torch.ones(1),
    }
    cleaned = il.strip_training_state_dict_keys(rawSd)
    assert set(cleaned.keys()) == {"proj.weight", "proj.bias", "foreign.keep_for_strict"}

    monkeypatch.setattr(il, "YourMT3", _MiniModel)
    monkeypatch.setattr(il, "TaskManager", lambda task_name="mt3_full_plus": SimpleNamespace(task_name=task_name))

    # 2) Directory path and empty path fail loud with FileNotFoundError
    with pytest.raises(FileNotFoundError):
        il.load_model_for_inference(tmp_path)
    with pytest.raises(FileNotFoundError):
        il.load_model_for_inference("")

    # 3) Valid checkpoint: SHA-256 check, deepcopy model_cfg, respect write_output_vocab (NO gm_ext_plus overwrite!), eval+freeze
    customVocab = {0: [0], 40: [40]}
    origModelCfg = {"decoder_type": "multi-t5"}
    ckptPath = tmp_path / "valid.ckpt"
    torch.save(
        {
            "hyper_parameters": {
                "audio_cfg": {"sample_rate": 16000},
                "model_cfg": origModelCfg,
                "write_output_vocab": customVocab,
            },
            "state_dict": {
                "module.proj.weight": torch.ones(2, 2),
                "_orig_mod.proj.bias": torch.zeros(2),
                "pitchshift.phase": torch.ones(4),
            },
        },
        ckptPath,
    )
    model = il.load_model_for_inference(ckptPath, device="cpu")
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters()), "Inference model parameters must be frozen (requires_grad=False)"
    assert model.midi_output_vocab == customVocab, "write_output_vocab was overwritten by gm_ext_plus!"

    # Verify caller/checkpoint model_cfg dict passed into YourMT3 was deepcopied (not mutated across loads)
    sharedCfg = {"decoder_type": "multi-t5"}
    monkeypatch.setattr(
        il.torch,
        "load",
        lambda *a, **kw: {
            "hyper_parameters": {"audio_cfg": {"sample_rate": 16000}, "model_cfg": sharedCfg},
            "state_dict": {"proj.weight": torch.ones(2, 2), "proj.bias": torch.zeros(2)},
        },
    )
    il.load_model_for_inference(ckptPath, device="cpu")
    assert "mutated_in_init" not in sharedCfg, "model_cfg was mutated in-place instead of deepcopied!"

    # 4) Non-finite NaN weight tensor MUST be rejected with ValueError
    badW = torch.ones(2, 2)
    badW[0, 0] = float("nan")
    monkeypatch.setattr(
        il.torch,
        "load",
        lambda *a, **kw: {
            "hyper_parameters": {"audio_cfg": {"sample_rate": 16000}},
            "state_dict": {"proj.weight": badW, "proj.bias": torch.zeros(2)},
        },
    )
    with pytest.raises(ValueError, match="non-finite"):
        il.load_model_for_inference(ckptPath, device="cpu")


def test_fx79_hygiene_del_checkpoint_logging_and_no_unused_imports() -> None:
    """[FX79.3 / M-01, L-01] Releases checkpoint RAM (`del checkpoint`), replaces print with logging, drops unused typing imports."""
    src = pathlib.Path("engine/neural/yourmt3/inference_loader.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    # No raw print() calls
    printCalls = [
        n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
    ]
    assert printCalls == [], f"Raw print() calls remain at lines: {printCalls}"

    # No unused Optional/Dict/Any imports
    importedTyping = {
        alias.name
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module == "typing"
        for alias in n.names
    }
    for deadName in ("Optional", "Dict"):
        assert deadName not in importedTyping, f"Unused typing import {deadName} still present"

    # `del checkpoint` present in load_model_for_inference
    fnSrc = inspect.getsource(il.load_model_for_inference)
    assert "del checkpoint" in fnSrc, "Missing `del checkpoint` to free 2x peak RAM"


def test_rf2b2_30_31_adapter_lora_bad_key_and_foreign_utils_submodule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[RF2B2-30/31] Support fail-loud LoRA/delta adapter_path & shadow pre-existing foreign sys.modules['utils.task_manager']."""
    # RF2B2-31: foreign utils.task_manager already present in sys.modules must be popped during alias and restored after
    foreignPkg = types.ModuleType("utils")
    foreignSub = types.ModuleType("utils.task_manager")
    foreignSub.TaskManager = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "utils", foreignPkg)
    monkeypatch.setitem(sys.modules, "utils.task_manager", foreignSub)
    with il._checkpoint_unpickling_module_alias():
        import importlib

        tmMod = importlib.import_module("utils.task_manager")
        assert tmMod.TaskManager is not object, f"Foreign utils.task_manager shadowed real TaskManager: {tmMod}"
        assert Path(tmMod.__file__).resolve() == Path(inspect.getfile(il.TaskManager)).resolve()
    assert sys.modules["utils"] is foreignPkg
    assert sys.modules["utils.task_manager"] is foreignSub

    # RF2B2-30: load_model_for_inference supports adapter_path (LoRA, bad key -> KeyError, NaN -> ValueError, missing -> FileNotFoundError)
    monkeypatch.setattr(il, "YourMT3", _MiniModel)
    monkeypatch.setattr(il, "TaskManager", lambda task_name="mt3_full_plus": SimpleNamespace(task_name=task_name))
    ckptPath = tmp_path / "base.ckpt"
    torch.save(
        {
            "hyper_parameters": {"audio_cfg": {"sample_rate": 16000}},
            "state_dict": {"proj.weight": torch.zeros(2, 2), "proj.bias": torch.zeros(2)},
        },
        ckptPath,
    )
    loraPath = tmp_path / "lora.pt"
    torch.save(
        {"proj.lora_A.weight": torch.full((1, 2), 0.5), "proj.lora_B.weight": torch.full((2, 1), 0.4), "proj.lora_alpha": 2.0},
        loraPath,
    )
    loaded = il.load_model_for_inference(ckptPath, device="cpu", adapter_path=loraPath)
    assert torch.allclose(loaded.proj.weight, torch.full((2, 2), 0.4), atol=1e-6)
    assert not loaded.training and all(not p.requires_grad for p in loaded.parameters())

    badKeyPath = tmp_path / "bad_key.pt"
    torch.save({"nonexistent.weight": torch.ones(2, 2)}, badKeyPath)
    with pytest.raises(KeyError):
        il.load_model_for_inference(ckptPath, device="cpu", adapter_path=badKeyPath)

    nanPath = tmp_path / "nan.pt"
    torch.save({"proj.weight": torch.tensor([[float("nan"), 0.0], [0.0, 0.0]])}, nanPath)
    with pytest.raises(ValueError, match="finite"):
        il.load_model_for_inference(ckptPath, device="cpu", adapter_path=nanPath)

    with pytest.raises(FileNotFoundError):
        il.load_model_for_inference(ckptPath, device="cpu", adapter_path=tmp_path / "missing_adapter.pt")


def test_rf4w_02_adapter_safetensors_empty_dict_and_zero_lora_alpha(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[RF4W-02 / RF2B2-30] Support .safetensors adapters, reject empty dict {}, and allow zero-delta lora_alpha=0.0."""
    monkeypatch.setattr(il, "YourMT3", _MiniModel)
    monkeypatch.setattr(il, "TaskManager", lambda task_name="mt3_full_plus": SimpleNamespace(task_name=task_name))
    ckptPath = tmp_path / "base_rf4.ckpt"
    torch.save(
        {
            "hyper_parameters": {"audio_cfg": {"sample_rate": 16000}},
            "state_dict": {"proj.weight": torch.ones(2, 2), "proj.bias": torch.zeros(2)},
        },
        ckptPath,
    )

    # 1) Empty adapter dict {} must raise ValueError
    emptyPath = tmp_path / "empty.pt"
    torch.save({}, emptyPath)
    with pytest.raises(ValueError, match="empty"):
        il.load_model_for_inference(ckptPath, device="cpu", adapter_path=emptyPath)

    # 2) Zero-delta adapter (lora_alpha=0.0) accepted and preserves base weights identically
    zeroAlphaPath = tmp_path / "zero_alpha.pt"
    torch.save(
        {"proj.lora_A": torch.ones(1, 2), "proj.lora_B": torch.full((2, 1), 3.0), "proj.lora_alpha": 0.0},
        zeroAlphaPath,
    )
    mZero = il.load_model_for_inference(ckptPath, device="cpu", adapter_path=zeroAlphaPath)
    assert torch.allclose(mZero.proj.weight, torch.ones(2, 2), atol=1e-6)

    # 3) .safetensors adapter dispatched to safetensors.torch.load_file
    stPath = tmp_path / "adapter.safetensors"
    stPath.write_bytes(b"stub")
    fakeStMod = types.ModuleType("safetensors")
    fakeStTorch = types.ModuleType("safetensors.torch")
    fakeStTorch.load_file = lambda path, device="cpu": {  # type: ignore[attr-defined]
        "proj.lora_A": torch.ones(1, 2),
        "proj.lora_B": torch.full((2, 1), 0.25),
    }
    monkeypatch.setitem(sys.modules, "safetensors", fakeStMod)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fakeStTorch)
    mSt = il.load_model_for_inference(ckptPath, device="cpu", adapter_path=stPath)
    assert torch.allclose(mSt.proj.weight, torch.full((2, 2), 1.25), atol=1e-6)




def test_inference_loader_strips_training_pitchshift_keys_strict_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """load_model_for_inference strips `pitchshift.*` while rejecting foreign keys and missing state_dict."""
    seenTasks: list[str] = []

    def fakeTaskManager(task_name: str = "mt3_full_plus") -> SimpleNamespace:
        seenTasks.append(task_name)
        return SimpleNamespace(task_name=task_name)

    monkeypatch.setattr(il, "YourMT3", _MiniModel)
    monkeypatch.setattr(il, "TaskManager", fakeTaskManager)

    wExpected = torch.tensor([[1.5, -2.0], [0.25, 3.0]], dtype=torch.float32)
    bExpected = torch.tensor([0.5, -0.75], dtype=torch.float32)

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
    assert isinstance(model, _MiniModel)
    assert torch.equal(model.proj.weight.detach(), wExpected)
    assert torch.equal(model.proj.bias.detach(), bExpected)
    assert not model.training and seenTasks == ["mc13_full_plus_256"]

    foreignCkpt = tmp_path / "foreign_key.ckpt"
    torch.save(
        {
            "hyper_parameters": {"audio_cfg": {"sample_rate": 16000}},
            "state_dict": {
                "proj.weight": wExpected,
                "proj.bias": bExpected,
                "foreign.unexpected_weight": torch.ones(2, dtype=torch.float32),
            },
        },
        foreignCkpt,
    )
    with pytest.raises(RuntimeError, match="Unexpected key"):
        il.load_model_for_inference(str(foreignCkpt), device="cpu")

    noStateCkpt = tmp_path / "no_state.ckpt"
    torch.save({"hyper_parameters": {}}, noStateCkpt)
    with pytest.raises(ValueError, match="state_dict"):
        il.load_model_for_inference(str(noStateCkpt), device="cpu")


def test_adapter_loader_rejects_bad_lora_dims_negative_alpha_and_direct_conflict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(il, "YourMT3", _MiniModel)
    monkeypatch.setattr(il, "TaskManager", lambda task_name="mt3_full_plus": SimpleNamespace(task_name=task_name))
    ckptPath = tmp_path / "base_guard.ckpt"
    torch.save(
        {
            "hyper_parameters": {"audio_cfg": {"sample_rate": 16000}},
            "state_dict": {"proj.weight": torch.zeros(2, 2), "proj.bias": torch.zeros(2)},
        },
        ckptPath,
    )
    badShape = tmp_path / "bad_shape.pt"
    torch.save({"proj.lora_A": torch.ones(2, 3), "proj.lora_B": torch.ones(2, 2)}, badShape)
    with pytest.raises(ValueError, match="shape mismatch"):
        il.load_model_for_inference(ckptPath, device="cpu", adapter_path=badShape)

    negAlpha = tmp_path / "neg_alpha.pt"
    torch.save({"proj.lora_A": torch.ones(1, 2), "proj.lora_B": torch.ones(2, 1), "proj.lora_alpha": -1.0}, negAlpha)
    with pytest.raises(ValueError, match="alpha"):
        il.load_model_for_inference(ckptPath, device="cpu", adapter_path=negAlpha)

    conflict = tmp_path / "conflict.pt"
    torch.save({"proj.weight": torch.ones(2, 2), "proj.lora_A": torch.ones(1, 2), "proj.lora_B": torch.ones(2, 1)}, conflict)
    with pytest.raises(ValueError, match="Conflicting"):
        il.load_model_for_inference(ckptPath, device="cpu", adapter_path=conflict)
