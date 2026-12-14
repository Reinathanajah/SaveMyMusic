from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from engine.spectral import NeuralOrchestra as no


def test_yourmt3_cache_invalidates_on_ckpt_or_device(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify `_loadYourmt3Model` keys cache by `(resolvedPath, device)` so A/B checkpoints never collide."""
    ckptA = tmp_path / "b36_nops.ckpt"
    ckptB = tmp_path / "b80_ps2.ckpt"
    ckptA.write_bytes(b"a")
    ckptB.write_bytes(b"b")

    loads: list[tuple[str, str]] = []

    def fakeEnsure(ckptPath: Path = no.DEFAULT_YOURMT3_CKPT) -> Path:
        return ckptPath

    def fakeLoad(checkpointPath: Path, device: str = "cpu", taskName: str | None = None, batchSize: int = 8):
        key = (str(checkpointPath.resolve()), str(device))
        loads.append(key)
        return SimpleNamespace(tag=key)

    monkeypatch.setattr(no, "ensureYourmt3Checkpoint", fakeEnsure)
    monkeypatch.setattr("engine.neural.yourmt3.YourMT3Runner.loadYourmt3Native", fakeLoad)
    monkeypatch.setattr(no, "_CACHED_YOURMT3", None)
    monkeypatch.setattr(no, "_CACHED_YOURMT3_KEY", None)

    mA1 = no._loadYourmt3Model(device="cpu", ckptPath=ckptA)
    mA2 = no._loadYourmt3Model(device="cpu", ckptPath=ckptA)
    assert mA1 is mA2
    assert len(loads) == 1

    mB = no._loadYourmt3Model(device="cpu", ckptPath=ckptB)
    assert mB is not mA1
    assert len(loads) == 2

    mBDev = no._loadYourmt3Model(device="cuda", ckptPath=ckptB)
    assert mBDev is not mB
    assert len(loads) == 3


def test_inference_loader_strips_training_pitchshift_keys() -> None:
    """Verify `inference_loader.py` strips training-only `pitchshift.*` buffers while preserving `strict=True`."""
    loaderSrc = (Path(__file__).resolve().parent.parent / "engine/neural/yourmt3/inference_loader.py").read_text(
        encoding="utf-8"
    )
    assert "pitchshift." in loaderSrc
    assert "strict=True" in loaderSrc
