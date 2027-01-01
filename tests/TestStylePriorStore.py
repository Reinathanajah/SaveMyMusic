"""Unit tests for zero-compile immutable Style Prior bundle loader and validator."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.style.StylePriorStore import (
    MEDIUM_VOCAB,
    METER_VOCAB,
    STYLE_PRIOR_FEATURE_VERSION,
    STYLE_PRIOR_SCHEMA_VERSION,
    TPC_NUM_CLASSES,
    loadStylePriorBundle,
    resolveManifestPath,
    saveStylePriorBundle,
)


def _makeSyntheticBundleParts(
    dModel: int = 32,
    numLayers: int = 1,
    numHeads: int = 4,
    dFf: int = 64,
    embedDim: int = 16,
    inputDim: int = 40,
    kProtos: int = 2,
    holdoutLeaks: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    rng = np.random.default_rng(7)
    tensors: dict[str, np.ndarray] = {
        "in_proj.weight": rng.normal(0.0, 0.1, (dModel, inputDim)).astype(np.float32),
        "in_proj.bias": np.zeros((dModel,), dtype=np.float32),
        "medium_emb.weight": rng.normal(0.0, 0.1, (len(MEDIUM_VOCAB), dModel)).astype(np.float32),
        "final_norm.weight": np.ones((dModel,), dtype=np.float32),
        "embed_proj.weight": rng.normal(0.0, 0.1, (embedDim, dModel)).astype(np.float32),
        "embed_proj.bias": np.zeros((embedDim,), dtype=np.float32),
        "proto.means": rng.normal(0.0, 0.2, (kProtos, embedDim)).astype(np.float32),
        "proto.precisions": np.repeat(np.eye(embedDim, dtype=np.float32)[None, :, :], kProtos, axis=0),
        "ood.pca_mean": np.zeros((embedDim,), dtype=np.float32),
        "ood.pca_basis": np.eye(4, embedDim, dtype=np.float32),
        "ood.pca_residual_var": np.array([0.25], dtype=np.float32),
        "head_spelling.weight": rng.normal(0.0, 0.1, (TPC_NUM_CLASSES, dModel)).astype(np.float32),
        "head_spelling.bias": np.zeros((TPC_NUM_CLASSES,), dtype=np.float32),
        "head_cadenza.weight": rng.normal(0.0, 0.1, (1, dModel)).astype(np.float32),
        "head_cadenza.bias": np.zeros((1,), dtype=np.float32),
        "head_meter.weight": rng.normal(0.0, 0.1, (len(METER_VOCAB), dModel)).astype(np.float32),
        "head_meter.bias": np.zeros((len(METER_VOCAB),), dtype=np.float32),
        "head_pulse_octave.weight": rng.normal(0.0, 0.1, (3, dModel)).astype(np.float32),
        "head_pulse_octave.bias": np.zeros((3,), dtype=np.float32),
        "proto.tpc_log_probs": np.full((kProtos, TPC_NUM_CLASSES), -np.log(TPC_NUM_CLASSES), dtype=np.float32),
        "neutral.tpc_log_probs": np.full((TPC_NUM_CLASSES,), -np.log(TPC_NUM_CLASSES), dtype=np.float32),
        "proto.meter_log_probs": np.full((kProtos, len(METER_VOCAB)), -np.log(len(METER_VOCAB)), dtype=np.float32),
        "neutral.meter_log_probs": np.full((len(METER_VOCAB),), -np.log(len(METER_VOCAB)), dtype=np.float32),
    }
    for li in range(numLayers):
        p = f"layers.{li}"
        tensors[f"{p}.norm1.weight"] = np.ones((dModel,), dtype=np.float32)
        tensors[f"{p}.qkv.weight"] = rng.normal(0.0, 0.1, (3 * dModel, dModel)).astype(np.float32)
        tensors[f"{p}.qkv.bias"] = np.zeros((3 * dModel,), dtype=np.float32)
        tensors[f"{p}.out_proj.weight"] = rng.normal(0.0, 0.1, (dModel, dModel)).astype(np.float32)
        tensors[f"{p}.out_proj.bias"] = np.zeros((dModel,), dtype=np.float32)
        tensors[f"{p}.norm2.weight"] = np.ones((dModel,), dtype=np.float32)
        tensors[f"{p}.ffn_gate.weight"] = rng.normal(0.0, 0.1, (dFf, dModel)).astype(np.float32)
        tensors[f"{p}.ffn_up.weight"] = rng.normal(0.0, 0.1, (dFf, dModel)).astype(np.float32)
        tensors[f"{p}.ffn_down.weight"] = rng.normal(0.0, 0.1, (dModel, dFf)).astype(np.float32)
    manifest: dict[str, object] = {
        "schemaVersion": STYLE_PRIOR_SCHEMA_VERSION,
        "featureVersion": STYLE_PRIOR_FEATURE_VERSION,
        "inputDim": inputDim,
        "dModel": dModel,
        "numLayers": numLayers,
        "numHeads": numHeads,
        "dFf": dFf,
        "embedDim": embedDim,
        "windowBars": 8,
        "holdoutLeaks": holdoutLeaks,
        "prototypes": [
            {
                "prototypeId": f"proto_{k}",
                "composer": f"comp_{k}",
                "era": "romantic",
                "school": "european",
                "medium": "solo_piano",
                "priorWeight": 0.5,
                "movementCount": 30,
                "noteEventCount": 300000,
            }
            for k in range(kProtos)
        ],
    }
    return tensors, manifest


def test_roundtrip_save_load_and_sha256_verify(tmp_path: Path) -> None:
    tensors, manifest = _makeSyntheticBundleParts()
    wPath, mPath = saveStylePriorBundle(tmp_path / "style_v1.safetensors", tensors, manifest)
    assert wPath.is_file()
    assert mPath == resolveManifestPath(wPath) and mPath.is_file()

    bundle = loadStylePriorBundle(wPath)
    assert bundle.manifest.dModel == 32
    assert bundle.manifest.holdoutLeaks == 0
    assert len(bundle.manifest.prototypes) == 2
    assert np.allclose(bundle.tensors["in_proj.weight"], tensors["in_proj.weight"])


def test_tampered_weights_fail_loud_sha256(tmp_path: Path) -> None:
    tensors, manifest = _makeSyntheticBundleParts()
    wPath, _ = saveStylePriorBundle(tmp_path / "tamper.safetensors", tensors, manifest)
    raw = bytearray(wPath.read_bytes())
    raw[-1] ^= 0xFF
    wPath.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        loadStylePriorBundle(wPath)


def test_missing_manifest_or_weights_fail_loud(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="weights not found"):
        loadStylePriorBundle(tmp_path / "nonexistent.safetensors")
    tensors, manifest = _makeSyntheticBundleParts()
    wPath, mPath = saveStylePriorBundle(tmp_path / "missing_manifest.safetensors", tensors, manifest)
    mPath.unlink()
    with pytest.raises(FileNotFoundError, match="manifest not found"):
        loadStylePriorBundle(wPath)


def test_nonzero_holdout_leaks_and_nan_tensors_refused(tmp_path: Path) -> None:
    tensors, manifest = _makeSyntheticBundleParts(holdoutLeaks=1)
    with pytest.raises(ValueError, match="holdoutLeaks"):
        saveStylePriorBundle(tmp_path / "leaked.safetensors", tensors, manifest)

    tensorsBad, manifestOk = _makeSyntheticBundleParts(holdoutLeaks=0)
    tensorsBad["proto.means"][0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        saveStylePriorBundle(tmp_path / "nan.safetensors", tensorsBad, manifestOk)
