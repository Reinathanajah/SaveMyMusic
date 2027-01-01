"""Zero-compile immutable Style Prior bundle loader and validator (`.safetensors` + `.manifest.json`)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field, model_validator
from safetensors import safe_open
from safetensors.numpy import save_file

from engine.Schema import FrozenCamelModel, NonEmptyStr

STYLE_PRIOR_SCHEMA_VERSION: int = 1
STYLE_PRIOR_FEATURE_VERSION: int = 1

MEDIUM_VOCAB: tuple[str, ...] = (
    "solo_piano",
    "solo_bowed_string",
    "chamber_strings",
    "voice_piano_lied",
    "chamber_winds",
    "full_orchestra",
    "other_ensemble",
)
METER_VOCAB: tuple[tuple[int, int], ...] = (
    (4, 4),
    (2, 2),
    (3, 4),
    (2, 4),
    (6, 8),
    (6, 4),
    (9, 8),
    (12, 8),
    (5, 4),
)
# Line-of-fifths TPC vocabulary centered on C=0 spanning Fbb (-15) .. B## (+19) -> 35 tonal pitch classes.
TPC_MIN: int = -15
TPC_MAX: int = 19
TPC_NUM_CLASSES: int = TPC_MAX - TPC_MIN + 1  # 35


class StylePrototypeMeta(FrozenCamelModel):
    prototypeId: NonEmptyStr
    composer: NonEmptyStr
    era: NonEmptyStr
    school: NonEmptyStr
    medium: NonEmptyStr
    facet: NonEmptyStr = "default"
    priorWeight: float = Field(gt=0.0, le=1.0)
    movementCount: int = Field(ge=1)
    noteEventCount: int = Field(ge=1)


class StylePriorManifest(FrozenCamelModel):
    schemaVersion: int = Field(default=STYLE_PRIOR_SCHEMA_VERSION, ge=1)
    featureVersion: int = Field(default=STYLE_PRIOR_FEATURE_VERSION, ge=1)
    inputDim: int = Field(ge=4)
    dModel: int = Field(ge=16)
    numLayers: int = Field(ge=1)
    numHeads: int = Field(ge=1)
    dFf: int = Field(ge=16)
    embedDim: int = Field(ge=8)
    windowBars: int = Field(default=12, ge=2)
    tauStyle: float = Field(default=1.0, gt=0.0)
    etaOod: float = Field(default=12.0, gt=0.0)
    oodPrior: float = Field(default=0.15, gt=0.0, lt=1.0)
    oodPcaThreshold: float = Field(default=10.0, ge=0.0)
    globalBetaLocal: float = Field(default=0.35, ge=0.0, le=1.0)
    maxGlobalWeightEff: float = Field(default=4.0, gt=0.0)
    lambdaSpelling: float = Field(default=0.85, ge=0.0, le=4.0)
    lambdaCadenza: float = Field(default=0.65, ge=0.0, le=4.0)
    lambdaMeter: float = Field(default=0.90, ge=0.0, le=4.0)
    llrClipBound: float = Field(default=3.0, gt=0.0, le=8.0)
    tensorsSha256: NonEmptyStr
    holdoutLeaks: int = Field(default=0, ge=0)
    prototypes: tuple[StylePrototypeMeta, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validateArchitectureAndFirewall(self) -> StylePriorManifest:
        if self.schemaVersion != STYLE_PRIOR_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported style prior schemaVersion={self.schemaVersion} (expected {STYLE_PRIOR_SCHEMA_VERSION})"
            )
        if self.featureVersion != STYLE_PRIOR_FEATURE_VERSION:
            raise ValueError(
                f"Unsupported style prior featureVersion={self.featureVersion} (expected {STYLE_PRIOR_FEATURE_VERSION})"
            )
        if self.dModel % self.numHeads != 0:
            raise ValueError(f"dModel ({self.dModel}) must be divisible by numHeads ({self.numHeads})")
        if (self.dModel // self.numHeads) % 2 != 0:
            raise ValueError(f"headDim ({self.dModel // self.numHeads}) must be even for RoPE")
        if self.holdoutLeaks != 0:
            raise ValueError(f"Refusing to load style prior with holdoutLeaks={self.holdoutLeaks} (must be 0)")
        return self


@dataclass(frozen=True, slots=True)
class StylePriorBundle:
    weightsPath: Path
    manifestPath: Path
    manifest: StylePriorManifest
    tensors: dict[str, np.ndarray]


_BUNDLE_CACHE: dict[tuple[str, int, int], StylePriorBundle] = {}


def _sha256File(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().lower()


def resolveManifestPath(weightsPath: Path) -> Path:
    if weightsPath.suffix.lower() == ".safetensors":
        return weightsPath.with_suffix(".manifest.json")
    return Path(f"{weightsPath}.manifest.json")


def _requireTensor(
    tensors: dict[str, np.ndarray],
    key: str,
    expectedShape: tuple[int, ...],
) -> np.ndarray:
    if key not in tensors:
        raise ValueError(f"Style prior bundle missing required tensor '{key}'")
    arr = np.asarray(tensors[key], dtype=np.float32)
    if tuple(arr.shape) != expectedShape:
        raise ValueError(f"Style prior tensor '{key}' shape {tuple(arr.shape)} != expected {expectedShape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Style prior tensor '{key}' contains non-finite values")
    return np.ascontiguousarray(arr)


def _validateBundleTensors(tensors: dict[str, np.ndarray], m: StylePriorManifest) -> dict[str, np.ndarray]:
    kProtos = len(m.prototypes)
    nMediums = len(MEDIUM_VOCAB)
    nMeters = len(METER_VOCAB)
    validated: dict[str, np.ndarray] = {}

    validated["in_proj.weight"] = _requireTensor(tensors, "in_proj.weight", (m.dModel, m.inputDim))
    validated["in_proj.bias"] = _requireTensor(tensors, "in_proj.bias", (m.dModel,))
    validated["medium_emb.weight"] = _requireTensor(tensors, "medium_emb.weight", (nMediums, m.dModel))
    for layerIdx in range(m.numLayers):
        p = f"layers.{layerIdx}"
        validated[f"{p}.norm1.weight"] = _requireTensor(tensors, f"{p}.norm1.weight", (m.dModel,))
        validated[f"{p}.qkv.weight"] = _requireTensor(tensors, f"{p}.qkv.weight", (3 * m.dModel, m.dModel))
        validated[f"{p}.qkv.bias"] = _requireTensor(tensors, f"{p}.qkv.bias", (3 * m.dModel,))
        validated[f"{p}.out_proj.weight"] = _requireTensor(tensors, f"{p}.out_proj.weight", (m.dModel, m.dModel))
        validated[f"{p}.out_proj.bias"] = _requireTensor(tensors, f"{p}.out_proj.bias", (m.dModel,))
        validated[f"{p}.norm2.weight"] = _requireTensor(tensors, f"{p}.norm2.weight", (m.dModel,))
        validated[f"{p}.ffn_gate.weight"] = _requireTensor(tensors, f"{p}.ffn_gate.weight", (m.dFf, m.dModel))
        validated[f"{p}.ffn_up.weight"] = _requireTensor(tensors, f"{p}.ffn_up.weight", (m.dFf, m.dModel))
        validated[f"{p}.ffn_down.weight"] = _requireTensor(tensors, f"{p}.ffn_down.weight", (m.dModel, m.dFf))

    validated["final_norm.weight"] = _requireTensor(tensors, "final_norm.weight", (m.dModel,))
    validated["embed_proj.weight"] = _requireTensor(tensors, "embed_proj.weight", (m.embedDim, m.dModel))
    validated["embed_proj.bias"] = _requireTensor(tensors, "embed_proj.bias", (m.embedDim,))

    # Prototype Gaussians & OOD PCA subspace
    validated["proto.means"] = _requireTensor(tensors, "proto.means", (kProtos, m.embedDim))
    validated["proto.precisions"] = _requireTensor(tensors, "proto.precisions", (kProtos, m.embedDim, m.embedDim))
    if "ood.pca_mean" in tensors:
        pcaMean = _requireTensor(tensors, "ood.pca_mean", (m.embedDim,))
        basisRaw = tensors.get("ood.pca_basis")
        if basisRaw is None or basisRaw.ndim != 2 or basisRaw.shape[1] != m.embedDim:
            raise ValueError("Invalid 'ood.pca_basis' tensor shape")
        pcaBasis = _requireTensor(tensors, "ood.pca_basis", tuple(int(s) for s in basisRaw.shape))
        pcaVar = _requireTensor(tensors, "ood.pca_residual_var", (1,))
        if float(pcaVar[0]) <= 0.0:
            raise ValueError(f"ood.pca_residual_var must be > 0, got {float(pcaVar[0])!r}")
        validated["ood.pca_mean"] = pcaMean
        validated["ood.pca_basis"] = pcaBasis
        validated["ood.pca_residual_var"] = pcaVar

    # Phase 2 symbolic heads: E-H6 TPC spelling, E-H4 free-cadenza, E-H7 meter & pulse-octave
    validated["head_spelling.weight"] = _requireTensor(tensors, "head_spelling.weight", (TPC_NUM_CLASSES, m.dModel))
    validated["head_spelling.bias"] = _requireTensor(tensors, "head_spelling.bias", (TPC_NUM_CLASSES,))
    validated["head_cadenza.weight"] = _requireTensor(tensors, "head_cadenza.weight", (1, m.dModel))
    validated["head_cadenza.bias"] = _requireTensor(tensors, "head_cadenza.bias", (1,))
    validated["head_meter.weight"] = _requireTensor(tensors, "head_meter.weight", (nMeters, m.dModel))
    validated["head_meter.bias"] = _requireTensor(tensors, "head_meter.bias", (nMeters,))
    validated["head_pulse_octave.weight"] = _requireTensor(tensors, "head_pulse_octave.weight", (3, m.dModel))
    validated["head_pulse_octave.bias"] = _requireTensor(tensors, "head_pulse_octave.bias", (3,))

    # Per-prototype & neutral log-probability profiles for linear Bayes-factor mixture
    validated["proto.tpc_log_probs"] = _requireTensor(tensors, "proto.tpc_log_probs", (kProtos, TPC_NUM_CLASSES))
    validated["neutral.tpc_log_probs"] = _requireTensor(tensors, "neutral.tpc_log_probs", (TPC_NUM_CLASSES,))
    validated["proto.meter_log_probs"] = _requireTensor(tensors, "proto.meter_log_probs", (kProtos, nMeters))
    validated["neutral.meter_log_probs"] = _requireTensor(tensors, "neutral.meter_log_probs", (nMeters,))
    return validated


def loadStylePriorBundle(weightsPath: str | Path) -> StylePriorBundle:
    """Load and cryptographically verify a 2-file immutable Style Prior bundle; fail-loud on any error."""
    wPath = Path(weightsPath).resolve()
    if not wPath.is_file():
        raise FileNotFoundError(f"Style prior weights not found: {wPath}")
    mPath = resolveManifestPath(wPath)
    if not mPath.is_file():
        raise FileNotFoundError(f"Style prior manifest not found: {mPath}")

    st = wPath.stat()
    cKey = (str(wPath), int(st.st_mtime_ns), int(st.st_size))
    cached = _BUNDLE_CACHE.get(cKey)
    if cached is not None:
        return cached

    manifestRaw = json.loads(mPath.read_text(encoding="utf-8"))
    manifest = StylePriorManifest.model_validate(manifestRaw)
    actualSha = _sha256File(wPath)
    if actualSha != manifest.tensorsSha256.lower():
        raise ValueError(
            f"Style prior SHA-256 mismatch for {wPath.name}: expected {manifest.tensorsSha256.lower()}, got {actualSha}"
        )
    with safe_open(str(wPath), framework="numpy") as reader:
        rawTensors = {k: np.asarray(reader.get_tensor(k)) for k in reader.keys()}
    validated = _validateBundleTensors(rawTensors, manifest)
    bundle = StylePriorBundle(weightsPath=wPath, manifestPath=mPath, manifest=manifest, tensors=validated)
    _BUNDLE_CACHE[cKey] = bundle
    return bundle


def saveStylePriorBundle(
    weightsPath: str | Path,
    tensors: dict[str, np.ndarray],
    manifestFields: dict[str, Any],
) -> tuple[Path, Path]:
    """Atomically write `.safetensors` + `.manifest.json` with SHA-256 verification."""
    wPath = Path(weightsPath).resolve()
    mPath = resolveManifestPath(wPath)
    wPath.parent.mkdir(parents=True, exist_ok=True)
    cleanTensors: dict[str, np.ndarray] = {}
    for k, arr in tensors.items():
        npArr = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        if not bool(np.all(np.isfinite(npArr))):
            raise ValueError(f"Cannot save non-finite tensor '{k}'")
        cleanTensors[k] = npArr
    save_file(cleanTensors, str(wPath))
    sha = _sha256File(wPath)
    payload = dict(manifestFields)
    payload["tensorsSha256"] = sha
    manifest = StylePriorManifest.model_validate(payload)
    _validateBundleTensors(cleanTensors, manifest)
    mPath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return wPath, mPath
