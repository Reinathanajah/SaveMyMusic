from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_CAL_SCALAR_KEYS: dict[str, str] = {
    "s0_temperature": "s0Temperature",
    "s0Temperature": "s0Temperature",
    "s0_bias": "s0Bias",
    "s0Bias": "s0Bias",
}
_ADAPTER_META_KEYS: frozenset[str] = frozenset({
    "arch_meta",
    "adapter_meta",
    "use_down_conv_skip",
    "useDownConvSkip",
})
_LEGACY_UNSUPPORTED_PREFIX = "backbone.upConv1dPixelShuffle."
_MHA_PARAM_NAMES: tuple[str, ...] = ("q_proj_weight", "k_proj_weight", "v_proj_weight")


class LoraMatrixDelta(nn.Module):
    """Training-time low-rank delta `(alpha / rank) * (lora_B @ lora_A)` for raw `nn.Parameter` projections."""

    def __init__(self, rows: int, cols: int, rank: int, alpha: float) -> None:
        super().__init__()
        if rank <= 0 or rows <= 0 or cols <= 0:
            raise ValueError(f"Invalid LoRA dims rows={rows}, cols={cols}, rank={rank}")
        if not math.isfinite(alpha) or alpha < 0.0:
            raise ValueError(f"Invalid LoRA alpha={alpha}")
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.lora_A = nn.Parameter(torch.empty((self.rank, int(cols))))
        self.lora_B = nn.Parameter(torch.zeros((int(rows), self.rank)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, baseWeight: torch.Tensor) -> torch.Tensor:
        scale = self.alpha / float(self.rank)
        delta = scale * (self.lora_B @ self.lora_A)
        return baseWeight + delta.to(dtype=baseWeight.dtype)


class LoraLinear(nn.Module):
    """Training-time LoRA wrapper around a frozen `nn.Linear` preserving exact merge parity."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        if not math.isfinite(alpha) or alpha < 0.0:
            raise ValueError(f"alpha must be finite and >= 0, got {alpha}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.lora_A = nn.Parameter(torch.empty((self.rank, int(base.in_features))))
        self.lora_B = nn.Parameter(torch.zeros((int(base.out_features), self.rank)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        baseOut = self.base(x)
        scale = self.alpha / float(self.rank)
        loraOut = F.linear(F.linear(x, self.lora_A.to(dtype=x.dtype)), self.lora_B.to(dtype=x.dtype))
        return baseOut + scale * loraOut


def inferDownConvSkipSpec(model: Any) -> tuple[int, int, tuple[int, int]]:
    """Derive exact `(inChannels, outChannels, (strideT, strideF))` directly from `backbone.downConv`."""
    bb = getattr(model, "backbone", None)
    downConv = getattr(bb, "downConv", None)
    if downConv is None:
        raise ValueError("Transkun model missing backbone.downConv required for downConvSkip")
    convs = [m for m in downConv if isinstance(m, nn.Conv2d)]
    if not convs:
        raise ValueError("backbone.downConv contains no Conv2d layers")
    sT = 1
    sF = 1
    for conv in convs:
        sT *= int(conv.stride[0])
        sF *= int(conv.stride[1])
    return int(convs[0].in_channels), int(convs[-1].out_channels), (sT, sF)


def _centeredKernelForStride(stride: tuple[int, int]) -> tuple[int, int]:
    return (stride[0] + 1 if stride[0] > 1 else 1, stride[1] + 1 if stride[1] > 1 else 1)


def attachDownConvSkip(
    model: Any,
    device: str | torch.device | None = None,
    bias: bool = True,
    kernelSize: tuple[int, int] | None = None,
) -> nn.Conv2d:
    """Attach zero-initialized centered `Conv2d` residual skip `(9, 5)` (or explicit `kernelSize`) onto `model.backbone`."""
    inCh, outCh, stride = inferDownConvSkipSpec(model)
    kSize = _centeredKernelForStride(stride) if kernelSize is None else (int(kernelSize[0]), int(kernelSize[1]))
    refParam = next(model.parameters(), None)
    tgtDevice = torch.device(device) if device is not None else (refParam.device if refParam is not None else torch.device("cpu"))
    tgtDtype = refParam.dtype if refParam is not None else torch.float32
    skip = nn.Conv2d(inCh, outCh, kernel_size=kSize, stride=stride, bias=bias).to(device=tgtDevice, dtype=tgtDtype)
    nn.init.zeros_(skip.weight)
    if skip.bias is not None:
        nn.init.zeros_(skip.bias)
    model.backbone.downConvSkip = skip
    return skip


def _attachLoraToBlock(block: nn.Module, rank: int, alpha: float) -> None:
    for mhaName in ("mhaBlockF", "mhaBlockT"):
        resBlk = getattr(block, mhaName, None)
        if resBlk is None:
            continue
        mha = resBlk.module
        adapters = nn.ModuleDict()
        for pName in _MHA_PARAM_NAMES:
            param = getattr(mha, pName)
            adapters[pName] = LoraMatrixDelta(int(param.shape[0]), int(param.shape[1]), rank, alpha).to(
                device=param.device, dtype=param.dtype
            )
        mha.loraAdapters = adapters
        mha.out_proj = LoraLinear(mha.out_proj, rank, alpha).to(
            device=mha.out_proj.weight.device, dtype=mha.out_proj.weight.dtype
        )
    for fnnName in ("fnnBlockF", "fnnBlockT"):
        resBlk = getattr(block, fnnName, None)
        if resBlk is None:
            continue
        seq = resBlk.module
        for idx in (0, 3):
            lin = seq[idx]
            if isinstance(lin, nn.Linear):
                seq[idx] = LoraLinear(lin, rank, alpha).to(device=lin.weight.device, dtype=lin.weight.dtype)


def _unfreezeModule(mod: nn.Module | None) -> None:
    if mod is None:
        return
    for p in mod.parameters():
        p.requires_grad = True


def attachTranskunTrainableAdapter(
    model: Any,
    *,
    loraRank: int = 8,
    loraAlpha: float = 16.0,
    loraLayerIndices: tuple[int, ...] = (4, 5),
    trainDownConvSkip: bool = True,
    trainUpConvSkip: bool = True,
    trainScorer: bool = True,
    trainVelocity: bool = True,
) -> dict[str, int]:
    """Freeze base Transkun weights and attach zero-init `downConvSkip` + LoRA on selected encoder layers."""
    if getattr(model, "_smmAdapterAttached", False):
        raise RuntimeError("Transkun trainable adapter is already attached to this model")
    for p in model.parameters():
        p.requires_grad = False
    if trainDownConvSkip:
        attachDownConvSkip(model)
    layers = model.backbone.encoderLayers
    for idx in loraLayerIndices:
        if idx < 0 or idx >= len(layers):
            raise IndexError(f"loraLayerIndex {idx} out of range for {len(layers)} encoder layers")
        _attachLoraToBlock(layers[idx], loraRank, loraAlpha)
    if trainUpConvSkip:
        _unfreezeModule(getattr(model.backbone, "upConv1dSkip", None))
    if trainScorer:
        _unfreezeModule(getattr(model, "scorer", None))
    if trainVelocity:
        _unfreezeModule(getattr(model, "velocityPredictor", None))
    setattr(model, "_smmAdapterAttached", True)
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    frozen = sum(int(p.numel()) for p in model.parameters() if not p.requires_grad)
    return {"trainableParams": trainable, "frozenParams": frozen, "totalParams": trainable + frozen}


def _collectModuleTensors(mod: nn.Module | None, prefix: str, out: dict[str, torch.Tensor]) -> None:
    if mod is None:
        return
    for name, tensor in mod.state_dict().items():
        out[f"{prefix}.{name}"] = tensor.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()


def extractTranskunAdapterStateDict(
    model: Any,
    *,
    s0Temperature: float | None = None,
    s0Bias: float | None = None,
) -> dict[str, torch.Tensor]:
    """Extract compact `fp32` CPU adapter state dict (`downConvSkip`, LoRA pairs, unfrozen heads, calibration)."""
    out: dict[str, torch.Tensor] = {}
    bb = model.backbone
    if getattr(bb, "downConvSkip", None) is not None:
        _collectModuleTensors(bb.downConvSkip, "backbone.downConvSkip", out)
    for modName, mod in model.named_modules():
        if isinstance(mod, LoraLinear):
            out[f"{modName}.lora_A"] = mod.lora_A.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
            out[f"{modName}.lora_B"] = mod.lora_B.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
            out[f"{modName}.lora_alpha"] = torch.tensor(float(mod.alpha), dtype=torch.float32)
        elif isinstance(mod, LoraMatrixDelta) and ".loraAdapters." in modName:
            basePrefix = modName.replace(".loraAdapters.", ".")
            out[f"{basePrefix}.lora_A"] = mod.lora_A.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
            out[f"{basePrefix}.lora_B"] = mod.lora_B.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
            out[f"{basePrefix}.lora_alpha"] = torch.tensor(float(mod.alpha), dtype=torch.float32)
    for prefix, mod in (
        ("backbone.upConv1dSkip", getattr(bb, "upConv1dSkip", None)),
        ("scorer", getattr(model, "scorer", None)),
        ("velocityPredictor", getattr(model, "velocityPredictor", None)),
    ):
        if mod is not None and any(p.requires_grad for p in mod.parameters()):
            _collectModuleTensors(mod, prefix, out)
    if s0Temperature is not None:
        out["s0_temperature"] = torch.tensor(float(s0Temperature), dtype=torch.float32)
    if s0Bias is not None:
        out["s0_bias"] = torch.tensor(float(s0Bias), dtype=torch.float32)
    if not out:
        raise ValueError("Extracted Transkun adapter state dict is empty")
    return out


def _loadAdapterPayload(adapterPath: Path, device: str) -> dict[str, Any]:
    if adapterPath.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file
        payload = load_file(str(adapterPath), device=str(device))
    else:
        raw = torch.load(str(adapterPath), map_location=device, weights_only=True)
        if isinstance(raw, dict) and isinstance(raw.get("best_state_dict"), dict):
            payload = raw["best_state_dict"]
        elif isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict):
            payload = raw["state_dict"]
        else:
            payload = raw
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Transkun adapter at {adapterPath} must be a non-empty tensor dict")
    return payload


def _resolveLoraKeys(pref: str, payload: dict[str, Any]) -> tuple[str, str, str]:
    return (
        f"{pref}.lora_A.weight" if f"{pref}.lora_A.weight" in payload else f"{pref}.lora_A",
        f"{pref}.lora_B.weight" if f"{pref}.lora_B.weight" in payload else f"{pref}.lora_B",
        f"{pref}.lora_alpha",
    )


def _extractLoraAlpha(val: Any, pref: str) -> float:
    alpha = float(val.item()) if isinstance(val, torch.Tensor) else float(val)
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"Invalid LoRA alpha {alpha} for '{pref}'")
    return alpha


def _validateLoraMatrices(pref: str, matA: Any, matB: Any, adapterPath: Path) -> int:
    if matA.ndim != 2 or matB.ndim != 2 or int(matA.shape[0]) <= 0 or int(matB.shape[1]) != int(matA.shape[0]):
        raise ValueError(f"Invalid LoRA matrix shapes for '{pref}': A={tuple(matA.shape)}, B={tuple(matB.shape)}")
    if not (bool(torch.isfinite(matA).all()) and bool(torch.isfinite(matB).all())):
        raise ValueError(f"Non-finite LoRA tensor for '{pref}' in {adapterPath}")
    return int(matA.shape[0])


def _mergeOneLoraPair(pref: str, payload: dict[str, Any], modelState: dict[str, Any], adapterPath: Path) -> tuple[set[str], str]:
    kA, kB, kAlpha = _resolveLoraKeys(pref, payload)
    if kA not in payload or kB not in payload:
        raise ValueError(f"Incomplete LoRA pair for '{pref}' in {adapterPath}")
    targetKey = pref if pref in modelState else f"{pref}.weight"
    if targetKey not in modelState:
        raise KeyError(f"LoRA target '{targetKey}' not found in Transkun model")
    tgt = modelState[targetKey]
    matA = payload[kA].to(device=tgt.device, dtype=tgt.dtype)
    matB = payload[kB].to(device=tgt.device, dtype=tgt.dtype)
    rank = _validateLoraMatrices(pref, matA, matB, adapterPath)
    alpha = _extractLoraAlpha(payload[kAlpha], pref) if kAlpha in payload else float(rank)
    delta = (alpha / float(rank)) * (matB @ matA)
    if tgt.ndim > 2 and tuple(delta.shape) == (int(tgt.shape[0]), int(tgt[0].numel())):
        delta = delta.reshape(tgt.shape)
    if tuple(delta.shape) != tuple(tgt.shape) or not bool(torch.isfinite(delta).all()):
        raise ValueError(f"LoRA shape/finiteness mismatch for '{targetKey}': delta={tuple(delta.shape)} vs {tuple(tgt.shape)}")
    tgt.add_(delta)
    return {kA, kB, kAlpha}, targetKey


def _applyCalScalarKey(model: Any, key: str, tensor: Any, adapterPath: Path) -> bool:
    calAttr = _CAL_SCALAR_KEYS.get(key)
    if calAttr is None:
        return False
    val = float(tensor.item()) if isinstance(tensor, torch.Tensor) else float(tensor)
    if not math.isfinite(val) or (calAttr == "s0Temperature" and val <= 0.0):
        raise ValueError(f"Invalid Transkun calibration '{key}'={val} in {adapterPath}")
    setattr(model, calAttr, val)
    return True


def _configureDownConvSkip(model: Any, payload: dict[str, Any], device: str, adapterPath: Path) -> None:
    if any(str(k).startswith(_LEGACY_UNSUPPORTED_PREFIX) for k in payload):
        raise ValueError(f"Legacy broken upConv1dPixelShuffle adapter is unsupported ({adapterPath}); use backbone.downConvSkip")
    hasWeight = "backbone.downConvSkip.weight" in payload
    hasBias = "backbone.downConvSkip.bias" in payload
    if not (hasWeight or hasBias):
        return
    if not hasWeight:
        raise ValueError(f"backbone.downConvSkip.bias present without weight in {adapterPath}")
    inCh, outCh, stride = inferDownConvSkipSpec(model)
    centeredK = _centeredKernelForStride(stride)
    w = payload["backbone.downConvSkip.weight"]
    legacyShape = (outCh, inCh, stride[0], stride[1])
    centeredShape = (outCh, inCh, centeredK[0], centeredK[1])
    if not isinstance(w, torch.Tensor) or tuple(w.shape) not in (legacyShape, centeredShape):
        raise ValueError(
            f"backbone.downConvSkip.weight shape {tuple(w.shape) if isinstance(w, torch.Tensor) else type(w)} "
            f"!= expected {legacyShape} or centered {centeredShape}"
        )
    wKernel = (int(w.shape[2]), int(w.shape[3]))
    curSkip = getattr(model.backbone, "downConvSkip", None)
    if curSkip is None or tuple(curSkip.kernel_size) != wKernel:
        attachDownConvSkip(model, device=device, bias=hasBias, kernelSize=wKernel)


def _copyDirectAdapterTensor(k: str, tensor: Any, modelState: dict[str, Any], loraTargets: set[str], adapterPath: Path) -> None:
    if k in loraTargets:
        raise ValueError(f"Conflicting LoRA and direct weight override for '{k}' in {adapterPath}")
    if k not in modelState:
        raise KeyError(f"Unknown Transkun adapter key '{k}' in {adapterPath}")
    if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != tuple(modelState[k].shape):
        raise ValueError(f"Adapter tensor shape mismatch for '{k}' in {adapterPath}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"Non-finite adapter tensor for '{k}' in {adapterPath}")
    modelState[k].copy_(tensor.to(device=modelState[k].device, dtype=modelState[k].dtype))


def applyTranskunAdapter(model: Any, adapterPath: Path, device: str, payload: dict[str, Any] | None = None) -> None:
    """Fail-loud Transkun adapter loader supporting `backbone.downConvSkip`, LoRA (Linear/Parameter), direct deltas & calibration."""
    data = _loadAdapterPayload(adapterPath, device) if payload is None else payload
    _configureDownConvSkip(model, data, device, adapterPath)
    modelState = model.state_dict()
    sfxList = (".lora_A.weight", ".lora_B.weight", ".lora_A", ".lora_B")
    loraPrefixes = {k[: -len(sfx)] for k in data for sfx in sfxList if k.endswith(sfx)}
    consumed: set[str] = set(_ADAPTER_META_KEYS)
    loraTargets: set[str] = set()
    with torch.no_grad():
        for pref in sorted(loraPrefixes):
            keysUsed, targetKey = _mergeOneLoraPair(pref, data, modelState, adapterPath)
            consumed.update(keysUsed)
            loraTargets.add(targetKey)
        for k, tensor in data.items():
            if k not in consumed and not _applyCalScalarKey(model, k, tensor, adapterPath):
                _copyDirectAdapterTensor(k, tensor, modelState, loraTargets, adapterPath)
