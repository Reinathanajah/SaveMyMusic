"""Pure-LoRA training & channel-sliced loss helpers for vendored YourMT3+ (`mc13_full_plus_256`)."""
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.coupled.YourMT3LogitController import CodecTokenLayout
from engine.spectral.TranskunAdapter import LoraLinear

DEFAULT_YOURMT3_CKPT_REL = Path(
    "data/models/yourmt3/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2/model.ckpt"
)
SOLO_CELLO_GM_PROGRAM: int = 42
SOLO_CELLO_CHANNEL: int = 5
SOLO_CELLO_TRAIN_CHANNELS: tuple[int, ...] = (0, 4, 5, 7, 8, 11, 12)
_PAD_IGNORE_INDEX: int = -100


def _isTargetAttentionLinear(moduleName: str) -> bool:
    if moduleName == "pre_decoder.0.linear":
        return True
    if moduleName.startswith("encoder.blocks."):
        return (
            ".spectral_cross_attention." in moduleName
            or (".local_transformer." in moduleName and ".attention." in moduleName)
            or (".temporal_transformer." in moduleName and ".attention." in moduleName)
        )
    if moduleName.startswith("decoder.decoder.block."):
        return ".SelfAttention." in moduleName or ".EncDecAttention." in moduleName
    return False


def discoverYourmt3LoraTargetNames(model: nn.Module) -> list[str]:
    """Dynamically locate all Encoder/Decoder Attention + `pre_decoder.0.linear` `nn.Linear` targets."""
    targets = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and _isTargetAttentionLinear(name)
    ]
    if not targets:
        raise ValueError("No eligible YourMT3+ Attention nn.Linear targets discovered for LoRA attachment")
    return targets


def _replaceSubmoduleByPath(root: nn.Module, dottedPath: str, replacement: nn.Module) -> None:
    if "." not in dottedPath:
        setattr(root, dottedPath, replacement)
        return
    parentPath, leafName = dottedPath.rsplit(".", 1)
    parentMod = root.get_submodule(parentPath)
    setattr(parentMod, leafName, replacement)


def attachYourmt3TrainableLora(
    model: Any,
    *,
    loraRank: int = 8,
    loraAlpha: float = 16.0,
) -> dict[str, int]:
    """Freeze all base YourMT3+ weights and inject zero-init `LoraLinear` on Attention + `pre_decoder`."""
    if getattr(model, "_smmYourmt3LoraAttached", False):
        raise RuntimeError("YourMT3+ trainable LoRA is already attached to this model")
    for p in model.parameters():
        p.requires_grad = False

    targets = discoverYourmt3LoraTargetNames(model)
    for dottedName in targets:
        baseLinear = model.get_submodule(dottedName)
        if not isinstance(baseLinear, nn.Linear):
            raise TypeError(f"Expected nn.Linear at '{dottedName}', got {type(baseLinear).__name__}")
        wrapped = LoraLinear(baseLinear, rank=loraRank, alpha=loraAlpha).to(
            device=baseLinear.weight.device,
            dtype=baseLinear.weight.dtype,
        )
        _replaceSubmoduleByPath(model, dottedName, wrapped)

    setattr(model, "_smmYourmt3LoraAttached", True)
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    frozen = sum(int(p.numel()) for p in model.parameters() if not p.requires_grad)
    return {
        "targetLayers": len(targets),
        "trainableParams": trainable,
        "frozenParams": frozen,
        "totalParams": trainable + frozen,
    }


def setYourmt3AdapterTrainModes(model: nn.Module) -> None:
    """Keep base model in `.eval()` (defeats `@torch.compile` & freezes `pre_encoder` BN); train ONLY `LoraLinear`."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, LoraLinear):
            mod.train()


def extractYourmt3AdapterStateDict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract strict `inference_loader._apply_adapter_weights`-compatible CPU fp32 LoRA tensors."""
    out: dict[str, torch.Tensor] = {}
    for modName, mod in model.named_modules():
        if not isinstance(mod, LoraLinear):
            continue
        aTensor = mod.lora_A.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
        bTensor = mod.lora_B.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
        if not bool(torch.isfinite(aTensor).all().item()) or not bool(torch.isfinite(bTensor).all().item()):
            raise ValueError(f"Non-finite LoRA weights detected in '{modName}'")
        out[f"{modName}.lora_A"] = aTensor
        out[f"{modName}.lora_B"] = bTensor
        out[f"{modName}.lora_alpha"] = torch.tensor(float(mod.alpha), dtype=torch.float32)
    if not out:
        raise ValueError("No LoraLinear modules found when extracting YourMT3+ adapter state dict")
    return out


def restoreYourmt3AdapterStateDict(model: nn.Module, payload: dict[str, torch.Tensor]) -> int:
    """Restore saved LoRA tensors onto an already-attached YourMT3+ training model (fail-loud)."""
    restored = 0
    for modName, mod in model.named_modules():
        if not isinstance(mod, LoraLinear):
            continue
        aKey = f"{modName}.lora_A"
        bKey = f"{modName}.lora_B"
        alphaKey = f"{modName}.lora_alpha"
        if aKey not in payload or bKey not in payload:
            raise KeyError(f"Missing LoRA keys for '{modName}' in adapter payload")
        aVal = payload[aKey]
        bVal = payload[bKey]
        if tuple(aVal.shape) != tuple(mod.lora_A.shape) or tuple(bVal.shape) != tuple(mod.lora_B.shape):
            raise ValueError(
                f"LoRA shape mismatch for '{modName}': "
                f"got A={tuple(aVal.shape)}, B={tuple(bVal.shape)} vs "
                f"expected A={tuple(mod.lora_A.shape)}, B={tuple(mod.lora_B.shape)}"
            )
        if not bool(torch.isfinite(aVal).all().item()) or not bool(torch.isfinite(bVal).all().item()):
            raise ValueError(f"Non-finite LoRA tensor in payload for '{modName}'")
        with torch.no_grad():
            mod.lora_A.copy_(aVal.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.copy_(bVal.to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
        if alphaKey in payload:
            alphaScalar = float(payload[alphaKey].item())
            if not math.isfinite(alphaScalar) or alphaScalar < 0.0:
                raise ValueError(f"Invalid alpha={alphaScalar} for '{modName}'")
            mod.alpha = alphaScalar
        restored += 1
    if restored == 0:
        raise ValueError("No LoraLinear modules found on model when restoring YourMT3+ adapter")
    return restored


def _trimTargetTokens(targetTokens: torch.LongTensor, padId: int) -> torch.LongTensor:
    nonPadCols = (targetTokens != padId).any(dim=(0, 1))
    nz = torch.nonzero(nonPadCols, as_tuple=False)
    if nz.numel() == 0:
        raise ValueError("Target token batch contains 100% PAD tokens")
    trimLen = int(nz[-1].item()) + 1
    return targetTokens[:, :, :trimLen].contiguous()


def forwardYourmt3ChannelSlicedLogits(
    model: Any,
    xBatch: torch.FloatTensor,
    targetTokens: torch.LongTensor,
    activeChannels: Sequence[int],
    *,
    useBf16: bool = False,
) -> tuple[torch.FloatTensor, torch.LongTensor]:
    """Run teacher-forced YourMT3+ forward on `activeChannels` with exact `ymt3.py` tied-scaling parity."""
    if xBatch.ndim != 3:
        raise ValueError(f"Expected xBatch shape (B, 1, T), got {tuple(xBatch.shape)}")
    if targetTokens.ndim != 3:
        raise ValueError(f"Expected targetTokens shape (B, C_act, L), got {tuple(targetTokens.shape)}")
    chList = [int(c) for c in activeChannels]
    if len(chList) != int(targetTokens.shape[1]) or not chList:
        raise ValueError(f"activeChannels len ({len(chList)}) must match targetTokens dim 1 ({int(targetTokens.shape[1])})")

    layout = CodecTokenLayout.fromTaskManager(model.task_manager)
    trimmedLabels = _trimTargetTokens(targetTokens, layout.padId)
    ampDevice = "cuda" if xBatch.device.type == "cuda" else "cpu"

    with torch.no_grad():
        specFeat = model.pre_encoder(model.spectrogram(xBatch))
    if not bool(torch.isfinite(specFeat).all().item()):
        raise RuntimeError("Non-finite spectrogram/pre_encoder features encountered")

    with torch.amp.autocast(device_type=ampDevice, dtype=torch.bfloat16, enabled=bool(useBf16)):
        encRaw = model.encoder(inputs_embeds=specFeat)["last_hidden_state"]
        encHs = model.project_enc_raw(encRaw, active_channels=chList)
        decInputIds = model.shift_right_fn(trimmedLabels)
        decInputsEmbeds = model.embed_tokens(decInputIds)
        decHs, _ = model.decoder(
            inputs_embeds=decInputsEmbeds,
            encoder_hidden_states=encHs,
            return_dict=False,
        )
        if bool(model.model_cfg.get("tie_word_embeddings", True)):
            dModel = int(model.model_cfg["decoder"][model.decoder_type]["d_model"])
            decHs = decHs * (float(dModel) ** -0.5)
        logits = model.lm_head(decHs)
    return logits, trimmedLabels


def computeYourmt3ChannelSlicedLoss(
    model: Any,
    xBatch: torch.FloatTensor,
    targetTokens: torch.LongTensor,
    activeChannels: Sequence[int],
    *,
    primaryChannelId: int = SOLO_CELLO_CHANNEL,
    useBf16: bool = False,
    distractorWeight: float = 0.15,
    tieOffWeight: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted fp32 CE loss on primary cello channel + distractor suppression channels."""
    chList = [int(c) for c in activeChannels]
    if int(primaryChannelId) not in chList:
        raise ValueError(f"primaryChannelId={primaryChannelId} missing from activeChannels={chList}")
    if not math.isfinite(distractorWeight) or distractorWeight < 0.0:
        raise ValueError(f"distractorWeight must be finite and >= 0, got {distractorWeight}")
    if not math.isfinite(tieOffWeight) or tieOffWeight <= 0.0:
        raise ValueError(f"tieOffWeight must be finite and > 0, got {tieOffWeight}")

    layout = CodecTokenLayout.fromTaskManager(model.task_manager)
    logits, labels = forwardYourmt3ChannelSlicedLogits(
        model,
        xBatch,
        targetTokens,
        chList,
        useBf16=useBf16,
    )
    logits32 = logits.float()
    vocabSize = int(logits32.shape[-1])
    maskedLabels = labels.masked_fill(labels == layout.padId, _PAD_IGNORE_INDEX)
    perTokenLoss = F.cross_entropy(
        logits32.reshape(-1, vocabSize),
        maskedLabels.reshape(-1),
        ignore_index=_PAD_IGNORE_INDEX,
        reduction="none",
    ).reshape(labels.shape)

    validMask = labels != layout.padId
    primaryPos = chList.index(int(primaryChannelId))
    weights = torch.zeros_like(perTokenLoss)
    weights[:, primaryPos, :] = 1.0
    boostMask = (labels[:, primaryPos, :] == layout.tieId) | (labels[:, primaryPos, :] == layout.velOffId)
    weights[:, primaryPos, :] = torch.where(boostMask, torch.full_like(weights[:, primaryPos, :], float(tieOffWeight)), weights[:, primaryPos, :])
    if distractorWeight > 0.0:
        for chIdx in range(len(chList)):
            if chIdx != primaryPos:
                weights[:, chIdx, :] = float(distractorWeight)
    weights = weights * validMask.float()

    weightSum = weights.sum()
    if float(weightSum.detach().item()) <= 0.0:
        raise RuntimeError("Zero active loss weight across channel-sliced YourMT3+ batch")
    totalLoss = (perTokenLoss * weights).sum() / weightSum

    with torch.no_grad():
        primValid = validMask[:, primaryPos, :]
        primDenom = max(1.0, float(primValid.sum().item()))
        primLoss = float((perTokenLoss[:, primaryPos, :] * primValid.float()).sum().item() / primDenom)
        preds = logits32[:, primaryPos, :, :].argmax(dim=-1)
        primAcc = float(((preds == labels[:, primaryPos, :]) & primValid).sum().item() / primDenom)
        distMask = validMask.clone()
        distMask[:, primaryPos, :] = False
        distDenom = float(distMask.sum().item())
        distLoss = float((perTokenLoss * distMask.float()).sum().item() / distDenom) if distDenom > 0.0 else 0.0

    metrics = {
        "loss": float(totalLoss.detach().item()),
        "primaryLoss": primLoss,
        "distractorLoss": distLoss,
        "primaryAcc": primAcc,
        "trimLen": float(labels.shape[2]),
    }
    return totalLoss, metrics
