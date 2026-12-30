"""Canonical 3-Domain Fusion Mathematical Contract SSOT (calibrated nats LLR, C^1 OOD ramp, dominance & breakers)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

OOD_ALPHA_FLOOR: float = 0.15
OOD_ALPHA_FULL: float = 0.55
OOD_ALPHA_SPAN: float = OOD_ALPHA_FULL - OOD_ALPHA_FLOOR
_SMOOTH_TIE_EPS: float = 1e-5
_MIN_TEMPERATURE: float = 0.25

DOMAIN_BUDGETS: Mapping[str, Mapping[str, float]] = MappingProxyType({
    "note_existence": MappingProxyType({
        "B1": 6.0, "B2": 1.0, "B3": 1.8, "tauGray": 1.5, "tauHard": 3.5,
    }),
    "grid": MappingProxyType({
        "B2": 0.026, "B3": 0.020, "maxTotal": 0.048,
    }),
    "hand_split": MappingProxyType({
        "B2Base": 2.5, "B3Base": 1.15, "spanBarrier": 28.0, "maxSqrtChord": 4.0,
    }),
    "ornament": MappingProxyType({
        "B2": 1.8, "B3Pos": 1.2,
    }),
    "key_mod": MappingProxyType({
        "B2": 0.8, "minRunAbs": 6.0, "maxRunAbs": 16.0,
    }),
})


def _requireFinite(name: str, val: float) -> float:
    if isinstance(val, bool) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be finite (not bool), got {val!r}")
    return float(val)


def verifyDomainBudgetInvariants() -> None:
    """Fail-loud startup verification of asymmetric anti-conspiracy dominance margins."""
    ne = DOMAIN_BUDGETS["note_existence"]
    if not (ne["tauGray"] < ne["B2"] + ne["B3"] < ne["tauHard"] < ne["B1"]):
        raise AssertionError(f"Note-existence dominance margin violated: {dict(ne)}")
    gr = DOMAIN_BUDGETS["grid"]
    if not (0.0 < gr["B3"] < gr["B2"] and (gr["B2"] + gr["B3"]) <= gr["maxTotal"]):
        raise AssertionError(f"Grid budget hierarchy violated: {dict(gr)}")
    hs = DOMAIN_BUDGETS["hand_split"]
    maxComb = (hs["B2Base"] + hs["B3Base"]) * math.sqrt(hs["maxSqrtChord"])
    if not (hs["B3Base"] < hs["B2Base"] and maxComb < 0.5 * hs["spanBarrier"]):
        raise AssertionError(f"Hand-split anatomical barrier violated: {dict(hs)}")


verifyDomainBudgetInvariants()


def computeDnaTrustWeight(
    alphaBar: float | None,
    nBars: int = 32,
    familyMatch: float = 1.0,
    styleMargin: float = 1.0,
) -> float:
    """C^1-smoothstep external DNA trust weight with Empirical-Bayes bar shrinkage, family & style-margin gates."""
    if alphaBar is None:
        return 0.0
    a = _requireFinite("alphaBar", alphaBar)
    if a <= OOD_ALPHA_FLOOR:
        return 0.0
    m = max(0, int(nBars))
    if m == 0:
        return 0.0
    fam = max(0.0, min(1.0, _requireFinite("familyMatch", familyMatch)))
    margin = max(0.0, min(1.0, _requireFinite("styleMargin", styleMargin) / 0.15))
    u = max(0.0, min(1.0, (a - OOD_ALPHA_FLOOR) / OOD_ALPHA_SPAN))
    smooth = u * u * (3.0 - 2.0 * u)
    shrink = float(m) / float(m + 16)
    return float(smooth * shrink * fam * margin)


def smoothBoundLlr(llr: float, bound: float) -> float:
    """Strictly monotonic smooth saturation B * tanh(llr / B) preserving ranking resolution under extremes."""
    x = _requireFinite("llr", llr)
    b = _requireFinite("bound", bound)
    if b <= 0.0:
        raise ValueError(f"bound must be > 0, got {bound!r}")
    return float(b * math.tanh(x / b) + _SMOOTH_TIE_EPS * math.asinh(x))


def calibrateLogitToLlr(
    zClass: float,
    zNull: float,
    temp: float = 1.0,
    logPriorClass: float = 0.0,
    logPriorNull: float = 0.0,
) -> float:
    """Convert raw logits into a pure Bayes factor LLR in nats by removing training class log-prior odds."""
    zc = _requireFinite("zClass", zClass)
    zn = _requireFinite("zNull", zNull)
    tVal = max(_MIN_TEMPERATURE, _requireFinite("temp", temp))
    lpC = _requireFinite("logPriorClass", logPriorClass)
    lpN = _requireFinite("logPriorNull", logPriorNull)
    return float((zc - zn) / tVal - (lpC - lpN))


def _sigmoid(x: float) -> float:
    xc = max(-40.0, min(40.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def computeHarmonicityGate(
    snrWeight: float,
    hRatio: float,
    sfm: float,
    cohS4: float,
) -> float:
    """Attenuate Domain-1 confidence to 0 during non-musical bursts (applause, coughs, pedal thumps)."""
    w = max(0.0, min(1.0, _requireFinite("snrWeight", snrWeight)))
    h = _requireFinite("hRatio", hRatio)
    s = _requireFinite("sfm", sfm)
    c = _requireFinite("cohS4", cohS4)
    if c < 0.30:
        return 0.0
    return float(w * _sigmoid((h - 0.35) / 0.10) * _sigmoid((0.45 - s) / 0.10))


def shouldVetoDeleteD1(s0Veto: bool, hotVeto: bool) -> bool:
    """Canonical disjunctive (OR) internal Domain-1 delete veto: either strong sensor protects a genuine note."""
    return bool(s0Veto) or bool(hotVeto)


def fuseInternalD1PrecisionWeighted(
    s0Llr: float,
    hotLlr: float,
    bmrDb: float = 0.0,
    f0Hz: float = 220.0,
    codecBwHz: float = 13500.0,
) -> float:
    """Precision-weighted internal D1 fusion discounting HotSpectralDB when physically masked or band-limited."""
    l0 = _requireFinite("s0Llr", s0Llr)
    lh = _requireFinite("hotLlr", hotLlr)
    bmr = _requireFinite("bmrDb", bmrDb)
    f0 = max(1.0, _requireFinite("f0Hz", f0Hz))
    bw = max(500.0, _requireFinite("codecBwHz", codecBwHz))
    tauS0 = 1.0
    maskAtten = 0.05 if bmr >= 10.0 else max(0.05, 1.0 - max(0.0, bmr - 4.0) / 6.0)
    bassAtten = 0.15 if f0 < 65.0 else 1.0
    bwAtten = 0.10 if (3.0 * f0) > (0.85 * bw) else 1.0
    tauHot = maskAtten * bassAtten * bwAtten
    return float((tauS0 * l0 + tauHot * lh) / (tauS0 + tauHot))


def _estimateNotesSplitMidpoint(notes: list[Any]) -> float | None:
    rhPitches = [int(n.midiPitch) for n in notes if str(getattr(n, "instrumentId", "")).lower().endswith("_rh")]
    lhPitches = [int(n.midiPitch) for n in notes if str(getattr(n, "instrumentId", "")).lower().endswith("_lh")]
    if rhPitches and lhPitches:
        return round(0.5 * (float(np.percentile(rhPitches, 20)) + float(np.percentile(lhPitches, 80))), 2)
    if rhPitches:
        return round(max(21.0, float(np.percentile(rhPitches, 10)) - 2.0), 2)
    if lhPitches:
        return round(min(108.0, float(np.percentile(lhPitches, 90)) + 2.0), 2)
    return None


def resolveLocalSplitPitch(barNum: int, graph: Any, barNodePriors: Any = None) -> float:
    """Resolve tempo/register-adaptive RH/LH split pitch for `barNum` without a hardcoded C4 (60) cliff."""
    priors = barNodePriors if barNodePriors is not None else getattr(graph, "barNodePriors", None)
    if priors is not None:
        spMap = getattr(priors, "handSplitPitchPriors", None) or {}
        if barNum in spMap and math.isfinite(float(spMap[barNum])):
            return float(spMap[barNum])
    notes = list(getattr(graph, "notes", ()) or ())
    if not notes:
        return 60.0
    barNotes = [n for n in notes if int(getattr(n, "measureNumber", 0) or 0) == int(barNum)]
    localMid = _estimateNotesSplitMidpoint(barNotes) if barNotes else None
    if localMid is not None:
        return localMid
    globalMid = _estimateNotesSplitMidpoint(notes)
    return globalMid if globalMid is not None else 60.0


def evaluate3TierCircuitBreaker(
    *,
    barEdits: int = 0,
    barGraceFrac: float = 0.0,
    barFlipFrac: float = 0.0,
    d3OverrideBarFrac: float = 0.0,
    outerRollbackFrac: float = 0.0,
    alphaBar: float | None = None,
    sfmMedian: float = 0.0,
) -> tuple[bool, str]:
    """Deterministic 3-tier circuit breaker (per-bar, per-piece, OOD) returning `(tripped, reason)`."""
    if barEdits > 2 or barGraceFrac > 0.40 or barFlipFrac > 0.30:
        return True, "tier1_bar_override_cap"
    if d3OverrideBarFrac > 0.12 or outerRollbackFrac > 0.50:
        return True, "tier2_piece_override_cap"
    if (alphaBar is not None and float(alphaBar) < OOD_ALPHA_FLOOR) or float(sfmMedian) > 0.45:
        return True, "tier3_ood_auto_mute"
    return False, "ok"


def verifyModelManifestEntry(
    artifactPath: Path,
    metaDict: Mapping[str, Any],
    activeD1Sha256: str | None = None,
    maxEce: float = 0.05,
) -> None:
    """Fail-loud model provenance and calibration contract check against manifest metadata."""
    required = ("schema_version", "feature_version", "sha256", "val_ece", "temperature", "log_class_priors")
    missing = [k for k in required if k not in metaDict or metaDict[k] is None]
    if missing:
        raise ValueError(f"Model manifest missing required keys {missing} for '{artifactPath}'")
    ece = _requireFinite("val_ece", float(metaDict["val_ece"]))
    if ece > float(maxEce):
        raise ValueError(f"Model '{artifactPath}' val_ece={ece:.4f} exceeds cap {maxEce:.4f}")
    if artifactPath.is_file():
        h = hashlib.sha256(artifactPath.read_bytes()).hexdigest()
        if str(metaDict["sha256"]).lower() != h.lower():
            raise ValueError(f"SHA-256 mismatch for '{artifactPath}': expected {metaDict['sha256']}, got {h}")
    parentSha = metaDict.get("parent_d1_sha256")
    if activeD1Sha256 and parentSha and str(parentSha).lower() != str(activeD1Sha256).lower():
        raise ValueError(f"Parent D1 checkpoint drift for '{artifactPath}': {parentSha} != {activeD1Sha256}")


def resolveInferenceDevice(requested: str = "auto") -> str:
    """Resolve inference device deterministically (`auto` -> `cuda` if available else `cpu`)."""
    req = str(requested).strip().lower()
    if req in ("cpu", "cuda") or req.startswith("cuda:"):
        return req
    if req == "auto":
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError(f"Unsupported inferenceDevice: {requested!r} (expected 'auto', 'cpu', or 'cuda')")
