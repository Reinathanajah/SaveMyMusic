"""Minimal fusion contract utilities (logit LLR calibration, device resolution, split pitch)."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from engine.Schema import CandidateNoteGraph

_MIN_TEMPERATURE: float = 0.25


def _requireFinite(name: str, val: float) -> float:
    if isinstance(val, bool) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be finite (not bool), got {val!r}")
    return float(val)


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


def resolveLocalSplitPitch(graph: CandidateNoteGraph) -> float:
    """Resolve register-adaptive RH/LH split pitch for `graph`."""
    if not graph.notes:
        return 60.0
    rh = [int(n.midiPitch) for n in graph.notes if n.instrumentId.lower().endswith("_rh")]
    lh = [int(n.midiPitch) for n in graph.notes if n.instrumentId.lower().endswith("_lh")]
    if rh and lh:
        return round(0.5 * (float(np.percentile(rh, 20)) + float(np.percentile(lh, 80))), 2)
    return 60.0


def resolveInferenceDevice(requested: str = "auto") -> str:
    req = str(requested).strip().lower()
    if req in ("cpu", "cuda") or req.startswith("cuda:"):
        return req
    if req == "auto":
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError(f"Unsupported inferenceDevice: {requested!r}")
