"""
WP3: Dual-Clock Von Neumann Single-Bus (`I/2` Krasnoselskii-Mann Damped Exchange +
Acoustic Forward Transfer Operator H_{hall,EQ,codec}).

PEP-562 lazy public facade over modular Dual-Clock Bus components:
  - `BusModels`: configuration, bar trace, report, and frozen nuisance containers
  - `BusPhysics`: causal hall operator, EQ curve, NNLS/Gram solvers, template interpolation
  - `BusInnerSolver`: Gram-domain Krasnoselskii-Mann `I/2` inner bus per bar
  - `BusDiscreteRefiner`: polar+transient-gated discrete swap/prune/add on dirty bars
  - `BusOuterLoop`: real `MuseScore4.exe -j` outer checkpoint calibration & rollback guard
  - `BusRobGate`: 4-Gate frozen-nuisance ROB guard and cycle-safe discrete loop
  - `BusFeatureExtract`: `[N, 6]` per-note acoustic bus feature & target extractors
"""
from __future__ import annotations

import importlib
from typing import Any

_PUBLIC_EXPORTS: dict[str, tuple[str, str]] = {
    "BUS_NOTE_FEAT_DIM": ("engine.synthesis.BusModels", "BUS_NOTE_FEAT_DIM"),
    "BUS_NOTE_FEAT_NAMES": ("engine.synthesis.BusModels", "BUS_NOTE_FEAT_NAMES"),
    "BusBarTrace": ("engine.synthesis.BusModels", "BusBarTrace"),
    "DualClockBusConfig": ("engine.synthesis.BusModels", "DualClockBusConfig"),
    "DualClockBusReport": ("engine.synthesis.BusModels", "DualClockBusReport"),
    "FrozenBarNuisanceState": ("engine.synthesis.BusModels", "FrozenBarNuisanceState"),
    "RobConfig": ("engine.synthesis.BusModels", "RobConfig"),
    "RobGateVerdict": ("engine.synthesis.BusModels", "RobGateVerdict"),
    "RobLoopResult": ("engine.synthesis.BusModels", "RobLoopResult"),
    "captureFrozenBarNuisance": ("engine.synthesis.BusInnerSolver", "captureFrozenBarNuisance"),
    "computeBusSelfSupervisedTargets": ("engine.synthesis.BusFeatureExtract", "computeBusSelfSupervisedTargets"),
    "computeJRob": ("engine.synthesis.BusRobGate", "computeJRob"),
    "computeMicroFluxResidual": ("engine.synthesis.BusRobGate", "computeMicroFluxResidual"),
    "evaluateFrozenNuisanceResidual": ("engine.synthesis.BusPhysics", "evaluateFrozenNuisanceResidual"),
    "evaluateRob4Gate": ("engine.synthesis.BusRobGate", "evaluateRob4Gate"),
    "extractBusNoteFeatures": ("engine.synthesis.BusFeatureExtract", "extractBusNoteFeatures"),
    "hashBarNotes": ("engine.synthesis.BusRobGate", "hashBarNotes"),
    "runCycleSafeRobBar": ("engine.synthesis.BusRobGate", "runCycleSafeRobBar"),
    "runDualClockBus": ("engine.synthesis.BusOuterLoop", "runDualClockBus"),
    "runInnerFastBusBar": ("engine.synthesis.BusInnerSolver", "runInnerFastBusBar"),
}

# shortcut: temporary compat for test_s04_statetensor_transkun_rob.py, remove once test imports BusInnerSolver directly
_LEGACY_HELPER_EXPORTS: dict[str, tuple[str, str]] = {
    "_solveInnerKrasnoselskiiMann": ("engine.synthesis.BusInnerSolver", "_solveInnerKrasnoselskiiMann"),
}

__all__ = sorted(_PUBLIC_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _PUBLIC_EXPORTS.get(name) or _LEGACY_HELPER_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    modName, attrName = target
    val = getattr(importlib.import_module(modName), attrName)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
