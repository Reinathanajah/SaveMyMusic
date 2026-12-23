from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BUS_NOTE_FEAT_DIM": ("engine.synthesis.BusModels", "BUS_NOTE_FEAT_DIM"),
    "BUS_NOTE_FEAT_NAMES": ("engine.synthesis.BusModels", "BUS_NOTE_FEAT_NAMES"),
    "BusBarTrace": ("engine.synthesis.BusModels", "BusBarTrace"),
    "DYNAMIC_GAIN_MAP": ("engine.synthesis.DynamicMixerSolver", "DYNAMIC_GAIN_MAP"),
    "DualClockBusConfig": ("engine.synthesis.BusModels", "DualClockBusConfig"),
    "DualClockBusReport": ("engine.synthesis.BusModels", "DualClockBusReport"),
    "FrozenBarNuisanceState": ("engine.synthesis.BusModels", "FrozenBarNuisanceState"),
    "RobConfig": ("engine.synthesis.BusModels", "RobConfig"),
    "RobGateVerdict": ("engine.synthesis.BusModels", "RobGateVerdict"),
    "RobLoopResult": ("engine.synthesis.BusModels", "RobLoopResult"),
    "SphereBarNode": ("engine.synthesis.SphereManifold", "SphereBarNode"),
    "SphereManifoldProfile": ("engine.synthesis.SphereManifold", "SphereManifoldProfile"),
    "VirtualAcousticMixTarget": ("engine.synthesis.SphereManifold", "VirtualAcousticMixTarget"),
    "applyArticulationFsm": ("engine.synthesis.ArticulationFSM", "applyArticulationFsm"),
    "buildSphereEmotionalManifold": ("engine.synthesis.SphereManifold", "buildSphereEmotionalManifold"),
    "computeGainInvariantCqtResidual": ("engine.synthesis.ResidualEvaluator", "computeGainInvariantCqtResidual"),
    "estimatePhraseDynamics": ("engine.synthesis.PhraseDynamics", "estimatePhraseDynamics"),
    "estimateTimbreDynamics": ("engine.synthesis.DynamicMixerSolver", "estimateTimbreDynamics"),
    "evaluateDirtySlicesMusescore": ("engine.synthesis.ResidualEvaluator", "evaluateDirtySlicesMusescore"),
    "extractLegatoSlurGroups": ("engine.synthesis.ArticulationFSM", "extractLegatoSlurGroups"),
    "runDualClockBus": ("engine.synthesis.BusOuterLoop", "runDualClockBus"),
    "solveDynamicsAndMixer": ("engine.synthesis.DynamicMixerSolver", "solveDynamicsAndMixer"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    modName, attrName = target
    val = getattr(importlib.import_module(modName), attrName)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
