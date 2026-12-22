from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "computePhaseInvariantCqt": ("engine.spectral.CQTNMF", "computePhaseInvariantCqt"),
    "decodeActivationsToNotes": ("engine.spectral.CQTNMF", "decodeActivationsToNotes"),
    "runSupervisedNmf": ("engine.spectral.CQTNMF", "runSupervisedNmf"),
    "transcribeAudioNmf": ("engine.spectral.CQTNMF", "transcribeAudioNmf"),
    "fuseSeedMidi": ("engine.spectral.MIDISeed", "fuseSeedMidi"),
    "loadSeedMidi": ("engine.spectral.MIDISeed", "loadSeedMidi"),
    "EigenAnomalyReport": ("engine.spectral.EigenModels", "EigenAnomalyReport"),
    "GaussNewtonAcousticSolution": ("engine.spectral.EigenModels", "GaussNewtonAcousticSolution"),
    "MissingNoteEigenCandidate": ("engine.spectral.EigenModels", "MissingNoteEigenCandidate"),
    "PairedSwapEigenCandidate": ("engine.spectral.EigenModels", "PairedSwapEigenCandidate"),
    "SpuriousNoteEigenCandidate": ("engine.spectral.EigenModels", "SpuriousNoteEigenCandidate"),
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
