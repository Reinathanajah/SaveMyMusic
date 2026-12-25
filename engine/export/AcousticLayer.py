from __future__ import annotations

import json
import math
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import ConfigDict, field_validator

from engine.export.MuseScoreAdapter import (
    MuseScoreAdapterReport,
    adaptMsczVirtualAcoustics,
)
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, FrozenCamelModel, InstrumentationPreset, NonEmptyStr
from engine.synthesis.SphereManifold import VirtualAcousticMixTarget

_DETERMINISTIC_ZIP_DATE: tuple[int, int, int, int, int, int] = (2020, 1, 1, 0, 0, 0)
_VALID_STAGE_BASELINES: frozenset[str] = frozenset({"berlin_philharmonie", "live_matched"})
_EQ_BLEND_CLAMP_DB: float = 3.0
_EQ_LIVE_WEIGHT: float = 0.35

# Berliner Philharmonie vineyard-hall acoustic baseline for MuseSounds Core:
# - RT60 ~ 1.95s, warm balanced early reflections, minimal internal mixer intervention
# - Immutable FrozenCamelModel singleton (VirtualAcousticMixTarget)
BERLIN_PHILHARMONIE_BASELINE = VirtualAcousticMixTarget(
    hallRt60Sec=1.95,
    wetDryRatio=0.34,
    hfDampingRatio=0.72,
    reverbAuxSend=0.46,
    reverbAuxReturnDb=0.4,
    masterVolumeDb=0.0,
    lowShelfDb=0.0,
    midGainDb=0.0,
    trebleShelfDb=0.0,
    liveSpectralCentroidHz=1180.0,
    lowBandRatio=0.35,
    midBandRatio=0.51,
    trebleBandRatio=0.14,
)


class ExternalVST3Spec(FrozenCamelModel):
    """Declarative immutable spec for attaching an installed `.vst3` plugin into MuseScore 4 `audiosettings.json`."""

    pluginId: NonEmptyStr
    vendor: NonEmptyStr
    vst3Path: Path
    category: NonEmptyStr = "Fx|Reverb"
    targetBus: Literal["aux0", "master"] = "aux0"

    @field_validator("vst3Path")
    @classmethod
    def _validateVst3Suffix(cls, val: Path) -> Path:
        if val.suffix.lower() != ".vst3":
            raise ValueError(f"vst3Path must have .vst3 suffix, got {val!r}")
        return val


class AcousticLayerReport(FrozenCamelModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    layerMode: Literal["berlin_philharmonie", "live_matched"]
    adapterReport: MuseScoreAdapterReport
    externalVst3Attached: bool = False
    externalVst3Id: str | None = None


def _rejectNonFiniteJson(token: str) -> Any:
    raise ValueError(f"Non-standard JSON float constant {token!r} is forbidden in audiosettings.json")


def _resolveHallProfile(
    graph: CandidateNoteGraph,
    hallProfile: HallAcousticProfile | None,
) -> HallAcousticProfile | None:
    if hallProfile is not None:
        return hallProfile
    raw = graph.hallProfile
    if raw is None:
        return None
    if isinstance(raw, HallAcousticProfile):
        return raw
    if isinstance(raw, dict):
        return HallAcousticProfile.model_validate(raw)
    raise ValueError(f"Unsupported graph.hallProfile payload type: {type(raw).__name__}")


def _hallProfileToMixTarget(hall: HallAcousticProfile) -> VirtualAcousticMixTarget:
    for fieldName, val in (
        ("rt60Sec", hall.rt60Sec),
        ("wetDryRatio", hall.wetDryRatio),
        ("hfDampingRatio", hall.hfDampingRatio),
    ):
        if not math.isfinite(float(val)):
            raise ValueError(f"HallAcousticProfile.{fieldName} must be finite, got {val!r}")
    rtF = float(np.clip((hall.rt60Sec - 0.30) / 2.20, 0.0, 1.0))
    wetF = float(np.clip(hall.wetDryRatio / 0.65, 0.0, 1.0))
    return VirtualAcousticMixTarget(
        hallRt60Sec=float(np.clip(hall.rt60Sec, 0.0, 15.0)),
        wetDryRatio=float(np.clip(hall.wetDryRatio, 0.0, 1.0)),
        hfDampingRatio=float(np.clip(hall.hfDampingRatio, 0.0, 1.0)),
        reverbAuxSend=round(float(np.clip(0.14 + 0.34 * rtF + 0.32 * wetF, 0.08, 0.85)), 3),
        reverbAuxReturnDb=round(float(np.clip(-5.0 + 4.8 * rtF + 3.2 * wetF, -8.0, 4.5)), 2),
    )


def _extractLiveMix(
    graph: CandidateNoteGraph,
    hallProfile: HallAcousticProfile | None,
) -> tuple[VirtualAcousticMixTarget | None, bool]:
    """Return `(liveMix, alreadyPreBlendedBySphere)`."""
    if graph.sphereProfile and isinstance(graph.sphereProfile, dict):
        rawMix = graph.sphereProfile.get("acoustic_mix")
        if rawMix is None:
            rawMix = graph.sphereProfile.get("acousticMix")
        if isinstance(rawMix, dict):
            return VirtualAcousticMixTarget.model_validate(rawMix), True
    resolvedHall = _resolveHallProfile(graph, hallProfile)
    if resolvedHall is not None:
        return _hallProfileToMixTarget(resolvedHall), False
    return None, False


def _blendBerlinPhilharmonieTarget(
    graph: CandidateNoteGraph,
    hallProfile: HallAcousticProfile | None = None,
    mode: Literal["berlin_philharmonie", "live_matched"] = "berlin_philharmonie",
) -> VirtualAcousticMixTarget:
    """
    Build the Layer-2 acoustic mix target while keeping internal mixer coloration bounded:
      - `berlin_philharmonie`: blends 3-band EQ cleanly against Berlin `0.0 dB` baseline (`[-3, +3] dB`),
        avoids double-blending reverb collapse when `sphereProfile` is already pre-blended, and keeps
        spectral band ratios consistent.
      - `live_matched`: follows the live recording's `sphereProfile` or `hallProfile` directly.
    """
    if mode not in _VALID_STAGE_BASELINES:
        raise ValueError(f"Invalid stageBaseline mode: {mode!r} (expected 'berlin_philharmonie' or 'live_matched')")

    liveMix, fromSphere = _extractLiveMix(graph, hallProfile)
    if mode == "live_matched":
        if liveMix is None:
            raise ValueError("stageBaseline='live_matched' requires sphereProfile['acoustic_mix'] or hallProfile")
        return liveMix
    if liveMix is None:
        return BERLIN_PHILHARMONIE_BASELINE.model_copy()

    bp = BERLIN_PHILHARMONIE_BASELINE
    # Avoid double-blending collapse (0.35 * 0.45 = 15.75%) when liveMix is already Gauss-Newton blended
    wBase, wLive = (0.35, 0.65) if fromSphere else (0.50, 0.50)
    wEqBase, wEqLive = 1.0 - _EQ_LIVE_WEIGHT, _EQ_LIVE_WEIGHT

    lowR = wBase * bp.lowBandRatio + wLive * liveMix.lowBandRatio
    midR = wBase * bp.midBandRatio + wLive * liveMix.midBandRatio
    trebR = wBase * bp.trebleBandRatio + wLive * liveMix.trebleBandRatio
    bandSum = max(1e-9, lowR + midR + trebR)

    return VirtualAcousticMixTarget(
        hallRt60Sec=round(wBase * bp.hallRt60Sec + wLive * liveMix.hallRt60Sec, 3),
        wetDryRatio=round(wBase * bp.wetDryRatio + wLive * liveMix.wetDryRatio, 3),
        hfDampingRatio=round(wBase * bp.hfDampingRatio + wLive * liveMix.hfDampingRatio, 3),
        reverbAuxSend=round(float(np.clip(wBase * bp.reverbAuxSend + wLive * liveMix.reverbAuxSend, 0.12, 0.78)), 3),
        reverbAuxReturnDb=round(float(np.clip(wBase * bp.reverbAuxReturnDb + wLive * liveMix.reverbAuxReturnDb, -5.0, 3.5)), 2),
        masterVolumeDb=round(float(np.clip(0.40 * liveMix.masterVolumeDb, -2.5, 2.0)), 2),
        lowShelfDb=round(float(np.clip(wEqBase * bp.lowShelfDb + wEqLive * liveMix.lowShelfDb, -_EQ_BLEND_CLAMP_DB, _EQ_BLEND_CLAMP_DB)), 2),
        midGainDb=round(float(np.clip(wEqBase * bp.midGainDb + wEqLive * liveMix.midGainDb, -_EQ_BLEND_CLAMP_DB, _EQ_BLEND_CLAMP_DB)), 2),
        trebleShelfDb=round(float(np.clip(wEqBase * bp.trebleShelfDb + wEqLive * liveMix.trebleShelfDb, -_EQ_BLEND_CLAMP_DB, _EQ_BLEND_CLAMP_DB)), 2),
        liveSpectralCentroidHz=round(wBase * bp.liveSpectralCentroidHz + wLive * liveMix.liveSpectralCentroidHz, 1),
        lowBandRatio=round(lowR / bandSum, 4),
        midBandRatio=round(midR / bandSum, 4),
        trebleBandRatio=round(trebR / bandSum, 4),
    )


def _resolveTargetFxChain(audioCfg: dict[str, Any], targetBus: Literal["aux0", "master"]) -> dict[str, Any] | None:
    if targetBus == "master":
        master = audioCfg.get("master")
        if not isinstance(master, dict):
            return None
        fxChain = master.setdefault("fxChain", {})
    else:
        auxList = audioCfg.get("aux")
        if not isinstance(auxList, list) or not auxList or not isinstance(auxList[0], dict):
            return None
        outCfg = auxList[0].get("out")
        if not isinstance(outCfg, dict):
            return None
        fxChain = outCfg.setdefault("fxChain", {})
    return fxChain if isinstance(fxChain, dict) else None


def _copyDeterministicZipInfo(info: zipfile.ZipInfo) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(filename=info.filename, date_time=_DETERMINISTIC_ZIP_DATE)
    zi.compress_type = info.compress_type
    zi.external_attr = info.external_attr
    zi.create_system = info.create_system
    zi.extra = info.extra
    zi.comment = info.comment
    zi.flag_bits = info.flag_bits
    return zi


def _atomicWriteZip(dst: Path, entries: list[tuple[zipfile.ZipInfo, bytes]]) -> None:
    fd, tmpStr = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.stem}.", suffix=".mscz.vsttmp")
    os.close(fd)
    tmpPath = Path(tmpStr)
    try:
        with zipfile.ZipFile(tmpPath, "w") as zout:
            for info, data in entries:
                zout.writestr(_copyDeterministicZipInfo(info), data)
        os.replace(tmpPath, dst)
    except Exception:
        if tmpPath.exists():
            tmpPath.unlink()
        raise


def _insertVst3IntoFxChain(fxChain: dict[str, Any], spec: ExternalVST3Spec) -> bool:
    """Insert VST3 spec into `fxChain` without overwriting existing slots; returns False if already attached."""
    for existing in fxChain.values():
        meta = existing.get("resourceMeta") if isinstance(existing, dict) else None
        if isinstance(meta, dict) and meta.get("id") == spec.pluginId:
            return False

    usedSlots = {int(k) for k in fxChain if str(k).isdigit()}
    nextSlot = 0
    while nextSlot in usedSlots:
        nextSlot += 1
    existingOrders = [
        int(v["chainOrder"])
        for v in fxChain.values()
        if isinstance(v, dict) and type(v.get("chainOrder")) is int
    ]
    nextOrder = (max(existingOrders) + 1) if existingOrders else 0
    fxChain[str(nextSlot)] = {
        "active": True,
        "chainOrder": nextOrder,
        "resourceMeta": {
            "attributes": {"categories": spec.category, "hasNativeEditorSupport": "true"},
            "id": spec.pluginId,
            "type": "VstPlugin",
            "vendor": spec.vendor,
        },
        "type": "VstPlugin",
    }
    return True


def _attachExternalVst3Plugin(msczPath: Path, spec: ExternalVST3Spec) -> bool:
    """
    Atomically attach an installed `.vst3` plugin into MuseScore 4 `audiosettings.json` (`aux[0].out.fxChain`
    or `master.fxChain`). Idempotent by `pluginId`, never overwrites existing slots, preserves ZipInfo,
    and returns `False` honestly if the target bus or `audiosettings.json` is absent.
    """
    if not spec.vst3Path.exists() or not msczPath.exists():
        return False

    with zipfile.ZipFile(msczPath, "r") as zin:
        entries = [(info, zin.read(info.filename)) for info in zin.infolist()]

    cfgIdx = next((i for i, (info, _) in enumerate(entries) if info.filename.lower() == "audiosettings.json"), -1)
    if cfgIdx < 0:
        return False
    try:
        audioCfg = json.loads(entries[cfgIdx][1].decode("utf-8"), parse_constant=_rejectNonFiniteJson)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt audiosettings.json in {msczPath}: {exc}") from exc
    if not isinstance(audioCfg, dict):
        return False

    fxChain = _resolveTargetFxChain(audioCfg, spec.targetBus)
    if fxChain is None:
        return False
    if not _insertVst3IntoFxChain(fxChain, spec):
        return True

    newBytes = json.dumps(audioCfg, indent=4, allow_nan=False).encode("utf-8")
    updatedEntries = [(info, newBytes if i == cfgIdx else data) for i, (info, data) in enumerate(entries)]
    _atomicWriteZip(msczPath, updatedEntries)
    return True


def applyAcousticLayerToMscz(
    msczPath: str | Path,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    hallProfile: HallAcousticProfile | None = None,
    stageBaseline: Literal["berlin_philharmonie", "live_matched"] = "berlin_philharmonie",
    externalVst3: ExternalVST3Spec | None = None,
    soundProfile: str = "MuseSounds",
) -> AcousticLayerReport:
    """
    Layer 2 (Separate Post-Notation Acoustic & Stage Layer):
      Decoupled from Layer 1 symbolic engraving. Configures stage reverb/EQ baseline
      and optional separate-layer external VST3 FX plugin hook.
    """
    if stageBaseline not in _VALID_STAGE_BASELINES:
        raise ValueError(f"Invalid stageBaseline: {stageBaseline!r} (expected 'berlin_philharmonie' or 'live_matched')")
    dst = Path(msczPath)
    if not dst.exists():
        raise FileNotFoundError(f"Target .mscz archive does not exist: {dst}")

    resolvedHall = _resolveHallProfile(graph, hallProfile)
    target = _blendBerlinPhilharmonieTarget(
        graph=graph,
        hallProfile=resolvedHall,
        mode=stageBaseline,
    )
    adapterRep = adaptMsczVirtualAcoustics(
        msczPath=dst,
        graph=graph,
        preset=preset,
        hallProfile=resolvedHall,
        mixTarget=target,
        soundProfile=soundProfile,
    )
    vstOk = False
    if externalVst3 is not None:
        vstOk = _attachExternalVst3Plugin(dst, externalVst3)

    return AcousticLayerReport(
        layerMode=stageBaseline,
        adapterReport=adapterRep,
        externalVst3Attached=vstOk,
        externalVst3Id=externalVst3.pluginId if vstOk and externalVst3 is not None else None,
    )
