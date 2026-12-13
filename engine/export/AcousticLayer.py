from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from engine.export.MuseScoreAdapter import (
    MuseScoreAdapterReport,
    adaptMsczVirtualAcoustics,
)
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, InstrumentationPreset
from engine.synthesis.SphereManifold import VirtualAcousticMixTarget


# Berliner Philharmonie vineyard-hall acoustic baseline for MuseSounds Core:
# - RT60 ~ 1.95s, warm balanced early reflections, minimal internal mixer intervention
# - Uses built-in Muse Reverb aux bus as clean orchestral baseline while keeping per-channel
#   mixer clean for optional external VST3 plugin layer!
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


@dataclass
class ExternalVST3Spec:
    """
    Declarative hook for attaching a separate-layer external VST3 audio plugin
    (installed under `C:\\Program Files\\Common Files\\VST3\\`) into MuseScore 4.7.8's
    Master or Aux FX chain (`audiosettings.json`).
    """

    pluginId: str
    vendor: str
    vst3Path: Path
    category: str = "Fx|Reverb"
    targetBus: Literal["aux0", "master"] = "aux0"


@dataclass
class AcousticLayerReport:
    layerMode: Literal["berlin_philharmonie", "live_matched"]
    adapterReport: MuseScoreAdapterReport
    externalVst3Attached: bool = False
    externalVst3Id: str | None = None


def _blendBerlinPhilharmonieTarget(
    graph: CandidateNoteGraph,
    hallProfile: HallAcousticProfile | None = None,
    mode: Literal["berlin_philharmonie", "live_matched"] = "berlin_philharmonie",
) -> VirtualAcousticMixTarget:
    """
    Build the Layer-2 acoustic mix target while MINIMIZING internal MuseScore mixer edits:
      - In `berlin_philharmonie` mode (default), anchors Muse Reverb aux send/return to the
        Berliner Philharmonie concert-hall baseline (65% Berlin baseline + 35% measured live hall),
        keeping master headroom clean and avoiding aggressive internal EQ coloring.
      - In `live_matched` mode, follows the live recording's Sphere/Gauss-Newton target directly.
    """
    liveMix: VirtualAcousticMixTarget | None = None
    if graph.sphereProfile and isinstance(graph.sphereProfile.get("acoustic_mix"), dict):
        liveMix = VirtualAcousticMixTarget.model_validate(graph.sphereProfile["acoustic_mix"])
    elif hallProfile is not None:
        rtF = float(np.clip((hallProfile.rt60Sec - 0.30) / 2.20, 0.0, 1.0))
        wetF = float(np.clip(hallProfile.wetDryRatio / 0.65, 0.0, 1.0))
        liveMix = VirtualAcousticMixTarget(
            hallRt60Sec=hallProfile.rt60Sec,
            wetDryRatio=hallProfile.wetDryRatio,
            hfDampingRatio=hallProfile.hfDampingRatio,
            reverbAuxSend=round(float(np.clip(0.14 + 0.34 * rtF + 0.32 * wetF, 0.08, 0.85)), 3),
            reverbAuxReturnDb=round(float(np.clip(-5.0 + 4.8 * rtF + 3.2 * wetF, -8.0, 4.5)), 2),
        )

    if mode == "live_matched" and liveMix is not None:
        return liveMix
    if liveMix is None:
        return BERLIN_PHILHARMONIE_BASELINE.model_copy()

    bp = BERLIN_PHILHARMONIE_BASELINE
    return VirtualAcousticMixTarget(
        hallRt60Sec=round(0.65 * bp.hallRt60Sec + 0.35 * liveMix.hallRt60Sec, 3),
        wetDryRatio=round(0.65 * bp.wetDryRatio + 0.35 * liveMix.wetDryRatio, 3),
        hfDampingRatio=round(0.65 * bp.hfDampingRatio + 0.35 * liveMix.hfDampingRatio, 3),
        reverbAuxSend=round(float(np.clip(0.65 * bp.reverbAuxSend + 0.35 * liveMix.reverbAuxSend, 0.18, 0.72)), 3),
        reverbAuxReturnDb=round(float(np.clip(0.65 * bp.reverbAuxReturnDb + 0.35 * liveMix.reverbAuxReturnDb, -4.0, 3.0)), 2),
        # Keep internal MuseScore master gain conservative and minimal
        masterVolumeDb=round(float(np.clip(0.40 * liveMix.masterVolumeDb, -2.5, 2.0)), 2),
        lowShelfDb=liveMix.lowShelfDb,
        midGainDb=liveMix.midGainDb,
        trebleShelfDb=liveMix.trebleShelfDb,
        liveSpectralCentroidHz=liveMix.liveSpectralCentroidHz,
        lowBandRatio=liveMix.lowBandRatio,
        midBandRatio=liveMix.midBandRatio,
        trebleBandRatio=liveMix.trebleBandRatio,
    )


def _attachExternalVst3Plugin(msczPath: Path, spec: ExternalVST3Spec) -> bool:
    """
    Optional separate-layer VST3 hook: inserts an installed `.vst3` plugin into MuseScore 4.7.8's
    `audiosettings.json` (`aux[0].out.fxChain` or `master.fxChain`) using MuseScore's official
    `VstPlugin` resource schema (verified against `known_audio_plugins.json`).
    """
    if not spec.vst3Path.exists() or not msczPath.exists():
        return False

    with zipfile.ZipFile(msczPath, "r") as zin:
        entries = [(info, zin.read(info.filename)) for info in zin.infolist()]

    cfgIdx = -1
    audioCfg: dict[str, Any] = {}
    for idx, (info, data) in enumerate(entries):
        if info.filename == "audiosettings.json":
            cfgIdx = idx
            audioCfg = json.loads(data.decode("utf-8"))
            break
    if cfgIdx < 0:
        return False

    pluginEntry = {
        "active": True,
        "chainOrder": 1,
        "resourceMeta": {
            "attributes": {"categories": spec.category, "hasNativeEditorSupport": "true"},
            "id": spec.pluginId,
            "type": "VstPlugin",
            "vendor": spec.vendor,
        },
        "type": "VstPlugin",
    }

    if spec.targetBus == "master":
        master = audioCfg.setdefault("master", {})
        fxChain = master.setdefault("fxChain", {})
        fxChain[str(len(fxChain))] = pluginEntry
    else:
        auxList = audioCfg.get("aux", [])
        if auxList:
            fxChain = auxList[0].setdefault("out", {}).setdefault("fxChain", {})
            fxChain[str(len(fxChain))] = pluginEntry

    newBytes = json.dumps(audioCfg, indent=4).encode("utf-8")
    tmp = msczPath.with_suffix(".mscz.vsttmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for idx, (info, data) in enumerate(entries):
            zout.writestr(info.filename, newBytes if idx == cfgIdx else data)
    tmp.replace(msczPath)
    return True


def applyAcousticLayerToMscz(
    msczPath: str | Path,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    hallProfile: HallAcousticProfile | None = None,
    stageBaseline: Literal["berlin_philharmonie", "live_matched"] = "berlin_philharmonie",
    externalVst3: ExternalVST3Spec | None = None,
) -> AcousticLayerReport:
    """
    Layer 2 (Separate Post-Notation Acoustic & Stage Layer):
      Completely decoupled from Layer 1 symbolic engraving. Configures MuseSounds Core +
      minimal Muse Reverb aux baseline (Berliner Philharmonie concert standard) and optional
      separate-layer external VST3 FX plugin hook.
    """
    dst = Path(msczPath)
    target = _blendBerlinPhilharmonieTarget(
        graph=graph,
        hallProfile=hallProfile,
        mode=stageBaseline,
    )
    adapterRep = adaptMsczVirtualAcoustics(
        msczPath=dst,
        graph=graph,
        preset=preset,
        hallProfile=hallProfile,
        mixTarget=target,
        soundProfile="MuseSounds",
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
