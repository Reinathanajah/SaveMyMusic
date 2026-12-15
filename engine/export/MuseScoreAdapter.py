from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import sosfiltfilt, butter

from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, InstrumentationPreset
from engine.synthesis.SphereManifold import VirtualAcousticMixTarget

_LOGGER = logging.getLogger(__name__)


# Concert stage stereo pan positions [-1.0 left .. +1.0 right] for solo & orchestral presets
_CONCERT_STAGE_BALANCE: dict[str, float] = {
    "piano_rh": 0.0,
    "piano_lh": 0.0,
    "piano": 0.0,
    "violin_1": -0.45,
    "violin": -0.42,
    "violin_2": -0.22,
    "viola": 0.12,
    "cello": 0.36,
    "contrabass": 0.48,
    "flute": -0.14,
    "piccolo": -0.18,
    "oboe": 0.08,
    "english_horn": 0.14,
    "clarinet": -0.08,
    "bass_clarinet": -0.04,
    "bassoon": 0.18,
    "contrabassoon": 0.24,
    "horn": -0.28,
    "trumpet": 0.15,
    "trombone": 0.30,
    "bass_trombone": 0.36,
    "tuba": 0.42,
    "timpani": -0.05,
    "percussion": 0.20,
    "harp": -0.48,
}


@dataclass
class MuseScoreAdapterReport:
    msczPath: Path
    partsConfigured: int
    activeSoundProfile: str
    reverbAuxSend: float
    reverbAuxReturnDb: float
    masterVolumeDb: float
    lowShelfDb: float
    midGainDb: float
    trebleShelfDb: float
    musefxEqAttached: bool


def _extractPartsFromMscx(mscxXml: bytes) -> list[tuple[str, str, str]]:
    """
    Parse native MuseScore 4 `.mscx` XML to recover exact `(part_id, instrument_id, track_name)`
    pairs required by MuseScore 4.7.8's `ProjectAudioSettings::read`.
    """
    root = ET.fromstring(mscxXml)
    score = root.find("Score")
    if score is None:
        return [("1", "keyboard.piano", "Piano")]

    parts: list[tuple[str, str, str]] = []
    for idx, partEl in enumerate(score.findall("Part"), start=1):
        pid = partEl.get("id") or str(idx)
        instEl = partEl.find("Instrument")
        instId = ""
        if instEl is not None:
            instId = (instEl.findtext("instrumentId") or "").strip()
        if not instId:
            instId = "keyboard.piano"
        tname = (partEl.findtext("trackName") or "").strip()
        parts.append((pid, instId, tname))
    return parts or [("1", "keyboard.piano", "Piano")]


def _extractMixTarget(
    graph: CandidateNoteGraph,
    hallProfile: HallAcousticProfile | None = None,
    mixTarget: VirtualAcousticMixTarget | None = None,
) -> VirtualAcousticMixTarget:
    if mixTarget is not None:
        return mixTarget
    if graph.sphereProfile and isinstance(graph.sphereProfile.get("acoustic_mix"), dict):
        return VirtualAcousticMixTarget.model_validate(graph.sphereProfile["acoustic_mix"])
    if hallProfile is not None:
        rtF = float(np.clip((hallProfile.rt60Sec - 0.30) / 2.20, 0.0, 1.0))
        wetF = float(np.clip(hallProfile.wetDryRatio / 0.65, 0.0, 1.0))
        return VirtualAcousticMixTarget(
            hallRt60Sec=hallProfile.rt60Sec,
            wetDryRatio=hallProfile.wetDryRatio,
            hfDampingRatio=hallProfile.hfDampingRatio,
            reverbAuxSend=round(float(np.clip(0.14 + 0.34 * rtF + 0.32 * wetF, 0.08, 0.85)), 3),
            reverbAuxReturnDb=round(float(np.clip(-5.0 + 4.8 * rtF + 3.2 * wetF, -8.0, 4.5)), 2),
        )
    if graph.hallProfile:
        rt60 = float(graph.hallProfile.get("rt60_sec", 1.2))
        wet = float(graph.hallProfile.get("wet_dry_ratio", 0.30))
        hf = float(graph.hallProfile.get("hf_damping_ratio", 0.75))
        rtF = float(np.clip((rt60 - 0.30) / 2.20, 0.0, 1.0))
        wetF = float(np.clip(wet / 0.65, 0.0, 1.0))
        return VirtualAcousticMixTarget(
            hallRt60Sec=rt60,
            wetDryRatio=wet,
            hfDampingRatio=hf,
            reverbAuxSend=round(float(np.clip(0.14 + 0.34 * rtF + 0.32 * wetF, 0.08, 0.85)), 3),
            reverbAuxReturnDb=round(float(np.clip(-5.0 + 4.8 * rtF + 3.2 * wetF, -8.0, 4.5)), 2),
        )
    return VirtualAcousticMixTarget()


def _matchTrackGainAndPan(
    trackName: str,
    instId: str,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
) -> tuple[float, float]:
    """Compute calibrated track `volumeDb` and stereo stage `balance` for one `.mscx` Part."""
    lowT = trackName.lower()
    lowI = instId.lower()
    matchedPresetId: str | None = None
    for spec in preset.instruments:
        if spec.id.lower() == lowT or spec.name.lower() == lowT or spec.musicxmlSound.lower() == lowI:
            matchedPresetId = spec.id
            break
    if matchedPresetId is None and "piano" in lowI:
        matchedPresetId = "piano"

    # Compute gain dB from graph.instrument_gains (when mixer wasn't bypassed)
    gainLin = 1.0
    if not graph.mixerBypassed and graph.instrumentGains:
        if matchedPresetId == "piano":
            rhG = float(graph.instrumentGains.get("piano_rh", 1.0))
            lhG = float(graph.instrumentGains.get("piano_lh", 1.0))
            gainLin = 0.5 * (rhG + lhG)
        elif matchedPresetId is not None and matchedPresetId in graph.instrumentGains:
            gainLin = float(graph.instrumentGains[matchedPresetId])

    volDb = float(np.clip(20.0 * np.log10(max(0.25, gainLin)), -9.0, 6.0))
    pan = _CONCERT_STAGE_BALANCE.get(matchedPresetId or "", 0.0)
    return round(volDb, 2), round(pan, 3)


def apply3bandEqTiltPcm(
    audio: np.ndarray,
    sampleRate: int,
    lowShelfDb: float = 0.0,
    midGainDb: float = 0.0,
    trebleShelfDb: float = 0.0,
) -> np.ndarray:
    """
    Zero-phase 3-band Linkwitz-style acoustic EQ filter (Low < 250 Hz, Mid 250..2000 Hz,
    Treble > 2000 Hz) used by the continuous Gauss-Newton acoustic verifier & virtual-hall
    render comparator so spectral tilt (bass warmth & treble air) matches the live venue!
    """
    if len(audio) < 512 or (
        abs(lowShelfDb) < 0.05 and abs(midGainDb) < 0.05 and abs(trebleShelfDb) < 0.05
    ):
        return audio.astype(np.float32, copy=False)

    x = audio.astype(np.float64, copy=False)
    nyq = 0.5 * float(sampleRate)
    f1 = min(0.45, 250.0 / nyq)
    f2 = min(0.85, 2000.0 / nyq)

    sosLow = butter(2, f1, btype="lowpass", output="sos")
    sosHi = butter(2, f2, btype="highpass", output="sos")
    yLow = sosfiltfilt(sosLow, x)
    yHi = sosfiltfilt(sosHi, x)
    yMid = x - yLow - yHi

    gLow = float(10.0 ** (float(np.clip(lowShelfDb, -10.0, 10.0)) / 20.0))
    gMid = float(10.0 ** (float(np.clip(midGainDb, -8.0, 8.0)) / 20.0))
    gHi = float(10.0 ** (float(np.clip(trebleShelfDb, -12.0, 12.0)) / 20.0))

    y = gLow * yLow + gMid * yMid + gHi * yHi
    peak = float(np.max(np.abs(y)))
    if peak > 0.98:
        y = y * (0.98 / peak)
    return y.astype(np.float32)


def adaptMsczVirtualAcoustics(
    msczPath: str | Path,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    hallProfile: HallAcousticProfile | None = None,
    mixTarget: VirtualAcousticMixTarget | None = None,
    soundProfile: str = "MuseSounds",
) -> MuseScoreAdapterReport:
    """
    Native MuseScore 4.7.8 Virtual Acoustic & Mixer Adapter:
      Surgically updates `audiosettings.json` inside a generated `.mscz` archive using
      100% official MuseScore 4.7.x `ProjectAudioSettings` schema:
        - `activeSoundProfile`: `"MuseSounds"`
        - `aux[0]`: Native built-in `"Muse Reverb"` (`muse_plugin`) with calibrated concert hall
          return gain (`reverb_aux_return_db`)
        - `tracks[]`: Per-part `partId` + `instrumentId` parsed directly from `.mscx` with
          calibrated `volumeDb`, concert stage `balance`, and `auxSends[0].signalAmount`
          matched to live `HallAcousticProfile` (`rt60_sec`, `wet_dry_ratio`, `hf_damping_ratio`)
        - `master`: Calibrated `volumeDb` aligned with live concert loudness!
      Preserves all other `.mscz` members untouched so MuseScore 4.7.8 opens and renders natively
      with ZERO corruption and audible concert-hall parity!
    """
    dst = Path(msczPath)
    if not dst.exists():
        raise FileNotFoundError(f"MSCZ archive not found for virtual acoustic adaptation: {dst}")

    mix = _extractMixTarget(graph, hallProfile=hallProfile, mixTarget=mixTarget)

    # Read existing archive contents
    with zipfile.ZipFile(dst, "r") as zin:
        entries: list[tuple[zipfile.ZipInfo, bytes]] = [
            (info, zin.read(info.filename)) for info in zin.infolist()
        ]

    mscxBytes: bytes | None = None
    existingAudioCfg: dict[str, Any] = {}
    for info, data in entries:
        if info.filename.endswith(".mscx"):
            mscxBytes = data
        elif info.filename == "audiosettings.json":
            try:
                existingAudioCfg = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                _LOGGER.warning("Malformed audiosettings.json in %s (%s); rebuilding defaults", dst, exc)
                existingAudioCfg = {}

    parts = _extractPartsFromMscx(mscxBytes) if mscxBytes is not None else [("1", "keyboard.piano", "Piano")]

    # Build official MuseScore 4.7.x `audiosettings.json` payload
    auxList = [
        {
            "out": {
                "balance": 0.0,
                "fxChain": {
                    "0": {
                        "active": True,
                        "chainOrder": 0,
                        "resourceMeta": {
                            "attributes": {"hasNativeEditorSupport": "true"},
                            "id": "Muse Reverb",
                            "type": "muse_plugin",
                            "vendor": "Muse",
                        },
                        "unitConfiguration": {},
                    }
                },
                "volumeDb": float(mix.reverbAuxReturnDb),
            },
            "soloMuteState": {"mute": False, "solo": False},
        }
    ]

    tracksList: list[dict[str, Any]] = []
    for pid, instId, tname in parts:
        volDb, pan = _matchTrackGainAndPan(tname, instId, graph, preset)
        tracksList.append(
            {
                "instrumentId": instId,
                "out": {
                    "auxSends": [
                        {"active": True, "signalAmount": float(mix.reverbAuxSend)},
                        {"active": True, "signalAmount": 0.0},
                    ],
                    "balance": float(pan),
                    "fxChain": {},
                    "volumeDb": float(volDb),
                },
                "partId": str(pid),
                "soloMuteState": {"mute": False, "solo": False},
            }
        )

    masterObj = dict(existingAudioCfg.get("master") or {})
    masterObj["balance"] = 0.0
    masterObj["volumeDb"] = float(mix.masterVolumeDb)
    masterObj.setdefault("fxChain", {})

    newAudioCfg = {
        "activeSoundProfile": soundProfile,
        "aux": auxList,
        "master": masterObj,
        "tracks": tracksList,
    }
    newAudioBytes = (json.dumps(newAudioCfg, indent=4) + "\n").encode("utf-8")

    # Atomically rewrite the `.mscz` archive
    tmpPath = dst.with_suffix(".mscz.tmp")
    wroteAudio = False
    with zipfile.ZipFile(tmpPath, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info, data in entries:
            if info.filename == "audiosettings.json":
                zout.writestr("audiosettings.json", newAudioBytes)
                wroteAudio = True
            else:
                zout.writestr(info, data)
        if not wroteAudio:
            zout.writestr("audiosettings.json", newAudioBytes)

    tmpPath.replace(dst)

    return MuseScoreAdapterReport(
        msczPath=dst,
        partsConfigured=len(tracksList),
        activeSoundProfile=soundProfile,
        reverbAuxSend=mix.reverbAuxSend,
        reverbAuxReturnDb=mix.reverbAuxReturnDb,
        masterVolumeDb=mix.masterVolumeDb,
        lowShelfDb=mix.lowShelfDb,
        midGainDb=mix.midGainDb,
        trebleShelfDb=mix.trebleShelfDb,
        musefxEqAttached=False,
    )
