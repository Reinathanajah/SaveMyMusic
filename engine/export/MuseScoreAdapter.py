from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import struct
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, InstrumentationPreset
from engine.spectral.GaussNewtonSolver import _cqt3bandEqCurve
from engine.synthesis.SphereManifold import VirtualAcousticMixTarget

_LOGGER = logging.getLogger(__name__)
_DETERMINISTIC_ZIP_DATE: tuple[int, int, int, int, int, int] = (2020, 1, 1, 0, 0, 0)
_ROMAN_SUFFIX_MAP: dict[str, str] = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6"}

# Concert stage stereo pan positions [-1.0 left .. +1.0 right] for solo & numbered orchestral desks
_CONCERT_STAGE_BALANCE: dict[str, float] = {
    "piano_rh": 0.0,
    "piano_lh": 0.0,
    "piano": 0.0,
    "violin_solo": -0.35,
    "violin_1": -0.45,
    "violin": -0.42,
    "violin_2": -0.22,
    "viola": 0.12,
    "cello": 0.36,
    "cello_1": 0.32,
    "cello_2": 0.40,
    "contrabass": 0.48,
    "flute": -0.14,
    "flute_1": -0.16,
    "flute_2": -0.12,
    "piccolo": -0.18,
    "oboe": 0.08,
    "oboe_1": 0.06,
    "oboe_2": 0.10,
    "english_horn": 0.14,
    "clarinet": -0.08,
    "clarinet_1": -0.10,
    "clarinet_2": -0.06,
    "bass_clarinet": -0.04,
    "bassoon": 0.18,
    "bassoon_1": 0.16,
    "bassoon_2": 0.20,
    "contrabassoon": 0.24,
    "horn": -0.28,
    "horn_1": -0.32,
    "horn_2": -0.26,
    "horn_3": -0.22,
    "horn_4": -0.18,
    "trumpet": 0.15,
    "trumpet_1": 0.12,
    "trumpet_2": 0.18,
    "trombone": 0.30,
    "trombone_1": 0.28,
    "trombone_2": 0.32,
    "bass_trombone": 0.36,
    "tuba": 0.42,
    "timpani": -0.05,
    "percussion": 0.20,
    "harp": -0.48,
}


@dataclass(frozen=True)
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


def _rejectNonFiniteJson(token: str) -> Any:
    raise ValueError(f"Non-standard JSON float constant {token!r} is forbidden in audiosettings.json")


def _requireFiniteFloat(name: str, val: Any) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number (not bool), got {val!r}")
    fVal = float(val)
    if not math.isfinite(fVal):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fVal


def _hallValuesToMixTarget(rt60: float, wet: float, hf: float) -> VirtualAcousticMixTarget:
    r = float(np.clip(_requireFiniteFloat("rt60Sec", rt60), 0.0, 15.0))
    w = float(np.clip(_requireFiniteFloat("wetDryRatio", wet), 0.0, 1.0))
    h = float(np.clip(_requireFiniteFloat("hfDampingRatio", hf), 0.0, 1.0))
    rtF = float(np.clip((r - 0.30) / 2.20, 0.0, 1.0))
    wetF = float(np.clip(w / 0.65, 0.0, 1.0))
    return VirtualAcousticMixTarget(
        hallRt60Sec=r,
        wetDryRatio=w,
        hfDampingRatio=h,
        reverbAuxSend=round(float(np.clip(0.14 + 0.34 * rtF + 0.32 * wetF, 0.08, 0.85)), 3),
        reverbAuxReturnDb=round(float(np.clip(-5.0 + 4.8 * rtF + 3.2 * wetF, -8.0, 4.5)), 2),
    )


def _selectRootMscxBytes(entries: list[tuple[zipfile.ZipInfo, bytes]], dst: Path) -> bytes:
    """Pick the archive-root `.mscx` score (strictly preferring root over `Excerpts/*.mscx`)."""
    rootHits: list[bytes] = []
    subHits: list[bytes] = []
    for info, data in entries:
        fn = info.filename.replace("\\", "/")
        if not fn.lower().endswith(".mscx"):
            continue
        if "/" not in fn:
            rootHits.append(data)
        elif not fn.lower().startswith("excerpts/"):
            subHits.append(data)
    if rootHits:
        return rootHits[0]
    if subHits:
        return subHits[0]
    raise ValueError(f"Corrupt .mscz archive {dst}: missing root .mscx score entry")


def _extractPartsFromMscx(mscxXml: bytes, msczPath: Path | None = None) -> list[tuple[str, str, str]]:
    """Parse native MuseScore 4 `.mscx` XML to recover exact `(partId, instrumentId, trackName)` pairs."""
    try:
        root = ET.fromstring(mscxXml)
    except ET.ParseError as exc:
        raise ValueError(f"Corrupt .mscx XML in {msczPath}: {exc}") from exc
    score = root.find("Score")
    if score is None:
        raise ValueError(f"Corrupt .mscx XML in {msczPath}: missing <Score> root element")

    parts: list[tuple[str, str, str]] = []
    for idx, partEl in enumerate(score.findall("Part"), start=1):
        pid = (partEl.get("id") or partEl.findtext("id") or str(idx)).strip()
        instEl = partEl.find("Instrument")
        instId = (instEl.findtext("instrumentId") or "").strip() if instEl is not None else ""
        tname = (partEl.findtext("trackName") or "").strip()
        parts.append((pid, instId or "keyboard.piano", tname))
    if not parts:
        raise ValueError(f"Corrupt .mscx XML in {msczPath}: <Score> contains no <Part> elements")
    return parts


def _extractMixTarget(
    graph: CandidateNoteGraph,
    hallProfile: HallAcousticProfile | None = None,
    mixTarget: VirtualAcousticMixTarget | None = None,
) -> VirtualAcousticMixTarget:
    if mixTarget is not None:
        _requireFiniteFloat("reverbAuxSend", mixTarget.reverbAuxSend)
        _requireFiniteFloat("reverbAuxReturnDb", mixTarget.reverbAuxReturnDb)
        _requireFiniteFloat("masterVolumeDb", mixTarget.masterVolumeDb)
        return mixTarget
    if graph.sphereProfile and isinstance(graph.sphereProfile, dict):
        rawMix = graph.sphereProfile.get("acoustic_mix") or graph.sphereProfile.get("acousticMix")
        if isinstance(rawMix, dict):
            return VirtualAcousticMixTarget.model_validate(rawMix)
    if hallProfile is not None:
        return _hallValuesToMixTarget(hallProfile.rt60Sec, hallProfile.wetDryRatio, hallProfile.hfDampingRatio)
    if graph.hallProfile and isinstance(graph.hallProfile, dict):
        hp = HallAcousticProfile.model_validate(graph.hallProfile)
        return _hallValuesToMixTarget(hp.rt60Sec, hp.wetDryRatio, hp.hfDampingRatio)
    return VirtualAcousticMixTarget()


def _normalizeDeskToken(text: str) -> str:
    tokens = [t for t in re.split(r"[^a-z0-9]+", text.strip().lower()) if t]
    if len(tokens) >= 2 and tokens[-1] in _ROMAN_SUFFIX_MAP:
        tokens[-1] = _ROMAN_SUFFIX_MAP[tokens[-1]]
    return "_".join(tokens)


def _resolveStagePan(matchedId: str | None) -> float:
    if not matchedId:
        return 0.0
    low = matchedId.lower()
    if low in _CONCERT_STAGE_BALANCE:
        return _CONCERT_STAGE_BALANCE[low]
    base = re.sub(r"_\d+$", "", low)
    return _CONCERT_STAGE_BALANCE.get(base, 0.0)


def _matchByNameOrToken(trackName: str, preset: InstrumentationPreset) -> str | None:
    lowT = trackName.strip().lower()
    if not lowT:
        return None
    for spec in preset.instruments:
        if lowT in (spec.id.lower(), spec.name.lower(), spec.abbreviation.lower()):
            return spec.id
    normT = _normalizeDeskToken(trackName)
    for spec in preset.instruments:
        if normT in (_normalizeDeskToken(spec.id), _normalizeDeskToken(spec.name)):
            return spec.id
    return None


def _matchPresetInstrumentId(trackName: str, instId: str, preset: InstrumentationPreset) -> str | None:
    lowT, lowI = trackName.strip().lower(), instId.strip().lower()
    if {s.id for s in preset.instruments} == {"piano_rh", "piano_lh"} and (lowT == "piano" or "piano" in lowI):
        return "piano"
    byName = _matchByNameOrToken(trackName, preset)
    if byName is not None:
        return byName
    soundMatches = [s.id for s in preset.instruments if s.musicxmlSound.lower() == lowI]
    if len(soundMatches) == 1:
        return soundMatches[0]
    if "piano" in lowI:
        return "piano"
    return soundMatches[0] if soundMatches else None


def _matchTrackGainAndPan(
    trackName: str,
    instId: str,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
) -> tuple[float, float]:
    """Compute calibrated track `volumeDb` and stereo stage `balance` for one `.mscx` Part."""
    matchedPresetId = _matchPresetInstrumentId(trackName, instId, preset)
    gainLin = 1.0
    if not graph.mixerBypassed and graph.instrumentGains:
        if matchedPresetId is not None and matchedPresetId in graph.instrumentGains:
            gainLin = _requireFiniteFloat(f"instrumentGains[{matchedPresetId!r}]", graph.instrumentGains[matchedPresetId])
        elif matchedPresetId == "piano":
            rhG = _requireFiniteFloat("instrumentGains['piano_rh']", graph.instrumentGains.get("piano_rh", 1.0))
            lhG = _requireFiniteFloat("instrumentGains['piano_lh']", graph.instrumentGains.get("piano_lh", 1.0))
            if rhG <= 0.0 or lhG <= 0.0:
                raise ValueError(f"Piano RH/LH gains must be > 0, got rh={rhG!r}, lh={lhG!r}")
            gainLin = 0.5 * (rhG + lhG)

    if not math.isfinite(gainLin) or gainLin <= 0.0:
        raise ValueError(f"Instrument gain must be finite and > 0, got {gainLin!r}")
    volDb = float(np.clip(20.0 * math.log10(max(0.25, gainLin)), -9.0, 6.0))
    pan = _resolveStagePan(matchedPresetId)
    return round(volDb, 2), round(pan, 3)


def apply3bandEqTiltPcm(
    audio: np.ndarray,
    sampleRate: int,
    lowShelfDb: float = 0.0,
    midGainDb: float = 0.0,
    trebleShelfDb: float = 0.0,
) -> np.ndarray:
    """
    Zero-phase 3-band acoustic EQ matching `GaussNewtonSolver._cqt3bandEqCurve` (Low < 250 Hz,
    Mid 250..2000 Hz, Treble > 2000 Hz) across mono `(N,)` and stereo `(N, C)` / `(C, N)` PCM.
    """
    sr = _requireFiniteFloat("sampleRate", sampleRate)
    if sr <= 0.0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate!r}")
    loDb = _requireFiniteFloat("lowShelfDb", lowShelfDb)
    miDb = _requireFiniteFloat("midGainDb", midGainDb)
    hiDb = _requireFiniteFloat("trebleShelfDb", trebleShelfDb)

    arr = np.asarray(audio, dtype=np.float64)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("audio contains non-finite values (NaN or Inf)")
    if arr.ndim not in (1, 2):
        raise ValueError(f"audio must be 1D or 2D, got shape {arr.shape}")

    timeAxis = 0 if (arr.ndim == 1 or (arr.shape[1] <= 8 and arr.shape[0] >= arr.shape[1])) else 1
    nSamples = arr.shape[timeAxis]
    if nSamples == 0 or (abs(loDb) < 0.05 and abs(miDb) < 0.05 and abs(hiDb) < 0.05):
        return arr.astype(np.float32, copy=False)

    freqs = np.fft.rfftfreq(nSamples, d=1.0 / sr)
    eqGain = _cqt3bandEqCurve(
        freqs,
        float(np.clip(loDb, -10.0, 10.0)),
        float(np.clip(miDb, -8.0, 8.0)),
        float(np.clip(hiDb, -12.0, 12.0)),
    )
    spec = np.fft.rfft(arr, axis=timeAxis)
    gainView = eqGain if arr.ndim == 1 else (eqGain[:, None] if timeAxis == 0 else eqGain[None, :])
    y = np.fft.irfft(spec * gainView, n=nSamples, axis=timeAxis)

    peak = float(np.max(np.abs(y)))
    if peak > 0.98:
        y = y * (0.98 / peak)
    return y.astype(np.float32)


def _copyDeterministicZipInfo(info: zipfile.ZipInfo) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(filename=info.filename, date_time=_DETERMINISTIC_ZIP_DATE)
    zi.compress_type = info.compress_type
    zi.external_attr = info.external_attr
    zi.create_system = info.create_system
    zi.extra = info.extra
    zi.comment = info.comment
    zi.flag_bits = info.flag_bits
    return zi


def _buildAuxList(existingAudioCfg: dict[str, Any], mix: VirtualAcousticMixTarget) -> list[dict[str, Any]]:
    rawAux = existingAudioCfg.get("aux")
    auxList = [dict(a) for a in rawAux if isinstance(a, dict)] if isinstance(rawAux, list) and rawAux else [{}]
    aux0 = dict(auxList[0])
    aux0Out = dict(aux0.get("out") or {})
    fxChain = dict(aux0Out.get("fxChain") or {}) if isinstance(aux0Out.get("fxChain"), dict) else {}
    fxChain["0"] = {
        "active": True,
        "chainOrder": 0,
        "resourceMeta": {
            "attributes": {"hasNativeEditorSupport": "true"},
            "id": "Muse Reverb",
            "type": "muse_plugin",
            "vendor": "Muse",
        },
        "unitConfiguration": {
            "rt60Sec": float(mix.hallRt60Sec),
            "hfDampingRatio": float(mix.hfDampingRatio),
            "wetDryRatio": float(mix.wetDryRatio),
        },
    }
    aux0Out["balance"] = float(aux0Out.get("balance", 0.0))
    aux0Out["fxChain"] = fxChain
    aux0Out["volumeDb"] = float(mix.reverbAuxReturnDb)
    aux0["out"] = aux0Out
    aux0.setdefault("soloMuteState", {"mute": False, "solo": False})
    auxList[0] = aux0
    return auxList


def _buildMergedTrackEntry(
    pid: str,
    instId: str,
    tname: str,
    existingTrack: dict[str, Any] | None,
    auxCount: int,
    mix: VirtualAcousticMixTarget,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    isGrandPiano: bool,
) -> dict[str, Any]:
    volDb, pan = _matchTrackGainAndPan(tname, instId, graph, preset)
    merged = dict(existingTrack) if isinstance(existingTrack, dict) else {}
    outObj = dict(merged.get("out") or {}) if isinstance(merged.get("out"), dict) else {}
    # Avoid double-applying instrumentGains when ScoreXMLAssembler already baked non-zero <volume> on ensemble
    existingVol = outObj.get("volumeDb")
    hasBakedVol = isinstance(existingVol, (int, float)) and not isinstance(existingVol, bool) and abs(float(existingVol)) > 1e-6
    finalVol = float(existingVol) if (not isGrandPiano and hasBakedVol) else float(volDb)

    rawSends = outObj.get("auxSends")
    sends: list[dict[str, Any]] = [
        dict(s) for s in rawSends if isinstance(s, dict)
    ] if isinstance(rawSends, list) else []
    while len(sends) < auxCount:
        sends.append({"active": True, "signalAmount": 0.0})
    sends = sends[:auxCount]
    sends[0] = {"active": True, "signalAmount": float(mix.reverbAuxSend)}

    outObj["auxSends"] = sends
    outObj["balance"] = float(pan)
    outObj.setdefault("fxChain", {})
    outObj["volumeDb"] = finalVol
    merged["instrumentId"] = instId
    merged["partId"] = str(pid)
    merged["out"] = outObj
    merged.setdefault("soloMuteState", {"mute": False, "solo": False})
    return merged


def _atomicWriteAdaptedZip(
    dst: Path, entries: list[tuple[zipfile.ZipInfo, bytes]], newAudioBytes: bytes,
) -> None:
    fd, tmpStr = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.stem}.", suffix=".mscz.adptmp")
    os.close(fd)
    tmpPath = Path(tmpStr)
    try:
        wroteAudio = False
        with zipfile.ZipFile(tmpPath, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for info, data in entries:
                zi = _copyDeterministicZipInfo(info)
                if info.filename.lower() == "audiosettings.json":
                    zout.writestr(zi, newAudioBytes)
                    wroteAudio = True
                else:
                    zout.writestr(zi, data)
            if not wroteAudio:
                ziNew = zipfile.ZipInfo("audiosettings.json", date_time=_DETERMINISTIC_ZIP_DATE)
                ziNew.compress_type = zipfile.ZIP_DEFLATED
                zout.writestr(ziNew, newAudioBytes)
        os.replace(tmpPath, dst)
    except Exception:
        if tmpPath.exists():
            tmpPath.unlink()
        raise


_MUSEFX_PROEQ_PATHS: tuple[Path, ...] = (
    Path(r"C:\Program Files\Common Files\VST3\MuseFX\ProEQ.vst3"),
    Path("/Library/Audio/Plug-Ins/VST3/MuseFX/ProEQ.vst3"),
)


def hasInstalledMuseFxEq() -> bool:
    """Return True when the native MuseFX ProEQ VST3 plugin binary is installed locally."""
    return any(p.exists() for p in _MUSEFX_PROEQ_PATHS)


def buildMuseFxProEqChainEntry(
    lowShelfDb: float,
    midGainDb: float,
    trebleShelfDb: float,
    chainOrder: int = 0,
) -> dict[str, Any]:
    """Build MuseScore 4 `audiosettings.json` `fxChain` entry for MuseFX `ProEQ` (`vst_plugin`, JUCE `VC2!` state)."""
    lo = float(np.clip(_requireFiniteFloat("lowShelfDb", lowShelfDb), -12.0, 12.0))
    mi = float(np.clip(_requireFiniteFloat("midGainDb", midGainDb), -12.0, 12.0))
    hi = float(np.clip(_requireFiniteFloat("trebleShelfDb", trebleShelfDb), -12.0, 12.0))
    xmlBytes = (
        f'<Plugin Version="1">'
        f'<PARAM id="GainLow" value="{lo:.3f}"/>'
        f'<PARAM id="GainLowMids" value="{0.5 * (lo + mi):.3f}"/>'
        f'<PARAM id="GainMids" value="{mi:.3f}"/>'
        f'<PARAM id="GainHigh" value="{hi:.3f}"/>'
        f"</Plugin>"
    ).encode("utf-8")
    blob = b"VC2!" + struct.pack("<I", len(xmlBytes)) + xmlBytes + b"\x00"
    return {
        "active": True,
        "chainOrder": int(chainOrder),
        "resourceMeta": {
            "attributes": {"categories": "Fx|EQ"},
            "hasNativeEditorSupport": True,
            "id": "ProEQ",
            "type": "vst_plugin",
            "vendor": "MuseFX",
        },
        "unitConfiguration": {
            "componentState": base64.b64encode(blob).decode("ascii"),
        },
    }


def _loadExistingAudioCfg(entries: list[tuple[zipfile.ZipInfo, bytes]], dst: Path) -> dict[str, Any]:
    for info, data in entries:
        if info.filename.lower() == "audiosettings.json":
            try:
                parsed = json.loads(data.decode("utf-8"), parse_constant=_rejectNonFiniteJson)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Corrupt audiosettings.json in {dst}: {exc}") from exc
            return parsed if isinstance(parsed, dict) else {}
    return {}


def _buildMasterAudioObj(
    existingAudioCfg: dict[str, Any],
    mix: VirtualAcousticMixTarget,
    attachMuseFxEq: bool,
) -> tuple[dict[str, Any], bool]:
    masterObj = dict(existingAudioCfg.get("master") or {})
    masterObj.setdefault("balance", 0.0)
    masterObj["volumeDb"] = float(mix.masterVolumeDb)
    rawFx = masterObj.get("fxChain")
    masterFx = dict(rawFx) if isinstance(rawFx, dict) else {}
    hasEqTilt = abs(mix.lowShelfDb) >= 0.1 or abs(mix.midGainDb) >= 0.1 or abs(mix.trebleShelfDb) >= 0.1
    eqAttached = False
    if attachMuseFxEq and hasEqTilt and hasInstalledMuseFxEq():
        # shortcut: MS4 4.7.8 headless -j VstAudioClient races & crashes 0xC0000005 on VST3 teardown; upgrade to default True once MS4 CLI fixes sync VST3 init/teardown
        masterFx["0"] = buildMuseFxProEqChainEntry(mix.lowShelfDb, mix.midGainDb, mix.trebleShelfDb, chainOrder=0)
        eqAttached = True
    masterObj["fxChain"] = masterFx
    return masterObj, eqAttached


def adaptMsczVirtualAcoustics(
    msczPath: str | Path,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    hallProfile: HallAcousticProfile | None = None,
    mixTarget: VirtualAcousticMixTarget | None = None,
    soundProfile: str = "MuseSounds",
    attachMuseFxEq: bool = False,
) -> MuseScoreAdapterReport:
    """Surgically update `audiosettings.json` inside `.mscz`, preserving MuseSounds patches & deterministic ZIP."""
    dst = Path(msczPath)
    if not dst.exists():
        raise FileNotFoundError(f"MSCZ archive not found for virtual acoustic adaptation: {dst}")

    mix = _extractMixTarget(graph, hallProfile=hallProfile, mixTarget=mixTarget)
    with zipfile.ZipFile(dst, "r") as zin:
        entries = [(info, zin.read(info.filename)) for info in zin.infolist()]

    mscxBytes = _selectRootMscxBytes(entries, dst)
    existingAudioCfg = _loadExistingAudioCfg(entries, dst)
    parts = _extractPartsFromMscx(mscxBytes, dst)
    auxList = _buildAuxList(existingAudioCfg, mix)
    rawTracks = existingAudioCfg.get("tracks")
    existingTracksByPid = {
        str(tr["partId"]): tr
        for tr in (rawTracks if isinstance(rawTracks, list) else ())
        if isinstance(tr, dict) and tr.get("partId") is not None
    }
    isGrandPiano = {s.id for s in preset.instruments} == {"piano_rh", "piano_lh"}
    tracksList = [
        _buildMergedTrackEntry(
            pid, instId, tname, existingTracksByPid.get(str(pid)),
            len(auxList), mix, graph, preset, isGrandPiano,
        )
        for pid, instId, tname in parts
    ]
    masterObj, eqAttached = _buildMasterAudioObj(existingAudioCfg, mix, attachMuseFxEq)
    newAudioCfg = {
        **existingAudioCfg, "activeSoundProfile": soundProfile,
        "aux": auxList, "master": masterObj, "tracks": tracksList,
    }
    _atomicWriteAdaptedZip(dst, entries, (json.dumps(newAudioCfg, indent=4, allow_nan=False) + "\n").encode("utf-8"))
    return MuseScoreAdapterReport(
        msczPath=dst, partsConfigured=len(tracksList), activeSoundProfile=soundProfile,
        reverbAuxSend=mix.reverbAuxSend, reverbAuxReturnDb=mix.reverbAuxReturnDb,
        masterVolumeDb=mix.masterVolumeDb, lowShelfDb=mix.lowShelfDb, midGainDb=mix.midGainDb,
        trebleShelfDb=mix.trebleShelfDb, musefxEqAttached=eqAttached,
    )
