from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.OracleProbeXml import (
    _BEAT_TYPE_MAP,
    _DYNAMIC_MIDI_VEL,
    DEFAULT_MS4_BATCH_TIMEOUT_SEC,
    DEFAULT_MS4_CONVERT_TIMEOUT_SEC,
    _resolveProbePitches,
    _sanitizeFilenameToken,
    _validateRenderedOutput,
    _validateTimeoutSec,
    buildCalibrationProbeMusicxml,
)
from engine.calibration.OracleTemplates import (
    _shiftCqtVector,
    _sliceProbeWavIntoTemplates,
    computeCqtMagnitude,
    midiToStepAlterOctave,
)
from engine.Config import CQTConfig, CalibrationConfig, resolveMusescorePath
from engine.ingress.CodecProfile import (
    applyForwardCodecFile,
    computeEmpiricalCodecWeights,
)
from engine.Schema import DeTailRecord, InstrumentSpec, InstrumentationPreset
from engine.spectral.CQTNMF import estimateAudioTuningBins, tuningBinsToA4Hz

_SINGLE_LOSSY_CODECS: frozenset[str] = frozenset(
    {"youtube_opus128", "youtube_aac128", "tiktok_aac96", "repost_mp3_128"}
)


def _shiftSingleTemplate(
    p: int, refPitch: int, entry: tuple[DeTailRecord, np.ndarray, np.ndarray], binsPerOctave: int
) -> tuple[DeTailRecord, np.ndarray, np.ndarray]:
    baseRec, baseSus, baseTail = entry
    delta = p - refPitch
    ratio = 2.0 ** (delta / 12.0)
    data = baseRec.model_dump(by_alias=False)
    data["midiPitch"] = p
    data["spectralCentroidHz"] = round(baseRec.spectralCentroidHz * ratio, 2)
    data["sustainCqtNorm"] = round(baseRec.sustainCqtNorm / (ratio ** 0.5), 6)
    data["tailCqtNorm"] = round(baseRec.tailCqtNorm / (ratio ** 0.5), 6)
    return (
        DeTailRecord.model_validate(data),
        _shiftCqtVector(baseSus, delta, binsPerOctave),
        _shiftCqtVector(baseTail, delta, binsPerOctave),
    )


def _blendMidpointTemplates(
    p: int,
    loPitch: int,
    hiPitch: int,
    loEntry: tuple[DeTailRecord, np.ndarray, np.ndarray],
    hiEntry: tuple[DeTailRecord, np.ndarray, np.ndarray],
    binsPerOctave: int,
) -> tuple[DeTailRecord, np.ndarray, np.ndarray]:
    loRec, loSus, loTail = _shiftSingleTemplate(p, loPitch, loEntry, binsPerOctave)
    hiRec, hiSus, hiTail = _shiftSingleTemplate(p, hiPitch, hiEntry, binsPerOctave)
    susMix, tailMix = 0.5 * (loSus + hiSus), 0.5 * (loTail + hiTail)
    sNorm, tNorm = float(np.linalg.norm(susMix)), float(np.linalg.norm(tailMix))
    susUnit = (susMix / sNorm) if sNorm > 1e-12 else susMix
    tailUnit = (tailMix / tNorm) if tNorm > 1e-12 else tailMix
    hLen = min(len(loRec.harmonicRatios), len(hiRec.harmonicRatios))
    hMix = [round(0.5 * (loRec.harmonicRatios[i] + hiRec.harmonicRatios[i]), 6) for i in range(hLen)]
    data = loRec.model_dump(by_alias=False)
    data.update({
        "spectralCentroidHz": round(0.5 * (loRec.spectralCentroidHz + hiRec.spectralCentroidHz), 2),
        "attackRms": round(0.5 * (loRec.attackRms + hiRec.attackRms), 6),
        "sustainRms": round(0.5 * (loRec.sustainRms + hiRec.sustainRms), 6),
        "sustainCqtNorm": round(0.5 * (loRec.sustainCqtNorm + hiRec.sustainCqtNorm), 6),
        "tailCqtNorm": round(0.5 * (loRec.tailCqtNorm + hiRec.tailCqtNorm), 6),
        "tailDecaySec": round(0.5 * (loRec.tailDecaySec + hiRec.tailDecaySec), 6),
        "harmonicRatios": hMix,
    })
    return DeTailRecord.model_validate(data), susUnit, tailUnit


def _expandSemitoneTemplates(
    measured: dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]],
    probePitches: list[int],
    targetPitches: list[int],
    binsPerOctave: int,
) -> list[tuple[DeTailRecord, np.ndarray, np.ndarray]]:
    if not measured:
        raise ValueError("Cannot expand semitone templates: measured dictionary is empty.")
    availPitches = sorted(measured.keys())
    out: list[tuple[DeTailRecord, np.ndarray, np.ndarray]] = []
    for p in targetPitches:
        if p in measured:
            out.append(measured[p])
            continue
        minDist = min(abs(ref - p) for ref in availPitches)
        tied = [ref for ref in availPitches if abs(ref - p) == minDist]
        if len(tied) >= 2:
            out.append(_blendMidpointTemplates(p, tied[0], tied[-1], measured[tied[0]], measured[tied[-1]], binsPerOctave))
        else:
            out.append(_shiftSingleTemplate(p, tied[0], measured[tied[0]], binsPerOctave))
    return out


def _renderProbeJobs(
    jobList: list[tuple[Path, Path]],
    maxPitches: int,
    mscore: Path,
    timeoutSec: int = DEFAULT_MS4_BATCH_TIMEOUT_SEC,
) -> None:
    tSec = _validateTimeoutSec(timeoutSec)
    if len(jobList) >= 2 and maxPitches >= 40:
        resolvedJobs = [(Path(x).resolve(), Path(w).resolve()) for x, w in jobList]
        for xmlRes, _ in resolvedJobs:
            if not xmlRes.is_file():
                raise FileNotFoundError(f"Calibration probe MusicXML not found: {xmlRes}")
        for xmlRes, wavRes in resolvedJobs:
            wavRes.parent.mkdir(parents=True, exist_ok=True)
            if wavRes.is_file():
                wavRes.unlink()
            try:
                res = subprocess.run(
                    [str(mscore), "-o", str(wavRes), str(xmlRes)],
                    capture_output=True, text=True, timeout=tSec, check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"MuseScore 4 probe render timed out after {tSec:.0f}s for '{xmlRes.name}'") from exc
            if res.returncode != 0:
                raise RuntimeError(
                    f"MuseScore 4 failed rendering calibration probe '{xmlRes.name}' (rc={res.returncode}): "
                    f"{res.stderr.strip() or res.stdout.strip()}"
                )
            err = _validateRenderedOutput(wavRes)
            if err is not None:
                raise RuntimeError(f"MuseScore 4 produced invalid probe WAV for '{xmlRes.name}': {err}")
    else:
        runMusescoreBatch(jobList, musescorePath=mscore, timeoutSec=max(int(tSec), 600))


def _measureAndStoreTuning(
    jobList: list[tuple[Path, Path]],
    ccfg: CQTConfig,
    ffmpegPath: Path | None,
    store: DeTailStore,
    presetName: str,
    dynamics: tuple[str, ...],
) -> float:
    if not jobList:
        return store.loadSynTuningBins(presetName)
    rawTunings = [
        float(
            estimateAudioTuningBins(
                applyForwardCodecFile(wavP, codecProfile="none", sampleRate=ccfg.sampleRate, ffmpegPath=ffmpegPath)[0],
                ccfg,
            )
        )
        for _, wavP in jobList
    ]
    finiteTunings = [t for t in rawTunings if math.isfinite(t)]
    synTuningBins = float(np.median(finiteTunings)) if finiteTunings else 0.0
    synA4Hz = tuningBinsToA4Hz(synTuningBins, binsPerOctave=ccfg.binsPerOctave)
    store.saveMeta(presetName, "syn_tuning_bins", f"{synTuningBins:.6f}")
    store.saveMeta(presetName, "syn_reference_a4_hz", f"{synA4Hz:.2f}")
    existingRaw = store.loadMeta(presetName, "calibrated_dynamics") or ""
    existingDyns = [d.strip() for d in existingRaw.split(",") if d.strip()]
    mergedDyns = list(dict.fromkeys([*existingDyns, *dynamics]))
    store.saveMeta(presetName, "calibrated_dynamics", ",".join(mergedDyns))
    return synTuningBins


def runMusescoreBatch(
    jobs: list[tuple[Path, Path]],
    musescorePath: Path | None = None,
    timeoutSec: int = DEFAULT_MS4_BATCH_TIMEOUT_SEC,
) -> list[Path]:
    """Execute multiple MuseScore 4 conversions/renders in a single `-j batch.json` invocation."""
    if not jobs:
        return []
    tSec = _validateTimeoutSec(timeoutSec)
    mscore = resolveMusescorePath(musescorePath)

    # Pass 1: validate ALL inputs before creating any directory or unlinking any existing output
    resolvedPairs: list[tuple[Path, Path, Path]] = []
    for src, dst in jobs:
        srcRes = Path(src).resolve()
        if not srcRes.is_file():
            raise FileNotFoundError(f"MuseScore 4 batch input not found: {srcRes}")
        dstRes = Path(dst).resolve()
        if dstRes.is_dir():
            raise IsADirectoryError(f"MuseScore 4 batch output is a directory: {dstRes}")
        resolvedPairs.append((srcRes, dstRes, dst))

    # Pass 2: prepare output destinations and build batch payload
    payload = []
    outputs: list[Path] = []
    for srcRes, dstRes, origDst in resolvedPairs:
        dstRes.parent.mkdir(parents=True, exist_ok=True)
        if dstRes.is_file():
            dstRes.unlink()
        payload.append({"in": str(srcRes), "out": str(dstRes)})
        outputs.append(origDst)

    with tempfile.TemporaryDirectory(prefix="smm_ms4_batch_") as tmpdir:
        batchJson = Path(tmpdir) / "batch.json"
        batchJson.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            res = subprocess.run(
                [str(mscore), "-j", str(batchJson)], capture_output=True, text=True, timeout=tSec, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"MuseScore 4 batch timed out after {tSec:.0f}s") from exc
        if res.returncode != 0:
            raise RuntimeError(
                f"MuseScore 4 batch failed (rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )
        invalid = [err for p in outputs if (err := _validateRenderedOutput(p)) is not None]
        if invalid:
            raise RuntimeError(f"MuseScore 4 batch produced invalid outputs: {'; '.join(invalid)}")
    return outputs


def convertMusicxmlToMscz(
    musicxmlPath: str | Path,
    msczPath: str | Path,
    musescorePath: Path | None = None,
    timeoutSec: int = DEFAULT_MS4_CONVERT_TIMEOUT_SEC,
) -> Path:
    """Convert MusicXML 4.0 cleanly to native MuseScore 4 `.mscz`."""
    tSec = _validateTimeoutSec(timeoutSec)
    mscore = resolveMusescorePath(musescorePath)
    src, dst = Path(musicxmlPath).resolve(), Path(msczPath).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"MusicXML input not found: {src}")
    if dst.is_dir():
        raise IsADirectoryError(f"MusicXML output path is a directory: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        dst.unlink()
    try:
        res = subprocess.run(
            [str(mscore), "-o", str(dst), str(src)], capture_output=True, text=True, timeout=tSec, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"MuseScore 4 conversion timed out after {tSec:.0f}s for '{src}'") from exc
    if res.returncode != 0:
        raise RuntimeError(
            f"MuseScore 4 failed converting '{src}' to '{dst}' (rc={res.returncode}): "
            f"{res.stderr.strip() or res.stdout.strip()}"
        )
    err = _validateRenderedOutput(dst)
    if err is not None:
        raise RuntimeError(f"MuseScore 4 produced invalid output for '{src}': {err}")
    return dst


def calibratePreset(
    preset: InstrumentationPreset,
    store: DeTailStore,
    cqtCfg: CQTConfig | None = None,
    calCfg: CalibrationConfig | None = None,
    musescorePath: Path | None = None,
    ffmpegPath: Path | None = None,
    pitchesByInstrument: dict[str, list[int]] | None = None,
) -> int:
    """Calibrate every instrument in `preset` via the unified tuning/OOM-guarded calibration pipeline."""
    kcfg = calCfg or CalibrationConfig()
    counts = calibratePresetMultiDynamic(
        preset=preset,
        store=store,
        dynamics=(kcfg.probeDynamic,),
        codecProfiles=(kcfg.youtubeCodec,),
        cqtCfg=cqtCfg,
        calCfg=kcfg,
        musescorePath=musescorePath,
        ffmpegPath=ffmpegPath,
        pitchesByInstrument=pitchesByInstrument,
    )
    return int(counts.get(kcfg.youtubeCodec, 0))


def _prepareMultiDynamicJobs(
    preset: InstrumentationPreset,
    dynamics: tuple[str, ...],
    step: int,
    baseKcfg: CalibrationConfig,
    pitchesByInstrument: dict[str, list[int]] | None,
    tmp: Path,
) -> tuple[list[tuple[Path, Path]], list[tuple[InstrumentSpec, str, list[int], list[int], Path]]]:
    uniqueJobs: dict[tuple[object, ...], tuple[Path, Path]] = {}
    probeMeta: list[tuple[InstrumentSpec, str, list[int], list[int], Path]] = []
    for dyn in dynamics:
        for inst in preset.instruments:
            probePitches, targetPitches = _resolveProbePitches(inst, step, pitchesByInstrument)
            midiChannel = 10 if inst.clefSign == "percussion" else 1
            sig: tuple[object, ...] = (
                dyn, inst.family, inst.name, inst.musicxmlSound,
                int(inst.midiProgram), inst.clefSign, int(inst.clefLine),
                midiChannel, int(getattr(inst, "transposeSemitones", 0) or 0), tuple(probePitches),
            )
            if sig not in uniqueJobs:
                xmlStr = buildCalibrationProbeMusicxml(
                    inst, probePitches, baseKcfg.probeBpm, baseKcfg.noteDurationBeats, baseKcfg.tailRestBeats, dyn
                )
                xp = tmp / f"probe_{len(uniqueJobs):02d}_{_sanitizeFilenameToken(inst.id)}_{_sanitizeFilenameToken(dyn)}.musicxml"
                wp = tmp / f"probe_{len(uniqueJobs):02d}_{_sanitizeFilenameToken(inst.id)}_{_sanitizeFilenameToken(dyn)}.wav"
                xp.write_text(xmlStr, encoding="utf-8")
                uniqueJobs[sig] = (xp, wp)
            probeMeta.append((inst, dyn, probePitches, targetPitches, uniqueJobs[sig][1]))
    return list(uniqueJobs.values()), probeMeta


def _saveCalibratedCodecWeights(
    store: DeTailStore,
    presetName: str,
    codecProfiles: tuple[str, ...],
    socialEntries: list[tuple[np.ndarray, list[str]]],
    ccfg: CQTConfig,
) -> None:
    if socialEntries:
        commonChannels = list(socialEntries[0][1])
        for _, chs in socialEntries[1:]:
            chSet = set(chs)
            commonChannels = [c for c in commonChannels if c in chSet]
        if len(commonChannels) < 2:
            raise ValueError(
                f"Social channel stacks for preset='{presetName}' share fewer than 2 common channels: {commonChannels}"
            )
        aligned = []
        for stack, chs in socialEntries:
            if stack.shape[1] != ccfg.nBins:
                raise ValueError(f"Social stack bin mismatch for preset='{presetName}': {stack.shape[1]} != {ccfg.nBins}")
            idxOrder = [chs.index(c) for c in commonChannels]
            aligned.append(stack[idxOrder, :, :])
        empWeights = computeEmpiricalCodecWeights(np.concatenate(aligned, axis=2), ccfg)
        store.saveCodecWeights(presetName, "social_lossy_mix", empWeights, commonChannels)

    # Pure empirical reliability (np.ones for M=1) so downstream computeCodecCqtWeights applies analytical curve ONCE
    onesEmp = np.ones(ccfg.nBins, dtype=np.float64)
    for codec in codecProfiles:
        if codec in _SINGLE_LOSSY_CODECS:
            store.saveCodecWeights(presetName, codec, onesEmp, [codec])


def calibratePresetMultiDynamic(
    preset: InstrumentationPreset,
    store: DeTailStore,
    dynamics: tuple[str, ...] = ("p", "mf", "f"),
    codecProfiles: tuple[str, ...] = ("none", "social_lossy_mix"),
    cqtCfg: CQTConfig | None = None,
    calCfg: CalibrationConfig | None = None,
    musescorePath: Path | None = None,
    ffmpegPath: Path | None = None,
    pitchesByInstrument: dict[str, list[int]] | None = None,
) -> dict[str, int]:
    """Calibrate every instrument in `preset` across dynamic layers onto canonical A4=440 CQT grid."""
    ccfg = cqtCfg or CQTConfig()
    baseKcfg = calCfg or CalibrationConfig()
    step = max(1, int(baseKcfg.pitchStepSemitones))
    mscore = resolveMusescorePath(musescorePath)

    with tempfile.TemporaryDirectory(prefix="smm_cal_multi_") as tmpdir:
        tmp = Path(tmpdir)
        jobList, probeMeta = _prepareMultiDynamicJobs(preset, dynamics, step, baseKcfg, pitchesByInstrument, tmp)
        _renderProbeJobs(jobList, max((len(pm[2]) for pm in probeMeta), default=0), mscore)
        synTuningBins = _measureAndStoreTuning(jobList, ccfg, ffmpegPath, store, preset.name, dynamics)

        countsByKey: dict[str, int] = {}
        socialEntries: list[tuple[np.ndarray, list[str]]] = []
        slicedCache: dict[tuple[str, Path], tuple[dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]], np.ndarray | None, list[str]]] = {}

        for codec in codecProfiles:
            allItems: list[tuple[DeTailRecord, np.ndarray, np.ndarray]] = []
            for inst, dyn, probePitches, targetPitches, wavPath in probeMeta:
                cacheK = (codec, wavPath)
                if cacheK not in slicedCache:
                    kcfgD = CalibrationConfig.model_validate(
                        {**baseKcfg.model_dump(by_alias=False), "probeDynamic": dyn, "youtubeCodec": codec}
                    )
                    slicedCache[cacheK] = _sliceProbeWavIntoTemplates(
                        inst, probePitches, wavPath, ccfg, kcfgD, ffmpegPath=ffmpegPath, probeTuningBins=synTuningBins
                    )
                    if slicedCache[cacheK][1] is not None and codec == "social_lossy_mix":
                        socialEntries.append((slicedCache[cacheK][1], list(slicedCache[cacheK][2])))
                measuredRaw, _, _ = slicedCache[cacheK]
                measured = {p: (rec.model_copy(update={"instrumentId": inst.id}), s, t) for p, (rec, s, t) in measuredRaw.items()}
                allItems.extend(_expandSemitoneTemplates(measured, probePitches, targetPitches, ccfg.binsPerOctave))
            countsByKey[codec] = store.upsertMany(preset.name, allItems)

        _saveCalibratedCodecWeights(store, preset.name, codecProfiles, socialEntries, ccfg)
        return countsByKey


__all__ = [
    "DEFAULT_MS4_BATCH_TIMEOUT_SEC",
    "DEFAULT_MS4_CONVERT_TIMEOUT_SEC",
    "_BEAT_TYPE_MAP",
    "_DYNAMIC_MIDI_VEL",
    "_validateRenderedOutput",
    "buildCalibrationProbeMusicxml",
    "calibratePreset",
    "calibratePresetMultiDynamic",
    "computeCqtMagnitude",
    "convertMusicxmlToMscz",
    "midiToStepAlterOctave",
    "runMusescoreBatch",
]
