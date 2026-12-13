from __future__ import annotations

import json
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.OracleTemplates import (
    _extractHarmonicRatios,
    _estimateTailDecaySec,
    _shiftCqtVector,
    _sliceProbeAudioIntoTemplates,
    _sliceProbeWavIntoTemplates,
    computeCqtMagnitude,
    midiToStepAlterOctave,
)
from engine.Config import CQTConfig, CalibrationConfig, resolveMusescorePath
from engine.ingress.CodecProfile import applyForwardCodecFile, computeEmpiricalCodecWeights
from engine.Schema import DeTailRecord, InstrumentSpec, InstrumentationPreset
from engine.spectral.CQTNMF import estimateAudioTuningBins, tuningBinsToA4Hz


def _resolveProbePitches(
    inst: InstrumentSpec,
    step: int,
    pitchesByInstrument: dict[str, list[int]] | None,
) -> tuple[list[int], list[int]]:
    if pitchesByInstrument and inst.id in pitchesByInstrument:
        probePitches = sorted(set(pitchesByInstrument[inst.id]))
        return probePitches, probePitches
    probePitches = list(range(inst.midiMin, inst.midiMax + 1, step))
    if probePitches[-1] != inst.midiMax:
        probePitches.append(inst.midiMax)
    return probePitches, list(range(inst.midiMin, inst.midiMax + 1))


def _expandSemitoneTemplates(
    measured: dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]],
    probePitches: list[int],
    targetPitches: list[int],
    binsPerOctave: int,
) -> list[tuple[DeTailRecord, np.ndarray, np.ndarray]]:
    out: list[tuple[DeTailRecord, np.ndarray, np.ndarray]] = []
    for p in targetPitches:
        if p in measured:
            out.append(measured[p])
            continue
        nearest = min(probePitches, key=lambda ref: abs(ref - p))
        baseRec, baseSus, baseTail = measured[nearest]
        delta = p - nearest
        ratio = 2.0 ** (delta / 12.0)
        interpRec = baseRec.model_copy(
            update={
                "midiPitch": p,
                "spectralCentroidHz": round(baseRec.spectralCentroidHz * ratio, 2),
                "sustainCqtNorm": round(baseRec.sustainCqtNorm / (ratio ** 0.5), 6),
            }
        )
        out.append(
            (interpRec, _shiftCqtVector(baseSus, delta, binsPerOctave), _shiftCqtVector(baseTail, delta, binsPerOctave))
        )
    return out


def _renderProbeJobs(
    jobList: list[tuple[Path, Path]],
    maxPitches: int,
    mscore: Path,
) -> None:
    if len(jobList) >= 2 and maxPitches >= 40:
        for xmlP, wavP in jobList:
            res = subprocess.run(
                [str(mscore), "-o", str(wavP.resolve()), str(xmlP.resolve())],
                capture_output=True, text=True, timeout=300, check=False,
            )
            if not wavP.exists() or wavP.stat().st_size == 0:
                raise RuntimeError(
                    f"MuseScore 4 failed rendering calibration probe '{xmlP.name}' (rc={res.returncode}): "
                    f"{res.stderr.strip() or res.stdout.strip()}"
                )
    else:
        runMusescoreBatch(jobList, musescorePath=mscore, timeoutSec=600)


def _measureAndStoreTuning(
    jobList: list[tuple[Path, Path]],
    ccfg: CQTConfig,
    ffmpegPath: Path | None,
    store: DeTailStore,
    presetName: str,
    dynamics: tuple[str, ...],
) -> float:
    probeTunings = [
        estimateAudioTuningBins(
            applyForwardCodecFile(wavP, codecProfile="none", sampleRate=ccfg.sampleRate, ffmpegPath=ffmpegPath)[0],
            ccfg,
        )
        for _, wavP in jobList
    ]
    synTuningBins = float(np.median(probeTunings)) if probeTunings else 0.0
    synA4Hz = tuningBinsToA4Hz(synTuningBins, binsPerOctave=ccfg.binsPerOctave)
    store.saveMeta(presetName, "syn_tuning_bins", f"{synTuningBins:.6f}")
    store.saveMeta(presetName, "syn_reference_a4_hz", f"{synA4Hz:.2f}")
    store.saveMeta(presetName, "calibrated_dynamics", ",".join(dynamics))
    return synTuningBins


def _appendProbeSetupAttributes(
    measure: ET.Element,
    divisions: int,
    beatsPerMeasure: int,
    instrument: InstrumentSpec,
    bpm: float,
    dynamic: str,
) -> None:
    attr = ET.SubElement(measure, "attributes")
    ET.SubElement(attr, "divisions").text = str(divisions)
    ET.SubElement(ET.SubElement(attr, "key"), "fifths").text = "0"
    timeEl = ET.SubElement(attr, "time")
    ET.SubElement(timeEl, "beats").text = str(beatsPerMeasure)
    ET.SubElement(timeEl, "beat-type").text = "4"
    clef = ET.SubElement(attr, "clef")
    ET.SubElement(clef, "sign").text = instrument.clefSign
    ET.SubElement(clef, "line").text = str(instrument.clefLine)

    direction = ET.SubElement(measure, "direction", placement="above")
    met = ET.SubElement(ET.SubElement(direction, "direction-type"), "metronome")
    ET.SubElement(met, "beat-unit").text = "quarter"
    ET.SubElement(met, "per-minute").text = str(int(round(bpm)))
    ET.SubElement(direction, "sound", tempo=f"{bpm:.2f}")

    dynDir = ET.SubElement(measure, "direction", placement="below")
    ET.SubElement(ET.SubElement(ET.SubElement(dynDir, "direction-type"), "dynamics"), dynamic)
    dynVelMap = {"pp": 36, "p": 54, "mp": 71, "mf": 89, "f": 107, "ff": 124}
    ET.SubElement(dynDir, "sound", dynamics=str(dynVelMap.get(dynamic, 89)))


def buildCalibrationProbeMusicxml(
    instrument: InstrumentSpec,
    pitches: list[int],
    bpm: float = 60.0,
    noteBeats: int = 2,
    tailRestBeats: int = 2,
    dynamic: str = "mf",
) -> str:
    """Build a MusicXML 4.0 multi-measure probe score (1 pitch + release tail per measure)."""
    divisions = 4
    score = ET.Element("score-partwise", version="4.0")
    ET.SubElement(ET.SubElement(score, "work"), "work-title").text = f"Calibration Probe - {instrument.name}"
    sp = ET.SubElement(ET.SubElement(score, "part-list"), "score-part", id="P1")
    ET.SubElement(sp, "part-name").text = instrument.name
    ET.SubElement(sp, "part-abbreviation").text = instrument.abbreviation
    si = ET.SubElement(sp, "score-instrument", id="P1-I1")
    ET.SubElement(si, "instrument-name").text = instrument.name
    ET.SubElement(si, "instrument-sound").text = instrument.musicxmlSound
    mi = ET.SubElement(sp, "midi-instrument", id="P1-I1")
    ET.SubElement(mi, "midi-channel").text = "1"
    ET.SubElement(mi, "midi-program").text = str(instrument.midiProgram)
    ET.SubElement(mi, "volume").text = "80"

    part = ET.SubElement(score, "part", id="P1")
    for idx, midiPitch in enumerate(pitches, start=1):
        measure = ET.SubElement(part, "measure", number=str(idx))
        if idx == 1:
            _appendProbeSetupAttributes(measure, divisions, noteBeats + tailRestBeats, instrument, bpm, dynamic)
        step, alter, octave = midiToStepAlterOctave(midiPitch)
        noteEl = ET.SubElement(measure, "note")
        pitchEl = ET.SubElement(noteEl, "pitch")
        ET.SubElement(pitchEl, "step").text = step
        if alter != 0:
            ET.SubElement(pitchEl, "alter").text = str(alter)
        ET.SubElement(pitchEl, "octave").text = str(octave)
        ET.SubElement(noteEl, "duration").text = str(noteBeats * divisions)
        ET.SubElement(noteEl, "voice").text = "1"
        ET.SubElement(noteEl, "type").text = "half" if noteBeats == 2 else "quarter"
        restEl = ET.SubElement(measure, "note")
        ET.SubElement(restEl, "rest")
        ET.SubElement(restEl, "duration").text = str(tailRestBeats * divisions)
        ET.SubElement(restEl, "voice").text = "1"
        ET.SubElement(restEl, "type").text = "half" if tailRestBeats == 2 else "quarter"

    ET.indent(score, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(score, encoding="unicode") + "\n"


def runMusescoreBatch(
    jobs: list[tuple[Path, Path]],
    musescorePath: Path | None = None,
    timeoutSec: int = 300,
) -> list[Path]:
    """Execute multiple MuseScore 4 conversions/renders in a single `-j batch.json` invocation."""
    if not jobs:
        return []
    mscore = resolveMusescorePath(musescorePath)
    payload = []
    outputs: list[Path] = []
    for src, dst in jobs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload.append({"in": str(src.resolve()), "out": str(dst.resolve())})
        outputs.append(dst)

    with tempfile.TemporaryDirectory(prefix="smm_ms4_batch_") as tmpdir:
        batchJson = Path(tmpdir) / "batch.json"
        batchJson.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        res = subprocess.run(
            [str(mscore), "-j", str(batchJson)], capture_output=True, text=True, timeout=timeoutSec, check=False
        )
        missing = [p for p in outputs if not p.exists() or p.stat().st_size == 0]
        if res.returncode != 0 and missing:
            raise RuntimeError(
                f"MuseScore 4 batch failed (rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )
        if missing:
            raise RuntimeError(f"MuseScore 4 batch did not produce expected outputs: {missing}")
    return outputs


def convertMusicxmlToMscz(
    musicxmlPath: str | Path,
    msczPath: str | Path,
    musescorePath: Path | None = None,
    timeoutSec: int = 120,
) -> Path:
    """Convert MusicXML 4.0 cleanly to native MuseScore 4 `.mscz`."""
    mscore = resolveMusescorePath(musescorePath)
    src, dst = Path(musicxmlPath).resolve(), Path(msczPath).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run([str(mscore), str(src), "-o", str(dst)], capture_output=True, text=True, timeout=timeoutSec, check=False)
    if not dst.exists() or dst.stat().st_size == 0:
        raise RuntimeError(
            f"MuseScore 4 failed converting '{src}' to '{dst}' (rc={res.returncode}): "
            f"{res.stderr.strip() or res.stdout.strip()}"
        )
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
    """Calibrate every instrument in `preset` via single batched `MuseScore4.exe -j` render."""
    ccfg = cqtCfg or CQTConfig()
    kcfg = calCfg or CalibrationConfig()
    step = max(1, int(kcfg.pitchStepSemitones))

    with tempfile.TemporaryDirectory(prefix="smm_cal_") as tmpdir:
        tmp = Path(tmpdir)
        jobs: list[tuple[Path, Path]] = []
        probeMeta: list[tuple[InstrumentSpec, list[int], list[int], Path]] = []
        for inst in preset.instruments:
            probePitches, targetPitches = _resolveProbePitches(inst, step, pitchesByInstrument)
            xmlStr = buildCalibrationProbeMusicxml(
                inst, probePitches, kcfg.probeBpm, kcfg.noteDurationBeats, kcfg.tailRestBeats, kcfg.probeDynamic
            )
            xmlPath, wavPath = tmp / f"probe_{inst.id}.musicxml", tmp / f"probe_{inst.id}.wav"
            xmlPath.write_text(xmlStr, encoding="utf-8")
            jobs.append((xmlPath, wavPath))
            probeMeta.append((inst, probePitches, targetPitches, wavPath))

        runMusescoreBatch(jobs, musescorePath=musescorePath)
        allItems, channelStacks, ensembleChannels = [], [], []
        for inst, probePitches, targetPitches, wavPath in probeMeta:
            measured, chStack, chNames = _sliceProbeWavIntoTemplates(
                inst, probePitches, wavPath, ccfg, kcfg, ffmpegPath=ffmpegPath
            )
            if chStack is not None:
                channelStacks.append(chStack)
                ensembleChannels = chNames
            allItems.extend(_expandSemitoneTemplates(measured, probePitches, targetPitches, ccfg.binsPerOctave))

        if channelStacks and kcfg.youtubeCodec == "social_lossy_mix":
            empWeights = computeEmpiricalCodecWeights(np.concatenate(channelStacks, axis=2), ccfg)
            store.saveCodecWeights(preset.name, "social_lossy_mix", empWeights, ensembleChannels)
        return store.upsertMany(preset.name, allItems)


def _prepareMultiDynamicJobs(
    preset: InstrumentationPreset,
    dynamics: tuple[str, ...],
    step: int,
    baseKcfg: CalibrationConfig,
    pitchesByInstrument: dict[str, list[int]] | None,
    tmp: Path,
) -> tuple[list[tuple[Path, Path]], list[tuple[InstrumentSpec, str, list[int], list[int], Path]]]:
    uniqueJobs: dict[tuple[str, str, int, tuple[int, ...]], tuple[Path, Path]] = {}
    probeMeta: list[tuple[InstrumentSpec, str, list[int], list[int], Path]] = []
    for dyn in dynamics:
        for inst in preset.instruments:
            probePitches, targetPitches = _resolveProbePitches(inst, step, pitchesByInstrument)
            sig = (dyn, inst.musicxmlSound, int(inst.midiProgram), tuple(probePitches))
            if sig not in uniqueJobs:
                xmlStr = buildCalibrationProbeMusicxml(
                    inst, probePitches, baseKcfg.probeBpm, baseKcfg.noteDurationBeats, baseKcfg.tailRestBeats, dyn
                )
                xp = tmp / f"probe_{len(uniqueJobs):02d}_{inst.id}_{dyn}.musicxml"
                wp = tmp / f"probe_{len(uniqueJobs):02d}_{inst.id}_{dyn}.wav"
                xp.write_text(xmlStr, encoding="utf-8")
                uniqueJobs[sig] = (xp, wp)
            probeMeta.append((inst, dyn, probePitches, targetPitches, uniqueJobs[sig][1]))
    return list(uniqueJobs.values()), probeMeta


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
        socialStacks: list[np.ndarray] = []
        socialChannels: list[str] = []
        slicedCache: dict[tuple[str, Path], tuple[dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]], np.ndarray | None, list[str]]] = {}

        for codec in codecProfiles:
            allItems: list[tuple[DeTailRecord, np.ndarray, np.ndarray]] = []
            for inst, dyn, probePitches, targetPitches, wavPath in probeMeta:
                cacheK = (codec, wavPath)
                if cacheK not in slicedCache:
                    kcfgD = baseKcfg.model_copy(update={"probeDynamic": dyn, "youtubeCodec": codec})
                    slicedCache[cacheK] = _sliceProbeWavIntoTemplates(
                        inst, probePitches, wavPath, ccfg, kcfgD, ffmpegPath=ffmpegPath, probeTuningBins=synTuningBins
                    )
                    if slicedCache[cacheK][1] is not None and codec == "social_lossy_mix":
                        socialStacks.append(slicedCache[cacheK][1])
                        socialChannels = slicedCache[cacheK][2]
                measuredRaw, _, _ = slicedCache[cacheK]
                measured = {p: (rec.model_copy(update={"instrumentId": inst.id}), s, t) for p, (rec, s, t) in measuredRaw.items()}
                allItems.extend(_expandSemitoneTemplates(measured, probePitches, targetPitches, ccfg.binsPerOctave))
            countsByKey[codec] = store.upsertMany(preset.name, allItems)

        if socialStacks:
            empWeights = computeEmpiricalCodecWeights(np.concatenate(socialStacks, axis=2), ccfg)
            store.saveCodecWeights(preset.name, "social_lossy_mix", empWeights, socialChannels)
            store.saveCodecWeights(preset.name, "youtube_opus128", empWeights, socialChannels)
        return countsByKey


__all__ = [
    "_estimateTailDecaySec",
    "_extractHarmonicRatios",
    "_shiftCqtVector",
    "_sliceProbeAudioIntoTemplates",
    "_sliceProbeWavIntoTemplates",
    "buildCalibrationProbeMusicxml",
    "calibratePreset",
    "calibratePresetMultiDynamic",
    "computeCqtMagnitude",
    "convertMusicxmlToMscz",
    "midiToStepAlterOctave",
    "runMusescoreBatch",
]
