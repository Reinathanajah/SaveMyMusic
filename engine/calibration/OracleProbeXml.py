from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from engine.calibration.OracleTemplates import midiToStepAlterOctave
from engine.Schema import InstrumentSpec


_BEAT_TYPE_MAP: dict[int, tuple[str, bool]] = {
    1: ("quarter", False),
    2: ("half", False),
    3: ("half", True),
    4: ("whole", False),
}
_DYNAMIC_MIDI_VEL: dict[str, int] = {
    "ppp": 24, "pp": 40, "p": 54, "mp": 70, "mf": 86, "f": 112, "ff": 118, "fff": 127,
}
DEFAULT_MS4_BATCH_TIMEOUT_SEC: int = 300
DEFAULT_MS4_CONVERT_TIMEOUT_SEC: int = 120


def _sanitizeFilenameToken(token: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(token)).strip("_")
    return cleaned or "inst"


def _validateTimeoutSec(timeoutSec: float | int) -> float:
    val = float(timeoutSec)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"timeoutSec must be finite and > 0, got {timeoutSec}")
    return val


def _resolveProbePitches(
    inst: InstrumentSpec,
    step: int,
    pitchesByInstrument: dict[str, list[int]] | None,
) -> tuple[list[int], list[int]]:
    stepVal = max(1, int(step))
    if pitchesByInstrument and inst.id in pitchesByInstrument:
        probePitches = sorted({int(p) for p in pitchesByInstrument[inst.id]})
        if not probePitches:
            raise ValueError(f"Empty pitchesByInstrument list for instrument '{inst.id}'")
        return probePitches, probePitches
    if int(inst.midiMin) > int(inst.midiMax):
        raise ValueError(f"Invalid MIDI range for '{inst.id}': {inst.midiMin} > {inst.midiMax}")
    probePitches = list(range(int(inst.midiMin), int(inst.midiMax) + 1, stepVal))
    if probePitches[-1] != int(inst.midiMax):
        probePitches.append(int(inst.midiMax))
    return probePitches, list(range(int(inst.midiMin), int(inst.midiMax) + 1))


def _appendDurationAndType(el: ET.Element, beats: int, divisions: int) -> None:
    if beats not in _BEAT_TYPE_MAP:
        raise ValueError(f"Unsupported probe beats={beats}; expected integer in 1..4")
    typeName, dotted = _BEAT_TYPE_MAP[beats]
    ET.SubElement(el, "duration").text = str(beats * divisions)
    ET.SubElement(el, "voice").text = "1"
    ET.SubElement(el, "type").text = typeName
    if dotted:
        ET.SubElement(el, "dot")


def _appendProbeSetupAttributes(
    measure: ET.Element,
    divisions: int,
    beatsPerMeasure: int,
    instrument: InstrumentSpec,
    bpm: float,
    dynamic: str,
    transposeSemitones: int = 0,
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

    octShift = int(math.trunc(transposeSemitones / 12))
    chromShift = int(transposeSemitones) - 12 * octShift
    diatShift = int(round(chromShift * 7.0 / 12.0))
    transEl = ET.SubElement(attr, "transpose")
    ET.SubElement(transEl, "diatonic").text = str(diatShift)
    ET.SubElement(transEl, "chromatic").text = str(chromShift)
    if octShift != 0:
        ET.SubElement(transEl, "octave-change").text = str(octShift)

    direction = ET.SubElement(measure, "direction", placement="above")
    met = ET.SubElement(ET.SubElement(direction, "direction-type"), "metronome")
    ET.SubElement(met, "beat-unit").text = "quarter"
    ET.SubElement(met, "per-minute").text = str(int(round(bpm)))
    ET.SubElement(direction, "sound", tempo=f"{bpm:.2f}")

    dynDir = ET.SubElement(measure, "direction", placement="below")
    ET.SubElement(ET.SubElement(ET.SubElement(dynDir, "direction-type"), "dynamics"), dynamic)
    # MusicXML 4.0 <sound dynamics> is percentage of standard forte (MIDI velocity 90)
    dynPct = (_DYNAMIC_MIDI_VEL[dynamic] / 90.0) * 100.0
    ET.SubElement(dynDir, "sound", dynamics=f"{dynPct:.2f}")


def _validateProbeInputs(
    pitches: list[int], bpm: float, noteBeats: int, tailRestBeats: int, dynamic: str
) -> None:
    if not math.isfinite(bpm) or bpm <= 0.0:
        raise ValueError(f"bpm must be finite and > 0, got {bpm}")
    if noteBeats not in _BEAT_TYPE_MAP or tailRestBeats not in _BEAT_TYPE_MAP:
        raise ValueError(f"noteBeats ({noteBeats}) and tailRestBeats ({tailRestBeats}) must be in 1..4")
    if dynamic not in _DYNAMIC_MIDI_VEL:
        raise ValueError(f"Unsupported MusicXML dynamic={dynamic!r}; expected one of {sorted(_DYNAMIC_MIDI_VEL)}")
    if not pitches or any(not (0 <= int(p) <= 127) for p in pitches):
        raise ValueError("pitches must be non-empty MIDI integers in 0..127")


def buildCalibrationProbeMusicxml(
    instrument: InstrumentSpec,
    pitches: list[int],
    bpm: float = 60.0,
    noteBeats: int = 2,
    tailRestBeats: int = 2,
    dynamic: str = "mf",
) -> str:
    """Build a MusicXML 4.0 multi-measure probe score (1 pitch + release tail per measure)."""
    _validateProbeInputs(pitches, bpm, noteBeats, tailRestBeats, dynamic)

    rawTranspose = int(getattr(instrument, "transposeSemitones", 0) or 0)
    effTranspose = rawTranspose if all(0 <= int(p) - rawTranspose <= 127 for p in pitches) else 0
    # MIDI channel 10 is strictly for unpitched percussion (clefSign=='percussion'), NEVER pitched timpani/mallets
    isUnpitchedPerc = instrument.clefSign == "percussion"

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
    ET.SubElement(mi, "midi-channel").text = "10" if isUnpitchedPerc else "1"
    ET.SubElement(mi, "midi-program").text = str(instrument.midiProgram)
    ET.SubElement(mi, "volume").text = "80"

    part = ET.SubElement(score, "part", id="P1")
    for idx, midiPitch in enumerate(pitches, start=1):
        measure = ET.SubElement(part, "measure", number=str(idx))
        if idx == 1:
            _appendProbeSetupAttributes(
                measure, divisions, noteBeats + tailRestBeats, instrument, bpm, dynamic, effTranspose
            )
        writtenPitch = int(midiPitch) - effTranspose
        step, alter, octave = midiToStepAlterOctave(writtenPitch)
        noteEl = ET.SubElement(measure, "note")
        pitchEl = ET.SubElement(noteEl, "pitch")
        ET.SubElement(pitchEl, "step").text = step
        if alter != 0:
            ET.SubElement(pitchEl, "alter").text = str(alter)
        ET.SubElement(pitchEl, "octave").text = str(octave)
        _appendDurationAndType(noteEl, noteBeats, divisions)
        restEl = ET.SubElement(measure, "note")
        ET.SubElement(restEl, "rest")
        _appendDurationAndType(restEl, tailRestBeats, divisions)

    ET.indent(score, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(score, encoding="unicode") + "\n"


def _validateRenderedOutput(dst: Path) -> str | None:
    if not dst.is_file() or dst.stat().st_size == 0:
        return f"missing or empty output '{dst.name}'"
    ext = dst.suffix.lower()
    if ext == ".wav":
        size = dst.stat().st_size
        with dst.open("rb") as fh:
            hdr = fh.read(4)
        if size <= 44 or hdr != b"RIFF":
            return f"truncated or invalid WAV '{dst.name}' ({size} bytes)"
    elif ext == ".mscz":
        try:
            with zipfile.ZipFile(dst, "r") as zf:
                if not any(name.lower().endswith(".mscx") for name in zf.namelist()):
                    return f"corrupt .mscz '{dst.name}' (missing .mscx entry)"
        except zipfile.BadZipFile:
            return f"corrupt .mscz '{dst.name}' (invalid ZIP archive)"
    return None


__all__ = [
    "DEFAULT_MS4_BATCH_TIMEOUT_SEC",
    "DEFAULT_MS4_CONVERT_TIMEOUT_SEC",
    "buildCalibrationProbeMusicxml",
]
