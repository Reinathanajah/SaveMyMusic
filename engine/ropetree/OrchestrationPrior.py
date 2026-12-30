from __future__ import annotations

from collections.abc import Sequence
import json
import logging
import math
import sqlite3
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from engine.dna.ScorePartRouting import _gmProgramFamily, _inferPianoHandByLabel, _isNonKeyboardPart, _matchPresetByPartName
from engine.Schema import InstrumentationPreset, NoteEvent

_LOGGER = logging.getLogger(__name__)
_CHORD_CLUSTER_TOL: float = 0.025
_PRIOR_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS orchestration_priors ("
    "preset_name TEXT PRIMARY KEY, scores_parsed INTEGER NOT NULL, "
    "cooccurrence_json TEXT NOT NULL, voice_leading_json TEXT NOT NULL, "
    "family_cooccurrence_json TEXT NOT NULL, "
    "smoothing_alpha REAL NOT NULL DEFAULT 0.5, chromatic_tolerance REAL NOT NULL DEFAULT 0.0);"
)
_UPSERT_SQL = (
    "INSERT INTO orchestration_priors (preset_name, scores_parsed, cooccurrence_json, "
    "voice_leading_json, family_cooccurrence_json, smoothing_alpha, chromatic_tolerance) "
    "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(preset_name) DO UPDATE SET "
    "scores_parsed=excluded.scores_parsed, cooccurrence_json=excluded.cooccurrence_json, "
    "voice_leading_json=excluded.voice_leading_json, family_cooccurrence_json=excluded.family_cooccurrence_json, "
    "smoothing_alpha=excluded.smoothing_alpha, chromatic_tolerance=excluded.chromatic_tolerance"
)
_DEFAULT_INTERVAL_WEIGHTS: dict[int, float] = {
    0: 4.5, 1: 0.6, 2: 1.4, 3: 3.4, 4: 3.6, 5: 3.0,
    6: 0.9, 7: 4.2, 8: 3.0, 9: 3.2, 10: 1.5, 11: 0.8,
}
_DEFAULT_VL_WEIGHTS: dict[int, float] = {
    0: 3.5, 1: 4.5, 2: 5.0, 3: 3.2, 4: 2.8, 5: 2.5,
    6: 0.8, 7: 2.6, 8: 1.4, 9: 1.2, 10: 0.9, 11: 0.6, 12: 2.0,
}
_STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _isPianoDescriptor(combined: str, sound: str, prog: int | None) -> bool:
    return ("piano" in combined or sound.startswith("keyboard.piano")) or (prog is not None and 1 <= prog <= 6)


def _stripXmlNamespaces(root: ET.Element) -> ET.Element:
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


def _validateFiniteNonNegFlat(data: object, label: str) -> dict[str, float]:
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a dict")
    out: dict[str, float] = {}
    for k, v in data.items():
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError(f"{label}[{k!r}] must be finite >= 0, got {v!r}")
        out[str(k)] = fv
    return out


def _validateFiniteNonNegNested(data: object, label: str) -> dict[str, dict[str, float]]:
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a dict")
    return {str(k): _validateFiniteNonNegFlat(inner, f"{label}[{k!r}]") for k, inner in data.items()}


def _groupSimultaneousClusters(items: list[tuple[int, float]], tol: float = _CHORD_CLUSTER_TOL) -> list[list[int]]:
    if not items:
        return []
    clusters: list[list[int]] = []
    curT, curPitches = items[0][1], [items[0][0]]
    for pitch, t in items[1:]:
        if (t - curT) <= tol:
            curPitches.append(pitch)
        else:
            clusters.append(curPitches)
            curT, curPitches = t, [pitch]
    clusters.append(curPitches)
    return clusters


def _iterClusterVoiceLeadingDeltas(clusters: list[list[int]]) -> list[int]:
    return [p - min(prevCl, key=lambda q: abs(p - q)) for prevCl, curCl in zip(clusters, clusters[1:]) for p in curCl]


def _pickFamilyFallback(prog1based: int, pitch: int, preset: InstrumentationPreset) -> str | None:
    fam = _gmProgramFamily(prog1based)
    famCands = [i for i in preset.instruments if fam is not None and i.family == fam]
    if not famCands:
        return None
    inRange = [i for i in famCands if i.midiMin <= pitch <= i.midiMax]
    cands = inRange if inRange else famCands
    return min(cands, key=lambda i: abs(pitch - 0.5 * (i.midiMin + i.midiMax))).id


def _matchSoundOrProg(sound: str, prog: int | None, preset: InstrumentationPreset) -> str | None:
    bySound = next((i.id for i in preset.instruments if sound and i.musicxmlSound.lower() == sound), None)
    if bySound is not None:
        return bySound
    return next((i.id for i in preset.instruments if prog is not None and i.midiProgram == prog), None)


def _copyNestedDict(src: dict[str, dict[str, float]] | None) -> dict[str, dict[str, float]]:
    return {str(k): {str(ik): float(iv) for ik, iv in v.items()} for k, v in (src or {}).items()}


class OrchestrationPrior:
    """Empirical Bayesian co-occurrence & chord-grouped voice-leading prior persisted atomically in SQLite."""

    def __init__(
        self,
        presetName: str = "default",
        cooccurrence: dict[str, dict[str, float]] | None = None,
        voiceLeading: dict[str, dict[str, float]] | None = None,
        familyCooccurrence: dict[str, float] | None = None,
        scoresParsed: int = 0,
        smoothingAlpha: float = 0.5,
        chromaticTolerance: float = 0.0,
    ) -> None:
        if isinstance(smoothingAlpha, bool) or not math.isfinite(float(smoothingAlpha)) or float(smoothingAlpha) <= 0.0:
            raise ValueError(f"smoothingAlpha must be finite and > 0, got {smoothingAlpha!r}")
        if isinstance(chromaticTolerance, bool) or not math.isfinite(float(chromaticTolerance)):
            raise ValueError(f"chromaticTolerance must be finite, got {chromaticTolerance!r}")
        if int(scoresParsed) < 0:
            raise ValueError(f"scoresParsed must be >= 0, got {scoresParsed!r}")
        self.presetName = str(presetName)
        self.smoothingAlpha = float(smoothingAlpha)
        self.chromaticTolerance = max(0.0, min(1.0, float(chromaticTolerance)))
        self.scoresParsed = int(scoresParsed)
        self.cooccurrence = _copyNestedDict(cooccurrence)
        self.voiceLeading = _copyNestedDict(voiceLeading)
        self.familyCooccurrence = {str(k): float(v) for k, v in (familyCooccurrence or {}).items()}

    @staticmethod
    def _pairKey(a: str, b: str) -> str:
        return f"{a}|{b}" if a <= b else f"{b}|{a}"

    @staticmethod
    def _loadMusicxmlRoot(path: Path) -> ET.Element:
        if path.suffix.lower() != ".mxl":
            return _stripXmlNamespaces(ET.parse(str(path)).getroot())
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            rootfile: str | None = None
            if "META-INF/container.xml" in names:
                rf = ET.fromstring(zf.read("META-INF/container.xml")).find(".//{*}rootfile")
                fp = rf.attrib.get("full-path") if rf is not None else None
                if fp:
                    cand = urllib.parse.unquote(fp)
                    rootfile = cand if cand in names else fp
            if rootfile is None or rootfile not in names:
                xmlCands = [n for n in names if n.lower().endswith((".musicxml", ".xml")) and not n.upper().startswith("META-INF/")]
                if not xmlCands:
                    raise ValueError(f"No MusicXML payload found inside MXL archive: {path}")
                rootfile = xmlCands[0]
            return _stripXmlNamespaces(ET.fromstring(zf.read(rootfile)))

    @staticmethod
    def _mapProgram(prog1based: int | None, pitch: int, preset: InstrumentationPreset, splitPitch: float = 60.0) -> str | None:
        presetIds = {i.id for i in preset.instruments}
        hasPianoPair = "piano_rh" in presetIds and "piano_lh" in presetIds
        if hasPianoPair and (prog1based is None or prog1based in range(1, 9)):
            return "piano_lh" if float(pitch) < float(splitPitch) else "piano_rh"
        if presetIds == {"piano_rh", "piano_lh"}:
            return None
        if prog1based is not None:
            exact = next((i.id for i in preset.instruments if i.midiProgram == prog1based), None)
            return exact if exact is not None else _pickFamilyFallback(prog1based, pitch, preset)
        return preset.instruments[0].id if len(preset.instruments) == 1 else None

    def _applyMidiChannelMsg(
        self, msg, ch: int, beat: float, chProg: dict[int, int], trackHandHint: str | None,
        preset: InstrumentationPreset, active: dict[tuple[int, int], list[tuple[str, float]]], events: list[tuple[str, int, float, float]],
    ) -> None:
        if msg.type == "program_change":
            chProg[ch] = int(msg.program) + 1
        elif msg.type == "note_on" and msg.velocity > 0 and 21 <= int(msg.note) <= 108:
            inst = self._mapProgram(chProg.get(ch), int(msg.note), preset)
            if inst is not None:
                inst = trackHandHint if (trackHandHint and inst in {"piano_rh", "piano_lh"}) else inst
                active.setdefault((ch, int(msg.note)), []).append((inst, beat))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            stack = active.get((ch, int(msg.note)))
            if stack:
                inst, onBeat = stack.pop(0)
                events.append((inst, int(msg.note), onBeat, max(onBeat, beat)))

    def _extractMidiTrackEvents(self, track, tpb: int, preset: InstrumentationPreset, hasPerc: bool, isSoloPianoOnly: bool) -> list[tuple[str, int, float, float]]:
        absTick, trackHandHint, chProg = 0, None, {}
        active: dict[tuple[int, int], list[tuple[str, float]]] = {}
        events: list[tuple[str, int, float, float]] = []
        for msg in track:
            absTick += int(msg.time)
            if msg.is_meta:
                if msg.type == "track_name" and isSoloPianoOnly:
                    trackHandHint = _inferPianoHandByLabel(str(msg.name))
                continue
            ch = getattr(msg, "channel", None)
            if ch is not None and not (ch == 9 and not hasPerc):
                self._applyMidiChannelMsg(msg, int(ch), absTick / float(tpb), chProg, trackHandHint, preset, active, events)
        endBeat = absTick / float(tpb)
        for (_, pitch), stack in active.items():
            events.extend((inst, pitch, onBeat, max(onBeat, endBeat)) for inst, onBeat in stack)
        return events

    def _extractEventsFromMidi(self, midiPath: Path, preset: InstrumentationPreset) -> list[tuple[str, int, float, float]]:
        import mido
        mid = mido.MidiFile(str(midiPath), clip=True)
        if getattr(mid, "type", 1) == 2:
            raise ValueError(f"SMF Type 2 MIDI not supported: {midiPath}")
        tpb = max(1, int(mid.ticks_per_beat))
        hasPerc = any(i.family == "percussion" for i in preset.instruments)
        isSolo = {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}
        return [e for tr in mid.tracks for e in self._extractMidiTrackEvents(tr, tpb, preset, hasPerc, isSolo)]

    @staticmethod
    def _safeFloatInt(text: str | None, default: int) -> int:
        if text is None:
            return default
        try:
            val = float(text.strip())
        except ValueError:
            return default
        return int(round(val)) if math.isfinite(val) else default

    @staticmethod
    def _matchScorePart(sp: ET.Element, preset: InstrumentationPreset) -> tuple[bool, str | None]:
        sound = (sp.findtext(".//instrument-sound") or "").strip().lower()
        combined = f"{(sp.findtext('part-name') or '').strip()} {(sp.findtext('.//instrument-name') or '').strip()}".strip()
        progTxt = (sp.findtext(".//midi-program") or "").strip()
        prog = int(progTxt) if progTxt.isdigit() else None
        isNonKb = _isNonKeyboardPart(prog, combined)
        isPno = _isPianoDescriptor(combined.lower(), sound, prog) and not isNonKb
        if {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}:
            return (True, "piano_rh") if (isPno and not isNonKb) else (False, None)
        byName = _matchPresetByPartName(combined, preset)
        return (isPno, byName.id) if byName is not None else (isPno, _matchSoundOrProg(sound, prog, preset))

    @staticmethod
    def _resolveXmlNoteInst(
        child: ET.Element, midi: int, pid: str, hasPianoPair: bool, isPianoPart: bool, partToInst: dict[str, str],
    ) -> str | None:
        if hasPianoPair and isPianoPart:
            staffTxt = (child.findtext("staff") or "").strip()
            return "piano_lh" if staffTxt == "2" else ("piano_rh" if staffTxt == "1" else ("piano_lh" if midi < 60 else "piano_rh"))
        return partToInst.get(pid)

    @staticmethod
    def _applyMeasureAttributes(attrEl: ET.Element, divisions: int, measureBeats: float, transposeSemi: int) -> tuple[int, float, int]:
        divEl = attrEl.find("divisions")
        if divEl is not None:
            divisions = max(1, OrchestrationPrior._safeFloatInt(divEl.text, divisions))
        timeEl = attrEl.find("time")
        if timeEl is not None:
            beats = OrchestrationPrior._safeFloatInt(timeEl.findtext("beats"), 4)
            beatType = OrchestrationPrior._safeFloatInt(timeEl.findtext("beat-type"), 4)
            if beats > 0 and beatType > 0:
                measureBeats = max(0.25, 4.0 * float(beats) / float(beatType))
        trEl = attrEl.find("transpose")
        if trEl is not None:
            chrom = OrchestrationPrior._safeFloatInt(trEl.findtext("chromatic"), 0)
            octChg = OrchestrationPrior._safeFloatInt(trEl.findtext("octave-change"), 0)
            transposeSemi = chrom + 12 * octChg
        return divisions, measureBeats, transposeSemi

    @staticmethod
    def _isTieStop(child: ET.Element) -> bool:
        return any(t.attrib.get("type") == "stop" for t in (*child.findall("tie"), *child.findall("notations/tied")))

    def _parseXmlNoteChild(
        self, child: ET.Element, vCur: float, lastAnchor: float, divisions: int, measureBeats: float,
        transposeSemi: int, pid: str, hasPianoPair: bool, isPnoPart: bool, partToInst: dict[str, str],
    ) -> tuple[tuple[str, int, float, float] | None, float, bool, bool]:
        if child.find("grace") is not None or child.find("cue") is not None:
            return None, 0.0, True, False
        isChord, dur, restEl = child.find("chord") is not None, self._safeFloatInt(child.findtext("duration"), 0), child.find("rest")
        if restEl is not None:
            isWhole = restEl.attrib.get("measure") == "yes"
            return None, (measureBeats if (dur <= 0 and isWhole) else max(0.0, dur / float(divisions))), isChord, isWhole
        durB, onset, pitchEl = max(0.0, dur / float(divisions)), (lastAnchor if isChord else vCur), child.find("pitch")
        if pitchEl is None or self._isTieStop(child):
            return None, durB, isChord, False
        step = (pitchEl.findtext("step") or "").strip().upper()
        if step not in _STEP_TO_PC:
            return None, durB, isChord, False
        midi = (self._safeFloatInt(pitchEl.findtext("octave"), 4) + 1) * 12 + _STEP_TO_PC[step] + self._safeFloatInt(pitchEl.findtext("alter"), 0) + transposeSemi
        inst = self._resolveXmlNoteInst(child, midi, pid, hasPianoPair, isPnoPart, partToInst) if (21 <= midi <= 108) else None
        return ((inst, midi, onset, onset + durB) if inst is not None else None), durB, isChord, False

    def _extractSinglePartEvents(self, part: ET.Element, hasPianoPair: bool, isPnoPart: bool, partToInst: dict[str, str]) -> list[tuple[str, int, float, float]]:
        pid = part.attrib.get("id", "")
        if not isPnoPart and pid not in partToInst:
            return []
        divisions, measureBeats, transposeSemi, curBeat, events = 24, 4.0, 0, 0.0, []
        for measure in part.findall("measure"):
            mStart = vCur = mMax = lastAnchor = curBeat
            wholeRest = False
            for child in list(measure):
                if child.tag == "attributes":
                    divisions, measureBeats, transposeSemi = self._applyMeasureAttributes(child, divisions, measureBeats, transposeSemi)
                elif child.tag == "backup":
                    vCur = lastAnchor = max(mStart, vCur - self._safeFloatInt(child.findtext("duration"), 0) / float(divisions))
                elif child.tag == "forward":
                    vCur = lastAnchor = vCur + self._safeFloatInt(child.findtext("duration"), 0) / float(divisions)
                    mMax = max(mMax, vCur)
                elif child.tag == "note":
                    evt, durB, isChord, isWhole = self._parseXmlNoteChild(child, vCur, lastAnchor, divisions, measureBeats, transposeSemi, pid, hasPianoPair, isPnoPart, partToInst)
                    wholeRest = wholeRest or isWhole
                    if evt is not None:
                        events.append(evt)
                    if not isChord:
                        lastAnchor, vCur = vCur, vCur + durB
                        mMax = max(mMax, vCur)
            curBeat = max(mMax, vCur, mStart + measureBeats if wholeRest else mStart)
        return events

    def _extractEventsFromMusicxml(self, xmlPath: Path, preset: InstrumentationPreset) -> list[tuple[str, int, float, float]]:
        root = self._loadMusicxmlRoot(xmlPath)
        presetIds = {i.id for i in preset.instruments}
        hasPianoPair = "piano_rh" in presetIds and "piano_lh" in presetIds
        partToInst: dict[str, str] = {}
        partIsPiano: dict[str, bool] = {}
        for sp in root.findall("./part-list/score-part"):
            pid = sp.attrib.get("id", "")
            isPno, matched = self._matchScorePart(sp, preset)
            partIsPiano[pid] = isPno
            if matched is not None:
                partToInst[pid] = matched
        events: list[tuple[str, int, float, float]] = []
        for part in root.findall("part"):
            pid = part.attrib.get("id", "")
            isPnoPart = partIsPiano.get(pid, False) or (hasPianoPair and partToInst.get(pid) in {"piano_rh", "piano_lh"})
            events.extend(self._extractSinglePartEvents(part, hasPianoPair, isPnoPart, partToInst))
        return events

    def _accumulateCooccurrence(
        self, eventsSorted: list[tuple[str, int, float, float]], famMap: dict[str, str], cooccurWindow: float,
    ) -> None:
        n = len(eventsSorted)
        for i in range(n):
            instA, pitchA, onA, offA = eventsSorted[i]
            stopTime = max(offA - 1e-6, onA + cooccurWindow)
            j = i + 1
            while j < n and eventsSorted[j][2] <= stopTime:
                instB, pitchB, _, _ = eventsSorted[j]
                if instA != instB:
                    row = self.cooccurrence.setdefault(self._pairKey(instA, instB), {})
                    ic = str(abs(pitchA - pitchB) % 12)
                    row[ic] = row.get(ic, 0.0) + 1.0
                    famA, famB = famMap.get(instA), famMap.get(instB)
                    if famA is not None and famB is not None:
                        fk = self._pairKey(famA, famB)
                        self.familyCooccurrence[fk] = self.familyCooccurrence.get(fk, 0.0) + 1.0
                j += 1

    def fitFromEvents(
        self,
        events: Sequence[tuple[str, int, float] | tuple[str, int, float, float]],
        preset: InstrumentationPreset,
        cooccurWindow: float = 0.15,
    ) -> None:
        """Accumulate chord-grouped voice-leading & sustain-aware co-occurrence counts (no limitJ cutoff)."""
        if not math.isfinite(float(cooccurWindow)) or float(cooccurWindow) < 0.0:
            raise ValueError(f"cooccurWindow must be finite >= 0, got {cooccurWindow!r}")
        if not events:
            return
        normEvents: list[tuple[str, int, float, float]] = []
        for e in events:
            on, off = float(e[2]), float(e[3]) if len(e) >= 4 else float(e[2])
            if not (math.isfinite(on) and math.isfinite(off)):
                raise ValueError(f"Non-finite event timing in fitFromEvents: {e!r}")
            normEvents.append((str(e[0]), int(e[1]), on, max(on, off)))
        eventsSorted = sorted(normEvents, key=lambda e: (e[2], e[0], e[1]))
        byInst: dict[str, list[tuple[int, float]]] = {}
        for inst, pitch, on, _ in eventsSorted:
            byInst.setdefault(inst, []).append((pitch, on))
        for inst, items in byInst.items():
            row = self.voiceLeading.setdefault(inst, {})
            for dSigned in _iterClusterVoiceLeadingDeltas(_groupSimultaneousClusters(items)):
                k = str(min(12, abs(dSigned)))
                row[k] = row.get(k, 0.0) + 1.0
        self._accumulateCooccurrence(eventsSorted, {i.id: i.family for i in preset.instruments}, float(cooccurWindow))

    def fitFromDirectory(self, scoresDir: str | Path, preset: InstrumentationPreset, enforceHoldout: bool = True) -> int:
        """Parse all .mid/.midi/.musicxml/.xml/.mxl files in `scoresDir` and update empirical counts."""
        root = Path(scoresDir)
        if not root.exists():
            return 0
        if enforceHoldout:
            from engine.dna.CorpusCatalog import isHeldOutPath
        parsed = 0
        for path in sorted(root.rglob("*")):
            if not path.is_file() or (enforceHoldout and isHeldOutPath(str(path.resolve()))):
                continue
            suf = path.suffix.lower()
            try:
                if suf in {".mid", ".midi"}:
                    evts = self._extractEventsFromMidi(path, preset)
                elif suf in {".musicxml", ".xml", ".mxl"}:
                    evts = self._extractEventsFromMusicxml(path, preset)
                else:
                    continue
                if evts:
                    self.fitFromEvents(evts, preset)
                    parsed += 1
            except (
                OSError, EOFError, TypeError, ValueError, KeyError, IndexError,
                OverflowError, RuntimeError, ZeroDivisionError, ET.ParseError, zipfile.BadZipFile,
            ) as exc:
                _LOGGER.warning("Skipping unparseable score %s during prior fit: %s", path, exc)
        self.scoresParsed += parsed
        return parsed

    def _effectiveVlWeight(self, d: int) -> float:
        base = _DEFAULT_VL_WEIGHTS.get(d, 1.0)
        return base + self.chromaticTolerance * (2.4 - base) if (self.chromaticTolerance > 0.0 and d in (6, 8, 9, 10, 11)) else base

    def _effectiveIntervalWeight(self, ic: int) -> float:
        base = _DEFAULT_INTERVAL_WEIGHTS.get(ic, 1.0)
        if self.chromaticTolerance > 0.0 and ic in (1, 2, 6, 10, 11):
            return base + self.chromaticTolerance * (3.0 - base)
        return base

    def logProbVoiceLeading(self, instrumentId: str, deltaSemitones: int) -> float:
        absD, d = abs(int(deltaSemitones)), min(12, abs(int(deltaSemitones)))
        counts, alpha = self.voiceLeading.get(instrumentId, {}), self.smoothingAlpha
        empNums = [max(0.0, float(counts.get(str(k), 0.0))) + alpha * self._effectiveVlWeight(k) for k in range(13)]
        empDen = sum(empNums)
        probs = [v / empDen for v in empNums]
        if self.chromaticTolerance > 0.0:
            chromW = [self._effectiveVlWeight(k) for k in range(13)]
            chromDen, lam = sum(chromW), 0.35 * self.chromaticTolerance
            probs = [(1.0 - lam) * probs[k] + lam * (chromW[k] / chromDen) for k in range(13)]
        decayRate = 0.16 * (1.0 - 0.35 * self.chromaticTolerance)
        r = math.exp(-decayRate)
        zNorm = 1.0 + probs[12] * (r / max(1e-9, 1.0 - r))
        lp = math.log(max(probs[d], 1e-12) / zNorm)
        return lp - decayRate * float(absD - 12) if absD > 12 else lp

    def logProbCooccurrence(self, instA: str, instB: str, intervalSemitones: int) -> float:
        ic = abs(int(intervalSemitones)) % 12
        counts, alpha = self.cooccurrence.get(self._pairKey(instA, instB), {}), self.smoothingAlpha
        empNums = [max(0.0, float(counts.get(str(k), 0.0))) + alpha * self._effectiveIntervalWeight(k) for k in range(12)]
        pVal = empNums[ic] / sum(empNums)
        if self.chromaticTolerance > 0.0:
            chromW = [self._effectiveIntervalWeight(k) for k in range(12)]
            lam = 0.35 * self.chromaticTolerance
            pVal = (1.0 - lam) * pVal + lam * (chromW[ic] / sum(chromW))
        return math.log(max(pVal, 1e-12))

    def scoreNotes(self, notes: list[NoteEvent], overlapTolSec: float = 0.08, tempoBpm: float = 120.0) -> float:
        """Compute normalized mean Bayesian log-probability over beat-normalized chord-grouped VL + overlapping co-occurrence."""
        active = [n for n in notes if not n.isAdvisoryRedNote]
        if not active:
            return -5.0
        spb = 60.0 / max(20.0, float(tempoBpm))
        ordered = sorted(active, key=lambda n: (n.onsetSec, n.instrumentId, n.midiPitch))
        scores: list[float] = []
        byTrack: dict[tuple[str, int], list[tuple[int, float]]] = {}
        for n in ordered:
            byTrack.setdefault((n.instrumentId, n.voice), []).append((n.midiPitch, n.onsetSec / spb))
        for (instId, _), items in byTrack.items():
            for dSigned in _iterClusterVoiceLeadingDeltas(_groupSimultaneousClusters(items)):
                scores.append(self.logProbVoiceLeading(instId, dSigned))
        m, tol = len(ordered), max(0.0, float(overlapTolSec))
        for i in range(m):
            a = ordered[i]
            isPointA = a.offsetSec <= a.onsetSec + 1e-4
            stopT = (a.onsetSec + tol) if isPointA else a.offsetSec
            for j in range(i + 1, m):
                b = ordered[j]
                if b.onsetSec > stopT:
                    break
                overlaps = (b.onsetSec - a.onsetSec) <= tol if isPointA else (b.onsetSec < a.offsetSec - 1e-4)
                if overlaps and a.instrumentId != b.instrumentId:
                    scores.append(self.logProbCooccurrence(a.instrumentId, b.instrumentId, a.midiPitch - b.midiPitch))
        return float(sum(scores) / len(scores)) if scores else -2.2

    @staticmethod
    def _ensurePriorSchema(conn: sqlite3.Connection) -> None:
        conn.execute(_PRIOR_SCHEMA_SQL)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(orchestration_priors)").fetchall()}
        if "smoothing_alpha" not in cols:
            conn.execute("ALTER TABLE orchestration_priors ADD COLUMN smoothing_alpha REAL NOT NULL DEFAULT 0.5")
        if "chromatic_tolerance" not in cols:
            conn.execute("ALTER TABLE orchestration_priors ADD COLUMN chromatic_tolerance REAL NOT NULL DEFAULT 0.0")

    def saveToSqlite(self, dbPath: str | Path) -> None:
        """Atomically persist prior tables and hyperparameters to SQLite via BEGIN IMMEDIATE."""
        coJson = json.dumps(_validateFiniteNonNegNested(self.cooccurrence, "cooccurrence"), allow_nan=False)
        vlJson = json.dumps(_validateFiniteNonNegNested(self.voiceLeading, "voiceLeading"), allow_nan=False)
        famJson = json.dumps(_validateFiniteNonNegFlat(self.familyCooccurrence, "familyCooccurrence"), allow_nan=False)
        path = Path(dbPath)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("BEGIN IMMEDIATE;")
            self._ensurePriorSchema(conn)
            conn.execute(_UPSERT_SQL, (self.presetName, int(self.scoresParsed), coJson, vlJson, famJson, float(self.smoothingAlpha), float(self.chromaticTolerance)))
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    @classmethod
    def loadFromSqlite(cls, dbPath: str | Path, presetName: str) -> "OrchestrationPrior":
        """Load prior in strict read-only mode (never mutates journal_mode or schema)."""
        path = Path(dbPath)
        if not path.exists():
            return cls(presetName=presetName)
        conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True, timeout=30.0)
        try:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(orchestration_priors)").fetchall()}
            if not cols:
                return cls(presetName=presetName)
            hasHyper = "smoothing_alpha" in cols and "chromatic_tolerance" in cols
            fields = "scores_parsed, cooccurrence_json, voice_leading_json, family_cooccurrence_json" + (", smoothing_alpha, chromatic_tolerance" if hasHyper else "")
            row = conn.execute(f"SELECT {fields} FROM orchestration_priors WHERE preset_name=?", (presetName,)).fetchone()
        finally:
            conn.close()
        if not row:
            return cls(presetName=presetName)
        return cls(
            presetName=presetName, scoresParsed=int(row[0]),
            cooccurrence=_validateFiniteNonNegNested(json.loads(row[1]), "cooccurrence"),
            voiceLeading=_validateFiniteNonNegNested(json.loads(row[2]), "voiceLeading"),
            familyCooccurrence=_validateFiniteNonNegFlat(json.loads(row[3]), "familyCooccurrence"),
            smoothingAlpha=float(row[4]) if len(row) >= 6 else 0.5,
            chromaticTolerance=float(row[5]) if len(row) >= 6 else 0.0,
        )
