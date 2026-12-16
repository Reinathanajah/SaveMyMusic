from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
import json
import logging
import math
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import mido

from engine.Schema import InstrumentationPreset, NoteEvent

_LOGGER = logging.getLogger(__name__)


def _isPianoDescriptor(combined: str, sound: str, prog: int | None) -> bool:
    if "piano" in combined or sound.startswith("keyboard.piano"):
        return True
    return prog is not None and 1 <= prog <= 8


_PRIOR_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS orchestration_priors (
    preset_name TEXT PRIMARY KEY,
    scores_parsed INTEGER NOT NULL,
    cooccurrence_json TEXT NOT NULL,
    voice_leading_json TEXT NOT NULL,
    family_cooccurrence_json TEXT NOT NULL
);
"""

# Classical / romantic harmonic interval consonance weights (pitch-class delta 0..11)
_DEFAULT_INTERVAL_WEIGHTS: dict[int, float] = {
    0: 4.5,   # unison / octave doubling
    1: 0.6,   # minor 2nd
    2: 1.4,   # major 2nd
    3: 3.4,   # minor 3rd
    4: 3.6,   # major 3rd
    5: 3.0,   # perfect 4th
    6: 0.9,   # tritone
    7: 4.2,   # perfect 5th
    8: 3.0,   # minor 6th
    9: 3.2,   # major 6th
    10: 1.5,  # minor 7th
    11: 0.8,  # major 7th
}

# Stepwise orchestral voice-leading default weights by |delta_semitones| (0..12+)
_DEFAULT_VL_WEIGHTS: dict[int, float] = {
    0: 3.5,
    1: 4.5,
    2: 5.0,
    3: 3.2,
    4: 2.8,
    5: 2.5,
    6: 0.8,
    7: 2.6,
    8: 1.4,
    9: 1.2,
    10: 0.9,
    11: 0.6,
    12: 2.0,
}

_STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


class OrchestrationPrior:
    """
    Lightweight empirical Bayesian co-occurrence & voice-leading prior over orchestral scores.
    Fits directly from open .mid / .musicxml files in data/reference_scores/ and caches
    log-probability tables in SQLite (with classical/romantic fallback priors when empty).
    """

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
        self.presetName = presetName
        self.smoothingAlpha = smoothingAlpha
        self.chromaticTolerance = max(0.0, min(1.0, float(chromaticTolerance)))
        self.scoresParsed = scoresParsed
        # cooccurrence["instA|instB"]["interval_class_0..11"] = count
        self.cooccurrence: dict[str, dict[str, float]] = cooccurrence or {}
        # voice_leading["inst"]["abs_delta_0..12"] = count
        self.voiceLeading: dict[str, dict[str, float]] = voiceLeading or {}
        # family_cooccurrence["famA|famB"] = count
        self.familyCooccurrence: dict[str, float] = familyCooccurrence or {}

    @staticmethod
    def _pairKey(a: str, b: str) -> str:
        return f"{a}|{b}" if a <= b else f"{b}|{a}"

    @staticmethod
    def _loadMusicxmlRoot(path: Path) -> ET.Element:
        if path.suffix.lower() == ".mxl":
            with zipfile.ZipFile(path, "r") as zf:
                rootfile: str | None = None
                if "META-INF/container.xml" in zf.namelist():
                    cRoot = ET.fromstring(zf.read("META-INF/container.xml"))
                    rf = cRoot.find(".//{*}rootfile")
                    if rf is not None and rf.attrib.get("full-path"):
                        rootfile = rf.attrib["full-path"]
                if rootfile is None or rootfile not in zf.namelist():
                    xmlCandidates = [
                        name
                        for name in zf.namelist()
                        if name.lower().endswith((".musicxml", ".xml"))
                        and not name.upper().startswith("META-INF/")
                    ]
                    if not xmlCandidates:
                        raise ValueError(f"No MusicXML payload found inside MXL archive: {path}")
                    rootfile = xmlCandidates[0]
                return ET.fromstring(zf.read(rootfile))
        return ET.parse(str(path)).getroot()

    @staticmethod
    def _mapProgram(prog1based: int | None, pitch: int, preset: InstrumentationPreset) -> str:
        presetIds = {i.id for i in preset.instruments}
        if "piano_rh" in presetIds and "piano_lh" in presetIds and (prog1based is None or prog1based in range(1, 9)):
            return "piano_lh" if pitch < 60 else "piano_rh"
        if prog1based is not None:
            for inst in preset.instruments:
                if inst.midiProgram == prog1based:
                    return inst.id
        inRange = [i for i in preset.instruments if i.midiMin <= pitch <= i.midiMax]
        cands = inRange if inRange else preset.instruments
        best = min(cands, key=lambda i: abs(pitch - 0.5 * (i.midiMin + i.midiMax)))
        return best.id

    def _extractEventsFromMidi(
        self, midiPath: Path, preset: InstrumentationPreset
    ) -> list[tuple[str, int, float]]:
        mid = mido.MidiFile(str(midiPath))
        chProg: dict[int, int] = {}
        events: list[tuple[str, int, float]] = []
        t = 0.0
        for msg in mid:
            t += float(msg.time)
            if getattr(msg, "channel", None) == 9:
                continue
            if msg.type == "program_change":
                chProg[msg.channel] = int(msg.program) + 1
            elif msg.type == "note_on" and msg.velocity > 0 and 21 <= int(msg.note) <= 108:
                inst = self._mapProgram(chProg.get(msg.channel), int(msg.note), preset)
                events.append((inst, int(msg.note), t))
        return events

    @staticmethod
    def _safeFloatInt(text: str | None, default: int) -> int:
        try:
            return int(float(text)) if text is not None else default
        except ValueError:
            return default

    @staticmethod
    def _matchScorePart(sp, preset: InstrumentationPreset) -> tuple[bool, str | None]:
        sound = (sp.findtext(".//instrument-sound") or "").strip().lower()
        partName = (sp.findtext("part-name") or "").strip().lower()
        instName = (sp.findtext(".//instrument-name") or "").strip().lower()
        combined = f"{partName} {instName}".strip()
        progTxt = sp.findtext(".//midi-program")
        prog = int(progTxt) if progTxt and progTxt.isdigit() else None
        isPno = _isPianoDescriptor(combined, sound, prog)
        for key, pred in (
            ("sound", lambda i: bool(sound) and i.musicxmlSound.lower() == sound),
            ("name", lambda i: bool(combined) and (i.name.lower() in combined or i.id.replace("_", " ") in combined)),
            ("prog", lambda i: prog is not None and i.midiProgram == prog),
        ):
            _ = key
            for inst in preset.instruments:
                if pred(inst):
                    return isPno, inst.id
        return isPno, None

    def _resolveXmlNoteInst(
        self, child, midi: int, pid: str, hasPianoPair: bool, isPianoPart: bool, partToInst: dict[str, str], preset: InstrumentationPreset
    ) -> str:
        if hasPianoPair and isPianoPart:
            staffTxt = (child.findtext("staff") or "").strip()
            if staffTxt == "2":
                return "piano_lh"
            if staffTxt == "1":
                return "piano_rh"
            return "piano_lh" if midi < 60 else "piano_rh"
        return partToInst.get(pid) or self._mapProgram(None, midi, preset)

    def _extractPartNoteEvent(
        self, child, vCur: float, mStart: float, divisions: int, pid: str,
        hasPianoPair: bool, isPianoPart: bool, partToInst: dict[str, str], preset: InstrumentationPreset
    ) -> tuple[tuple[str, int, float] | None, float, bool]:
        isChord = child.find("chord") is not None
        dur = self._safeFloatInt(child.findtext("duration"), 0)
        pitchEl = child.find("pitch")
        tieStop = any(t.attrib.get("type") == "stop" for t in child.findall("tie"))
        evt: tuple[str, int, float] | None = None
        if pitchEl is not None and not tieStop:
            step = (pitchEl.findtext("step") or "C").strip().upper()
            alter = self._safeFloatInt(pitchEl.findtext("alter"), 0)
            octave = self._safeFloatInt(pitchEl.findtext("octave"), 4)
            midi = (octave + 1) * 12 + _STEP_TO_PC.get(step, 0) + alter
            if 21 <= midi <= 108:
                inst = self._resolveXmlNoteInst(child, midi, pid, hasPianoPair, isPianoPart, partToInst, preset)
                onset = vCur if not isChord else max(mStart, vCur - dur / float(divisions))
                evt = (inst, midi, onset)
        return evt, dur / float(divisions), isChord

    def _extractSinglePartEvents(
        self, part, preset: InstrumentationPreset, hasPianoPair: bool, isPnoPart: bool, partToInst: dict[str, str]
    ) -> list[tuple[str, int, float]]:
        pid = part.attrib.get("id", "")
        divisions, curBeat = 24, 0.0
        events: list[tuple[str, int, float]] = []
        for measure in part.findall("measure"):
            divEl = measure.find("attributes/divisions")
            if divEl is not None:
                divisions = max(1, self._safeFloatInt(divEl.text, 24))
            mStart = vCur = mMax = curBeat
            for child in list(measure):
                if child.tag == "backup":
                    vCur = max(mStart, vCur - self._safeFloatInt(child.findtext("duration"), 0) / float(divisions))
                elif child.tag == "forward":
                    vCur += self._safeFloatInt(child.findtext("duration"), 0) / float(divisions)
                elif child.tag == "note":
                    evt, durB, isChord = self._extractPartNoteEvent(
                        child, vCur, mStart, divisions, pid, hasPianoPair, isPnoPart, partToInst, preset
                    )
                    if evt is not None:
                        events.append(evt)
                    if not isChord:
                        vCur += durB
                        mMax = max(mMax, vCur)
            curBeat = max(mMax, vCur)
        return events

    def _extractEventsFromMusicxml(
        self, xmlPath: Path, preset: InstrumentationPreset
    ) -> list[tuple[str, int, float]]:
        root = self._loadMusicxmlRoot(xmlPath)
        presetIds = {i.id for i in preset.instruments}
        hasPianoPair = "piano_rh" in presetIds and "piano_lh" in presetIds
        partToInst: dict[str, str] = {}
        partIsPiano: dict[str, bool] = {}

        for sp in root.findall("./part-list/score-part"):
            pid = sp.attrib.get("id", "")
            isPno, matched = self._matchScorePart(sp, preset)
            partIsPiano[pid] = isPno
            if matched:
                partToInst[pid] = matched

        events: list[tuple[str, int, float]] = []
        for part in root.findall("part"):
            pid = part.attrib.get("id", "")
            isPnoPart = partIsPiano.get(pid, False) or (hasPianoPair and partToInst.get(pid) in {"piano_rh", "piano_lh", None})
            events.extend(self._extractSinglePartEvents(part, preset, hasPianoPair, isPnoPart, partToInst))
        return events

    def fitFromEvents(
        self,
        events: list[tuple[str, int, float]],
        preset: InstrumentationPreset,
        cooccurWindow: float = 0.15,
    ) -> None:
        """Accumulate empirical co-occurrence & voice-leading counts from (inst, midi, time) events."""
        if not events:
            return
        famMap = {i.id: i.family for i in preset.instruments}
        eventsSorted = sorted(events, key=lambda e: (e[2], e[0], e[1]))

        # 1. Per-instrument voice leading transitions
        lastPitch: dict[str, int] = {}
        for inst, pitch, _ in eventsSorted:
            if inst in lastPitch:
                delta = min(12, abs(pitch - lastPitch[inst]))
                row = self.voiceLeading.setdefault(inst, {})
                k = str(delta)
                row[k] = row.get(k, 0.0) + 1.0
            lastPitch[inst] = pitch

        # 2. Simultaneous / near-simultaneous cross-instrument co-occurrences
        n = len(eventsSorted)
        for i in range(n):
            instA, pitchA, tA = eventsSorted[i]
            j = i + 1
            limitJ = min(n, i + 25)
            while j < limitJ and (eventsSorted[j][2] - tA) <= cooccurWindow:
                instB, pitchB, _ = eventsSorted[j]
                if instA != instB:
                    pk = self._pairKey(instA, instB)
                    ic = str(abs(pitchA - pitchB) % 12)
                    row = self.cooccurrence.setdefault(pk, {})
                    row[ic] = row.get(ic, 0.0) + 1.0
                    fk = self._pairKey(famMap.get(instA, "strings"), famMap.get(instB, "strings"))
                    self.familyCooccurrence[fk] = self.familyCooccurrence.get(fk, 0.0) + 1.0
                j += 1

    def fitFromDirectory(
        self,
        scoresDir: str | Path,
        preset: InstrumentationPreset,
        enforceHoldout: bool = True,
    ) -> int:
        """
        Parse all .mid/.midi/.musicxml/.xml/.mxl files in `scores_dir` and update empirical counts.
        Enforces `HOLD_OUT_PATTERNS` by default so blind benchmark pieces never leak into the prior.
        """
        root = Path(scoresDir)
        if not root.exists():
            return 0
        if enforceHoldout:
            from engine.dna.ExternalFetcher import isHeldOutPath
        parsed = 0
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if enforceHoldout and isHeldOutPath(str(path)):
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
            except (OSError, ValueError, KeyError, RuntimeError, ET.ParseError, zipfile.BadZipFile) as exc:
                _LOGGER.warning("Skipping unparseable score %s during prior fit: %s", path, exc)
                continue
        self.scoresParsed += parsed
        return parsed

    def _effectiveVlWeight(self, d: int) -> float:
        base = _DEFAULT_VL_WEIGHTS.get(d, 1.0)
        if self.chromaticTolerance <= 0.0:
            return base
        # Relax chromatic / wide-leap penalties proportionally to Song DNA chromatic_tolerance
        if d in (6, 8, 9, 10, 11):
            return base + self.chromaticTolerance * (2.6 - base)
        return base

    def _effectiveIntervalWeight(self, ic: int) -> float:
        base = _DEFAULT_INTERVAL_WEIGHTS.get(ic, 1.0)
        if self.chromaticTolerance <= 0.0:
            return base
        # Relax intentional extended-harmony tension penalties (m2, M2, tritone, m7, M7)
        if ic in (1, 6, 11):
            return base + self.chromaticTolerance * (3.4 - base)
        if ic in (2, 10):
            return base + self.chromaticTolerance * (3.2 - base)
        return base

    def logProbVoiceLeading(self, instrumentId: str, deltaSemitones: int) -> float:
        absD = abs(int(deltaSemitones))
        d = min(12, absD)
        counts = self.voiceLeading.get(instrumentId, {})
        alpha = self.smoothingAlpha
        # De-bias bucket 12 when counts were accumulated with clamped >=12 tail
        effCounts = dict(counts)
        if "12" in effCounts and len(effCounts) >= 12:
            medNeighbor = 0.5 * (effCounts.get("7", 0.0) + effCounts.get("5", 0.0))
            effCounts["12"] = min(effCounts["12"], max(medNeighbor * 1.15, effCounts.get("0", 0.0)))
        num = effCounts.get(str(d), 0.0) + alpha * self._effectiveVlWeight(d)
        denom = sum(
            effCounts.get(str(k), 0.0) + alpha * self._effectiveVlWeight(k)
            for k in range(13)
        )
        lp = math.log(max(num, 1e-9) / max(denom, 1e-9))
        if absD > 12:
            # Smooth physical leap decay beyond 1 octave (relaxed proportionally by chromatic_tolerance)
            decayRate = 0.16 * (1.0 - 0.35 * self.chromaticTolerance)
            lp -= decayRate * float(absD - 12)
        return lp

    def logProbCooccurrence(self, instA: str, instB: str, intervalSemitones: int) -> float:
        ic = abs(int(intervalSemitones)) % 12
        pk = self._pairKey(instA, instB)
        counts = self.cooccurrence.get(pk, {})
        alpha = self.smoothingAlpha
        num = counts.get(str(ic), 0.0) + alpha * self._effectiveIntervalWeight(ic)
        denom = sum(
            counts.get(str(k), 0.0) + alpha * self._effectiveIntervalWeight(k)
            for k in range(12)
        )
        return math.log(max(num, 1e-9) / max(denom, 1e-9))

    def scoreNotes(self, notes: list[NoteEvent], overlapTolSec: float = 0.08) -> float:
        """
        Compute normalized mean Bayesian log-probability (voice-leading + harmonic co-occurrence)
        for a candidate set of NoteEvents. Higher (less negative) means more idiomatic orchestration.
        """
        if not notes:
            return -5.0
        ordered = sorted(notes, key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
        scores: list[float] = []

        # Voice leading per instrument+voice (only across distinct onsets, not intra-chord stack)
        prevByTrack: dict[tuple[str, int], tuple[int, float]] = {}
        for n in ordered:
            tk = (n.instrumentId, n.voice)
            if tk in prevByTrack:
                prevP, prevT = prevByTrack[tk]
                if n.onsetSec - prevT > 0.025:
                    scores.append(self.logProbVoiceLeading(n.instrumentId, n.midiPitch - prevP))
            prevByTrack[tk] = (n.midiPitch, n.onsetSec)

        # Harmonic co-occurrence across overlapping notes
        m = len(ordered)
        for i in range(m):
            a = ordered[i]
            for j in range(i + 1, m):
                b = ordered[j]
                if b.onsetSec > a.offsetSec + overlapTolSec:
                    break
                if a.instrumentId != b.instrumentId:
                    scores.append(
                        self.logProbCooccurrence(a.instrumentId, b.instrumentId, a.midiPitch - b.midiPitch)
                    )

        if not scores:
            # Single isolated note: mild neutral prior
            return -2.2
        return float(sum(scores) / len(scores))

    @staticmethod
    @contextmanager
    def _connect(dbPath: Path) -> Iterator[sqlite3.Connection]:
        dbPath.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(dbPath))
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(_PRIOR_SCHEMA_SQL)
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def saveToSqlite(self, dbPath: str | Path) -> None:
        path = Path(dbPath)
        with self._connect(path) as conn:
            conn.execute(
                """
                INSERT INTO orchestration_priors (
                    preset_name, scores_parsed, cooccurrence_json,
                    voice_leading_json, family_cooccurrence_json
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(preset_name) DO UPDATE SET
                    scores_parsed=excluded.scores_parsed,
                    cooccurrence_json=excluded.cooccurrence_json,
                    voice_leading_json=excluded.voice_leading_json,
                    family_cooccurrence_json=excluded.family_cooccurrence_json
                """,
                (
                    self.presetName,
                    int(self.scoresParsed),
                    json.dumps(self.cooccurrence),
                    json.dumps(self.voiceLeading),
                    json.dumps(self.familyCooccurrence),
                ),
            )

    @classmethod
    def loadFromSqlite(cls, dbPath: str | Path, presetName: str) -> "OrchestrationPrior":
        path = Path(dbPath)
        if not path.exists():
            return cls(presetName=presetName)
        with cls._connect(path) as conn:
            row = conn.execute(
                """
                SELECT scores_parsed, cooccurrence_json, voice_leading_json, family_cooccurrence_json
                FROM orchestration_priors WHERE preset_name=?
                """,
                (presetName,),
            ).fetchone()
        if not row:
            return cls(presetName=presetName)
        return cls(
            presetName=presetName,
            scoresParsed=int(row[0]),
            cooccurrence=json.loads(row[1]),
            voiceLeading=json.loads(row[2]),
            familyCooccurrence=json.loads(row[3]),
        )
