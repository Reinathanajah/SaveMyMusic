from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from engine.dna.CorpusCatalog import isHeldOutPath
from engine.dna.ScoreParsers import parseExternalMidiToGraph, parseExternalMusicxmlToGraph
from engine.Schema import InstrumentationPreset

_CHORD_CLUSTER_TOL: float = 0.025
_PRIOR_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS orchestration_priors ("
    "preset_name TEXT PRIMARY KEY, scores_parsed INTEGER NOT NULL, "
    "cooccurrence_json TEXT NOT NULL, voice_leading_json TEXT NOT NULL, "
    "smoothing_alpha REAL NOT NULL DEFAULT 0.5);"
)
_UPSERT_SQL = (
    "INSERT INTO orchestration_priors (preset_name, scores_parsed, cooccurrence_json, "
    "voice_leading_json, smoothing_alpha) "
    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(preset_name) DO UPDATE SET "
    "scores_parsed=excluded.scores_parsed, cooccurrence_json=excluded.cooccurrence_json, "
    "voice_leading_json=excluded.voice_leading_json, smoothing_alpha=excluded.smoothing_alpha"
)
_DEFAULT_INTERVAL_WEIGHTS: dict[int, float] = {
    0: 4.5, 1: 0.6, 2: 1.4, 3: 3.4, 4: 3.6, 5: 3.0, 6: 0.9, 7: 4.2, 8: 3.0, 9: 3.2, 10: 1.5, 11: 0.8,
}
_DEFAULT_VL_WEIGHTS: dict[int, float] = {
    0: 3.5, 1: 4.5, 2: 5.0, 3: 3.2, 4: 2.8, 5: 2.5, 6: 0.8, 7: 2.6, 8: 1.4, 9: 1.2, 10: 0.9, 11: 0.6, 12: 2.0,
}


def _validateNested(data: object, label: str) -> dict[str, dict[str, float]]:
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a dict")
    out: dict[str, dict[str, float]] = {}
    for k, inner in data.items():
        if not isinstance(inner, dict):
            raise ValueError(f"{label}[{k!r}] must be a dict")
        out[str(k)] = {str(ik): float(iv) for ik, iv in inner.items()}
    return out


def _groupSimultaneousClusters(items: list[tuple[int, float]], tol: float = _CHORD_CLUSTER_TOL) -> list[list[int]]:
    if not items:
        return []
    clusters: list[list[int]] = [[items[0][0]]]
    curT = items[0][1]
    for pitch, t in items[1:]:
        if (t - curT) <= tol:
            clusters[-1].append(pitch)
        else:
            clusters.append([pitch])
            curT = t
    return clusters


def _iterClusterVoiceLeadingDeltas(clusters: list[list[int]]) -> list[int]:
    deltas: list[int] = []
    for prevCluster, curCluster in zip(clusters, clusters[1:]):
        for curPitch in curCluster:
            nearestPrev = min(prevCluster, key=lambda prevPitch: abs(curPitch - prevPitch))
            deltas.append(curPitch - nearestPrev)
    return deltas


class OrchestrationPrior:
    """Empirical Bayesian co-occurrence & voice-leading prior persisted atomically in SQLite."""

    def __init__(
        self,
        presetName: str = "default",
        cooccurrence: dict[str, dict[str, float]] | None = None,
        voiceLeading: dict[str, dict[str, float]] | None = None,
        scoresParsed: int = 0,
        smoothingAlpha: float = 0.5,
    ) -> None:
        if isinstance(smoothingAlpha, bool) or not math.isfinite(float(smoothingAlpha)) or float(smoothingAlpha) <= 0.0:
            raise ValueError(f"smoothingAlpha must be finite > 0, got {smoothingAlpha!r}")
        if int(scoresParsed) < 0:
            raise ValueError(f"scoresParsed must be >= 0, got {scoresParsed!r}")
        self.presetName = str(presetName)
        self.smoothingAlpha = float(smoothingAlpha)
        self.scoresParsed = int(scoresParsed)
        self.cooccurrence = _validateNested(cooccurrence or {}, "cooccurrence")
        self.voiceLeading = _validateNested(voiceLeading or {}, "voiceLeading")

    @staticmethod
    def _pairKey(a: str, b: str) -> str:
        return f"{a}|{b}" if a <= b else f"{b}|{a}"

    def fitFromEvents(
        self,
        events: Sequence[tuple[str, int, float] | tuple[str, int, float, float]],
        cooccurWindow: float = 0.15,
    ) -> None:
        if not events:
            return
        normEvents: list[tuple[str, int, float, float]] = []
        for ev in events:
            instId = str(ev[0])
            pitch = int(ev[1])
            onset = float(ev[2])
            offset = max(onset, float(ev[3])) if len(ev) >= 4 else onset
            normEvents.append((instId, pitch, onset, offset))
        normEvents.sort(key=lambda e: (e[2], e[0], e[1]))
        byInst: dict[str, list[tuple[int, float]]] = {}
        for inst, pitch, on, _ in normEvents:
            byInst.setdefault(inst, []).append((pitch, on))
        for inst, items in byInst.items():
            row = self.voiceLeading.setdefault(inst, {})
            for dSigned in _iterClusterVoiceLeadingDeltas(_groupSimultaneousClusters(items)):
                k = str(min(12, abs(dSigned)))
                row[k] = row.get(k, 0.0) + 1.0
        n = len(normEvents)
        for i in range(n):
            instA, pitchA, onA, offA = normEvents[i]
            stopT = max(offA - 1e-6, onA + float(cooccurWindow))
            j = i + 1
            while j < n and normEvents[j][2] <= stopT:
                instB, pitchB, _, _ = normEvents[j]
                if instA != instB:
                    row = self.cooccurrence.setdefault(self._pairKey(instA, instB), {})
                    ic = str(abs(pitchA - pitchB) % 12)
                    row[ic] = row.get(ic, 0.0) + 1.0
                j += 1

    def fitFromDirectory(self, scoresDir: str | Path, preset: InstrumentationPreset, enforceHoldout: bool = True) -> int:
        root = Path(scoresDir)
        if not root.exists():
            return 0
        parsed = 0
        for path in sorted(root.rglob("*")):
            if not path.is_file() or (enforceHoldout and isHeldOutPath(str(path.resolve()))):
                continue
            suf = path.suffix.lower()
            graph = None
            if suf in {".mid", ".midi"}:
                graph = parseExternalMidiToGraph(path, preset, maxBars=512)
            elif suf in {".musicxml", ".xml", ".mxl"}:
                graph = parseExternalMusicxmlToGraph(path, preset, maxBars=512)
            if graph is not None and graph.notes:
                spb = 60.0 / max(20.0, float(graph.tempoBpm))
                evts = [(n.instrumentId, n.midiPitch, n.onsetSec / spb, n.offsetSec / spb) for n in graph.notes]
                self.fitFromEvents(evts)
                parsed += 1
        self.scoresParsed += parsed
        return parsed

    def logProbVoiceLeading(self, instrumentId: str, deltaSemitones: int) -> float:
        absD = abs(int(deltaSemitones))
        d = min(12, absD)
        counts = self.voiceLeading.get(instrumentId, {})
        alpha = self.smoothingAlpha
        empNums = [max(0.0, float(counts.get(str(k), 0.0))) + alpha * _DEFAULT_VL_WEIGHTS.get(k, 1.0) for k in range(13)]
        empDen = sum(empNums)
        probs = [v / empDen for v in empNums]
        decayRate = 0.16
        r = math.exp(-decayRate)
        zNorm = 1.0 + probs[12] * (r / max(1e-9, 1.0 - r))
        lp = math.log(max(probs[d], 1e-12) / zNorm)
        return lp - decayRate * float(absD - 12) if absD > 12 else lp

    def logProbCooccurrence(self, instA: str, instB: str, intervalSemitones: int) -> float:
        ic = abs(int(intervalSemitones)) % 12
        counts = self.cooccurrence.get(self._pairKey(instA, instB), {})
        alpha = self.smoothingAlpha
        empNums = [max(0.0, float(counts.get(str(k), 0.0))) + alpha * _DEFAULT_INTERVAL_WEIGHTS.get(k, 1.0) for k in range(12)]
        empSum = sum(empNums)
        return math.log(max(empNums[ic] / empSum, 1e-12))

    def saveToSqlite(self, dbPath: str | Path) -> None:
        coJson = json.dumps(_validateNested(self.cooccurrence, "cooccurrence"), allow_nan=False)
        vlJson = json.dumps(_validateNested(self.voiceLeading, "voiceLeading"), allow_nan=False)
        path = Path(dbPath)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(_PRIOR_SCHEMA_SQL)
            cols = {row[1] for row in conn.execute("PRAGMA table_info(orchestration_priors)").fetchall()}
            if "family_cooccurrence_json" in cols:
                conn.execute(
                    "INSERT INTO orchestration_priors (preset_name, scores_parsed, cooccurrence_json, "
                    "voice_leading_json, family_cooccurrence_json, smoothing_alpha) "
                    "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(preset_name) DO UPDATE SET "
                    "scores_parsed=excluded.scores_parsed, cooccurrence_json=excluded.cooccurrence_json, "
                    "voice_leading_json=excluded.voice_leading_json, smoothing_alpha=excluded.smoothing_alpha",
                    (self.presetName, int(self.scoresParsed), coJson, vlJson, "{}", float(self.smoothingAlpha)),
                )
            else:
                conn.execute(
                    _UPSERT_SQL,
                    (self.presetName, int(self.scoresParsed), coJson, vlJson, float(self.smoothingAlpha)),
                )
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    @classmethod
    def loadFromSqlite(cls, dbPath: str | Path, presetName: str) -> "OrchestrationPrior":
        path = Path(dbPath)
        if not path.exists():
            return cls(presetName=presetName)
        conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True, timeout=30.0)
        try:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(orchestration_priors)").fetchall()}
            if not cols:
                return cls(presetName=presetName)
            fields = "scores_parsed, cooccurrence_json, voice_leading_json" + (", smoothing_alpha" if "smoothing_alpha" in cols else "")
            row = conn.execute(f"SELECT {fields} FROM orchestration_priors WHERE preset_name=?", (presetName,)).fetchone()
        finally:
            conn.close()
        if not row:
            return cls(presetName=presetName)
        return cls(
            presetName=presetName,
            scoresParsed=int(row[0]),
            cooccurrence=_validateNested(json.loads(row[1]), "cooccurrence"),
            voiceLeading=_validateNested(json.loads(row[2]), "voiceLeading"),
            smoothingAlpha=float(row[3]) if len(row) >= 4 else 0.5,
        )
