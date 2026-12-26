"""Global post-measure forensic checks (`E1a`, `E3`, `E4b`, `E5a`, `E5b`, `E6`, `E7`, `E8` routing)."""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from engine.Schema import CamelModel, NoteEvent

_SLOW_WORDS = ("rit.", "ritard", "rall.", "rallent", "allarg", "morendo", "smorz", "calando")
_FAST_WORDS = ("accel.", "acceler", "stringendo", "stretto")


class ForensicGateReport(CamelModel):
    """Piece-agnostic `E1..E7` forensic audit report + `E8` target bars."""

    totalBars: int = 0
    totalAttacks: int = 0
    durErr: int = 0
    arpeggiateNoteheads: int = 0
    graceNotes: int = 0
    totalMixedTups: int = 0
    uniformRawMixedTups: int = 0
    restInTuplets: int = 0
    gouldIllegalRests: int = 0
    choppyMicroRests: int = 0
    adjacentUnconsolidatedRests: int = 0
    shatteredRolledChords: int = 0
    ledger5PlusNotes: int = 0
    intraRunOutlierSpikes: int = 0
    barlineScaleOverflows: int = 0
    emptyRestSoundTempos: int = 0
    trailingRestTempos: int = 0
    beat0HiddenVisInversions: int = 0
    tempoWordBpmContradictions: int = 0
    unmotivatedBpmPlunges: int = 0
    tieSlurCollisions: int = 0
    unclosedSlurs: int = 0
    floatingCrossRestSlurs: int = 0
    phantomZeroDurOctShifts: int = 0
    octaveShiftPlacementErrors: int = 0
    octaveFlickers: int = 0
    simultaneousTupletCollisions: int = 0
    negativeOffsetPedals: int = 0
    stackedPedals: int = 0
    oneBarClefPingPongs: int = 0
    spuriousKeyChanges: int = 0
    samePitchEchoes: int = 0
    dynamicWedgeOverlaps: int = 0
    perBarScore: dict[int, float] = {}
    topWorstBars: list[int] = []
    anchorBars: list[int] = []
    barFindings: dict[int, list[str]] = {}


@dataclass
class AttackRec:
    bar: int
    staff: int
    voice: str
    posDiv: int
    durDiv: int
    divPerQ: int
    midi: int
    isChord: bool
    isGrace: bool
    hasArp: bool


@dataclass
class ParseState:
    divPerQ: int = 24
    beats: int = 4
    beatType: int = 4
    clefByStaff: dict[int, tuple[str, int, int]] = field(default_factory=lambda: {1: ("G", 2, 0), 2: ("F", 4, 0)})
    octShiftByStaff: dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    octStartPos: dict[int, tuple[int, int]] = field(default_factory=dict)
    octLastStop: dict[int, tuple[int, int, int]] = field(default_factory=dict)
    activeWedges: dict[tuple[int, str], tuple[int, int, bool]] = field(default_factory=dict)
    slurOpenCount: dict[tuple[int, str], int] = field(default_factory=lambda: defaultdict(int))
    keyHistory: list[tuple[int, int]] = field(default_factory=list)
    clefHistoryByStaff: dict[int, list[tuple[int, str]]] = field(default_factory=lambda: {1: [], 2: []})
    barBpmStart: dict[int, float] = field(default_factory=dict)
    barBpmEnd: dict[int, float] = field(default_factory=dict)
    barBpmAll: dict[int, list[tuple[int, float, bool]]] = field(default_factory=lambda: defaultdict(list))
    barWords: dict[int, list[str]] = field(default_factory=lambda: defaultdict(list))
    barHasRegimeHeader: dict[int, bool] = field(default_factory=dict)
    barHasFermata: dict[int, bool] = field(default_factory=dict)
    barSoundingDivs: dict[int, set[int]] = field(default_factory=lambda: defaultdict(set))
    barStartSec: dict[int, float] = field(default_factory=dict)
    barEndSec: dict[int, float] = field(default_factory=dict)
    curTempoBpm: float = 120.0
    curTimeSec: float = 0.0
    attacks: list[AttackRec] = field(default_factory=list)
    barAttacks: dict[int, list[AttackRec]] = field(default_factory=lambda: defaultdict(list))
    barExpectedDivs: dict[int, int] = field(default_factory=dict)
    barDivPerQ: dict[int, int] = field(default_factory=dict)
    findings: dict[int, list[str]] = field(default_factory=lambda: defaultdict(list))
    scores: dict[int, float] = field(default_factory=lambda: defaultdict(float))


def flagBar(st: ParseState, bar: int, tag: str, weight: float) -> None:
    st.findings[bar].append(tag)
    st.scores[bar] += weight


def auditKeysAndClefs(st: ParseState, rep: ForensicGateReport) -> None:
    keys = st.keyHistory
    for idx in range(1, len(keys)):
        mNum, fifths = keys[idx]
        prevFifths = keys[idx - 1][1]
        nextBar = keys[idx + 1][0] if idx + 1 < len(keys) else rep.totalBars + 1
        if fifths == prevFifths or (nextBar - mNum) < 4:
            rep.spuriousKeyChanges += 1
            flagBar(st, mNum, f"E7:spurious_key({prevFifths}->{fifths})", 2.5)
    for sNum, hist in st.clefHistoryByStaff.items():
        for idx in range(1, len(hist) - 1):
            _, cPrev = hist[idx - 1]
            bCur, cCur = hist[idx]
            bNext, cNext = hist[idx + 1]
            if cCur != cPrev and cNext == cPrev and (bNext - bCur) == 1:
                rep.oneBarClefPingPongs += 1
                flagBar(st, bCur, f"E7:clef_pingpong_st{sNum}", 2.0)


def _isFermata2xTempoJump(mNum: int, bpm: float, prevBpm: float, st: ParseState) -> bool:
    if not (st.barHasFermata.get(mNum, False) or st.barHasFermata.get(mNum - 1, False)):
        return False
    bCur, bPrv = max(1.0, float(bpm)), max(1.0, float(prevBpm))
    return abs(math.log((2.0 * bCur) / bPrv)) <= 0.22 or abs(math.log(bCur / (2.0 * bPrv))) <= 0.22


def _auditBarTempoEntries(
    mNum: int, attDivs: set[int], lastAttDiv: int, prevBpm: float | None, st: ParseState, rep: ForensicGateReport,
) -> float | None:
    for posDiv, bpm, hasMetro in st.barBpmAll.get(mNum, []):
        if not hasMetro and posDiv not in attDivs:
            rep.emptyRestSoundTempos += 1
            flagBar(st, mNum, f"E5b:empty_rest_tempo@{posDiv}", 1.5)
        if not hasMetro and (lastAttDiv < 0 or posDiv > lastAttDiv):
            rep.trailingRestTempos += 1
            flagBar(st, mNum, f"E5b:trailing_rest_tempo@{posDiv}", 2.0)
        if prevBpm is not None and not st.barHasRegimeHeader.get(mNum, False):
            logRatio = abs(math.log(max(1.0, float(bpm)) / max(1.0, float(prevBpm))))
            if logRatio >= 0.22 and not _isFermata2xTempoJump(mNum, bpm, prevBpm, st):
                rep.unmotivatedBpmPlunges += 1
                flagBar(st, mNum, f"E6:bpm_plunge({prevBpm:.0f}->{bpm:.0f})", 2.5)
        prevBpm = bpm
    return prevBpm


def _auditBarWordDirection(mNum: int, st: ParseState, rep: ForensicGateReport) -> None:
    words = st.barWords.get(mNum, [])
    b0 = st.barBpmStart.get(mNum)
    b1 = st.barBpmEnd.get(mNum) if st.barHasRegimeHeader.get(mNum + 1, False) else st.barBpmEnd.get(mNum + 1, st.barBpmEnd.get(mNum))
    if b0 is None or b1 is None or not words:
        return
    hasSlow = any(k in w for w in words for k in _SLOW_WORDS)
    hasFast = any(k in w for w in words for k in _FAST_WORDS)
    if hasSlow and b1 > b0 + 2.0:
        rep.tempoWordBpmContradictions += 1
        flagBar(st, mNum, f"E6:rit_rising({b0:.1f}->{b1:.1f})", 3.0)
    if hasFast and b1 < b0 - 2.0:
        rep.tempoWordBpmContradictions += 1
        flagBar(st, mNum, f"E6:accel_falling({b0:.1f}->{b1:.1f})", 3.0)


def _auditBarScaleOverflow(mNum: int, barAtt: list[AttackRec], lastAttDiv: int, st: ParseState, rep: ForensicGateReport) -> None:
    if mNum < 2:
        return
    prevFast = len({a.posDiv for a in st.barAttacks.get(mNum - 1, []) if not a.isChord and a.durDiv <= max(1, a.divPerQ // 4)})
    if prevFast < 10:
        return
    divQ = st.barDivPerQ.get(mNum, 24)
    expDivs = st.barExpectedDivs.get(mNum, 96)
    curFastDivs = {a.posDiv for a in barAtt if not a.isChord and a.posDiv < divQ and a.durDiv <= max(1, a.divPerQ // 4)}
    if len(curFastDivs) >= 2 and lastAttDiv < expDivs // 2:
        rep.barlineScaleOverflows += 1
        flagBar(st, mNum, f"E5a:scale_overflow({len(curFastDivs)})", 4.0)


def auditTemposAndOverflows(st: ParseState, rep: ForensicGateReport) -> None:
    prevBpm: float | None = None
    for mNum in range(1, rep.totalBars + 1):
        barAtt = st.barAttacks.get(mNum, [])
        attDivs = {a.posDiv for a in barAtt} | st.barSoundingDivs.get(mNum, set())
        lastAttDiv = max(attDivs) if attDivs else -1
        prevBpm = _auditBarTempoEntries(mNum, attDivs, lastAttDiv, prevBpm, st, rep)
        _auditBarWordDirection(mNum, st, rep)
        _auditBarScaleOverflow(mNum, barAtt, lastAttDiv, st, rep)


def _checkStaffBarSpikes(mNum: int, lst: list[AttackRec], st: ParseState, rep: ForensicGateReport) -> None:
    mono = [x for x in lst if not x.isChord and not x.isGrace]
    for i in range(2, len(mono) - 2):
        w = mono[i - 2 : i + 3]
        maxGap = max(w[k + 1].posDiv - w[k].posDiv for k in range(4))
        if maxGap > max(1, w[0].divPerQ // 2):
            continue
        p0, p1, p2, p3, p4 = (x.midi for x in w)
        smoothFlanks = abs(p1 - p3) <= 5 and abs(p0 - p1) <= 7 and abs(p3 - p4) <= 7
        if smoothFlanks and abs(p2 - statistics.median([p0, p1, p3, p4])) >= 10 and (p2 - p1) * (p3 - p2) < 0:
            rep.intraRunOutlierSpikes += 1
            flagBar(st, mNum, f"E4b:outlier_spike@{w[2].posDiv}", 2.0)


def _checkStaffBarEchoes(mNum: int, lst: list[AttackRec], st: ParseState, rep: ForensicGateReport) -> None:
    divQ = lst[0].divPerQ
    sixteenth = max(1, divQ // 4)
    barBpm = max(20.0, st.barBpmStart.get(mNum, 120.0))
    byPitch: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for a in lst:
        byPitch[a.midi].append((a.posDiv, a.durDiv))
    for pitch, pairs in byPitch.items():
        dts = [pairs[k + 1][0] - pairs[k][0] for k in range(len(pairs) - 1)]
        if len(pairs) >= 4 and all(0 < dt <= sixteenth for dt in dts):
            continue
        for k, dt in enumerate(dts):
            dtSec = (dt / float(divQ)) * (60.0 / barBpm)
            isMarch = pairs[k + 1][0] % divQ == 0 and pairs[k][1] == sixteenth
            if 0 < dt <= sixteenth and dtSec <= 0.055 and not isMarch:
                rep.samePitchEchoes += 1
                flagBar(st, mNum, f"E7:same_pitch_echo({pitch})@{pairs[k + 1][0]}", 1.5)


def auditSpikesAndEchoes(st: ParseState, rep: ForensicGateReport) -> None:
    byStaffBar: dict[tuple[int, int], list[AttackRec]] = defaultdict(list)
    for a in st.attacks:
        byStaffBar[(a.bar, a.staff)].append(a)
    for (mNum, _), lst in byStaffBar.items():
        lst.sort(key=lambda x: (x.posDiv, x.midi))
        _checkStaffBarSpikes(mNum, lst, st, rep)
        _checkStaffBarEchoes(mNum, lst, st, rep)


def _auditUniformRawMixedTups(
    st: ParseState, rep: ForensicGateReport,
    mixedByBar: dict[int, list[tuple[int, int]]], sortedRaw: list[NoteEvent],
) -> None:
    for mNum, spans in mixedByBar.items():
        t0, t1 = st.barStartSec.get(mNum, 0.0), st.barEndSec.get(mNum, 0.0)
        expDivs = max(1, st.barExpectedDivs.get(mNum, 96))
        for sDiv, dDiv in spans:
            w0, w1 = t0 + (t1 - t0) * (sDiv / expDivs), t0 + (t1 - t0) * ((sDiv + dDiv) / expDivs)
            onsets = sorted({round(float(n.onsetSec), 3) for n in sortedRaw if w0 - 0.03 <= float(n.onsetSec) <= w1 + 0.03})
            iois = [onsets[k + 1] - onsets[k] for k in range(len(onsets) - 1) if onsets[k + 1] - onsets[k] > 0.015]
            if len(onsets) >= 4 and len(iois) >= 3:
                meanIoi = sum(iois) / len(iois)
                if (statistics.pstdev(iois) / meanIoi if meanIoi > 1e-6 else 1.0) <= 0.35:
                    rep.uniformRawMixedTups += 1
                    flagBar(st, mNum, f"E1a:uniform_raw_mixed_tup@{sDiv}", 3.0)


def _collectAscendingRoll(sortedRaw: list[NoteEvent], startIdx: int) -> tuple[list[NoteEvent], int]:
    grp = [sortedRaw[startIdx]]
    j = startIdx + 1
    while j < len(sortedRaw):
        dt = float(sortedRaw[j].onsetSec) - float(grp[-1].onsetSec)
        if dt > 0.105 or int(sortedRaw[j].midiPitch) <= int(grp[-1].midiPitch):
            break
        grp.append(sortedRaw[j])
        j += 1
    return grp, j


def _auditHandShatteredRolls(
    handNotes: list[NoteEvent], st: ParseState, rep: ForensicGateReport,
) -> None:
    idx = 0
    while idx < len(handNotes) - 1:
        grp, j = _collectAscendingRoll(handNotes, idx)
        spanSec = float(grp[-1].onsetSec) - float(grp[0].onsetSec)
        pSpan = int(grp[-1].midiPitch) - int(grp[0].midiPitch)
        nextIoi = (float(handNotes[j].onsetSec) - float(grp[-1].onsetSec)) if j < len(handNotes) else 1.0
        wideRoll = (len(grp) >= 2 and pSpan >= 13) or (len(grp) >= 3 and pSpan >= 9)
        if wideRoll and 0.025 <= spanSec <= 0.130 and nextIoi >= max(0.160, 1.5 * spanSec):
            barHit = next((m for m, t0 in st.barStartSec.items() if t0 <= float(grp[0].onsetSec) < st.barEndSec.get(m, t0)), None)
            if barHit is not None and not any(a.hasArp for a in st.barAttacks.get(barHit, [])):
                rep.shatteredRolledChords += 1
                flagBar(st, barHit, f"E3:shattered_roll({len(grp)}n,{pSpan}st)", 2.5)
            idx = j
        else:
            idx += 1


def auditRawDependentGates(
    st: ParseState, rep: ForensicGateReport,
    mixedByBar: dict[int, list[tuple[int, int]]], rawNotes: list[NoteEvent],
) -> None:
    sortedRaw = sorted(rawNotes, key=lambda n: (float(n.onsetSec), int(n.midiPitch)))
    _auditUniformRawMixedTups(st, rep, mixedByBar, sortedRaw)
    byInst: dict[str, list[NoteEvent]] = defaultdict(list)
    for n in sortedRaw:
        byInst[n.instrumentId or "default"].append(n)
    for handNotes in byInst.values():
        _auditHandShatteredRolls(handNotes, st, rep)


def selectE8Targets(st: ParseState, rep: ForensicGateReport) -> None:
    nBars = rep.totalBars
    rep.perBarScore = {m: round(sc, 2) for m, sc in sorted(st.scores.items()) if sc > 0.0}
    rep.barFindings = {m: fList for m, fList in sorted(st.findings.items()) if fList}
    rep.topWorstBars = [m for m, _ in sorted(rep.perBarScore.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
    counts = [len(st.barAttacks.get(m, [])) for m in range(1, nBars + 1)]
    firstShift = next((i + 1 for i in range(1, len(counts)) if counts[i] >= max(8, 2 * max(1, counts[i - 1]))), min(nBars, 2))
    rawAnchors = [1, min(2, nBars), firstShift, max(1, nBars // 2), max(1, nBars - 1), nBars]
    rep.anchorBars = list(dict.fromkeys(b for b in rawAnchors if 1 <= b <= nBars))
