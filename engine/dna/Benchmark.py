from __future__ import annotations

import math
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from pydantic import Field

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig, EngineConfig, loadPreset, resolveFfmpegPath
from engine.dna.DNASolver import solveSongDna
from engine.dna.ScoreParsers import parseExternalMusicxmlToGraph
from engine.dna.VEBUniverse import DNAUniverseStore, UniverseManifest
from engine.evaluation.PolarEvaluator import evaluatePolarTranscription
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import CodecProfile, dynamicStorageKey
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import CamelModel, CandidateNoteGraph, HairpinEvent, NoteEvent
from engine.synthesis.ResidualEvaluator import computeGainInvariantCqtResidual

_TEMPO_OR_TECHNIQUE_RE = re.compile(
    r"\b(?:allegro|adagio|andante|largo|presto|vivace|moderato|lento|grave|allegretto|"
    r"andantino|larghetto|prestissimo|maestoso|a\s+tempo|tempo\s+i|rit\.?|ritardando|"
    r"rall\.?|rallentando|accel\.?|accelerando|rubato|ped\.?|una\s+corda|tre\s+corde|"
    r"senza\s+sord\.?|con\s+sord\.?|pizz\.?|arco|8va|8vb|loco|sim\.?|m\.m\.?)\b",
    re.IGNORECASE,
)
_NON_EXPR_DIRECTION_TAGS = frozenset(("metronome", "pedal", "octave-shift"))


class StyleBenchmarkRow(CamelModel):
    caseName: str
    expectedStyles: list[str]
    gtDnaStyle: str
    gtDnaCorrect: bool
    gtChromaticTolerance: float = Field(ge=0.0, le=1.0)
    gtProtectedBars: list[int]
    noDnaNotes: int = Field(ge=0)
    withDnaNotes: int = Field(ge=0)
    noDnaCqtResidual: float = Field(ge=0.0)
    withDnaCqtResidual: float = Field(ge=0.0)
    noDnaNoteF1: float = Field(default=0.0, ge=0.0, le=1.0)
    withDnaNoteF1: float = Field(default=0.0, ge=0.0, le=1.0)
    noDnaDtwF1: float = Field(default=0.0, ge=0.0, le=1.0)
    withDnaDtwF1: float = Field(default=0.0, ge=0.0, le=1.0)
    noDnaExpressions: int = Field(ge=0)
    withDnaExpressions: int = Field(ge=0)
    recoveredDnaStyle: str | None = None
    recoveredDnaHex: str | None = None
    recoveredDnaNormBefore: float | None = None
    recoveredDnaNormAfter: float | None = None
    msczRerenderOk: bool = False


class Stage3ppBenchmarkReport(CamelModel):
    universeDb: str
    universeDigest: str
    universeNodes: int = Field(ge=0)
    codecProfile: str
    gtStyleAccuracy: float = Field(ge=0.0, le=1.0)
    meanCqtResidualNoDna: float = Field(default=0.0, ge=0.0)
    meanCqtResidualWithDna: float = Field(default=0.0, ge=0.0)
    meanNoteF1NoDna: float = Field(default=0.0, ge=0.0, le=1.0)
    meanNoteF1WithDna: float = Field(default=0.0, ge=0.0, le=1.0)
    totalExpressionsNoDna: int = Field(default=0, ge=0)
    totalExpressionsWithDna: int = Field(default=0, ge=0)
    elapsedSec: float = Field(default=0.0, ge=0.0)
    rows: list[StyleBenchmarkRow] = Field(default_factory=list)


def _localTag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _isMusicalExpressionWord(text: str) -> bool:
    clean = text.strip()
    if not clean or "=" in clean:
        return False
    return _TEMPO_OR_TECHNIQUE_RE.search(clean) is None


def _countMusicxmlExpressions(xmlPath: Path) -> int:
    """Count musical expression `<words>` (namespace-safe; excludes tempo, metronome, pedal, and technique words)."""
    root = ET.parse(xmlPath).getroot()
    count = 0
    for direction in root.iter():
        if _localTag(direction.tag) != "direction":
            continue
        dirTypes = [c for c in direction if _localTag(c.tag) == "direction-type"]
        if any(_localTag(sub.tag) in _NON_EXPR_DIRECTION_TAGS for dt in dirTypes for sub in dt):
            continue
        for dt in dirTypes:
            for sub in dt:
                if _localTag(sub.tag) == "words" and sub.text and _isMusicalExpressionWord(sub.text):
                    count += 1
    return count


def _foldPitchToBounds(midi: int, lo: int, hi: int) -> int:
    p = int(midi)
    while p < lo and p + 12 <= hi:
        p += 12
    while p > hi and p - 12 >= lo:
        p -= 12
    return max(lo, min(hi, p))


def _mapVoiceSlots(presetName: str) -> tuple[tuple[str, int, int], ...]:
    """Map 4 contrapuntal voices (S, A, T, B) onto the active preset's real instruments."""
    preset = loadPreset(presetName)
    byId = {s.id: (s.id, s.midiMin, s.midiMax) for s in preset.instruments}
    if all(k in byId for k in ("violin", "viola", "cello", "contrabass")):
        return (byId["violin"], byId["viola"], byId["cello"], byId["contrabass"])
    ordered = sorted(
        preset.instruments,
        key=lambda s: (0 if s.clefSign == "G" else (1 if s.clefSign == "C" else 2), -(s.midiMin + s.midiMax), s.id),
    )
    n = len(ordered)
    return tuple((ordered[min(n - 1, (v * n) // 4)].id, ordered[min(n - 1, (v * n) // 4)].midiMin, ordered[min(n - 1, (v * n) // 4)].midiMax) for v in range(4))


def _finalizePieceGraph(
    presetName: str,
    tempoBpm: float,
    keyMode: str,
    keyFifths: int,
    durationSec: float,
    notes: list[NoteEvent],
    hairpins: list[HairpinEvent] | None = None,
) -> CandidateNoteGraph:
    notesSorted = sorted(notes, key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))
    counts: dict[str, int] = {}
    for n in notesSorted:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return CandidateNoteGraph(
        presetName=presetName, tempoBpm=tempoBpm, timeSigNum=4, timeSigDen=4,
        keyMode=keyMode, keyFifths=keyFifths, durationSec=round(durationSec, 6),
        notes=notesSorted, notesPerInstrument=counts, hairpins=list(hairpins or ()),
    )


def _addVoiceNote(
    out: list[NoteEvent], slot: tuple[str, int, int], midi: int, onset: float, offset: float,
    velocity: int, dynamic: str, articulation: str = "none", voice: int = 1,
) -> None:
    instId, lo, hi = slot
    t0 = round(onset, 6)
    t1 = round(max(t0 + 0.04, offset), 6)
    out.append(NoteEvent(
        instrumentId=instId, midiPitch=_foldPitchToBounds(midi, lo, hi),
        onsetSec=t0, offsetSec=t1, velocity=velocity, dynamic=dynamic, articulation=articulation, voice=voice,
    ))


def _buildUnseenBaroquePiece(presetName: str) -> CandidateNoteGraph:
    slots = _mapVoiceSlots(presetName)
    b1 = 60.0 / 98.0
    bar1 = 4.0 * b1
    bachVln = [
        [62, 64, 66, 67, 69, 67, 66, 64], [66, 67, 69, 71, 73, 71, 69, 67],
        [69, 67, 66, 64, 66, 67, 69, 66], [64, 66, 67, 66, 64, 62, 61, 62],
    ]
    bachVla = [(57, 59), (59, 61), (57, 54), (55, 57)]
    bachCel = [(50, 54, 57, 54), (47, 50, 54, 50), (45, 50, 52, 50), (45, 43, 45, 50)]
    bachCb = [(38, 42, 45, 42), (35, 38, 42, 38), (33, 38, 40, 38), (33, 31, 33, 38)]
    notes: list[NoteEvent] = []
    for k in range(8):
        tb, m = round(k * bar1, 6), k % 4
        for s, p in enumerate(bachVln[m]):
            _addVoiceNote(notes, slots[0], p, tb + s * 0.5 * b1, tb + (s * 0.5 + 0.44) * b1, 84, "mf")
        _addVoiceNote(notes, slots[1], bachVla[m][0], tb, tb + 1.9 * b1, 80, "mf", voice=2 if slots[1][0] == slots[0][0] else 1)
        _addVoiceNote(notes, slots[1], bachVla[m][1], tb + 2.0 * b1, tb + 3.9 * b1, 80, "mf", voice=2 if slots[1][0] == slots[0][0] else 1)
        for q, p in enumerate(bachCel[m]):
            _addVoiceNote(notes, slots[2], p, tb + q * b1, tb + (q + 0.88) * b1, 82, "mf")
        for q, p in enumerate(bachCb[m]):
            _addVoiceNote(notes, slots[3], p, tb + q * b1, tb + (q + 0.88) * b1, 82, "mf", "tenuto" if q == 0 else "none", voice=2 if slots[3][0] == slots[2][0] else 1)
    return _finalizePieceGraph(presetName, 98.0, "major", 2, 8.0 * bar1, notes)


def _buildUnseenRomanticPiece(presetName: str) -> CandidateNoteGraph:
    slots = _mapVoiceSlots(presetName)
    b2 = 60.0 / 68.0
    bar2 = 4.0 * b2
    dyns = ["pp", "mp", "mf", "f", "ff", "f", "mp", "pp"]
    vels = [40, 68, 84, 100, 114, 96, 66, 44]
    melody = [(76, 81, 80), (77, 81, 79), (76, 83, 81), (74, 77, 76)]
    notes: list[NoteEvent] = []
    for k in range(8):
        tb, m = round(k * bar2, 6), k % 4
        dyn, vel = dyns[k], vels[k]
        p1, p2, p3 = melody[m]
        _addVoiceNote(notes, slots[0], p1, tb, tb + 1.48 * b2, vel, dyn, "tenuto")
        _addVoiceNote(notes, slots[0], p2, tb + 1.50 * b2, tb + 2.45 * b2, vel, dyn, "legato")
        _addVoiceNote(notes, slots[0], p3, tb + 2.50 * b2, tb + 3.94 * b2, vel, dyn, "legato")
        v2 = 2 if slots[1][0] == slots[0][0] else 1
        _addVoiceNote(notes, slots[1], 60 + (m % 2) * 2, tb, tb + 1.95 * b2, vel, dyn, "legato", voice=v2)
        _addVoiceNote(notes, slots[1], 64 - (m % 2) * 2, tb + 2.0 * b2, tb + 3.94 * b2, vel, dyn, "tenuto", voice=v2)
        _addVoiceNote(notes, slots[2], 45 + (m % 2) * 5, tb, tb + 1.95 * b2, vel, dyn, "legato")
        _addVoiceNote(notes, slots[2], 48 + (m % 2) * 4, tb + 2.0 * b2, tb + 3.94 * b2, vel, dyn, "tenuto")
        v4 = 2 if slots[3][0] == slots[2][0] else 1
        _addVoiceNote(notes, slots[3], 33 if m % 2 == 0 else 40, tb, tb + 3.94 * b2, vel, dyn, "tenuto", voice=v4)
    hairpins = [HairpinEvent(instrumentId=slots[0][0], wedgeType="crescendo", startSec=0.0, endSec=round(4.5 * bar2, 6), startDynamic="pp", endDynamic="ff")]
    return _finalizePieceGraph(presetName, 68.0, "minor", 0, 8.0 * bar2, notes, hairpins=hairpins)


def _buildUnseenModernPiece(presetName: str) -> CandidateNoteGraph:
    slots = _mapVoiceSlots(presetName)
    b3 = 60.0 / 100.0
    bar3 = 4.0 * b3
    chords = [(65, 76, 71, 82), (67, 74, 73, 80), (63, 74, 69, 75), (66, 77, 72, 79)]
    syncOnsets = [0.25, 1.25, 2.50, 3.25]
    notes: list[NoteEvent] = []
    for k in range(8):
        tb, c = round(k * bar3, 6), chords[k % 4]
        dyn, velVln = ("f", 100) if k % 2 == 0 else ("mp", 70)
        for idxS, relB in enumerate(syncOnsets):
            p, t0 = c[idxS], tb + relB * b3
            art = "accent" if idxS in (0, 2) else "staccato"
            _addVoiceNote(notes, slots[0], p, t0, min(tb + bar3 - 0.02, t0 + 0.60 * b3), velVln, dyn, art, voice=1)
            if idxS in (0, 2):
                _addVoiceNote(notes, slots[0], p - 1, t0, min(tb + bar3 - 0.02, t0 + 0.56 * b3), 68, "mp", "legato", voice=2)
        v2 = 2 if slots[1][0] == slots[0][0] else 1
        _addVoiceNote(notes, slots[1], c[1] - 12, tb + 0.25 * b3, tb + 3.85 * b3, 84, "mf", "tenuto", voice=v2)
        _addVoiceNote(notes, slots[2], c[2] - 24, tb + 0.25 * b3, tb + 3.85 * b3, 84, "mf", "tenuto")
        v4 = 2 if slots[3][0] == slots[2][0] else 1
        for idxB, (relB, shift) in enumerate([(0.0, 0), (1.50, 6), (2.75, 1)]):
            t0 = tb + relB * b3
            _addVoiceNote(notes, slots[3], (c[0] - 24) + shift, t0, min(tb + bar3 - 0.02, t0 + 0.85 * b3), 100, "f", "accent" if idxB == 0 else "staccato", voice=v4)
    return _finalizePieceGraph(presetName, 100.0, "major", -1, 8.0 * bar3, notes)


def buildUnseenBenchmarkPieces(presetName: str) -> list[tuple[str, list[str], CandidateNoteGraph]]:
    """Build 3 unseen 8-bar (>= 16s) compositions adapted dynamically to any InstrumentationPreset."""
    return [
        ("unseen_baroque_bach", ["bach"], _buildUnseenBaroquePiece(presetName)),
        ("unseen_romantic_mahler", ["mahler", "chopin"], _buildUnseenRomanticPiece(presetName)),
        ("unseen_extended_modern", ["extended_modern"], _buildUnseenModernPiece(presetName)),
    ]


def _renderUnseenGroundTruths(
    pieces: list[tuple[str, list[str], CandidateNoteGraph]], preset, root: Path, musescorePath: Path | None,
) -> dict[str, Path]:
    ms4Jobs: list[tuple[Path, Path]] = []
    wavPaths: dict[str, Path] = {}
    for caseName, _, gtGraph in pieces:
        xmlP = writeMusicxmlScore(gtGraph, preset, root / f"{caseName}_gt.musicxml", title=caseName)
        wavP = root / f"{caseName}_gt.wav"
        ms4Jobs.append((xmlP, wavP))
        wavPaths[caseName] = wavP
    runMusescoreBatch(ms4Jobs, musescorePath=musescorePath, timeoutSec=240)
    return wavPaths


def _encodeOpus128k(wavP: Path, webmP: Path, ffmpegPath: Path | None, caseName: str) -> None:
    ffBin = resolveFfmpegPath(ffmpegPath)
    enc = subprocess.run(
        [str(ffBin), "-y", "-nostdin", "-v", "error", "-i", str(wavP), "-c:a", "libopus", "-b:a", "128k", str(webmP)],
        capture_output=True, text=True, check=False, timeout=120,
    )
    if enc.returncode != 0 or not webmP.exists():
        raise RuntimeError(f"FFmpeg Opus encode failed for {caseName}: {enc.stderr.strip()}")


def _buildStageConfig(
    presetName: str, calibrationDbPath: str | Path, universeDbPath: str | Path,
    musescorePath: Path | None, ffmpegPath: Path | None, enableDna: bool,
    codecProfile: CodecProfile = "youtube_opus128",
) -> EngineConfig:
    cfg = EngineConfig(preset=presetName, musescorePath=musescorePath, ffmpegPath=ffmpegPath)
    cfg.calibration.calibrationDbPath = Path(calibrationDbPath)
    cfg.calibration.youtubeCodec = codecProfile
    cfg.ropetree.maxLoopIterations = 2
    cfg.dna.universeDbPath = Path(universeDbPath)
    cfg.dna.enableDnaBridge = enableDna
    return cfg


def _safeFiniteFloat(val: float, default: float = 1.0) -> float:
    fVal = float(val)
    return round(fVal, 4) if math.isfinite(fVal) and fVal >= 0.0 else default


def _computeNoteF1FromMusicxml(gtGraph: CandidateNoteGraph, xmlPath: Path, preset) -> tuple[float, float]:
    """Compute (mirEvalOnsetF1, dtw88KeyF1) between ground-truth graph and recovered MusicXML."""
    if not xmlPath.exists():
        return 0.0, 0.0
    recGraph = parseExternalMusicxmlToGraph(xmlPath, preset, maxBars=64)
    if recGraph is None or not recGraph.notes:
        return 0.0, 0.0
    rep = evaluatePolarTranscription(predNotes=recGraph.notes, gtNotes=gtGraph.notes)
    return round(float(rep.mirEvalOnsetF1), 4), round(float(rep.dtw88KeyF1), 4)


def _evaluateBenchmarkCase(
    caseName: str, expectedStyles: list[str], gtGraph: CandidateNoteGraph, wavP: Path, root: Path,
    preset, universe: DNAUniverseStore, universeDbPath: str | Path, calibrationDbPath: str | Path,
    musescorePath: Path | None, ffmpegPath: Path | None, cqtCfg: CQTConfig, runRecoveryStage2,
    codecProfile: CodecProfile = "youtube_opus128",
) -> StyleBenchmarkRow:
    webmP = root / f"{caseName}_yt.webm"
    _encodeOpus128k(wavP, webmP, ffmpegPath, caseName)
    # Decode the exact encoded webmP that recovery ingests, and use matching DeTailStore Basis-3 calibration
    ytPcm, sr = decodeAudio(webmP, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath)
    calStore = DeTailStore(calibrationDbPath) if Path(calibrationDbPath).exists() else None
    dynKey = dynamicStorageKey("mf", codecProfile)
    gtDna = solveSongDna(
        graph=gtGraph, preset=preset, universeStore=universe, audio=ytPcm, sampleRate=sr,
        calibrationStore=calStore, dynamicKey=dynKey, cqtCfg=cqtCfg, pieceId=caseName,
    )
    gtCorrect = gtDna.dominantStyle in expectedStyles

    cfgNo = _buildStageConfig(preset.name, calibrationDbPath, universeDbPath, musescorePath, ffmpegPath, False, codecProfile)
    resNo = runRecoveryStage2(
        inputAudio=webmP, outDir=root / f"{caseName}_no_dna", cfg=cfgNo,
        exportMscz=True, autoCalibrate=False, title=f"{caseName} (No DNA)",
    )
    cfgWith = _buildStageConfig(preset.name, calibrationDbPath, universeDbPath, musescorePath, ffmpegPath, True, codecProfile)
    resWith = runRecoveryStage2(
        inputAudio=webmP, outDir=root / f"{caseName}_with_dna", cfg=cfgWith,
        exportMscz=True, autoCalibrate=False, title=f"{caseName} (Stage 3++ With DNA)",
    )

    rrNo, rrWith = root / f"{caseName}_rr_no_dna.wav", root / f"{caseName}_rr_with_dna.wav"
    if resNo.msczPath is None or resWith.msczPath is None:
        raise RuntimeError(f"Missing recovered .mscz for {caseName}")
    runMusescoreBatch([(resNo.msczPath, rrNo), (resWith.msczPath, rrWith)], musescorePath=musescorePath, timeoutSec=180)
    pcmRrNo, _ = decodeAudio(rrNo, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath)
    pcmRrWith, _ = decodeAudio(rrWith, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath)
    applyCodec = codecProfile != "none"
    cqtResNo = computeGainInvariantCqtResidual(
        ytPcm, pcmRrNo, cqtCfg, codecProfile=codecProfile, applyForwardCodec=applyCodec, ffmpegPath=ffmpegPath,
    )
    cqtResWith = computeGainInvariantCqtResidual(
        ytPcm, pcmRrWith, cqtCfg, codecProfile=codecProfile, applyForwardCodec=applyCodec, ffmpegPath=ffmpegPath,
    )
    noF1, noDtw = _computeNoteF1FromMusicxml(gtGraph, resNo.musicxmlPath, preset)
    withF1, withDtw = _computeNoteF1FromMusicxml(gtGraph, resWith.musicxmlPath, preset)
    minWavBytes = max(10000, int(gtGraph.durationSec * cqtCfg.sampleRate * 2 * 0.25))

    return StyleBenchmarkRow(
        caseName=caseName, expectedStyles=expectedStyles, gtDnaStyle=gtDna.dominantStyle,
        gtDnaCorrect=gtCorrect, gtChromaticTolerance=gtDna.chromaticTolerance,
        gtProtectedBars=gtDna.dissonanceProtectionBars,
        noDnaNotes=resNo.noteCount, withDnaNotes=resWith.noteCount,
        noDnaCqtResidual=_safeFiniteFloat(cqtResNo), withDnaCqtResidual=_safeFiniteFloat(cqtResWith),
        noDnaNoteF1=noF1, withDnaNoteF1=withF1, noDnaDtwF1=noDtw, withDnaDtwF1=withDtw,
        noDnaExpressions=_countMusicxmlExpressions(resNo.musicxmlPath),
        withDnaExpressions=_countMusicxmlExpressions(resWith.musicxmlPath),
        recoveredDnaStyle=resWith.dnaDominantStyle, recoveredDnaHex=resWith.dnaHex,
        recoveredDnaNormBefore=resWith.dnaNormBefore, recoveredDnaNormAfter=resWith.dnaNormAfter,
        msczRerenderOk=(rrNo.stat().st_size >= minWavBytes and rrWith.stat().st_size >= minWavBytes),
    )


def _aggregateBenchmarkReport(
    universeDbPath: str | Path, manifest: UniverseManifest, rows: list[StyleBenchmarkRow], elapsedSec: float,
) -> Stage3ppBenchmarkReport:
    n = float(max(1, len(rows)))
    gtHits = sum(1 for r in rows if r.gtDnaCorrect)
    return Stage3ppBenchmarkReport(
        universeDb=str(Path(universeDbPath).resolve()), universeDigest=manifest.sha256Digest,
        universeNodes=manifest.totalNodes, codecProfile=manifest.codecProfile,
        gtStyleAccuracy=round(gtHits / n, 4),
        meanCqtResidualNoDna=round(sum(r.noDnaCqtResidual for r in rows) / n, 4),
        meanCqtResidualWithDna=round(sum(r.withDnaCqtResidual for r in rows) / n, 4),
        meanNoteF1NoDna=round(sum(r.noDnaNoteF1 for r in rows) / n, 4),
        meanNoteF1WithDna=round(sum(r.withDnaNoteF1 for r in rows) / n, 4),
        totalExpressionsNoDna=sum(r.noDnaExpressions for r in rows),
        totalExpressionsWithDna=sum(r.withDnaExpressions for r in rows),
        elapsedSec=round(max(0.0, elapsedSec), 2),
        rows=rows,
    )


def runStage3ppLiveBenchmark(
    universeDbPath: str | Path, calibrationDbPath: str | Path, workDir: str | Path,
    presetName: str = "chamber_strings", musescorePath: Path | None = None, ffmpegPath: Path | None = None,
) -> Stage3ppBenchmarkReport:
    """Stage 3++ Part E End-to-End Live Multi-Style Benchmark (8-bar >=16s, codec/Basis-3 parity, Polar F1)."""
    t0 = time.perf_counter()
    from engine.Pipeline import runRecoveryStage2

    root = Path(workDir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    preset = loadPreset(presetName)
    universe = DNAUniverseStore(universeDbPath)
    manifest = universe.readManifest()
    if manifest is None or manifest.totalNodes == 0 or not universe.verifyIntegrity():
        raise RuntimeError(f"Invalid, empty, or corrupted DNA blackbox universe at '{universeDbPath}'")

    pieces = buildUnseenBenchmarkPieces(preset.name)
    wavPaths = _renderUnseenGroundTruths(pieces, preset, root, musescorePath)
    cqtCfg = CQTConfig()
    rows = [
        _evaluateBenchmarkCase(
            caseName=caseName, expectedStyles=expectedStyles, gtGraph=gtGraph,
            wavP=wavPaths[caseName], root=root, preset=preset, universe=universe,
            universeDbPath=universeDbPath, calibrationDbPath=calibrationDbPath,
            musescorePath=musescorePath, ffmpegPath=ffmpegPath, cqtCfg=cqtCfg,
            runRecoveryStage2=runRecoveryStage2,
        )
        for caseName, expectedStyles, gtGraph in pieces
    ]
    report = _aggregateBenchmarkReport(universeDbPath, manifest, rows, time.perf_counter() - t0)
    (root / "stage3pp_benchmark_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
