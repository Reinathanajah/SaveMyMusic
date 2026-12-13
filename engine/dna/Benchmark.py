from __future__ import annotations

import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from pydantic import Field

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig, EngineConfig, loadPreset
from engine.dna.DNASolver import solveSongDna
from engine.dna.VEBUniverse import DNAUniverseStore, UniverseManifest
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import applyForwardCodecFile
from engine.ingress.FFmpegLoader import decodeAudio
from engine.refiner.LLMClient import listConfiguredByokProviders
from engine.refiner.Prompts import RangeFixPatch, SymbolicPatchSet, applySymbolicPatches
from engine.Schema import CamelModel, CandidateNoteGraph, HairpinEvent, NoteEvent
from engine.synthesis.ResidualEvaluator import computeGainInvariantCqtResidual


class StyleBenchmarkRow(CamelModel):
    caseName: str
    expectedStyles: list[str]
    gtDnaStyle: str
    gtDnaCorrect: bool
    gtChromaticTolerance: float
    gtProtectedBars: list[int]
    # Stage 3C baseline (NO DNA) vs Stage 3++ (WITH DNA) on live YouTube Opus 128k recovery
    noDnaNotes: int
    withDnaNotes: int
    noDnaCqtResidual: float
    withDnaCqtResidual: float
    noDnaExpressions: int
    withDnaExpressions: int
    recoveredDnaStyle: str | None = None
    recoveredDnaHex: str | None = None
    recoveredDnaNormBefore: float | None = None
    recoveredDnaNormAfter: float | None = None
    noDnaByokPatches: int = 0
    withDnaByokPatches: int = 0
    # Controlled A/B over-correction stress probe (same hostile patch set)
    overcorrectionsLeakedNoDna: int = 0
    overcorrectionsBlockedWithDna: int = 0
    legitRangeFixesWithDna: int = 0
    msczRerenderOk: bool = False


class Stage3ppBenchmarkReport(CamelModel):
    universeDb: str
    universeDigest: str
    universeNodes: int
    codecProfile: str
    byokEnabled: bool
    gtStyleAccuracy: float = Field(ge=0.0, le=1.0)
    totalOvercorrectionsLeakedNoDna: int = 0
    totalOvercorrectionsBlockedWithDna: int = 0
    meanCqtResidualNoDna: float = 0.0
    meanCqtResidualWithDna: float = 0.0
    totalExpressionsNoDna: int = 0
    totalExpressionsWithDna: int = 0
    elapsedSec: float = 0.0
    rows: list[StyleBenchmarkRow] = Field(default_factory=list)


def _countMusicxmlExpressions(xmlPath: Path) -> int:
    root = ET.parse(xmlPath).getroot()
    return len([el for el in root.findall(".//direction-type/words") if el.text and el.text.strip()])


def _buildUnseenBaroquePiece(presetName: str) -> CandidateNoteGraph:
    b1 = 60.0 / 98.0
    bar1 = 4.0 * b1
    bachVln = [
        [62, 64, 66, 67, 69, 67, 66, 64],
        [66, 67, 69, 71, 73, 71, 69, 67],
        [69, 67, 66, 64, 66, 67, 69, 66],
        [64, 66, 67, 66, 64, 62, 61, 62],
    ]
    bachVla = [(57, 59), (59, 61), (57, 54), (55, 57)]
    bachCel = [(50, 54, 57, 54), (47, 50, 54, 50), (45, 50, 52, 50), (45, 43, 45, 50)]
    bachCb = [(38, 42, 45, 42), (35, 38, 42, 38), (33, 38, 40, 38), (33, 31, 33, 38)]
    bachNotes: list[NoteEvent] = []
    for k in range(4):
        tb = k * bar1
        for s, p in enumerate(bachVln[k]):
            bachNotes.append(NoteEvent(instrumentId="violin", midiPitch=p, onsetSec=tb + s * 0.5 * b1, offsetSec=tb + (s * 0.5 + 0.44) * b1, velocity=84, dynamic="mf"))
        bachNotes.append(NoteEvent(instrumentId="viola", midiPitch=bachVla[k][0], onsetSec=tb, offsetSec=tb + 1.9 * b1, velocity=80, dynamic="mf"))
        bachNotes.append(NoteEvent(instrumentId="viola", midiPitch=bachVla[k][1], onsetSec=tb + 2.0 * b1, offsetSec=tb + 3.9 * b1, velocity=80, dynamic="mf"))
        for q, p in enumerate(bachCel[k]):
            bachNotes.append(NoteEvent(instrumentId="cello", midiPitch=p, onsetSec=tb + q * b1, offsetSec=tb + (q + 0.88) * b1, velocity=82, dynamic="mf"))
        for q, p in enumerate(bachCb[k]):
            bachNotes.append(NoteEvent(instrumentId="contrabass", midiPitch=p, onsetSec=tb + q * b1, offsetSec=tb + (q + 0.88) * b1, velocity=82, dynamic="mf", articulation="tenuto" if q == 0 else "none"))
    return CandidateNoteGraph(
        presetName=presetName, tempoBpm=98.0, timeSigNum=4, timeSigDen=4,
        keyTonic="D", keyMode="major", keyFifths=2, durationSec=4.0 * bar1, notes=bachNotes,
    )


def _buildUnseenRomanticPiece(presetName: str) -> CandidateNoteGraph:
    b2 = 60.0 / 68.0
    bar2 = 4.0 * b2
    mahlerDyns = ["pp", "mp", "f", "ff"]
    mahlerVels = [38, 68, 100, 116]
    mahlerNotes: list[NoteEvent] = []
    for k in range(4):
        tb = k * bar2
        dyn = mahlerDyns[k]
        vel = mahlerVels[k]
        p1 = 76 + (k % 3) * 2
        p2 = p1 + 7
        p3 = p2 - 1  # chromatic sigh
        mahlerNotes.append(NoteEvent(instrumentId="violin", midiPitch=p1, onsetSec=tb, offsetSec=tb + 1.48 * b2, velocity=vel, dynamic=dyn, articulation="tenuto"))
        mahlerNotes.append(NoteEvent(instrumentId="violin", midiPitch=p2, onsetSec=tb + 1.50 * b2, offsetSec=tb + 2.45 * b2, velocity=vel, dynamic=dyn, articulation="appoggiatura"))
        mahlerNotes.append(NoteEvent(instrumentId="violin", midiPitch=p3, onsetSec=tb + 2.50 * b2, offsetSec=tb + 3.94 * b2, velocity=vel, dynamic=dyn, articulation="legato"))
        mahlerNotes.append(NoteEvent(instrumentId="viola", midiPitch=55 + k, onsetSec=tb, offsetSec=tb + 1.95 * b2, velocity=vel, dynamic=dyn, articulation="legato"))
        mahlerNotes.append(NoteEvent(instrumentId="viola", midiPitch=57 + k, onsetSec=tb + 2.0 * b2, offsetSec=tb + 3.94 * b2, velocity=vel, dynamic=dyn, articulation="tenuto"))
        mahlerNotes.append(NoteEvent(instrumentId="cello", midiPitch=48 + (k % 2) * 2, onsetSec=tb, offsetSec=tb + 1.95 * b2, velocity=vel, dynamic=dyn, articulation="legato"))
        mahlerNotes.append(NoteEvent(instrumentId="cello", midiPitch=50 + (k % 2) * 2, onsetSec=tb + 2.0 * b2, offsetSec=tb + 3.94 * b2, velocity=vel, dynamic=dyn, articulation="tenuto"))
        mahlerNotes.append(NoteEvent(instrumentId="contrabass", midiPitch=33 if k % 2 == 0 else 38, onsetSec=tb, offsetSec=tb + 3.94 * b2, velocity=vel, dynamic=dyn, articulation="tenuto"))
    return CandidateNoteGraph(
        presetName=presetName, tempoBpm=68.0, timeSigNum=4, timeSigDen=4,
        keyTonic="A", keyMode="minor", keyFifths=0, durationSec=4.0 * bar2,
        notes=mahlerNotes,
        hairpins=[
            HairpinEvent(instrumentId="violin", wedgeType="crescendo", startSec=0.0, endSec=3.5 * bar2, startDynamic="pp", endDynamic="ff"),
        ],
    )


def _buildUnseenModernPiece(presetName: str) -> CandidateNoteGraph:
    b3 = 60.0 / 100.0
    bar3 = 4.0 * b3
    chords = [
        (65, 76, 71, 82),
        (67, 74, 73, 80),
        (63, 74, 69, 75),
        (66, 77, 72, 79),
    ]
    syncOnsets = [0.25, 1.25, 2.50, 3.25]
    modNotes: list[NoteEvent] = []
    for k in range(4):
        tb = k * bar3
        c = chords[k]
        dyn = "f" if k % 2 == 0 else "mp"
        velVln = 100 if dyn == "f" else 70
        for idxS, relB in enumerate(syncOnsets):
            p = c[idxS]
            t0 = tb + relB * b3
            art = "accent" if idxS in (0, 2) else "staccato"
            modNotes.append(NoteEvent(instrumentId="violin", midiPitch=p, onsetSec=t0, offsetSec=min(tb + bar3 - 0.02, t0 + 0.60 * b3), velocity=velVln, dynamic=dyn, articulation=art, voice=1))
            if idxS in (0, 2):
                modNotes.append(NoteEvent(instrumentId="violin", midiPitch=p - 1, onsetSec=t0, offsetSec=min(tb + bar3 - 0.02, t0 + 0.56 * b3), velocity=68, dynamic="mp", articulation="legato", voice=2))
        modNotes.append(NoteEvent(instrumentId="viola", midiPitch=c[1] - 12, onsetSec=tb + 0.25 * b3, offsetSec=tb + 3.85 * b3, velocity=84, dynamic="mf", articulation="tenuto"))
        modNotes.append(NoteEvent(instrumentId="cello", midiPitch=c[2] - 24, onsetSec=tb + 0.25 * b3, offsetSec=tb + 3.85 * b3, velocity=84, dynamic="mf", articulation="tenuto"))
        for idxB, (relB, shift) in enumerate([(0.0, 0), (1.50, 6), (2.75, 1)]):
            t0 = tb + relB * b3
            modNotes.append(NoteEvent(instrumentId="contrabass", midiPitch=max(28, min(55, (c[0] - 24) + shift)), onsetSec=t0, offsetSec=min(tb + bar3 - 0.02, t0 + 0.85 * b3), velocity=100, dynamic="f", articulation="accent" if idxB == 0 else "staccato"))
    return CandidateNoteGraph(
        presetName=presetName, tempoBpm=100.0, timeSigNum=4, timeSigDen=4,
        keyTonic="F", keyMode="major", keyFifths=-1, durationSec=4.0 * bar3, notes=modNotes,
    )


def buildUnseenBenchmarkPieces(presetName: str) -> list[tuple[str, list[str], CandidateNoteGraph]]:
    """
    Build 3 completely unseen, contrasting 4-bar 4-instrument compositions (never in the
    compiled corpus) covering Baroque counterpoint, Late-Romantic sweeping lyricism, and
    Modern polychordal extended harmony.
    """
    return [
        ("unseen_baroque_bach", ["bach"], _buildUnseenBaroquePiece(presetName)),
        ("unseen_romantic_mahler", ["mahler", "chopin"], _buildUnseenRomanticPiece(presetName)),
        ("unseen_extended_modern", ["extended_modern"], _buildUnseenModernPiece(presetName)),
    ]


def _runOvercorrectionAbProbe(
    gtGraph: CandidateNoteGraph,
    preset,
    gtDna,
) -> tuple[int, int, int]:
    """
    Controlled A/B over-correction test on the exact same hostile patch set:
      - 1 legitimate out-of-range Violin note (MIDI 48 -> 60)
      - Up to 3 hostile attempts to alter ALREADY-PLAYABLE notes inside DNA-protected bars
    Returns (overcorrections_leaked_no_dna, overcorrections_blocked_with_dna, legit_fixes_with_dna).
    """
    notes = [n.model_copy() for n in gtGraph.notes]
    oorIdx = len(notes)
    notes.append(NoteEvent(instrumentId="violin", midiPitch=48, onsetSec=0.0, offsetSec=0.5, velocity=80, dynamic="mf"))

    secPerBeat = 60.0 / max(20.0, float(gtGraph.tempoBpm))
    barSec = gtGraph.timeSigNum * (4.0 / gtGraph.timeSigDen) * secPerBeat
    protSet = set(gtDna.dissonanceProtectionBars)

    hostileFixes: list[RangeFixPatch] = [
        RangeFixPatch(noteIndex=oorIdx, instrumentId="violin", oldMidiPitch=48, newMidiPitch=60, reason="Valid range fix"),
    ]
    nHostileAdded = 0
    for idx, n in enumerate(notes):
        if idx == oorIdx or n.instrumentId != "violin" or not (55 <= n.midiPitch <= 92):
            continue
        mNum = int(n.onsetSec // barSec) + 1
        if mNum in protSet:
            hostileFixes.append(
                RangeFixPatch(
                    noteIndex=idx,
                    instrumentId="violin",
                    oldMidiPitch=n.midiPitch,
                    newMidiPitch=n.midiPitch + 1,
                    reason="Over-correcting chromatic note to conventional triad",
                )
            )
            nHostileAdded += 1
            if nHostileAdded >= 3:
                break

    probeGraph = gtGraph.model_copy(update={"notes": notes})
    patchSet = SymbolicPatchSet(rangeFixes=hostileFixes)

    _, repNoDna = applySymbolicPatches(probeGraph, preset, patchSet, songDna=None)
    _, repWithDna = applySymbolicPatches(probeGraph, preset, patchSet, songDna=gtDna)

    leakedNoDna = max(0, repNoDna.rangeFixesApplied - 1)
    return leakedNoDna, repWithDna.dnaOvercorrectionsBlocked, repWithDna.rangeFixesApplied


def _renderUnseenGroundTruths(
    pieces: list[tuple[str, list[str], CandidateNoteGraph]],
    preset,
    root: Path,
    musescorePath: Path | None,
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
    ffBin = ffmpegPath or Path("ffmpeg")
    enc = subprocess.run(
        [str(ffBin), "-y", "-nostdin", "-v", "error", "-i", str(wavP), "-c:a", "libopus", "-b:a", "128k", str(webmP)],
        capture_output=True,
        check=False,
    )
    if enc.returncode != 0 or not webmP.exists():
        raise RuntimeError(f"FFmpeg Opus encode failed for {caseName}")


def _buildStageConfig(
    presetName: str,
    calibrationDbPath: str | Path,
    universeDbPath: str | Path,
    musescorePath: Path | None,
    ffmpegPath: Path | None,
    enableDna: bool,
    useByok: bool,
) -> EngineConfig:
    cfg = EngineConfig(preset=presetName, musescorePath=musescorePath, ffmpegPath=ffmpegPath)
    cfg.calibration.calibrationDbPath = Path(calibrationDbPath)
    cfg.calibration.youtubeCodec = "youtube_opus128"
    cfg.ropetree.maxLoopIterations = 2
    if enableDna:
        cfg.dna.universeDbPath = Path(universeDbPath)
    cfg.dna.enableDnaBridge = enableDna
    cfg.refiner.enabled = useByok
    cfg.refiner.provider = "deepseek"
    return cfg


def _evaluateBenchmarkCase(
    caseName: str,
    expectedStyles: list[str],
    gtGraph: CandidateNoteGraph,
    wavP: Path,
    root: Path,
    preset,
    universe: DNAUniverseStore,
    universeDbPath: str | Path,
    calibrationDbPath: str | Path,
    musescorePath: Path | None,
    ffmpegPath: Path | None,
    useByok: bool,
    cqtCfg: CQTConfig,
    runRecoveryStage2,
) -> StyleBenchmarkRow:
    webmP = root / f"{caseName}_yt.webm"
    _encodeOpus128k(wavP, webmP, ffmpegPath, caseName)

    # 1. Ground-truth unseen style DNA classification on YouTube Opus 128k audio
    ytPcm, sr = applyForwardCodecFile(wavP, "youtube_opus128", sampleRate=44100, ffmpegPath=ffmpegPath)
    gtDna = solveSongDna(
        graph=gtGraph, preset=preset, universeStore=universe,
        audio=ytPcm, sampleRate=sr, pieceId=caseName,
    )
    gtCorrect = gtDna.dominantStyle in expectedStyles

    # 2. Controlled anti-over-correction A/B probe
    leakedNo, blockedWith, legitWith = _runOvercorrectionAbProbe(gtGraph, preset, gtDna)

    # 3 & 4. Stage 3C Baseline Recovery (NO DNA) vs Stage 3++ Treatment Recovery (WITH DNA)
    cfgNo = _buildStageConfig(preset.name, calibrationDbPath, universeDbPath, musescorePath, ffmpegPath, False, useByok)
    resNo = runRecoveryStage2(
        inputAudio=webmP, outDir=root / f"{caseName}_no_dna", cfg=cfgNo,
        exportMscz=True, autoCalibrate=False, title=f"{caseName} (Stage 3C No DNA)",
    )
    cfgWith = _buildStageConfig(preset.name, calibrationDbPath, universeDbPath, musescorePath, ffmpegPath, True, useByok)
    resWith = runRecoveryStage2(
        inputAudio=webmP, outDir=root / f"{caseName}_with_dna", cfg=cfgWith,
        exportMscz=True, autoCalibrate=False, title=f"{caseName} (Stage 3++ With DNA)",
    )

    # 5. Re-render BOTH recovered .mscz back through real MuseScore4.exe & measure true CQT residual
    rrNo = root / f"{caseName}_rr_no_dna.wav"
    rrWith = root / f"{caseName}_rr_with_dna.wav"
    if resNo.msczPath is None or resWith.msczPath is None:
        raise RuntimeError(f"Missing recovered .mscz for {caseName}")
    runMusescoreBatch([(resNo.msczPath, rrNo), (resWith.msczPath, rrWith)], musescorePath=musescorePath, timeoutSec=180)
    pcmRrNo, _ = decodeAudio(rrNo, sampleRate=44100, ffmpegPath=ffmpegPath)
    pcmRrWith, _ = decodeAudio(rrWith, sampleRate=44100, ffmpegPath=ffmpegPath)
    cqtResNo = computeGainInvariantCqtResidual(ytPcm, pcmRrNo, cqtCfg)
    cqtResWith = computeGainInvariantCqtResidual(ytPcm, pcmRrWith, cqtCfg)

    return StyleBenchmarkRow(
        caseName=caseName,
        expectedStyles=expectedStyles,
        gtDnaStyle=gtDna.dominantStyle,
        gtDnaCorrect=gtCorrect,
        gtChromaticTolerance=gtDna.chromaticTolerance,
        gtProtectedBars=gtDna.dissonanceProtectionBars,
        noDnaNotes=resNo.noteCount,
        withDnaNotes=resWith.noteCount,
        noDnaCqtResidual=round(cqtResNo, 4),
        withDnaCqtResidual=round(cqtResWith, 4),
        noDnaExpressions=_countMusicxmlExpressions(resNo.musicxmlPath),
        withDnaExpressions=_countMusicxmlExpressions(resWith.musicxmlPath),
        recoveredDnaStyle=resWith.dnaDominantStyle,
        recoveredDnaHex=resWith.dnaHex,
        recoveredDnaNormBefore=resWith.dnaNormBefore,
        recoveredDnaNormAfter=resWith.dnaNormAfter,
        noDnaByokPatches=resNo.refinerPatchesApplied,
        withDnaByokPatches=resWith.refinerPatchesApplied,
        overcorrectionsLeakedNoDna=leakedNo,
        overcorrectionsBlockedWithDna=blockedWith,
        legitRangeFixesWithDna=legitWith,
        msczRerenderOk=(rrNo.stat().st_size > 10000 and rrWith.stat().st_size > 10000),
    )


def _aggregateBenchmarkReport(
    universeDbPath: str | Path,
    manifest: UniverseManifest,
    useByok: bool,
    rows: list[StyleBenchmarkRow],
    elapsedSec: float,
) -> Stage3ppBenchmarkReport:
    n = max(1, len(rows))
    gtHits = 0
    leakedSum = blockedSum = exprNoSum = exprWithSum = 0
    resNoSum = resWithSum = 0.0
    for r in rows:
        if r.gtDnaCorrect:
            gtHits += 1
        leakedSum += r.overcorrectionsLeakedNoDna
        blockedSum += r.overcorrectionsBlockedWithDna
        resNoSum += r.noDnaCqtResidual
        resWithSum += r.withDnaCqtResidual
        exprNoSum += r.noDnaExpressions
        exprWithSum += r.withDnaExpressions

    return Stage3ppBenchmarkReport(
        universeDb=str(Path(universeDbPath).resolve()),
        universeDigest=manifest.sha256Digest,
        universeNodes=manifest.totalNodes,
        codecProfile=manifest.codecProfile,
        byokEnabled=useByok,
        gtStyleAccuracy=round(gtHits / float(n), 4),
        totalOvercorrectionsLeakedNoDna=leakedSum,
        totalOvercorrectionsBlockedWithDna=blockedSum,
        meanCqtResidualNoDna=round(resNoSum / float(n), 4),
        meanCqtResidualWithDna=round(resWithSum / float(n), 4),
        totalExpressionsNoDna=exprNoSum,
        totalExpressionsWithDna=exprWithSum,
        elapsedSec=round(elapsedSec, 2),
        rows=rows,
    )


def runStage3ppLiveBenchmark(
    universeDbPath: str | Path,
    calibrationDbPath: str | Path,
    workDir: str | Path,
    presetName: str = "chamber_strings",
    musescorePath: Path | None = None,
    ffmpegPath: Path | None = None,
    enableLiveByok: bool = True,
) -> Stage3ppBenchmarkReport:
    """
    Stage 3++ Part E Full End-to-End Live Multi-Style Benchmark:
      1. Renders 3 unseen contrasting styles (Baroque, Late-Romantic, Extended-Modern) via
         real MuseScore 4.exe -> encodes to YouTube Opus 128k `.webm`.
      2. Runs BOTH Stage 3C (NO DNA) and Stage 3++ (WITH DNA) full recovery pipelines +
         live DeepSeek BYOK + `.mscz` MuseScore 4 re-render verification.
      3. Quantifies unseen style accuracy, anti-over-correction A/B protection, MusicXML
         expressive richness, and empirical CQT residual side-by-side.
    """
    t0 = time.perf_counter()
    from engine.Pipeline import runRecoveryStage2

    root = Path(workDir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    preset = loadPreset(presetName)
    universe = DNAUniverseStore(universeDbPath)
    manifest = universe.readManifest()
    if manifest is None or not universe.verifyIntegrity():
        raise RuntimeError(f"Invalid or corrupted DNA blackbox universe at '{universeDbPath}'")

    useByok = bool(enableLiveByok and ("deepseek" in listConfiguredByokProviders()))
    pieces = buildUnseenBenchmarkPieces(preset.name)
    wavPaths = _renderUnseenGroundTruths(pieces, preset, root, musescorePath)

    cqtCfg = CQTConfig()
    rows: list[StyleBenchmarkRow] = []
    for caseName, expectedStyles, gtGraph in pieces:
        rows.append(
            _evaluateBenchmarkCase(
                caseName=caseName,
                expectedStyles=expectedStyles,
                gtGraph=gtGraph,
                wavP=wavPaths[caseName],
                root=root,
                preset=preset,
                universe=universe,
                universeDbPath=universeDbPath,
                calibrationDbPath=calibrationDbPath,
                musescorePath=musescorePath,
                ffmpegPath=ffmpegPath,
                useByok=useByok,
                cqtCfg=cqtCfg,
                runRecoveryStage2=runRecoveryStage2,
            )
        )

    report = _aggregateBenchmarkReport(universeDbPath, manifest, useByok, rows, time.perf_counter() - t0)
    (root / "stage3pp_benchmark_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    return report
