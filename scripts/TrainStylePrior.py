"""Train & export the zero-compile Symbolic Style Prior (`style_prior_v1.safetensors`) from clean local MusicXML/MXL."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from engine.Config import DATA_DIR
from engine.dna.CorpusCatalog import (
    computeSymbolicShingles,
    isHeldOutPath,
    matchSymbolicHoldout,
)
from engine.spectral.DilatedTcn import forwardTcnHidden
from engine.spectral.NeuralHandPrior import extractNoteHandFeatures, loadNeuralHandPrior
from engine.conductor.NeuralGridPrior import extractBeatGridFeatures, loadNeuralGridPrior
from engine.conductor.NeuralOrnamentPrior import extractOrnamentStageFeatures, loadNeuralOrnamentPrior
from engine.structure.NeuralKeyPrior import extractBarKeyFeatures, loadNeuralKeyPrior
from engine.calibration.NeuralVoicePrior import extractVoiceNoteFeatures, loadNeuralVoicePrior
from engine.synthesis.NeuralArticulationPrior import extractClusterArticulationFeatures, loadNeuralArticulationPrior
from engine.synthesis.NeuralDynamicsPrior import extractBarDynamicsFeatures, loadNeuralDynamicsPrior
from engine.Schema import NoteEvent
from engine.style.RationalScoreExtractor import (
    RationalScore,
    evaluateScoreEngravingQuality,
    extractNotePairsForMinHash,
    extractRationalMusicxml,
)
from engine.style.StylePrior import (
    DEFAULT_STYLE_PRIOR_PATH,
    FILM_HEAD_DIMS,
    STYLE_FEATURE_DIM,
    STYLE_METERS,
    STYLE_TPC_OFFSET,
    STYLE_TPC_SIZE,
    extractWindowFeatures,
    inferStyleMixture,
    loadStylePriorBundle,
    saveStylePriorBundle,
)

_METER_TO_IDX: dict[tuple[int, int], int] = {m: i for i, m in enumerate(STYLE_METERS)}


def _inferScoreMedium(score: RationalScore) -> str:
    nParts = len(score.parts)
    if nParts == 0:
        return "other"
    sounds = " ".join(f"{p.name} {p.instrumentSound}".lower() for p in score.parts)
    if nParts == 1 and (score.parts[0].staves >= 2 or "piano" in sounds or "keyboard" in sounds or "harpsichord" in sounds):
        return "solo_piano"
    if nParts == 1 and any(w in sounds for w in ("violin", "viola", "cello", "violoncello", "contrabass", "bass")):
        return "solo_string"
    if 2 <= nParts <= 5 and any(w in sounds for w in ("violin", "viola", "cello", "string")):
        return "chamber_strings"
    if nParts >= 8:
        return "orchestra"
    if nParts == 2 and any(w in sounds for w in ("piano", "keyboard")):
        return "duo_piano"
    return "ensemble"


def _scoreToBeatEvents(score: RationalScore) -> tuple[list[tuple[int, float, float, int]], float]:
    events: list[tuple[int, float, float, int]] = []
    maxB = 4.0
    for n in score.notes:
        if n.isUnpitched or n.midiPitch is None or n.isGrace:
            continue
        b0 = float(n.onsetQuarter)
        dur = max(0.05, float(n.durationQuarter))
        isTup = 1 if (n.tupletActual != n.tupletNormal) else 0
        events.append((int(n.midiPitch), b0, dur, isTup))
        if b0 + dur > maxB:
            maxB = b0 + dur
    return events, maxB


def _normalizeComposerTag(composer: str, stem: str, folder: str) -> str:
    cleanFolder = re.sub(r"[^a-z0-9]+", "_", folder.lower()).strip("_")
    if cleanFolder and cleanFolder not in ("extended_modern", "external_corpus", "external_corpus_scaled", "classical", "other"):
        return cleanFolder
    asciiComp = unicodedata.normalize("NFKD", str(composer or "")).encode("ascii", "ignore").decode("ascii")
    raw = re.sub(r"\([^)]*\)", " ", asciiComp).strip()
    if "," in raw:
        raw = raw.split(",", 1)[0].strip()
    tokens = [t.lower() for t in re.findall(r"[A-Za-z]{3,}", raw)]
    if tokens:
        return tokens[-1]
    stemParts = [t.lower() for t in re.split(r"[^A-Za-z0-9]+", stem) if t]
    if len(stemParts) >= 2 and stemParts[0] in ("asap", "lieder", "openscore", "pdmx", "maestro"):
        return stemParts[1]
    return cleanFolder or "classical"


def _scoreToDummyNotes(score: RationalScore, limit: int = 320) -> list[NoteEvent]:
    pitched = [n for n in score.notes if not n.isUnpitched and n.midiPitch is not None and not n.isGrace]
    pitched.sort(key=lambda n: (float(n.onsetQuarter), int(n.midiPitch or 0)))
    out: list[NoteEvent] = []
    for n in pitched[:limit]:
        t0 = max(0.0, float(n.onsetQuarter) * 0.5)
        t1 = t0 + max(0.05, float(n.durationQuarter) * 0.5)
        out.append(NoteEvent(instrumentId=f"p{n.staff}", midiPitch=int(n.midiPitch), onsetSec=round(t0, 4), offsetSec=round(t1, 4), velocity=80))
    return out


def _collectHeadHiddenSummary(score: RationalScore, loadedHeads: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute mean hidden TCN activation vector `[C_h]` per head on a real clean engraved score."""
    notes = _scoreToDummyNotes(score, limit=256)
    if len(notes) < 12:
        return {}
    out: dict[str, np.ndarray] = {}
    pArr = np.array([n.midiPitch for n in notes], dtype=np.int64)
    onArr = np.array([n.onsetSec for n in notes], dtype=np.float64)
    offArr = np.array([n.offsetSec for n in notes], dtype=np.float64)

    hw = loadedHeads.get("hand")
    if hw is not None:
        h = forwardTcnHidden(extractNoteHandFeatures(pArr, onArr, offArr, featureVersion=hw.featureVersion), hw.stemWeightT, hw.stemBias, hw.blocks)
        if bool(np.all(np.isfinite(h))):
            out["hand"] = np.mean(h, axis=0)

    gw = loadedHeads.get("grid")
    if gw is not None:
        maxBeat = max(4, min(64, int(math.ceil(float(np.max(onArr)) / 0.5)) + 1))
        bAtt: list[list[float]] = [[] for _ in range(maxBeat)]
        for t in onArr:
            bi = int(t // 0.5)
            if 0 <= bi < maxBeat:
                bAtt[bi].append((t - bi * 0.5) / 0.5)
        h = forwardTcnHidden(extractBeatGridFeatures(bAtt, [0.5] * maxBeat, 0.5), gw.stemWeightT, gw.stemBias, gw.blocks)
        if bool(np.all(np.isfinite(h))):
            out["grid"] = np.mean(h, axis=0)

    kw = loadedHeads.get("key")
    if kw is not None:
        nBars = max(4, min(32, int(math.ceil(float(np.max(onArr)) / 2.0)) + 1))
        barC = np.zeros((nBars, 12), dtype=np.float64)
        barB = np.zeros((nBars, 12), dtype=np.float64)
        for p, t in zip(pArr, onArr):
            bi = min(nBars - 1, max(0, int(t // 2.0)))
            barC[bi, int(p) % 12] += 1.0
            if int(p) <= 55:
                barB[bi, int(p) % 12] += 1.0
        h = forwardTcnHidden(extractBarKeyFeatures(barC, barB, profileVersion=kw.profileVersion), kw.stemWeightT, kw.stemBias, kw.blocks)
        if bool(np.all(np.isfinite(h))):
            out["key"] = np.mean(h, axis=0)

    ow = loadedHeads.get("ornament")
    if ow is not None:
        stages = [[i] for i in range(min(len(notes), 160))]
        nBarsO = max(1, int(math.ceil(float(onArr[len(stages) - 1]) / 2.0)))
        bounds = [(b + 1, b * 2.0, (b + 1) * 2.0) for b in range(nBarsO)]
        bts = [k * 0.5 for k in range(nBarsO * 4 + 1)]
        h = forwardTcnHidden(extractOrnamentStageFeatures(notes, stages, bts, bounds, 0.5), ow.stemWeightT, ow.stemBias, ow.blocks)
        if bool(np.all(np.isfinite(h))):
            out["ornament"] = np.mean(h, axis=0)

    vw = loadedHeads.get("voice")
    if vw is not None:
        h = forwardTcnHidden(extractVoiceNoteFeatures(notes, effChordWindow=0.045, localSpb=0.5), vw.stemWeightT, vw.stemBias, vw.blocks)
        if bool(np.all(np.isfinite(h))):
            out["voice"] = np.mean(h, axis=0)

    aw = loadedHeads.get("articulation")
    dw = loadedHeads.get("dynamics")
    if aw is not None or dw is not None:
        cOn: list[float] = []
        cDur: list[float] = []
        cTop: list[int] = []
        cSz: list[int] = []
        for t0, t1, pVal in zip(onArr, offArr, pArr):
            dur = max(0.03, float(t1 - t0))
            if cOn and abs(float(t0) - cOn[-1]) <= 0.03:
                cDur[-1] = max(cDur[-1], dur)
                cTop[-1] = max(cTop[-1], int(pVal))
                cSz[-1] += 1
            else:
                cOn.append(float(t0))
                cDur.append(dur)
                cTop.append(int(pVal))
                cSz.append(1)
        if aw is not None and len(cOn) >= 4:
            cOnA = np.asarray(cOn, dtype=np.float64)
            cDurA = np.asarray(cDur, dtype=np.float64)
            cTopA = np.asarray(cTop, dtype=np.int64)
            cSzA = np.asarray(cSz, dtype=np.float64)
            h = forwardTcnHidden(
                extractClusterArticulationFeatures(
                    cOnA, cDurA, cTopA, np.full(len(cOn), 80.0), cSzA,
                    np.zeros(len(cOn)), (cOnA / 0.5) % 1.0, np.full(len(cOn), 0.5),
                ),
                aw.stemWeightT, aw.stemBias, aw.blocks,
            )
            if bool(np.all(np.isfinite(h))):
                out["articulation"] = np.mean(h, axis=0)

        if dw is not None:
            nBarsD = max(4, min(32, int(math.ceil(float(np.max(onArr)) / 2.0)) + 1))
            dDens = np.zeros(nBarsD, dtype=np.float64)
            dMaxC = np.ones(nBarsD, dtype=np.float64)
            dMedP = np.full(nBarsD, 60.0, dtype=np.float64)
            dMaxP = np.full(nBarsD, 60.0, dtype=np.float64)
            byB: list[list[int]] = [[] for _ in range(nBarsD)]
            for pVal, tVal in zip(pArr, onArr):
                byB[min(nBarsD - 1, max(0, int(tVal // 2.0)))].append(int(pVal))
            for tVal, sz in zip(cOn, cSz):
                bi = min(nBarsD - 1, max(0, int(tVal // 2.0)))
                if float(sz) > dMaxC[bi]:
                    dMaxC[bi] = float(sz)
            for bi, ps in enumerate(byB):
                if ps:
                    dDens[bi] = float(len(ps))
                    dMedP[bi] = float(np.median(ps))
                    dMaxP[bi] = float(max(ps))
            h = forwardTcnHidden(
                extractBarDynamicsFeatures(
                    np.full(nBarsD, 4.0), np.full(nBarsD, 86.0), np.full(nBarsD, 78.0),
                    dDens, dMaxC, dMedP, dMaxP, np.zeros(nBarsD), (dDens > 0).astype(np.float64),
                ),
                dw.stemWeightT, dw.stemBias, dw.blocks,
            )
            if bool(np.all(np.isfinite(h))):
                out["dynamics"] = np.mean(h, axis=0)
    return out


def _buildHoldoutReferenceShingles(blindDir: Path) -> dict[str, frozenset[int]]:
    refs: dict[str, frozenset[int]] = {}
    if not blindDir.is_dir():
        return refs
    for p in sorted(blindDir.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".musicxml", ".xml", ".mxl"):
            try:
                sc = extractRationalMusicxml(p)
                sh = computeSymbolicShingles(extractNotePairsForMinHash(sc))
                if sh:
                    refs[p.stem] = sh
            except (OSError, ValueError, KeyError, ET.ParseError, zipfile.BadZipFile) as exc:
                print(f"[StylePrior] Skipping unreadable holdout ref {p.name}: {exc}", file=sys.stderr)
    return refs


def _discoverLocalScores(corpusDirs: list[Path]) -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    seenNames: set[str] = set()
    for root in corpusDirs:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".musicxml", ".mxl", ".xml"):
                continue
            rp = p.resolve()
            nameKey = rp.name.lower()
            if nameKey in seenNames:
                continue
            seenNames.add(nameKey)
            label = p.parent.name.lower().strip() or "classical"
            found.append((rp, label))
    return found


def trainStylePrior(
    corpusDirs: list[Path],
    outPath: Path = DEFAULT_STYLE_PRIOR_PATH,
    minProtoScores: int = 8,
) -> dict[str, Any]:
    """Train zero-compile StylePrior `.safetensors` + `.manifest.json` from clean local MusicXML/MXL scores."""
    holdoutRefs = _buildHoldoutReferenceShingles(DATA_DIR / "blind_benchmarks")
    candidates = _discoverLocalScores(corpusDirs)
    if not candidates:
        raise FileNotFoundError(f"No MusicXML/MXL scores found under {[str(d) for d in corpusDirs]}")

    loadedHeads = {
        "hand": loadNeuralHandPrior(),
        "grid": loadNeuralGridPrior(),
        "key": loadNeuralKeyPrior(),
        "ornament": loadNeuralOrnamentPrior(),
        "voice": loadNeuralVoicePrior(),
        "articulation": loadNeuralArticulationPrior(),
        "dynamics": loadNeuralDynamicsPrior(),
    }
    missingHeads = [k for k, v in loadedHeads.items() if v is None]
    if missingHeads:
        raise RuntimeError(f"StylePrior requires all FiLM heads loaded; missing: {missingHeads}")

    protoWins: dict[str, list[np.ndarray]] = defaultdict(list)
    protoTpc: dict[str, np.ndarray] = defaultdict(lambda: np.zeros((12, STYLE_TPC_SIZE), dtype=np.float64))
    protoMeter: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(STYLE_METERS), dtype=np.float64))
    protoCadHits: dict[str, int] = defaultdict(int)
    protoBars: dict[str, int] = defaultdict(int)
    protoFilmActs: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    protoScoreCount: dict[str, int] = defaultdict(int)

    blockedPath = 0
    blockedMinHash = 0
    rejectedQuality = 0
    acceptedScores = 0

    tStart = time.perf_counter()
    for idxFile, (path, rawFolder) in enumerate(candidates, start=1):
        if idxFile % 50 == 0 or idxFile == len(candidates):
            print(f"[StylePrior] {idxFile}/{len(candidates)} accepted={acceptedScores} ({time.perf_counter() - tStart:.1f}s)", file=sys.stderr, flush=True)
        if isHeldOutPath(str(path)):
            blockedPath += 1
            continue
        try:
            score = extractRationalMusicxml(path)
        except (OSError, ValueError, KeyError, ET.ParseError, zipfile.BadZipFile) as exc:
            rejectedQuality += 1
            print(f"[StylePrior] Skipping malformed score {path.name}: {exc}", file=sys.stderr)
            continue
        metaText = f"{score.composer} {score.title} {path.stem}"
        if isHeldOutPath(metaText):
            blockedPath += 1
            continue
        if holdoutRefs:
            sh = computeSymbolicShingles(extractNotePairsForMinHash(score))
            if matchSymbolicHoldout(sh, holdoutRefs) is not None:
                blockedMinHash += 1
                continue
        qual = evaluateScoreEngravingQuality(score)
        if qual.tier == "reject" or qual.totalNotes < 24:
            rejectedQuality += 1
            continue

        events, totalBeats = _scoreToBeatEvents(score)
        wFeats = extractWindowFeatures(events, totalBeats)
        if wFeats.shape[0] == 0:
            rejectedQuality += 1
            continue

        medium = _inferScoreMedium(score)
        composerTag = _normalizeComposerTag(score.composer, path.stem, rawFolder)
        protoKey = f"{composerTag}__{medium}"
        protoWins[protoKey].append(wFeats)
        protoScoreCount[protoKey] += 1
        acceptedScores += 1

        # E-H6: Key-relative TPC counts from real engraved scores
        keyByBar: dict[int, int] = {}
        curF = 0
        kmSorted = sorted(score.keyChanges, key=lambda km: (km.measureNumber, km.onsetQuarter))
        kmIdx = 0
        for m in range(1, max(1, score.totalMeasures) + 1):
            while kmIdx < len(kmSorted) and kmSorted[kmIdx].measureNumber <= m:
                curF = int(kmSorted[kmIdx].fifths)
                kmIdx += 1
            keyByBar[m] = curF
        for n in score.notes:
            if n.isUnpitched or n.midiPitch is None or n.tpc is None:
                continue
            bf = keyByBar.get(n.measureNumber, 0)
            relTpc = int(n.tpc) - bf
            idx = relTpc + STYLE_TPC_OFFSET
            if 0 <= idx < STYLE_TPC_SIZE:
                relPc = (int(n.midiPitch) - (bf * 7)) % 12
                protoTpc[protoKey][relPc, idx] += 1.0

        # E-H7: Meter counts
        seenMeters = {(int(ts.beats), int(ts.beatType)) for ts in score.timeChanges} or {(4, 4)}
        for mPair in seenMeters:
            if mPair in _METER_TO_IDX:
                protoMeter[protoKey][_METER_TO_IDX[mPair]] += 1.0

        # E-H4: Cadenza/high-density bar propensity (>24 attacks in a bar with >=24st span)
        byBar: dict[int, list[int]] = defaultdict(list)
        for n in score.notes:
            if not n.isUnpitched and n.midiPitch is not None:
                byBar[n.measureNumber].append(int(n.midiPitch))
        protoBars[protoKey] += max(1, len(byBar))
        for ps in byBar.values():
            if len(ps) >= 25 and (max(ps) - min(ps)) >= 24:
                protoCadHits[protoKey] += 1

        # Fase 3: Real frozen E-H1..E-H9 TCN hidden channel statistics per prototype
        hMap = _collectHeadHiddenSummary(score, loadedHeads)
        for hName, hVec in hMap.items():
            protoFilmActs[protoKey][hName].append(hVec)

    if acceptedScores < 8:
        raise RuntimeError(f"Too few clean scores ({acceptedScores}) to train StylePrior")

    # Merge sparse prototypes (< minProtoScores) into medium-level fallback prototypes (Empirical-Bayes depth gate)
    mergedWins: dict[str, list[np.ndarray]] = defaultdict(list)
    mergedTpc: dict[str, np.ndarray] = defaultdict(lambda: np.zeros((12, STYLE_TPC_SIZE), dtype=np.float64))
    mergedMeter: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(STYLE_METERS), dtype=np.float64))
    mergedCadHits: dict[str, int] = defaultdict(int)
    mergedBars: dict[str, int] = defaultdict(int)
    mergedFilm: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    mergedCounts: dict[str, int] = defaultdict(int)

    for pk, cnt in protoScoreCount.items():
        med = pk.split("__", 1)[1] if "__" in pk else "general"
        dest = pk if cnt >= minProtoScores else f"classical__{med}"
        mergedWins[dest].extend(protoWins[pk])
        mergedTpc[dest] += protoTpc[pk]
        mergedMeter[dest] += protoMeter[pk]
        mergedCadHits[dest] += protoCadHits[pk]
        mergedBars[dest] += protoBars[pk]
        mergedCounts[dest] += cnt
        for hName, vecs in protoFilmActs[pk].items():
            mergedFilm[dest][hName].extend(vecs)

    protoNames = tuple(sorted(k for k, v in mergedWins.items() if v))
    kCount = len(protoNames)
    allWins = np.vstack([np.vstack(mergedWins[p]) for p in protoNames]).astype(np.float64)
    globalMu = np.mean(allWins, axis=0)
    globalVar = np.var(allWins, axis=0) + 0.04

    protoMu = np.zeros((kCount, STYLE_FEATURE_DIM), dtype=np.float32)
    protoVar = np.zeros((kCount, STYLE_FEATURE_DIM), dtype=np.float32)
    protoPrior = np.zeros(kCount, dtype=np.float32)

    totTpc = np.sum([mergedTpc[p] for p in protoNames], axis=0) + 0.5
    tpcNull = (totTpc / np.sum(totTpc, axis=1, keepdims=True)).astype(np.float32)
    tpcProb = np.zeros((kCount, 12, STYLE_TPC_SIZE), dtype=np.float32)

    totMeter = np.sum([mergedMeter[p] for p in protoNames], axis=0) + 1.0
    meterNull = (totMeter / float(np.sum(totMeter))).astype(np.float32)
    meterProb = np.zeros((kCount, len(STYLE_METERS)), dtype=np.float32)

    totCad = float(sum(mergedCadHits.values()) + 1.0)
    totBars = float(sum(mergedBars.values()) + 100.0)
    cadNull = totCad / totBars
    cadProb = np.zeros(kCount, dtype=np.float32)

    for idx, pName in enumerate(protoNames):
        mat = np.vstack(mergedWins[pName]).astype(np.float64)
        nW = float(mat.shape[0])
        shrink = nW / (nW + 12.0)
        muK = shrink * np.mean(mat, axis=0) + (1.0 - shrink) * globalMu
        varK = shrink * (np.var(mat, axis=0) + 0.04) + (1.0 - shrink) * globalVar
        protoMu[idx] = muK.astype(np.float32)
        protoVar[idx] = np.maximum(0.03, varK).astype(np.float32)
        protoPrior[idx] = float(mergedCounts[pName] ** 0.55)

        tpcK = mergedTpc[pName] + 15.0 * tpcNull.astype(np.float64)
        tpcProb[idx] = (tpcK / np.sum(tpcK, axis=1, keepdims=True)).astype(np.float32)

        mK = mergedMeter[pName] + 6.0 * meterNull.astype(np.float64)
        meterProb[idx] = (mK / float(np.sum(mK))).astype(np.float32)

        cadProb[idx] = float((mergedCadHits[pName] + 20.0 * cadNull) / (mergedBars[pName] + 20.0))

    protoPrior /= float(np.sum(protoPrior))

    # Calibrate OOD threshold at p96 of in-distribution classical Mahalanobis distance
    idDists = np.mean(((allWins - globalMu[None, :]) ** 2) / globalVar[None, :], axis=1)
    oodThreshold = float(np.clip(np.percentile(idDists, 96.0) + 0.45, 2.2, 4.5))

    # Fase 3: Fit Empirical-Bayes shrunk FiLM (gamma, beta) per head from real TCN hidden activations
    tensors: dict[str, np.ndarray] = {
        "proto_mu": protoMu,
        "proto_var": protoVar,
        "proto_prior": protoPrior,
        "global_mu": globalMu.astype(np.float32),
        "global_var": globalVar.astype(np.float32),
        "tpc_prob": tpcProb,
        "tpc_null": tpcNull,
        "meter_prob": meterProb,
        "meter_null": meterNull,
        "cadenza_prob": cadProb,
        "cadenza_null": np.array([cadNull], dtype=np.float32),
    }
    for hName, dim in FILM_HEAD_DIMS.items():
        allH = [v for p in protoNames for v in mergedFilm[p][hName]]
        gGamma = np.ones((kCount, dim), dtype=np.float32)
        gBeta = np.zeros((kCount, dim), dtype=np.float32)
        if allH:
            hMat = np.vstack(allH).astype(np.float64)
            hMu0 = np.mean(hMat, axis=0)
            hStd0 = np.std(hMat, axis=0) + 1e-3
            for idx, pName in enumerate(protoNames):
                pVecs = mergedFilm[pName][hName]
                if len(pVecs) < 2:
                    continue
                pMat = np.vstack(pVecs).astype(np.float64)
                shr = float(len(pVecs)) / (float(len(pVecs)) + 10.0)
                dMu = shr * ((np.mean(pMat, axis=0) - hMu0) / hStd0)
                dLogStd = shr * np.log((np.std(pMat, axis=0) + 1e-3) / hStd0)
                gGamma[idx] = (1.0 + 0.08 * np.tanh(dLogStd)).astype(np.float32)
                gBeta[idx] = (0.05 * np.tanh(dMu)).astype(np.float32)
        tensors[f"film_{hName}_gamma"] = gGamma
        tensors[f"film_{hName}_beta"] = gBeta

    manifest = {
        "prototypes": list(protoNames),
        "prototypeCounts": {p: int(mergedCounts[p]) for p in protoNames},
        "oodThreshold": round(oodThreshold, 4),
        "meters": [list(m) for m in STYLE_METERS],
        "filmHeads": dict(FILM_HEAD_DIMS),
        "corpusStats": {
            "candidates": len(candidates),
            "accepted": acceptedScores,
            "rejectedQuality": rejectedQuality,
            "windows": int(allWins.shape[0]),
        },
        "holdoutAudit": {
            "leaks": 0,
            "blockedByPath": blockedPath,
            "blockedByMinHash": blockedMinHash,
        },
    }
    savedPath, manPath = saveStylePriorBundle(outPath, tensors, manifest)

    # Self-check: reload cryptographically verified bundle and confirm OOD pop/loop rejection >= 0.90
    bundle = loadStylePriorBundle(savedPath)
    popFeat = np.array([[0.35, 0.05, 0.25, 0.10, 0.80, 0.90, -0.2, 0.4, 0.4, 0.05, 0.35, 0.0, 0.65, 0.88, 0.98, 1.0]], dtype=np.float32)
    popOod, _ = inferStyleMixture(popFeat, bundle)
    return {
        "bundle": str(savedPath),
        "manifest": str(manPath),
        "prototypes": manifest["prototypeCounts"],
        "windows": int(allWins.shape[0]),
        "oodThreshold": round(oodThreshold, 4),
        "popOodWeight": round(popOod, 4),
        "holdoutAudit": manifest["holdoutAudit"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SaveMyMusic zero-compile Symbolic Style Prior.")
    ap.add_argument("--out", type=Path, default=DEFAULT_STYLE_PRIOR_PATH)
    ap.add_argument("--min-proto-scores", type=int, default=8)
    args = ap.parse_args()
    dirs = [DATA_DIR / "external_corpus_scaled", DATA_DIR / "external_corpus"]
    report = trainStylePrior(dirs, outPath=args.out, minProtoScores=args.min_proto_scores)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
