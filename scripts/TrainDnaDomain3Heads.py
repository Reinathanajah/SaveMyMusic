"""Train Domain-3 DNA Heads (DNA-H1 Switchbar, DNA-H3 Spectral-Normed KM-GAT, DNA-H4 Motif) & Compile UniverseV2."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
from pathlib import Path
import signal
import sqlite3
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from engine.Config import DATA_DIR, loadPreset
from engine.dna.BarNodeMatrix import (
    TRACK_A_BETA_SUM as BETA_SUM,
    TRACK_A_KM_LAMBDA as KM_LAMBDA,
    TRACK_A_MAX_BP_ITERS as MAX_BP_ITERS,
    _bucketNotesByBar,
    _extractOneBarVectors,
    buildBarNodeMatrix,
)
from engine.dna.BarPacker import packGraphToBarFootprints
from engine.dna.BitstringCodec import encodeBitstringU64, encodeMortonU24
from engine.dna.CorpusBuilder import STYLE_CATALOG
from engine.dna.CorpusCatalog import isHeldOutPath
from engine.dna.InstrumentTaxonomy import (
    CANONICAL_INSTRUMENTS,
    DEFAULT_PER_COMPOSER_CAP,
    INSTRUMENT_BY_ID,
    UNPITCHED_RHYTHMIC_MASK_48,
    CompiledUniverseV2,
    ProvenanceRecord,
    compileUniverseV2,
    resolveCanonicalInstrumentId,
)
from engine.dna.NeuralDnaHeads import (
    DEFAULT_DNA_HEADS_MODEL_PATH,
    DNA_H1_IN_DIM,
    DNA_H1_NUM_SHELVES,
    DNA_H1_OUT_DIM,
    DNA_H3_LIPSCHITZ_CAP,
    DNA_H3_NODE_DIM,
    DNA_H3_Z_DIM,
    DNA_H4_IN_DIM,
    DNA_H4_OUT_DIM,
    extractTranspositionInvariantContour24,
    loadNeuralDnaHeads,
    verifyEmpiricalLipschitzBound,
)
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)
from engine.dna.ScoreParsers import parseExternalMusicxmlToGraph
from engine.dna.VEBUniverse import DNAUniverseStore
from engine.neural.transkun.Data import parseMIDIFile
from engine.Schema import CandidateNoteGraph, NoteEvent
from scripts.TrainTranskunAdapter import isTranskunHoldoutPath

DEFAULT_UNIVERSE_V2_PATH: Path = DATA_DIR / "dna_universe_v2.smmdna"
DEFAULT_QUOTA_LEDGER_PATH: str = "/content/drive/MyDrive/SaveMyMusic_GPU_Checkpoints/quota_ledger.json"
DEFAULT_MAESTRO_DIR: Path = Path(r"D:\SaveMyMusicDatasets\maestro-v3.0.0")
_STOP_REQUESTED: bool = False
_H3_FACTOR_SPEC_CAP: float = 0.88


def _handleStopSignal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[W4B-TRAIN] Received signal {signum}; scheduling graceful stop & checkpoint.", flush=True)


def isDnaHoldoutPath(pathOrName: str) -> bool:
    """Strict holdout firewall blocking Kissin, Volodos, Yuja, and all 5 Blind ASAP pieces."""
    return bool(isTranskunHoldoutPath(pathOrName) or isHeldOutPath(pathOrName))


def updateQuotaLedger(
    ledgerPath: Path | str,
    *,
    runId: str,
    elapsedSec: float,
    burnRatePerHour: float,
    status: str,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically record wall-time & Colab Pro compute-unit burn to quota_ledger.json."""
    path = Path(ledgerPath)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {"totalUnitsUsed": 0.0, "runs": []}
    units = round((max(0.0, float(elapsedSec)) / 3600.0) * max(0.0, float(burnRatePerHour)), 5)
    data["totalUnitsUsed"] = round(float(data.get("totalUnitsUsed", 0.0)) + units, 5)
    data.setdefault("runs", []).append({
        "runId": str(runId),
        "elapsedSec": round(float(elapsedSec), 2),
        "burnRatePerHour": float(burnRatePerHour),
        "unitsBurned": units,
        "status": str(status),
        "metrics": metrics or {},
    })
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)
    return data


def _unassignColabRuntime() -> bool:
    try:
        runtimeMod = importlib.import_module("google.colab.runtime")
    except ImportError:
        return False
    runtimeMod.unassign()
    return True


def _checkQuotaOrStop(
    tStart: float, maxWallSec: float, stopFile: str, maxUnits: float, burnRate: float,
) -> str | None:
    if _STOP_REQUESTED:
        return "signal_stop"
    if stopFile and Path(stopFile).exists():
        return "stop_file"
    elapsed = time.perf_counter() - tStart
    if maxWallSec > 0.0 and elapsed >= maxWallSec:
        return "max_wall_minutes"
    if maxUnits > 0.0 and burnRate > 0.0 and (elapsed / 3600.0) * burnRate >= maxUnits:
        return "max_compute_units"
    return None


class DnaSwitchbarH1Net(nn.Module):
    """DNA-H1 (~109K params): 75D -> 256 -> 256 -> 64D unit sphere + 18 canonical shelf classifier."""

    def __init__(self, hiddenDim: int = 272) -> None:
        super().__init__()
        self.fc1 = nn.Linear(DNA_H1_IN_DIM, hiddenDim)
        self.ln1 = nn.LayerNorm(hiddenDim)
        self.fc2 = nn.Linear(hiddenDim, hiddenDim)
        self.ln2 = nn.LayerNorm(hiddenDim)
        self.fc3 = nn.Linear(hiddenDim, DNA_H1_OUT_DIM)
        self.shelfHead = nn.Linear(DNA_H1_OUT_DIM, DNA_H1_NUM_SHELVES)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.gelu(self.ln1(self.fc1(x)))
        h = F.gelu(self.ln2(self.fc2(h)))
        z = F.normalize(self.fc3(h), p=2, dim=-1, eps=1e-8)
        return z, self.shelfHead(z)


class DnaMotifH4Net(nn.Module):
    """DNA-H4 (~38K params): 24D transposition-invariant contour -> 192 -> 144 -> 32D unit sphere."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(DNA_H4_IN_DIM, 192)
        self.fc2 = nn.Linear(192, 144)
        self.fc3 = nn.Linear(144, DNA_H4_OUT_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        h = F.gelu(self.fc2(h))
        return F.normalize(self.fc3(h), p=2, dim=-1, eps=1e-8)


class DnaSpectralGatH3Net(nn.Module):
    """DNA-H3 (~82K params): Spectral-normed symmetric-attention GAT with proven Lip_X <= 0.75 < 1."""

    def __init__(self, qkDim: int = 128, midDim: int = 224) -> None:
        super().__init__()
        self.wq = spectral_norm(nn.Linear(DNA_H3_Z_DIM, qkDim, bias=False))
        self.wk = spectral_norm(nn.Linear(DNA_H3_Z_DIM, qkDim, bias=False))
        self.wv = spectral_norm(nn.Linear(DNA_H3_NODE_DIM, midDim))
        self.wmid = spectral_norm(nn.Linear(midDim, midDim))
        self.wout = spectral_norm(nn.Linear(midDim, DNA_H3_NODE_DIM))

    def attentionMatrix(self, aff: torch.Tensor, embZ: torch.Tensor) -> torch.Tensor:
        m = aff.shape[0]
        q, k = self.wq(embZ), self.wk(embZ)
        scores = torch.clamp((q @ k.T) / math.sqrt(float(q.shape[1])), -12.0, 12.0)
        eye = torch.eye(m, device=aff.device, dtype=torch.bool)
        active = aff > 1e-4
        mask = active | eye
        logBias = torch.where(active, torch.log(torch.clamp(aff, min=1e-4)), torch.full_like(aff, -2.0))
        logits = torch.where(mask, scores + logBias, torch.full_like(scores, -1e9))
        pMat = torch.softmax(logits, dim=-1)
        sym = 0.5 * (pMat + pMat.T)
        deg = torch.clamp(sym.sum(dim=-1), min=1e-8)
        invSqrt = deg.rsqrt()
        return invSqrt[:, None] * sym * invSqrt[None, :]

    def forwardStep(self, nodeX: torch.Tensor, pMat: torch.Tensor) -> torch.Tensor:
        v = pMat @ (self.wv(nodeX) * _H3_FACTOR_SPEC_CAP)
        h = torch.tanh(self.wmid(v) * _H3_FACTOR_SPEC_CAP)
        return self.wout(h) * _H3_FACTOR_SPEC_CAP


_COMPOSER_DEATH_YEARS: dict[str, int] = {
    "bach": 1750, "scarlatti": 1757, "handel": 1759, "haydn": 1809, "mozart": 1791,
    "beethoven": 1827, "schubert": 1828, "clementi": 1832, "mendelssohn": 1847,
    "chopin": 1849, "schumann": 1856, "czerny": 1857, "mussorgsky": 1881,
    "liszt": 1886, "franck": 1890, "tchaikovsky": 1893, "brahms": 1897,
    "dvorak": 1904, "grieg": 1907, "albeniz": 1909, "balakirev": 1910,
    "mahler": 1911, "scriabin": 1915, "granados": 1916, "debussy": 1918,
    "faure": 1924, "berg": 1935, "ravel": 1937, "rachmaninoff": 1943,
    "bartok": 1945, "medtner": 1951, "prokofiev": 1953,
}


def _resolveComposerPdYears(composer: str) -> tuple[int | None, int | None, bool]:
    low = str(composer or "").lower()
    for key, deathYr in _COMPOSER_DEATH_YEARS.items():
        if key in low:
            return deathYr, max(1650, deathYr - 12), True
    return None, None, False


def _readMidiTempoAndMeter(midiPath: Path) -> tuple[float, int, int]:
    import mido

    tempoBpm, tsNum, tsDen = 120.0, 4, 4
    mid = mido.MidiFile(str(midiPath))
    gotTempo, gotMeter = False, False
    for trk in mid.tracks:
        for msg in trk:
            if not gotTempo and msg.type == "set_tempo" and int(getattr(msg, "tempo", 0)) > 0:
                tempoBpm = float(np.clip(mido.tempo2bpm(msg.tempo), 36.0, 240.0))
                gotTempo = True
            elif not gotMeter and msg.type == "time_signature":
                tsNum = max(1, min(12, int(getattr(msg, "numerator", 4))))
                tsDen = int(getattr(msg, "denominator", 4))
                if tsDen not in (2, 4, 8):
                    tsDen = 4
                gotMeter = True
            if gotTempo and gotMeter:
                return tempoBpm, tsNum, tsDen
    return tempoBpm, tsNum, tsDen


def _packMidiToPieceSample(midiPath: Path, composer: str, maxBars: int = 96) -> dict[str, Any] | None:
    try:
        rawNotes = parseMIDIFile(str(midiPath))
        tempoBpm, tsNum, tsDen = _readMidiTempoAndMeter(midiPath)
    except (OSError, ValueError, RuntimeError, EOFError, KeyError) as exc:
        print(f"[W4B-DATA] Skipping malformed MIDI {midiPath.name}: {exc}", flush=True)
        return None
    if len(rawNotes) < 40:
        return None
    barDurSec = (60.0 / max(36.0, tempoBpm)) * (float(tsNum) * (4.0 / float(tsDen)))
    maxSec = maxBars * max(0.5, barDurSec)
    notes: list[NoteEvent] = []
    for rn in rawNotes:
        p = int(rn.pitch)
        if not (21 <= p <= 108):
            continue
        on = max(0.0, float(rn.start))
        off = max(on + 0.03, float(rn.end))
        if on >= maxSec:
            break
        notes.append(
            NoteEvent(
                instrumentId="piano_rh" if p >= 60 else "piano_lh",
                midiPitch=p,
                onsetSec=round(on, 4),
                offsetSec=round(off, 4),
                velocity=max(1, min(127, int(rn.velocity))),
                confidence=0.92,
            )
        )
    if len(notes) < 32:
        return None
    dur = min(maxSec, max(n.offsetSec for n in notes) + 0.2)
    graph = CandidateNoteGraph(
        presetName="solo_piano", durationSec=max(4.0, dur), tempoBpm=round(tempoBpm, 2),
        timeSigNum=tsNum, timeSigDen=tsDen, notes=notes,
    )
    mat = buildBarNodeMatrix(graph, dnaHeads=loadNeuralDnaHeads(modelPath=None))
    return _extractPieceArraysFromGraph(graph, mat, pieceId=midiPath.stem, sourcePath=str(midiPath), composer=composer, styleLabel=_composerToStyle(composer), instId=1)


def _composerToStyle(composer: str) -> str:
    low = composer.lower()
    if "bach" in low or "scarlatti" in low or "handel" in low:
        return "bach"
    if "mozart" in low or "haydn" in low or "beethoven" in low:
        return "mozart"
    if "chopin" in low or "schubert" in low or "schumann" in low or "mendelssohn" in low:
        return "chopin"
    if "liszt" in low or "rachmaninoff" in low or "balakirev" in low:
        return "liszt"
    if "brahms" in low or "mahler" in low or "tchaikovsky" in low or "franck" in low:
        return "mahler"
    return "extended_modern"


def _extractPieceArraysFromGraph(
    graph: CandidateNoteGraph,
    mat: Any,
    *,
    pieceId: str,
    sourcePath: str,
    composer: str,
    styleLabel: str,
    instId: int,
) -> dict[str, Any]:
    m = mat.totalBars
    bounds = list(mat.barBounds)
    byBar = _bucketNotesByBar(graph.notes, bounds)
    ornByBar: dict[int, set[str]] = {}
    for orn in graph.ornaments:
        ornByBar.setdefault(int(orn.barNumber), set()).add(str(orn.ornamentType))

    feats75 = np.zeros((m, DNA_H1_IN_DIM), dtype=np.float32)
    cont24 = np.zeros((m, DNA_H4_IN_DIM), dtype=np.float32)
    planar48 = np.zeros((m, 48), dtype=np.float32)
    u64Arr = np.zeros(m, dtype=np.uint64)
    m24Arr = np.zeros(m, dtype=np.uint32)
    spec = INSTRUMENT_BY_ID[instId]
    famHot = np.zeros(5, dtype=np.float32)
    famHot[spec.familyIdx] = 1.0
    beatsInBar = max(1.0, float(graph.timeSigNum) * (4.0 / float(max(1, graph.timeSigDen))))
    fpByBar: dict[int, list[BarFootprintNode]] = {}
    preset = loadPreset(graph.presetName) if graph.presetName in ("solo_piano", "full_orchestra") else loadPreset("solo_piano")
    for fpNode in packGraphToBarFootprints(graph, preset, pieceId=pieceId, styleLabel=styleLabel, symbolicOnly=True):
        fpByBar.setdefault(int(fpNode.measureNumber), []).append(fpNode)
    for i, (bNum, t0, t1) in enumerate(bounds):
        f75, c24, _, _, _, _ = _extractOneBarVectors(
            bNum, byBar.get(bNum, []), t0, t1, ornByBar, beatsInBar=beatsInBar, familyOnehot5=famHot,
        )
        barFps = fpByBar.get(bNum, [])
        if barFps:
            p48 = np.mean(np.stack([fp.planarVector48() for fp in barFps], axis=0), axis=0).astype(np.float32)
            p48[32:37] = famHot
            u64Arr[i] = np.uint64(barFps[0].bitstringU64)
            m24Arr[i] = np.uint32(barFps[0].mortonU24)
        else:
            p48 = np.clip(f75[:48].copy(), 0.0, 1.0)
        if instId == 18:
            f75[:48] *= UNPITCHED_RHYTHMIC_MASK_48
            p48 *= UNPITCHED_RHYTHMIC_MASK_48
        feats75[i], cont24[i], planar48[i] = f75, c24, np.clip(p48, 0.0, 1.0)
    return {
        "pieceId": pieceId,
        "sourcePath": sourcePath,
        "composer": composer,
        "styleLabel": styleLabel,
        "instId": instId,
        "feats75": feats75,
        "planar48": planar48,
        "u64": u64Arr,
        "m24": m24Arr,
        "cont24": cont24,
        "x0": mat.barFeaturesX0.copy(),
        "aff": mat.fusedAffinity.copy(),
        "embZ": mat.barEmbeddingsZ.copy(),
        "noteCounts": [int(mat.barStats[b[0]]["noteCount"]) for b in bounds],
    }


def _collectCleanTrainingSamples(
    maestroDir: Path | None,
    corpusDirs: list[Path],
    maxMaestroPieces: int,
    maxCorpusPieces: int,
) -> tuple[list[dict[str, Any]], int]:
    samples: list[dict[str, Any]] = []
    blocked = 0
    rows: list[tuple[Path, str]] = []
    if maestroDir is not None and maestroDir.is_dir():
        csvPaths = sorted(maestroDir.glob("maestro-v3.0.0.csv"))
        if csvPaths:
            with csvPaths[0].open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    rel = row.get("midi_filename", "")
                    titleKey = f"{row.get('canonical_composer', '')} {row.get('canonical_title', '')} {rel}"
                    if isDnaHoldoutPath(titleKey):
                        blocked += 1
                        continue
                    fp = maestroDir / rel
                    if fp.is_file():
                        rows.append((fp, row.get("canonical_composer", "unknown")))
        else:
            for fp in sorted(maestroDir.rglob("*.mid*")):
                if isDnaHoldoutPath(str(fp)):
                    blocked += 1
                    continue
                rows.append((fp, "maestro_piano"))
    step = max(1, len(rows) // max(1, maxMaestroPieces))
    chosenMaestro = rows[::step][:maxMaestroPieces]
    tM0 = time.perf_counter()
    for idxM, (fp, comp) in enumerate(chosenMaestro, start=1):
        samp = _packMidiToPieceSample(fp, comp)
        if samp is not None:
            samples.append(samp)
        if idxM % 60 == 0 or idxM == len(chosenMaestro):
            print(f"[W4B-DATA] MAESTRO {idxM}/{len(chosenMaestro)} loaded ({len(samples)} valid, {time.perf_counter() - tM0:.1f}s)", flush=True)

    preset = loadPreset("solo_piano")
    xmlFiles: list[Path] = []
    for rootDir in corpusDirs:
        if rootDir.is_dir():
            for fp in sorted(rootDir.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in (".musicxml", ".xml", ".mxl"):
                    if isDnaHoldoutPath(str(fp)):
                        blocked += 1
                        continue
                    xmlFiles.append(fp)
    stepX = max(1, len(xmlFiles) // max(1, maxCorpusPieces))
    chosenXml = xmlFiles[::stepX][:maxCorpusPieces]
    tX0 = time.perf_counter()
    for idxX, fp in enumerate(chosenXml, start=1):
        try:
            graph = parseExternalMusicxmlToGraph(fp, preset)
        except (OSError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile, ET.ParseError) as exc:
            print(f"[W4B-DATA] Skipping malformed MusicXML {fp.name}: {exc}", flush=True)
            continue
        if graph is None or len(graph.notes) < 24:
            continue
        styleLbl = fp.parent.name if fp.parent.name in STYLE_CATALOG else "mozart"
        instId = resolveCanonicalInstrumentId(fp.stem, midiProgram=1) or 1
        mat = buildBarNodeMatrix(graph, preset, dnaHeads=loadNeuralDnaHeads(modelPath=None))
        samples.append(_extractPieceArraysFromGraph(graph, mat, pieceId=fp.stem, sourcePath=str(fp), composer=styleLbl, styleLabel=styleLbl, instId=instId))
        if idxX % 50 == 0 or idxX == len(chosenXml):
            print(f"[W4B-DATA] Corpus XML {idxX}/{len(chosenXml)} loaded ({len(samples)} total, {time.perf_counter() - tX0:.1f}s)", flush=True)
    return samples, blocked


def _buildShelfAugmentedBatch(
    baseFeats: np.ndarray,
    rng: np.random.Generator,
    batchSize: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample positive pairs & full 18-shelf hard-negative pool respecting CANONICAL_INSTRUMENTS."""
    nBase = baseFeats.shape[0]
    idx = rng.integers(0, nBase, size=batchSize)
    shelves = rng.integers(0, DNA_H1_NUM_SHELVES, size=batchSize)
    xA = baseFeats[idx].copy()
    xB = baseFeats[idx].copy()
    for b in range(batchSize):
        spec = CANONICAL_INSTRUMENTS[int(shelves[b])]
        famHot = np.zeros(5, dtype=np.float32)
        famHot[spec.familyIdx] = 1.0
        regMid = float(np.clip(((0.5 * (spec.midiMin + spec.midiMax)) - 21.0) / 87.0, 0.0, 1.0))
        regJitter = float(rng.uniform(-0.04, 0.04))
        for arr in (xA, xB):
            arr[b, 32:37] = famHot
            arr[b, 37] = float(np.clip(regMid + regJitter, 0.0, 1.0))
            if spec.rhythmicOnly:
                arr[b, :48] *= UNPITCHED_RHYTHMIC_MASK_48
        xB[b] += rng.normal(0.0, 0.025, size=DNA_H1_IN_DIM).astype(np.float32)
        if spec.rhythmicOnly:
            xB[b, :48] *= UNPITCHED_RHYTHMIC_MASK_48
    return torch.from_numpy(xA), torch.from_numpy(xB), torch.from_numpy(shelves.astype(np.int64))


def _hardNegativeInfoNce(zA: torch.Tensor, zB: torch.Tensor, labels: torch.Tensor, tau: float = 0.12) -> torch.Tensor:
    sim = (zA @ zB.T) / float(tau)
    bsz = sim.shape[0]
    eye = torch.eye(bsz, device=sim.device, dtype=torch.bool)
    diffShelf = labels[:, None] != labels[None, :]
    negMask = diffShelf & (~eye)
    posSim = torch.diag(sim)
    hardNeg = torch.where(negMask, sim, torch.full_like(sim, -1e9))
    topK = min(24, max(1, bsz - 1))
    hardVals, _ = torch.topk(hardNeg, k=topK, dim=-1)
    logits = torch.cat([posSim[:, None], hardVals], dim=-1)
    targets = torch.zeros(bsz, dtype=torch.long, device=sim.device)
    return F.cross_entropy(logits, targets)


def _exportDomain3Npz(
    h1: DnaSwitchbarH1Net,
    h3: DnaSpectralGatH3Net,
    h4: DnaMotifH4Net,
    outPath: Path,
    metaScalars: dict[str, float] | None = None,
) -> float:
    h1.eval()
    h3.eval()
    h4.eval()
    wv = (h3.wv.weight.detach().cpu().numpy().T * _H3_FACTOR_SPEC_CAP).astype(np.float32)
    wmid = (h3.wmid.weight.detach().cpu().numpy().T * _H3_FACTOR_SPEC_CAP).astype(np.float32)
    wout = (h3.wout.weight.detach().cpu().numpy().T * _H3_FACTOR_SPEC_CAP).astype(np.float32)
    sProd = float(np.linalg.svd(wv, compute_uv=False)[0] * np.linalg.svd(wmid, compute_uv=False)[0] * np.linalg.svd(wout, compute_uv=False)[0])
    if sProd > DNA_H3_LIPSCHITZ_CAP - 0.03:
        scale = ((DNA_H3_LIPSCHITZ_CAP - 0.03) / max(1e-6, sProd)) ** (1.0 / 3.0)
        wv, wmid, wout = (wv * scale).astype(np.float32), (wmid * scale).astype(np.float32), (wout * scale).astype(np.float32)

    arrays = {
        "h1_w1": h1.fc1.weight.detach().cpu().numpy().T.astype(np.float32),
        "h1_b1": h1.fc1.bias.detach().cpu().numpy().astype(np.float32),
        "h1_ln1_w": h1.ln1.weight.detach().cpu().numpy().astype(np.float32),
        "h1_ln1_b": h1.ln1.bias.detach().cpu().numpy().astype(np.float32),
        "h1_w2": h1.fc2.weight.detach().cpu().numpy().T.astype(np.float32),
        "h1_b2": h1.fc2.bias.detach().cpu().numpy().astype(np.float32),
        "h1_ln2_w": h1.ln2.weight.detach().cpu().numpy().astype(np.float32),
        "h1_ln2_b": h1.ln2.bias.detach().cpu().numpy().astype(np.float32),
        "h1_w3": h1.fc3.weight.detach().cpu().numpy().T.astype(np.float32),
        "h1_b3": h1.fc3.bias.detach().cpu().numpy().astype(np.float32),
        "h1_shelf_w": h1.shelfHead.weight.detach().cpu().numpy().T.astype(np.float32),
        "h1_shelf_b": h1.shelfHead.bias.detach().cpu().numpy().astype(np.float32),
        "h3_wq": h3.wq.weight.detach().cpu().numpy().T.astype(np.float32),
        "h3_wk": h3.wk.weight.detach().cpu().numpy().T.astype(np.float32),
        "h3_wv": wv,
        "h3_bv": (h3.wv.bias.detach().cpu().numpy() * _H3_FACTOR_SPEC_CAP).astype(np.float32),
        "h3_wmid": wmid,
        "h3_bmid": (h3.wmid.bias.detach().cpu().numpy() * _H3_FACTOR_SPEC_CAP).astype(np.float32),
        "h3_wout": wout,
        "h3_bout": (h3.wout.bias.detach().cpu().numpy() * _H3_FACTOR_SPEC_CAP).astype(np.float32),
        "h4_w1": h4.fc1.weight.detach().cpu().numpy().T.astype(np.float32),
        "h4_b1": h4.fc1.bias.detach().cpu().numpy().astype(np.float32),
        "h4_w2": h4.fc2.weight.detach().cpu().numpy().T.astype(np.float32),
        "h4_b2": h4.fc2.bias.detach().cpu().numpy().astype(np.float32),
        "h4_w3": h4.fc3.weight.detach().cpu().numpy().T.astype(np.float32),
        "h4_b3": h4.fc3.bias.detach().cpu().numpy().astype(np.float32),
    }
    for mKey, mVal in (metaScalars or {}).items():
        arrays[f"meta_{mKey}"] = np.array(float(mVal), dtype=np.float32)
    outPath.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = outPath.with_name(f"{outPath.stem}_tmp.npz")
    np.savez(str(tmpPath), **arrays)
    tmpPath.replace(outPath)
    heads = loadNeuralDnaHeads(outPath)
    rng = np.random.default_rng(7)
    probeAff = np.clip(rng.uniform(0.0, 1.0, size=(32, 32)).astype(np.float32), 0.0, 1.0)
    probeAff = 0.5 * (probeAff + probeAff.T)
    probeZ = rng.normal(0.0, 1.0, size=(32, DNA_H3_Z_DIM)).astype(np.float32)
    probeZ /= np.maximum(1e-8, np.linalg.norm(probeZ, axis=1, keepdims=True))
    empLip = verifyEmpiricalLipschitzBound(heads, probeAff, probeZ, nTrials=32)
    if empLip > DNA_H3_LIPSCHITZ_CAP:
        raise RuntimeError(f"Exported DNA-H3 violated Lipschitz bound: {empLip:.4f} > {DNA_H3_LIPSCHITZ_CAP}")
    return empLip


def _row48ToFootprintNode(
    vec48: np.ndarray, styleLbl: str, instId: int, measNum: int, noteCnt: int, m24: int, u64: int,
) -> BarFootprintNode:
    v = np.clip(np.asarray(vec48, dtype=np.float64), 0.0, 1.0)
    cSum = float(v[3] + v[4] + v[5])
    if cSum > 1.0:
        v[3:6] /= cSum
    slSum = float(v[6] + v[7])
    if slSum > 1.0:
        v[6:8] /= slSum
    ihSum = float(np.sum(v[14:20]))
    if ihSum > 1.0:
        v[14:20] /= ihSum
    famOne = np.zeros(5, dtype=np.float64)
    famOne[INSTRUMENT_BY_ID[instId].familyIdx] = 1.0
    b1 = Basis1MelodicVector(
        noteDensity=float(v[0]) if noteCnt > 0 else 0.0, pitchCenterNorm=float(v[1]),
        pitchSpanNorm=float(v[2]) if noteCnt > 0 else 0.0,
        contourUpRatio=float(v[3]) if noteCnt > 0 else 0.0, contourDownRatio=float(v[4]) if noteCnt > 0 else 0.0,
        contourRepeatRatio=float(v[5]) if noteCnt > 0 else 0.0, stepwiseRatio=float(v[6]) if noteCnt > 0 else 0.0,
        leapRatio=float(v[7]) if noteCnt > 0 else 0.0, chromaticRatio=float(v[8]) if noteCnt > 0 else 0.0,
        harmonicTension=float(v[9]) if noteCnt > 0 else 0.0, syncopationRatio=float(v[10]) if noteCnt > 0 else 0.0,
        tripletRatio=float(v[11]) if noteCnt > 0 else 0.0, polyphonyRatio=float(v[12]) if noteCnt > 0 else 0.0,
        pitchClassEntropy=float(v[13]) if noteCnt > 0 else 0.0,
        intervalHist6=tuple(float(x) if noteCnt > 0 else 0.0 for x in v[14:20]),
    )
    b2 = Basis2OrnamentVector(
        dynamicLevelNorm=float(v[20]), dynamicVariance=float(v[21]) if noteCnt > 0 else 0.0,
        hasCrescendo=float(v[22]), hasDiminuendo=float(v[23]),
        staccatoRatio=float(v[24]) if noteCnt > 0 else 0.0, legatoRatio=float(v[25]) if noteCnt > 0 else 0.0,
        tenutoRatio=float(v[26]) if noteCnt > 0 else 0.0, accentRatio=float(v[27]) if noteCnt > 0 else 0.0,
        appoggiaturaRatio=float(v[28]) if noteCnt > 0 else 0.0, tempoCurveNorm=float(v[29]),
        mixerGainNorm=float(v[30]), durationDutyCycle=float(v[31]) if noteCnt > 0 else 0.0,
    )
    b3 = Basis3SoundVector(
        familyOnehot5=tuple(float(x) for x in famOne), registerNorm=float(v[37]),
        spectralCentroidLogNorm=float(v[38]), tailDecayNorm=float(v[39]),
        harmonicProfile8=tuple(float(x) for x in v[40:48]),
    )
    return BarFootprintNode(
        pieceId="universe_v2", styleLabel=styleLbl, measureNumber=max(1, int(measNum)),
        instrumentId=INSTRUMENT_BY_ID[instId].canonicalName, startSec=0.0, endSec=2.0,
        noteCount=max(0, int(noteCnt)), basis1=b1, basis2=b2, basis3=b3,
        laplaceShard=LaplaceComplexShard(), bitstringU64=int(u64), mortonU24=int(m24),
    )


def saveCompiledUniverseV2Sqlite(compiled: CompiledUniverseV2, dbPath: Path | str) -> None:
    """Persist CompiledUniverseV2 into a tamper-evident DNAUniverseStore 3pp.v2 SQLite archive + taxonomy meta."""
    idx = compiled.csrIndex
    invW = np.where(idx.sqrtActiveW48 > 1e-6, 1.0 / np.maximum(idx.sqrtActiveW48, 1e-6), 0.0).astype(np.float32)
    nodesWithHints: list[tuple[BarFootprintNode, str]] = []
    for pos in range(idx.nNodes):
        raw48 = np.clip(idx.uX[pos].astype(np.float32) * invW, 0.0, 1.0)
        stLbl = idx.styleNames[int(idx.styleIdx[pos])]
        instId = int(compiled.instIds[pos])
        node = _row48ToFootprintNode(
            raw48, stLbl, instId, int(idx.measureNumber[pos]), int(idx.noteCount[pos]),
            int(idx.mortonU24[pos]), int(idx.bitstringU64[pos]),
        )
        nodesWithHints.append((node, f"{stLbl}:{INSTRUMENT_BY_ID[instId].canonicalName}:m{int(idx.measureNumber[pos])}"))
    store = DNAUniverseStore(dbPath)
    store.writeCompiledUniverse(nodesWithHints, STYLE_CATALOG, presetName="universe_v2_18shelves", codecProfile="clean")
    with sqlite3.connect(str(dbPath)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS taxonomy_v2_meta (id INTEGER PRIMARY KEY CHECK (id = 1), inst_counts_json TEXT NOT NULL, coverage_json TEXT NOT NULL, rejected_holdout INTEGER NOT NULL, rejected_non_tier_a INTEGER NOT NULL);"
        )
        conn.execute("DELETE FROM taxonomy_v2_meta;")
        covObj = {str(k): [v[0], v[1], bool(v[2])] for k, v in compiled.coverageAudit.items()}
        conn.execute(
            "INSERT INTO taxonomy_v2_meta (id, inst_counts_json, coverage_json, rejected_holdout, rejected_non_tier_a) VALUES (1, ?, ?, ?, ?);",
            (json.dumps(compiled.instCounts, sort_keys=True), json.dumps(covObj, sort_keys=True), int(compiled.rejectedHoldout), int(compiled.rejectedNonTierA)),
        )
        conn.commit()


def compileAndSaveUniverseV2(samples: list[dict[str, Any]], outDbPath: Path) -> CompiledUniverseV2:
    """Compile data/dna_universe_v2.smmdna via InstrumentTaxonomy.compileUniverseV2 (Tier-A PD, 0% holdout)."""
    rows48: list[np.ndarray] = []
    u64List: list[int] = []
    m24List: list[int] = []
    recs: list[ProvenanceRecord] = []
    for samp in samples:
        f48 = np.clip(samp["planar48"] if "planar48" in samp else samp["feats75"][:, :48], 0.0, 1.0)
        u64Src = samp.get("u64")
        m24Src = samp.get("m24")
        deathYr, pubYr, isCc0 = _resolveComposerPdYears(samp["composer"])
        for barIdx in range(f48.shape[0]):
            nc = int(samp["noteCounts"][barIdx])
            if nc <= 0:
                continue
            v = f48[barIdx].copy()
            rows48.append(v)
            if u64Src is not None and m24Src is not None and int(u64Src[barIdx]) != 0:
                u64List.append(int(u64Src[barIdx]))
                m24List.append(int(m24Src[barIdx]))
            else:
                b1 = Basis1MelodicVector(noteDensity=float(v[0]), pitchCenterNorm=float(v[1]))
                b2 = Basis2OrnamentVector(dynamicLevelNorm=float(v[20]))
                b3 = Basis3SoundVector(familyOnehot5=tuple(float(x) for x in v[32:37]) if float(np.sum(v[32:37])) <= 1.0 else (0.0, 0.0, 0.0, 0.0, 1.0))
                u64List.append(encodeBitstringU64(b1, b2, b3))
                m24List.append(encodeMortonU24(b1, b2, b3))
            recs.append(
                ProvenanceRecord(
                    pieceId=samp["pieceId"],
                    sourcePath=samp["sourcePath"],
                    composer=samp["composer"],
                    era=STYLE_CATALOG.get(samp["styleLabel"], ("classical", ""))[0],
                    styleLabel=samp["styleLabel"],
                    instId=int(samp["instId"]),
                    deathYear=deathYr,
                    pubYear=pubYr,
                    isCc0=isCc0,
                    measureNumber=barIdx + 1,
                    noteCount=nc,
                )
            )
    compiled = compileUniverseV2(
        rawVec48=np.stack(rows48, axis=0).astype(np.float32),
        bitstringsU64=np.array(u64List, dtype=np.uint64),
        mortonU24=np.array(m24List, dtype=np.uint32),
        records=recs,
        perComposerCap=DEFAULT_PER_COMPOSER_CAP,
        digest="w4b_universe_v2",
    )
    saveCompiledUniverseV2Sqlite(compiled, outDbPath)
    return compiled


def runDomain3Training(args: argparse.Namespace) -> dict[str, Any]:
    """Train DNA-H1 + DNA-H3 + DNA-H4 jointly with Colab Pro Quota-Guard & compile UniverseV2."""
    signal.signal(signal.SIGTERM, _handleStopSignal)
    signal.signal(signal.SIGINT, _handleStopSignal)
    tStart = time.perf_counter()
    maxWallSec = float(args.max_wall_minutes) * 60.0 if float(args.max_wall_minutes) > 0.0 else (
        (float(args.max_compute_units) / max(1e-4, float(args.unit_burn_rate))) * 3600.0
    )
    status = "completed"
    report: dict[str, Any] = {}
    try:
        device = torch.device(args.device)
        torch.manual_seed(int(args.seed))
        rng = np.random.default_rng(int(args.seed))

        maestroDir = Path(args.maestro_dir) if args.maestro_dir else (DEFAULT_MAESTRO_DIR if DEFAULT_MAESTRO_DIR.is_dir() else None)
        corpusDirs = [ROOT / "data/external_corpus", ROOT / "data/external_corpus_scaled"]
        samples, blockedCount = _collectCleanTrainingSamples(maestroDir, corpusDirs, int(args.max_maestro), int(args.max_corpus))
        if len(samples) < 4:
            raise RuntimeError(f"Insufficient clean symbolic training pieces ({len(samples)})")

        allFeats75 = np.concatenate([s["feats75"] for s in samples], axis=0)
        allCont24 = np.concatenate([s["cont24"] for s in samples], axis=0)
        h1, h3, h4 = DnaSwitchbarH1Net().to(device), DnaSpectralGatH3Net().to(device), DnaMotifH4Net().to(device)
        opt = torch.optim.AdamW(list(h1.parameters()) + list(h3.parameters()) + list(h4.parameters()), lr=float(args.lr), weight_decay=1e-3)
        startEpoch = 1
        if args.resume_checkpoint and Path(args.resume_checkpoint).is_file():
            ckpt = torch.load(args.resume_checkpoint, map_location=device, weights_only=True)
            h1.load_state_dict(ckpt["h1"])
            h3.load_state_dict(ckpt["h3"])
            h4.load_state_dict(ckpt["h4"])
            opt.load_state_dict(ckpt["opt"])
            startEpoch = int(ckpt.get("epoch", 0)) + 1

        lastLosses = {"h1": 0.0, "h3": 0.0, "h4": 0.0}
        for epoch in range(startEpoch, int(args.epochs) + 1):
            reason = _checkQuotaOrStop(tStart, maxWallSec, args.stop_file, float(args.max_compute_units), float(args.unit_burn_rate))
            if reason is not None:
                status = f"early_stop:{reason}"
                break
            h1.train()
            h3.train()
            h4.train()
            epH1 = epH3 = epH4 = 0.0
            nSteps = max(1, int(args.steps_per_epoch))
            for _ in range(nSteps):
                opt.zero_grad(set_to_none=True)
                xA, xB, shelfY = _buildShelfAugmentedBatch(allFeats75, rng, int(args.batch_size))
                xA, xB, shelfY = xA.to(device), xB.to(device), shelfY.to(device)
                zA, logA = h1(xA)
                zB, _ = h1(xB)
                lossH1 = _hardNegativeInfoNce(zA, zB, shelfY) + 0.50 * F.cross_entropy(logA, shelfY)

                cIdx = rng.integers(0, allCont24.shape[0], size=int(args.batch_size))
                cA = torch.from_numpy(allCont24[cIdx]).to(device)
                cB = torch.clamp(cA + torch.randn_like(cA) * 0.025, 0.0, 1.0)
                mA, mB = h4(cA), h4(cB)
                mSim = (mA @ mB.T) / 0.10
                lossH4 = F.cross_entropy(mSim, torch.arange(mSim.shape[0], device=device))

                samp = samples[int(rng.integers(0, len(samples)))]
                xClean = torch.from_numpy(samp["x0"]).to(device)
                affT = torch.from_numpy(samp["aff"]).to(device)
                zT = torch.from_numpy(samp["embZ"]).to(device)
                corruptMask = (torch.rand(xClean.shape[0], 1, device=device) < 0.25).float()
                xNoisy = torch.clamp(xClean * (1.0 - corruptMask) + corruptMask * (0.5 * xClean + 0.15 * torch.randn_like(xClean)), 0.0, 1.0)
                with torch.no_grad():
                    zH1P, _ = h1(torch.from_numpy(samp["feats75"]).to(device))
                    zH4P = h4(torch.from_numpy(samp["cont24"]).to(device))
                    zLive = F.normalize(torch.cat([zH1P * math.sqrt(0.55), zH4P * math.sqrt(0.45)], dim=-1), p=2, dim=-1, eps=1e-8)
                pMat = h3.attentionMatrix(affT, zLive)
                xCur = xNoisy
                for _k in range(MAX_BP_ITERS):
                    msg = h3.forwardStep(xCur, pMat)
                    xCur = (1.0 - KM_LAMBDA) * xCur + KM_LAMBDA * ((1.0 - BETA_SUM) * xNoisy + BETA_SUM * msg)
                lossH3 = F.smooth_l1_loss(xCur, xClean)

                totalLoss = lossH1 + lossH3 + lossH4
                totalLoss.backward()
                torch.nn.utils.clip_grad_norm_(list(h1.parameters()) + list(h3.parameters()) + list(h4.parameters()), 1.0)
                opt.step()
                epH1 += float(lossH1.item())
                epH3 += float(lossH3.item())
                epH4 += float(lossH4.item())
            lastLosses = {"h1": round(epH1 / nSteps, 4), "h3": round(epH3 / nSteps, 4), "h4": round(epH4 / nSteps, 4)}
            print(f"[W4B-TRAIN] epoch={epoch}/{args.epochs} h1={lastLosses['h1']:.4f} h3={lastLosses['h3']:.4f} h4={lastLosses['h4']:.4f}", flush=True)
            if args.resume_checkpoint:
                rp = Path(args.resume_checkpoint)
                rp.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"epoch": epoch, "h1": h1.state_dict(), "h3": h3.state_dict(), "h4": h4.state_dict(), "opt": opt.state_dict()}, str(rp))

        empLip = _exportDomain3Npz(
            h1, h3, h4, Path(args.output),
            metaScalars={
                "h1_loss": float(lastLosses["h1"]),
                "h3_loss": float(lastLosses["h3"]),
                "h4_loss": float(lastLosses["h4"]),
                "pieces_used": float(len(samples)),
                "epochs": float(args.epochs),
            },
        )
        compiled = compileAndSaveUniverseV2(samples, Path(args.universe_out)) if not args.skip_universe else None
        paramCounts = {
            "h1": sum(p.numel() for p in h1.parameters()),
            "h3": sum(p.numel() for p in h3.parameters()),
            "h4": sum(p.numel() for p in h4.parameters()),
        }
        report = {
            "status": status,
            "piecesUsed": len(samples),
            "holdoutsBlocked": blockedCount,
            "totalBars": int(allFeats75.shape[0]),
            "paramCounts": paramCounts,
            "finalLosses": lastLosses,
            "empiricalLipschitzH3": empLip,
            "outputNpz": str(args.output),
            "universeNodes": compiled.csrIndex.nNodes if compiled is not None else 0,
            "universePath": str(args.universe_out) if compiled is not None else "",
        }
        return report
    finally:
        elapsed = time.perf_counter() - tStart
        if args.quota_ledger:
            try:
                updateQuotaLedger(
                    args.quota_ledger,
                    runId=f"w4b_dna_{int(time.time())}",
                    elapsedSec=elapsed,
                    burnRatePerHour=float(args.unit_burn_rate),
                    status=status,
                    metrics=report.get("finalLosses"),
                )
            except OSError as exc:
                print(f"[W4B-TRAIN] Quota ledger write skipped ({exc})", flush=True)
        if not args.no_unassign:
            _unassignColabRuntime()


def buildArgParser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Domain-3 DNA-H1/H3/H4 heads & compile UniverseV2.")
    p.add_argument("--maestro-dir", type=str, default=str(DEFAULT_MAESTRO_DIR))
    p.add_argument("--output", type=str, default=str(DEFAULT_DNA_HEADS_MODEL_PATH))
    p.add_argument("--universe-out", type=str, default=str(DEFAULT_UNIVERSE_V2_PATH))
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--steps-per-epoch", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--max-maestro", type=int, default=180)
    p.add_argument("--max-corpus", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-universe", action="store_true")
    p.add_argument("--no-unassign", action="store_true")
    p.add_argument("--max-compute-units", type=float, default=25.0)
    p.add_argument("--unit-burn-rate", type=float, default=2.0)
    p.add_argument("--quota-ledger", type=str, default=DEFAULT_QUOTA_LEDGER_PATH)
    p.add_argument("--max-wall-minutes", type=float, default=0.0)
    p.add_argument("--stop-file", type=str, default="")
    p.add_argument("--resume-checkpoint", type=str, default="")
    return p


def main() -> None:
    args = buildArgParser().parse_args()
    rep = runDomain3Training(args)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
