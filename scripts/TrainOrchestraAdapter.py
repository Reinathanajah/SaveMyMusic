"""Train & CPU-preflight YourMT3+ Multi-Family Orchestra Pure-LoRA (`mc13_full_plus_256`, ch 5/6/7/8)."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from dataclasses import dataclass
import json
import math
import re
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mido
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from engine.Config import loadPreset
from engine.coupled.YourMT3CacheBridge import computeFileSha256, transcribeYourmt3WithCache
from engine.coupled.YourMT3LogitController import CodecTokenLayout, selectActiveChannelsForPreset
from engine.dna.CorpusCatalog import isHeldOutPath, verifyDatasetHoldoutFirewall
from engine.neural.yourmt3.inference_loader import load_model_for_inference
from engine.neural.yourmt3.YourMT3Runner import YourMT3NativeRunner, resolveYourmt3TaskName
from scripts.TrainYourMT3Adapter import (
    DEFAULT_YOURMT3_CKPT_REL,
    SAMPLE_RATE_16K,
    SEGMENT_DUR_SEC,
    SEGMENT_FRAMES,
    TPS,
    CelloNote,
    _atomicSaveSafetensors,
    _atomicSaveTorchCheckpoint,
    _atomicWriteJson,
    _checkQuotaOrStop,
    _computeStepLr,
    _loadAudio16kMono,
    _snapshotPreEncoderBnStats,
    _unassignColabRuntime,
    _updateQuotaLedger,
    attachYourmt3TrainableLora,
    detectActiveSampleBounds,
    extractYourmt3AdapterStateDict,
    forwardYourmt3ChannelSlicedLogits,
    parseScientificPitchName,
    parseUrmpNotesTxt,
    restoreYourmt3AdapterStateDict,
    setYourmt3AdapterTrainModes,
    trimOverlappingSamePitch,
)

ORCHESTRA_TRAIN_CHANNELS: tuple[int, ...] = (5, 6, 7, 8)
_PAD_IGNORE_INDEX: int = -100
_AUDIO_EXTS: tuple[str, ...] = (".flac", ".wav", ".aif", ".aiff")
DEFAULT_ORCH_QUOTA_LEDGER: str = "/content/drive/MyDrive/SaveMyMusic_GPU_Checkpoints/quota_ledger_orchestra.json"

# Canonical YourMT3+ mc13_full_plus_256 GM0 programs mapped to active orchestra channels (5, 6, 7, 8).
URMP_CODE_TO_GM0: dict[str, int] = {
    "vn": 40, "va": 41, "vc": 42, "db": 43,
    "fl": 73, "ob": 68, "cl": 71, "bn": 70, "sax": 66,
    "tpt": 56, "hn": 60, "tbn": 57, "tba": 58,
}
TINYSOL_CODE_TO_GM0: dict[str, int] = {
    "Vn": 40, "Va": 41, "Vc": 42, "Cb": 43,
    "Fl": 73, "Ob": 68, "ClBb": 71, "Bn": 70,
    "TpC": 56, "Hn": 60, "Tbn": 57, "BTb": 58,
}
BSD_INSTRUMENT_TO_GM0: dict[str, int] = {
    "violin": 40,
    "viola": 41,
    "violoncello": 42,
    "cello": 42,
    "contrabass": 43,
    "double bass": 43,
    "timpani": 47,
    "trumpet": 56,
    "trombone": 57,
    "alto trombone": 57,
    "tenor trombone": 57,
    "bass trombone": 57,
    "tuba": 58,
    "french horn": 60,
    "horn": 60,
    "oboe": 68,
    "bassoon": 70,
    "contrabassoon": 70,
    "clarinet": 71,
    "flute": 73,
    "piccolo": 73,
}
_TINYSOL_ORCH_RX = re.compile(r"^([A-Za-z]+)-[^-]+-([A-Ga-g][#b]?-?\d+)-", re.IGNORECASE)
_TIMPANI_PITCH_RX = re.compile(r"(?:timpani|timp)[._-].*?([A-Ga-g][#b]?[1-4])", re.IGNORECASE)
_ORCH_STOP_REQUESTED: bool = False


def _handleOrchStopSignal(_signum: int, _frame: Any) -> None:
    global _ORCH_STOP_REQUESTED
    _ORCH_STOP_REQUESTED = True


def canonicalOrchGmAndChannel(gmProgram: int) -> tuple[int, int] | None:
    """Map raw GM0 program to `(canonicalYourMT3Gm0, activeChannelId)` inside `(5, 6, 7, 8)`."""
    p = int(gmProgram)
    if p == 47:
        return 47, 5
    if 40 <= p <= 43:
        return p, 5
    if p in (44, 45, 48, 49):
        return 48, 5
    if p in (50, 51):
        return 50, 5
    if p in (56, 59):
        return 56, 6
    if p in (57, 58, 60, 61):
        return p, 6
    if p in (62, 63):
        return 61, 6
    if p in (64, 65):
        return 64, 7
    if p in (66, 67, 68, 69, 70, 71):
        return p, 7
    if 72 <= p <= 79:
        return 73, 8
    return None


def _channelFamilyWeights(targetFamily: str) -> dict[int, float]:
    """Upweight starved Brass/Woodwind channels relative to Strings to cure YourMT3+ string-prior bias."""
    fam = targetFamily.strip().lower()
    if fam == "brass":
        return {5: 0.35, 6: 2.2, 7: 0.45, 8: 0.45}
    if fam == "woodwinds":
        return {5: 0.35, 6: 0.45, 7: 2.0, 8: 2.0}
    if fam == "timpani":
        return {5: 1.8, 6: 0.40, 7: 0.40, 8: 0.40}
    if fam == "strings":
        return {5: 1.8, 6: 0.40, 7: 0.40, 8: 0.40}
    return {5: 1.0, 6: 1.65, 7: 1.50, 8: 1.50}


@dataclass(frozen=True)
class StemTrack:
    stemId: str
    gmProgram: int
    channelId: int
    audioPath: Path
    notesPath: Path
    labelKind: str


@dataclass(frozen=True)
class MultiStemPiece:
    pieceId: str
    source: str
    stems: tuple[StemTrack, ...]


@dataclass(frozen=True)
class MultiTrackMidiPiece:
    pieceId: str
    audioPath: Path
    midiPath: Path


@dataclass(frozen=True)
class SymphonyCsvPiece:
    pieceId: str
    movementKey: str
    audioPath: Path
    csvPath: Path


@dataclass(frozen=True)
class OrchIsolatedSample:
    sampleId: str
    gmProgram: int
    channelId: int
    midiPitch: int
    audioPath: Path


@dataclass
class OrchestraCorpus:
    stemPieces: list[MultiStemPiece]
    midiPieces: list[MultiTrackMidiPiece]
    samplesByChannel: dict[int, list[OrchIsolatedSample]]
    timpaniSamples: list[OrchIsolatedSample]
    symphonyPieces: list[SymphonyCsvPiece] = ()  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not isinstance(self.symphonyPieces, list):
            self.symphonyPieces = list(self.symphonyPieces)


def splitOrchestraTrainVal(corpus: OrchestraCorpus) -> tuple[OrchestraCorpus, OrchestraCorpus]:
    """Deterministic disjoint piece/movement split so validation never leaks training stems or same-movement recordings."""
    def _splitList(items: list[Any], minForSplit: int) -> tuple[list[Any], list[Any]]:
        if len(items) < minForSplit:
            return list(items), list(items)
        valStep = max(4, min(7, len(items) // max(1, int(round(0.15 * len(items))))))
        tr, va = [], []
        for idx, it in enumerate(items):
            (va if (idx % valStep == valStep - 1) else tr).append(it)
        return (tr or list(items)), (va or [items[-1]])

    trStems, vaStems = _splitList(corpus.stemPieces, 4)
    trMidis, vaMidis = _splitList(corpus.midiPieces, 4)
    # Group symphonic recordings by movementKey so different conductors of the same movement stay in the same split.
    movKeys = sorted({p.movementKey for p in corpus.symphonyPieces})
    if len(movKeys) >= 4:
        _, vaMovList = _splitList(movKeys, 4)
        vaMovs = set(vaMovList)
        trSym = [p for p in corpus.symphonyPieces if p.movementKey not in vaMovs]
        vaSym = [p for p in corpus.symphonyPieces if p.movementKey in vaMovs]
        if not trSym or not vaSym:
            trSym, vaSym = list(corpus.symphonyPieces), list(corpus.symphonyPieces)
    else:
        trSym, vaSym = list(corpus.symphonyPieces), list(corpus.symphonyPieces)
    trSmp: dict[int, list[OrchIsolatedSample]] = {}
    vaSmp: dict[int, list[OrchIsolatedSample]] = {}
    for ch, items in corpus.samplesByChannel.items():
        trSmp[ch], vaSmp[ch] = _splitList(items, 8)
    trTimp, vaTimp = _splitList(corpus.timpaniSamples, 6)
    return (
        OrchestraCorpus(trStems, trMidis, trSmp, trTimp, trSym),
        OrchestraCorpus(vaStems, vaMidis, vaSmp, vaTimp, vaSym),
    )


def encodeOrchestraSegmentTokens(
    notes: Sequence[CelloNote],
    segStartSec: float,
    segDurSec: float,
    layout: CodecTokenLayout,
    *,
    activeChannels: Sequence[int] = ORCHESTRA_TRAIN_CHANNELS,
    maxTokenLen: int = 256,
    tps: int = TPS,
    minNoteDurSec: float = 0.030,
) -> np.ndarray:
    """Encode simultaneous multi-family notes across all active YourMT3+ channels `(5, 6, 7, 8)`."""
    chList = [int(c) for c in activeChannels]
    if not chList or segDurSec <= 0.0 or maxTokenLen < 4 or tps <= 0:
        raise ValueError(f"Invalid orchestra tokenizer args: ch={chList}, segDur={segDurSec}")
    out = np.full((len(chList), int(maxTokenLen)), int(layout.padId), dtype=np.int64)
    byCh: dict[int, list[CelloNote]] = {c: [] for c in chList}
    for n in notes:
        mapped = canonicalOrchGmAndChannel(n.gmProgram)
        if mapped is None:
            continue
        canonGm, chId = mapped
        if chId not in byCh or not (0 <= int(n.midiPitch) <= 127):
            continue
        on = max(0.0, float(n.onsetSec))
        off = max(float(n.offsetSec), on + float(minNoteDurSec))
        byCh[chId].append(CelloNote(on, off, int(n.midiPitch), canonGm))

    segStart = float(segStartSec)
    segEnd = segStart + float(segDurSec)
    maxShift = int(layout.shiftEnd - layout.shiftStart)

    for chPos, chId in enumerate(chList):
        cleanNotes = trimOverlappingSamePitch(byCh[chId], minDurSec=0.01)
        tieByKey: dict[tuple[int, int], CelloNote] = {}
        events: list[tuple[int, int, int, int]] = []
        for n in cleanNotes:
            if n.onsetSec < segStart and n.offsetSec > segStart + 0.005:
                tieByKey[(n.gmProgram, n.midiPitch)] = n
                if n.offsetSec < segEnd:
                    offTick = max(1, min(maxShift, int(round((n.offsetSec - segStart) * tps))))
                    events.append((offTick, 0, n.gmProgram, n.midiPitch))
            elif segStart <= n.onsetSec < segEnd - 0.005:
                onTick = max(0, min(maxShift, int(round((n.onsetSec - segStart) * tps))))
                events.append((onTick, 1, n.gmProgram, n.midiPitch))
                if n.offsetSec < segEnd:
                    offTick = max(0, min(maxShift, int(round((n.offsetSec - segStart) * tps))))
                    if offTick <= onTick:
                        if onTick < maxShift:
                            offTick = onTick + 1
                        else:
                            continue
                    events.append((offTick, 0, n.gmProgram, n.midiPitch))
        events.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        toks: list[int] = []
        progState: int | None = None
        activePairs: set[tuple[int, int]] = set()
        for tn in sorted(tieByKey.values(), key=lambda item: (item.gmProgram, item.midiPitch)):
            if tn.gmProgram != progState:
                toks.append(int(layout.progStart + tn.gmProgram))
                progState = tn.gmProgram
            toks.append(int(layout.pitchStart + tn.midiPitch))
            activePairs.add((tn.gmProgram, tn.midiPitch))
        toks.append(int(layout.tieId))
        curTick = 0
        velState: int | None = None
        for relTick, vel, prog, pitch in events:
            pair = (prog, pitch)
            if vel == 0 and pair not in activePairs:
                continue
            if relTick > curTick:
                toks.append(int(layout.shiftStart + relTick))
                curTick = relTick
            if prog != progState:
                toks.append(int(layout.progStart + prog))
                progState = prog
            if vel != velState:
                toks.append(int(layout.velOnId if vel == 1 else layout.velOffId))
                velState = vel
            toks.append(int(layout.pitchStart + pitch))
            if vel == 1:
                activePairs.add(pair)
            else:
                activePairs.discard(pair)
        toks.append(int(layout.eosId))
        if len(toks) > maxTokenLen:
            toks = toks[: maxTokenLen - 1] + [int(layout.eosId)]
        out[chPos, : len(toks)] = toks
    return out


def computeOrchestraChannelSlicedLoss(
    model: Any,
    xBatch: torch.FloatTensor,
    targetTokens: torch.LongTensor,
    activeChannels: Sequence[int] = ORCHESTRA_TRAIN_CHANNELS,
    *,
    targetFamily: str = "all",
    useBf16: bool = False,
    emptyChannelWeight: float = 0.25,
    tieOffWeight: float = 1.4,
    timpaniBoost: float = 1.8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Family-balanced cross-entropy across orchestral channels so Brass/Reeds/Flute/Timpani overcome string prior."""
    chList = [int(c) for c in activeChannels]
    layout = CodecTokenLayout.fromTaskManager(model.task_manager)
    logits, labels = forwardYourmt3ChannelSlicedLogits(model, xBatch, targetTokens, chList, useBf16=useBf16)
    logits32 = logits.float()
    maskedLabels = labels.masked_fill(labels == layout.padId, _PAD_IGNORE_INDEX)
    perTok = F.cross_entropy(
        logits32.reshape(-1, int(logits32.shape[-1])),
        maskedLabels.reshape(-1),
        ignore_index=_PAD_IGNORE_INDEX,
        reduction="none",
    ).reshape(labels.shape)

    validMask = labels != layout.padId
    famWeights = _channelFamilyWeights(targetFamily)
    weights = torch.zeros_like(perTok)
    timpProgTok = int(layout.progStart + 47)
    for chPos, chId in enumerate(chList):
        baseW = float(famWeights.get(chId, 1.0))
        chLabels = labels[:, chPos, :]
        # Active channel has >2 non-PAD tokens (more than bare [TIE, EOS])
        isActive = (validMask[:, chPos, :].sum(dim=-1, keepdim=True) > 2).float()
        chW = isActive * baseW + (1.0 - isActive) * float(emptyChannelWeight)
        tieOffBoost = (chLabels == layout.tieId) | (chLabels == layout.velOffId)
        wSlice = torch.where(tieOffBoost, chW * float(tieOffWeight), chW)
        if chId == 5:
            hasTimp = (chLabels == timpProgTok).any(dim=-1, keepdim=True)
            wSlice = torch.where(hasTimp, wSlice * float(timpaniBoost), wSlice)
        weights[:, chPos, :] = wSlice * validMask[:, chPos, :].float()

    wSum = weights.sum()
    if float(wSum.detach().item()) <= 0.0:
        raise RuntimeError("Zero active loss weight across orchestra batch")
    totalLoss = (perTok * weights).sum() / wSum
    with torch.no_grad():
        preds = logits32.argmax(dim=-1)
        tokAcc = float(((preds == labels) & validMask).sum().item() / max(1.0, float(validMask.sum().item())))
    return totalLoss, {"loss": float(totalLoss.detach().item()), "tokAcc": tokAcc, "trimLen": float(labels.shape[2])}


def parseMultiInstrumentMidi(midiPath: Path) -> list[CelloNote]:
    """Parse Type-0/Type-1 multi-instrument MIDI keeping per-(track, channel) program isolation."""
    mid = mido.MidiFile(str(midiPath))
    tpb = max(1, int(mid.ticks_per_beat))
    tempoEvents: list[tuple[int, int]] = [(0, 500000)]
    for tr in mid.tracks:
        tick = 0
        for msg in tr:
            tick += int(msg.time)
            if msg.type == "set_tempo":
                tempoEvents.append((tick, int(msg.tempo)))
    tempoEvents.sort(key=lambda item: item[0])

    def _tickToSec(targetTick: int) -> float:
        sec = 0.0
        prevTick = 0
        curTempo = 500000
        for tTick, tUs in tempoEvents:
            if tTick >= targetTick:
                break
            if tTick > prevTick:
                sec += float(mido.tick2second(tTick - prevTick, tpb, curTempo))
                prevTick = tTick
            curTempo = tUs
        if targetTick > prevTick:
            sec += float(mido.tick2second(targetTick - prevTick, tpb, curTempo))
        return sec

    notes: list[CelloNote] = []
    for tr in mid.tracks:
        tick = 0
        chanProg: dict[int, int] = {ch: 40 for ch in range(16)}
        active: dict[tuple[int, int], list[tuple[float, int]]] = {}
        for msg in tr:
            tick += int(msg.time)
            if msg.type == "program_change":
                chanProg[int(msg.channel)] = int(msg.program)
            elif msg.type in ("note_on", "note_off") and getattr(msg, "channel", 0) != 9:
                ch = int(msg.channel)
                pitch = int(msg.note)
                curSec = _tickToSec(tick)
                if msg.type == "note_on" and int(msg.velocity) > 0:
                    active.setdefault((ch, pitch), []).append((curSec, chanProg.get(ch, 40)))
                else:
                    starts = active.get((ch, pitch))
                    if starts:
                        onset, gm = starts.pop(0)
                        if curSec > onset:
                            mapped = canonicalOrchGmAndChannel(gm)
                            if mapped is not None:
                                notes.append(CelloNote(onset, curSec, pitch, mapped[0]))
    return trimOverlappingSamePitch(notes, minDurSec=0.015)


def parseBsdAlignedCsv(csvPath: Path, *, minMatchingScore: float = 0.65) -> list[CelloNote]:
    """Parse BSD/BSED semicolon-delimited Note-Level-Alignment CSV into canonical orchestral notes."""
    notes: list[CelloNote] = []
    with csvPath.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        for row in reader:
            instName = str(row.get("instrument") or "").strip().lower()
            gm0 = BSD_INSTRUMENT_TO_GM0.get(instName)
            if gm0 is None:
                continue
            mapped = canonicalOrchGmAndChannel(gm0)
            if mapped is None:
                continue
            mScoreRaw = row.get("matching_score")
            if mScoreRaw is not None and str(mScoreRaw).strip() != "":
                try:
                    if float(mScoreRaw) < float(minMatchingScore):
                        continue
                except ValueError:
                    continue
            try:
                onset = float(row["start_sec"])
                offset = float(row["end_sec"])
                pitch = int(round(float(row["pitch"])))
            except (KeyError, TypeError, ValueError):
                continue
            if not (math.isfinite(onset) and math.isfinite(offset)) or offset <= onset or not (0 <= pitch <= 127):
                continue
            notes.append(CelloNote(max(0.0, onset), offset, pitch, mapped[0]))
    return trimOverlappingSamePitch(notes, minDurSec=0.015)


def _symphonyMovementKey(stem: str) -> str:
    """Extract canonical movement key (e.g. `Beethoven_Op067-01`) across BSD/BSED conductor variants."""
    m = re.search(r"(Beethoven_Op\d+-\d+)", stem, re.IGNORECASE)
    if m is not None:
        return m.group(1)
    parts = stem.split("_")
    return "_".join(parts[:-1]) if len(parts) >= 2 else stem


def loadOrchestraCorpus(dataDir: Path) -> OrchestraCorpus:
    """Load firewall-checked URMP stems, MusicNet multi-instrument tracks, and TinySOL/UIowa orchestral samples."""
    if not dataDir.is_dir():
        raise FileNotFoundError(f"Orchestra dataset root not found: {dataDir}")
    manifestPath = dataDir / "manifest.json"
    if manifestPath.is_file():
        verifyDatasetHoldoutFirewall(manifestPath)

    stemPieces: list[MultiStemPiece] = []
    urmpDir = dataDir / "urmp_train"
    if urmpDir.is_dir():
        for pieceDir in sorted(p for p in urmpDir.iterdir() if p.is_dir()):
            if isHeldOutPath(f"urmp {pieceDir.name}") or isHeldOutPath(str(pieceDir)):
                raise ValueError(f"Holdout piece detected in urmp_train: {pieceDir}")
            stems: list[StemTrack] = []
            for notePath in sorted(pieceDir.glob("Notes_*.txt")):
                parts = notePath.stem.split("_")
                if len(parts) < 3:
                    continue
                idxCode, instCode = parts[1], parts[2].lower()
                gm0 = URMP_CODE_TO_GM0.get(instCode)
                if gm0 is None:
                    continue
                mapped = canonicalOrchGmAndChannel(gm0)
                if mapped is None:
                    continue
                audPath = next(
                    (
                        p for ext in _AUDIO_EXTS
                        for p in sorted(pieceDir.glob(f"AuSep_{idxCode}_{parts[2]}*{ext}"))
                    ),
                    None,
                )
                if audPath is None:
                    raise FileNotFoundError(f"Missing URMP audio stem for {notePath}")
                stems.append(StemTrack(f"{pieceDir.name}_{idxCode}_{instCode}", mapped[0], mapped[1], audPath, notePath, "urmp_notes"))
            if stems:
                stemPieces.append(MultiStemPiece(f"urmp_{pieceDir.name}", "urmp", tuple(stems)))

    midiPieces: list[MultiTrackMidiPiece] = []
    mnDir = dataDir / "musicnet_orch_train"
    if mnDir.is_dir():
        for midPath in sorted(mnDir.glob("*.mid")):
            trackId = midPath.stem.removesuffix("_em")
            if isHeldOutPath(f"musicnet {trackId}") or isHeldOutPath(str(midPath)):
                raise ValueError(f"Holdout track detected in musicnet_orch_train: {midPath}")
            audPath = next((mnDir / f"{trackId}{ext}" for ext in _AUDIO_EXTS if (mnDir / f"{trackId}{ext}").is_file()), None)
            if audPath is None:
                raise FileNotFoundError(f"Missing MusicNet audio for {midPath}")
            midiPieces.append(MultiTrackMidiPiece(f"musicnet_{trackId}", audPath, midPath))

    samplesByCh: dict[int, list[OrchIsolatedSample]] = {c: [] for c in ORCHESTRA_TRAIN_CHANNELS}
    timpaniSamples: list[OrchIsolatedSample] = []
    tsDir = dataDir / "tinysol_orch"
    if tsDir.is_dir():
        for audPath in sorted(p for p in tsDir.rglob("*") if p.is_file() and p.suffix.lower() in _AUDIO_EXTS):
            if isHeldOutPath(str(audPath)):
                raise ValueError(f"Holdout file detected in tinysol_orch: {audPath}")
            m = _TINYSOL_ORCH_RX.match(audPath.name)
            if m is None:
                continue
            gm0 = next((v for k, v in TINYSOL_CODE_TO_GM0.items() if k.lower() == m.group(1).lower()), None)
            if gm0 is None:
                continue
            mapped = canonicalOrchGmAndChannel(gm0)
            if mapped is None:
                continue
            pitch = parseScientificPitchName(m.group(2))
            samplesByCh[mapped[1]].append(OrchIsolatedSample(audPath.stem, mapped[0], mapped[1], pitch, audPath))

    timpDir = dataDir / "timpani_samples"
    if timpDir.is_dir():
        for audPath in sorted(p for p in timpDir.rglob("*") if p.is_file() and p.suffix.lower() in _AUDIO_EXTS):
            if isHeldOutPath(str(audPath)):
                raise ValueError(f"Holdout file detected in timpani_samples: {audPath}")
            m = _TIMPANI_PITCH_RX.search(audPath.name)
            if m is None:
                continue
            pitch = parseScientificPitchName(m.group(1))
            timpaniSamples.append(OrchIsolatedSample(audPath.stem, 47, 5, pitch, audPath))

    symphonyPieces: list[SymphonyCsvPiece] = []
    for subName in ("bsd_symphony_train", "bsed_symphony_train"):
        symDir = dataDir / subName
        if not symDir.is_dir():
            continue
        for csvPath in sorted(symDir.glob("*.csv")):
            stem = csvPath.stem
            if isHeldOutPath(f"{subName} {stem}") or isHeldOutPath(str(csvPath)):
                raise ValueError(f"Holdout track detected in {subName}: {csvPath}")
            audPath = next((symDir / f"{stem}{ext}" for ext in _AUDIO_EXTS if (symDir / f"{stem}{ext}").is_file()), None)
            if audPath is None:
                raise FileNotFoundError(f"Missing audio file for symphony CSV: {csvPath}")
            symphonyPieces.append(SymphonyCsvPiece(f"{subName}_{stem}", _symphonyMovementKey(stem), audPath, csvPath))

    if not (stemPieces or midiPieces or symphonyPieces or any(samplesByCh.values()) or timpaniSamples):
        raise ValueError(f"No valid orchestral training assets found under {dataDir}")
    return OrchestraCorpus(stemPieces, midiPieces, samplesByCh, timpaniSamples, symphonyPieces)


class _OrchAudioCache:
    def __init__(self, maxItems: int = 64) -> None:
        self._max = maxItems
        self._audio: dict[Path, np.ndarray] = {}
        self._notes: dict[Path, list[CelloNote]] = {}
        self._bounds: dict[Path, tuple[float, float]] = {}

    def audio(self, path: Path) -> np.ndarray:
        if path not in self._audio:
            if len(self._audio) >= self._max:
                self._audio.pop(next(iter(self._audio)))
            self._audio[path] = _loadAudio16kMono(path)
        return self._audio[path]

    def stemNotes(self, stem: StemTrack) -> list[CelloNote]:
        if stem.notesPath not in self._notes:
            self._notes[stem.notesPath] = parseUrmpNotesTxt(stem.notesPath, gmProgram=stem.gmProgram)
        return self._notes[stem.notesPath]

    def midiNotes(self, midiPath: Path) -> list[CelloNote]:
        if midiPath not in self._notes:
            self._notes[midiPath] = parseMultiInstrumentMidi(midiPath)
        return self._notes[midiPath]

    def bsdNotes(self, csvPath: Path) -> list[CelloNote]:
        if csvPath not in self._notes:
            self._notes[csvPath] = parseBsdAlignedCsv(csvPath)
        return self._notes[csvPath]

    def sampleBounds(self, path: Path, isPerc: bool) -> tuple[float, float]:
        if path not in self._bounds:
            self._bounds[path] = detectActiveSampleBounds(self.audio(path), SAMPLE_RATE_16K, isPizz=isPerc)
        return self._bounds[path]


def _slicePaddedAudio(y: np.ndarray, startSec: float) -> np.ndarray:
    i0 = max(0, int(round(startSec * SAMPLE_RATE_16K)))
    chunk = y[i0 : i0 + SEGMENT_FRAMES]
    if chunk.size < SEGMENT_FRAMES:
        padded = np.zeros(SEGMENT_FRAMES, dtype=np.float32)
        padded[: chunk.size] = chunk
        return padded
    return chunk.astype(np.float32, copy=True)


def _overlaySampleEvents(
    mix: np.ndarray,
    notesOut: list[CelloNote],
    samples: Sequence[OrchIsolatedSample],
    cache: _OrchAudioCache,
    rng: np.random.Generator,
    nEvents: int,
    *,
    isPerc: bool = False,
) -> None:
    if not samples or nEvents <= 0:
        return
    for _ in range(nEvents):
        smp = samples[int(rng.integers(0, len(samples)))]
        y = cache.audio(smp.audioPath)
        t0, t1 = cache.sampleBounds(smp.audioPath, isPerc=isPerc)
        s0 = max(0, int(round(t0 * SAMPLE_RATE_16K)))
        s1 = min(y.size, max(s0 + 800, int(round(t1 * SAMPLE_RATE_16K))))
        clip = y[s0:s1]
        if clip.size < 400:
            continue
        maxDurFrames = int(rng.uniform(0.18, 0.90) * SAMPLE_RATE_16K)
        if clip.size > maxDurFrames:
            clip = clip[:maxDurFrames].copy()
            fade = min(240, clip.size // 4)
            clip[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        onsetSec = float(rng.uniform(0.02, max(0.08, SEGMENT_DUR_SEC - 0.14)))
        iStart = int(round(onsetSec * SAMPLE_RATE_16K))
        nCopy = min(clip.size, SEGMENT_FRAMES - iStart)
        if nCopy < 400:
            continue
        gain = float(10.0 ** (rng.uniform(-10.0, -2.0) / 20.0))
        pk = max(1e-5, float(np.max(np.abs(clip[:nCopy]))))
        mix[iStart : iStart + nCopy] += (clip[:nCopy] / pk) * gain
        durSec = float(nCopy) / float(SAMPLE_RATE_16K)
        notesOut.append(CelloNote(onsetSec, onsetSec + durSec, smp.midiPitch, smp.gmProgram))


def _sampleOneOrchestraExample(
    corpus: OrchestraCorpus,
    cache: _OrchAudioCache,
    layout: CodecTokenLayout,
    rng: np.random.Generator,
    *,
    maxTokenLen: int,
    augment: bool,
) -> tuple[np.ndarray, np.ndarray]:
    mix = np.zeros(SEGMENT_FRAMES, dtype=np.float32)
    notesOut: list[CelloNote] = []
    modes: list[str] = []
    modeWeights: list[float] = []
    if corpus.symphonyPieces:
        modes.append("symphony")
        modeWeights.append(0.60)
    if corpus.stemPieces:
        modes.extend(["urmp_mix", "urmp_supermix"])
        modeWeights.extend([0.14, 0.14])
    if corpus.midiPieces:
        modes.append("musicnet")
        modeWeights.append(0.18)
    if any(corpus.samplesByChannel.values()) or corpus.timpaniSamples:
        modes.append("synth_tutti")
        modeWeights.append(0.18)
    probs = np.asarray(modeWeights, dtype=np.float64)
    probs /= float(np.sum(probs))
    mode = modes[int(rng.choice(len(modes), p=probs))]

    if mode == "symphony":
        piece = corpus.symphonyPieces[int(rng.integers(0, len(corpus.symphonyPieces)))]
        y = cache.audio(piece.audioPath)
        pieceNotes = cache.bsdNotes(piece.csvPath)
        maxStart = max(0.0, (float(y.size) / float(SAMPLE_RATE_16K)) - SEGMENT_DUR_SEC - 0.05)
        # Anchor 75% of crops on starved Brass/Woodwind/Timpani entries inside real symphonic tutti recordings.
        starved = [n for n in pieceNotes if n.gmProgram in (47, 56, 57, 58, 60, 61, 68, 70, 71, 73)]
        anchorPool = starved if (starved and float(rng.random()) < 0.75) else pieceNotes
        if anchorPool and float(rng.random()) < 0.90:
            anchor = anchorPool[int(rng.integers(0, len(anchorPool)))].onsetSec
            segStart = float(np.clip(anchor - float(rng.uniform(0.0, 1.4)), 0.0, maxStart))
        else:
            segStart = float(rng.uniform(0.0, maxStart)) if maxStart > 0.05 else 0.0
        mix += _slicePaddedAudio(y, segStart)
        for n in pieceNotes:
            if n.offsetSec > segStart + 0.005 and n.onsetSec < segStart + SEGMENT_DUR_SEC - 0.005:
                notesOut.append(CelloNote(n.onsetSec - segStart, n.offsetSec - segStart, n.midiPitch, n.gmProgram))
    elif mode == "urmp_mix":
        piece = corpus.stemPieces[int(rng.integers(0, len(corpus.stemPieces)))]
        refY = cache.audio(piece.stems[0].audioPath)
        maxStart = max(0.0, (float(refY.size) / float(SAMPLE_RATE_16K)) - SEGMENT_DUR_SEC - 0.05)
        segStart = float(rng.uniform(0.0, maxStart)) if maxStart > 0.05 else 0.0
        for st in piece.stems:
            if augment and len(piece.stems) > 2 and float(rng.random()) < 0.20:
                continue
            ySt = _slicePaddedAudio(cache.audio(st.audioPath), segStart)
            gain = float(10.0 ** (rng.uniform(-5.0, 5.0) / 20.0)) if augment else 1.0
            mix += ySt * gain
            for n in cache.stemNotes(st):
                if n.offsetSec > segStart + 0.005 and n.onsetSec < segStart + SEGMENT_DUR_SEC - 0.005:
                    notesOut.append(CelloNote(n.onsetSec - segStart, n.offsetSec - segStart, n.midiPitch, n.gmProgram))
        if augment and corpus.timpaniSamples and float(rng.random()) < 0.45:
            _overlaySampleEvents(mix, notesOut, corpus.timpaniSamples, cache, rng, int(rng.integers(1, 4)), isPerc=True)
    elif mode == "urmp_supermix":
        # Cross-piece tutti super-mixture: layer 2..3 independent URMP pieces to expose Brass+Reeds+Flute+Strings together
        nPieces = min(len(corpus.stemPieces), int(rng.integers(2, 4)))
        chosen = rng.choice(len(corpus.stemPieces), size=nPieces, replace=False)
        for pIdx in chosen:
            piece = corpus.stemPieces[int(pIdx)]
            refY = cache.audio(piece.stems[0].audioPath)
            maxStart = max(0.0, (float(refY.size) / float(SAMPLE_RATE_16K)) - SEGMENT_DUR_SEC - 0.05)
            segStart = float(rng.uniform(0.0, maxStart)) if maxStart > 0.05 else 0.0
            for st in piece.stems:
                if float(rng.random()) < 0.35:
                    continue
                ySt = _slicePaddedAudio(cache.audio(st.audioPath), segStart)
                gain = float(10.0 ** (rng.uniform(-6.0, 3.0) / 20.0))
                mix += ySt * gain
                for n in cache.stemNotes(st):
                    if n.offsetSec > segStart + 0.005 and n.onsetSec < segStart + SEGMENT_DUR_SEC - 0.005:
                        notesOut.append(CelloNote(n.onsetSec - segStart, n.offsetSec - segStart, n.midiPitch, n.gmProgram))
        if corpus.timpaniSamples and float(rng.random()) < 0.60:
            _overlaySampleEvents(mix, notesOut, corpus.timpaniSamples, cache, rng, int(rng.integers(1, 5)), isPerc=True)
    elif mode == "musicnet":
        piece = corpus.midiPieces[int(rng.integers(0, len(corpus.midiPieces)))]
        y = cache.audio(piece.audioPath)
        pieceNotes = cache.midiNotes(piece.midiPath)
        maxStart = max(0.0, (float(y.size) / float(SAMPLE_RATE_16K)) - SEGMENT_DUR_SEC - 0.05)
        if pieceNotes and float(rng.random()) < 0.85:
            anchor = pieceNotes[int(rng.integers(0, len(pieceNotes)))].onsetSec
            segStart = float(np.clip(anchor - float(rng.uniform(0.0, 1.5)), 0.0, maxStart))
        else:
            segStart = float(rng.uniform(0.0, maxStart)) if maxStart > 0.05 else 0.0
        mix += _slicePaddedAudio(y, segStart)
        for n in pieceNotes:
            if n.offsetSec > segStart + 0.005 and n.onsetSec < segStart + SEGMENT_DUR_SEC - 0.005:
                notesOut.append(CelloNote(n.onsetSec - segStart, n.offsetSec - segStart, n.midiPitch, n.gmProgram))
    else:
        for chId in ORCHESTRA_TRAIN_CHANNELS:
            pool = corpus.samplesByChannel.get(chId, [])
            if pool and float(rng.random()) < 0.85:
                _overlaySampleEvents(mix, notesOut, pool, cache, rng, int(rng.integers(1, 4)), isPerc=False)
        if corpus.timpaniSamples and float(rng.random()) < 0.70:
            _overlaySampleEvents(mix, notesOut, corpus.timpaniSamples, cache, rng, int(rng.integers(1, 4)), isPerc=True)

    peak = float(np.max(np.abs(mix)))
    if peak > 1e-5:
        targetPk = float(rng.uniform(0.20, 0.92)) if augment else 0.75
        mix = (mix * (targetPk / peak)).astype(np.float32)
    if augment:
        mix = np.clip(mix + rng.normal(0.0, float(rng.uniform(1e-4, 1.5e-3)), size=SEGMENT_FRAMES).astype(np.float32), -1.0, 1.0)
    toks = encodeOrchestraSegmentTokens(
        notesOut, 0.0, SEGMENT_DUR_SEC, layout, activeChannels=ORCHESTRA_TRAIN_CHANNELS, maxTokenLen=maxTokenLen
    )
    return mix, toks


def runOrchestraCpuSmokeTest(
    checkpointPath: Path, outAdapterPath: Path, *, loraRank: int = 8, loraAlpha: float = 16.0
) -> dict[str, Any]:
    """$0 preflight verifying multi-channel (5,6,7,8) tokenizer, zero-init, BN freeze, grad flow & merge parity."""
    ckpt = Path(checkpointPath)
    if not ckpt.is_file():
        raise FileNotFoundError(f"YourMT3+ checkpoint missing: {ckpt}")
    taskName = resolveYourmt3TaskName(ckpt)
    model = load_model_for_inference(ckpt, device="cpu", task_name=taskName)
    layout = CodecTokenLayout.fromTaskManager(model.task_manager)

    tArr = np.arange(SEGMENT_FRAMES, dtype=np.float32) / float(SAMPLE_RATE_16K)
    synthWave = (
        0.22 * np.sin(2.0 * math.pi * 164.81 * tArr)
        + 0.20 * np.sin(2.0 * math.pi * 329.63 * tArr)
        + 0.18 * np.sin(2.0 * math.pi * 523.25 * tArr)
        + 0.15 * np.sin(2.0 * math.pi * 783.99 * tArr)
    ).astype(np.float32)
    synthNotes = [
        CelloNote(0.10, 1.50, 52, 42),   # Cello (ch 5)
        CelloNote(0.20, 0.70, 40, 47),   # Timpani (ch 5)
        CelloNote(0.30, 1.60, 64, 60),   # Horn (ch 6)
        CelloNote(0.40, 1.40, 72, 71),   # Clarinet (ch 7)
        CelloNote(0.50, 1.30, 79, 73),   # Flute (ch 8)
    ]
    tokArr = encodeOrchestraSegmentTokens(
        synthNotes, 0.0, SEGMENT_DUR_SEC, layout, activeChannels=ORCHESTRA_TRAIN_CHANNELS, maxTokenLen=int(model.max_total_token_length)
    )
    for chPos in range(len(ORCHESTRA_TRAIN_CHANNELS)):
        _, _, _, decErr = model.task_manager.detokenize(tokArr[chPos].tolist(), start_time=0.0)
        if sum(int(v) for v in decErr.values()) != 0:
            raise RuntimeError(f"Orchestra channel {ORCHESTRA_TRAIN_CHANNELS[chPos]} detokenize error: {dict(decErr)}")

    xBatch = torch.from_numpy(synthWave[np.newaxis, np.newaxis, :]).float()
    yBatch = torch.from_numpy(tokArr[np.newaxis, :, :]).long()
    with torch.no_grad():
        baseLogits, _ = forwardYourmt3ChannelSlicedLogits(model, xBatch, yBatch, ORCHESTRA_TRAIN_CHANNELS, useBf16=False)

    paramStats = attachYourmt3TrainableLora(model, loraRank=loraRank, loraAlpha=loraAlpha)
    setYourmt3AdapterTrainModes(model)
    bnBefore = _snapshotPreEncoderBnStats(model)
    with torch.no_grad():
        zeroLogits, _ = forwardYourmt3ChannelSlicedLogits(model, xBatch, yBatch, ORCHESTRA_TRAIN_CHANNELS, useBf16=False)
    zeroDiff = float((baseLogits.float() - zeroLogits.float()).abs().max().item())
    if zeroDiff > 1e-5:
        raise RuntimeError(f"Zero-init parity failed: {zeroDiff}")

    trainParams = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainParams, lr=1e-3, weight_decay=0.0)
    losses: list[float] = []
    for _ in range(2):
        setYourmt3AdapterTrainModes(model)
        opt.zero_grad(set_to_none=True)
        loss, _ = computeOrchestraChannelSlicedLoss(model, xBatch, yBatch, ORCHESTRA_TRAIN_CHANNELS, useBf16=False)
        loss.backward()
        opt.step()
        losses.append(round(float(loss.detach().item()), 5))

    bnAfter = _snapshotPreEncoderBnStats(model)
    maxBnDrift = max(
        (max(float((m0 - bnAfter[n][0]).abs().max().item()), float((v0 - bnAfter[n][1]).abs().max().item())) for n, (m0, v0) in bnBefore.items()),
        default=0.0,
    )
    if maxBnDrift > 0.0:
        raise RuntimeError(f"BN stats mutated: {maxBnDrift}")

    stateDict = extractYourmt3AdapterStateDict(model)
    _atomicSaveSafetensors(stateDict, outAdapterPath)
    model.eval()
    with torch.no_grad():
        trainAfter, _ = forwardYourmt3ChannelSlicedLogits(model, xBatch, yBatch, ORCHESTRA_TRAIN_CHANNELS, useBf16=False)
    reloaded = load_model_for_inference(ckpt, device="cpu", task_name=taskName, adapter_path=outAdapterPath)
    with torch.no_grad():
        mergedAfter, _ = forwardYourmt3ChannelSlicedLogits(reloaded, xBatch, yBatch, ORCHESTRA_TRAIN_CHANNELS, useBf16=False)
    mergeDiff = float((trainAfter.float() - mergedAfter.float()).abs().max().item())
    if mergeDiff > 1e-4:
        raise RuntimeError(f"Merge parity failed: {mergeDiff}")

    orchPreset = loadPreset("full_orchestra")
    runner = YourMT3NativeRunner(model=reloaded, device="cpu", batchSize=1, adapterPath=outAdapterPath)
    decRes = transcribeYourmt3WithCache(runner=runner, audio16k=synthWave, sr=SAMPLE_RATE_16K, preset=orchPreset, useFsm=True, soloOverlapStride=False)
    expectedChs = selectActiveChannelsForPreset(orchPreset)
    if decRes.activeChannels != expectedChs:
        raise RuntimeError(f"Unexpected orchestra activeChannels {decRes.activeChannels} != {expectedChs}")
    return {
        "status": "ok", "channels": list(ORCHESTRA_TRAIN_CHANNELS), "paramStats": paramStats,
        "zeroDiff": zeroDiff, "mergeDiff": mergeDiff, "losses": losses, "activeChannels": decRes.activeChannels,
    }


def runOrchestraTraining(args: argparse.Namespace) -> dict[str, Any]:
    global _ORCH_STOP_REQUESTED
    _ORCH_STOP_REQUESTED = False
    signal.signal(signal.SIGTERM, _handleOrchStopSignal)
    signal.signal(signal.SIGINT, _handleOrchStopSignal)
    tStart = time.perf_counter()

    maxUnits = float(args.max_compute_units)
    burnRate = float(args.unit_burn_rate)
    maxWallSec = (float(args.max_wall_minutes) * 60.0) if float(args.max_wall_minutes) > 0.0 else (
        (maxUnits / max(1e-4, burnRate)) * 3600.0 if maxUnits > 0.0 else 0.0
    )
    status = "ok"
    report: dict[str, Any] = {}
    try:
        trainCorpus, valCorpus = splitOrchestraTrainVal(loadOrchestraCorpus(Path(args.data_dir)))
        ckptPath = Path(args.checkpoint)
        taskName = resolveYourmt3TaskName(ckptPath)
        baseSha = computeFileSha256(ckptPath)
        device = str(args.device)
        model = load_model_for_inference(ckptPath, device=device, task_name=taskName)
        paramStats = attachYourmt3TrainableLora(model, loraRank=int(args.lora_rank), loraAlpha=float(args.lora_alpha))
        setYourmt3AdapterTrainModes(model)

        trainParams = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainParams, lr=float(args.lr), weight_decay=float(args.weight_decay))
        useBf16 = bool(args.bf16) and torch.cuda.is_available() and torch.cuda.is_bf16_supported() and device.startswith("cuda")
        layout = CodecTokenLayout.fromTaskManager(model.task_manager)
        cache = _OrchAudioCache()
        rng = np.random.default_rng(int(args.seed))
        valRng = np.random.default_rng(int(args.seed) + 991)
        maxLen = int(model.max_total_token_length)

        valBatches: list[tuple[torch.FloatTensor, torch.LongTensor]] = []
        valBs = max(1, min(int(args.batch_size), 8))
        for _ in range(max(1, int(args.val_batches))):
            xs, ys = zip(*[_sampleOneOrchestraExample(valCorpus, cache, layout, valRng, maxTokenLen=maxLen, augment=False) for _ in range(valBs)])
            valBatches.append((torch.from_numpy(np.stack(xs)[:, np.newaxis, :]).float(), torch.from_numpy(np.stack(ys)).long()))

        outPath = Path(args.output)
        outPath.parent.mkdir(parents=True, exist_ok=True)
        bestPath = outPath.with_suffix(".best.safetensors")
        resumeCkpt = str(args.resume_checkpoint or "")
        startStep = 1
        bestValLoss = float("inf")
        bestSaved = False
        if resumeCkpt and Path(resumeCkpt).is_file():
            state = torch.load(resumeCkpt, map_location=device, weights_only=True)
            restoreYourmt3AdapterStateDict(model, state["adapter"])
            opt.load_state_dict(state["opt"])
            startStep = int(state.get("step", 0)) + 1
            bestValLoss = float(state.get("bestValLoss", float("inf")))
            bestSaved = bestPath.is_file()

        gradAccum = max(1, int(args.grad_accum))
        warmupSteps = max(1, int(args.warmup_steps))
        valEvery = max(1, int(args.val_every))
        saveEvery = max(1, int(args.save_every))
        lastCompleted = startStep - 1
        skippedNan = 0
        consecNan = 0
        history: list[float] = []

        for step in range(startStep, int(args.steps) + 1):
            reason = "signal" if _ORCH_STOP_REQUESTED else _checkQuotaOrStop(tStart, maxWallSec, str(args.stop_file or ""), maxUnits, burnRate)
            if reason is not None:
                status = f"early_stop:{reason}"
                print(f"[YMT3-ORCH-QUOTA] Early stop ({reason}) at step {step}/{args.steps}", flush=True)
                if resumeCkpt and lastCompleted >= startStep and (lastCompleted % saveEvery != 0):
                    _atomicSaveTorchCheckpoint({"step": lastCompleted, "adapter": extractYourmt3AdapterStateDict(model), "opt": opt.state_dict(), "bestValLoss": bestValLoss}, Path(resumeCkpt))
                break

            stepLr = _computeStepLr(step, int(args.steps), warmupSteps, float(args.lr))
            for pg in opt.param_groups:
                pg["lr"] = stepLr

            setYourmt3AdapterTrainModes(model)
            opt.zero_grad(set_to_none=True)
            accumLoss = 0.0
            accumAcc = 0.0
            badStep = False
            for _ in range(gradAccum):
                xs, ys = zip(*[_sampleOneOrchestraExample(trainCorpus, cache, layout, rng, maxTokenLen=maxLen, augment=True) for _ in range(int(args.batch_size))])
                xB = torch.from_numpy(np.stack(xs)[:, np.newaxis, :]).float().to(device)
                yB = torch.from_numpy(np.stack(ys)).long().to(device)
                loss, metrics = computeOrchestraChannelSlicedLoss(
                    model, xB, yB, ORCHESTRA_TRAIN_CHANNELS, targetFamily=str(args.target_family), useBf16=useBf16
                )
                if not bool(torch.isfinite(loss)):
                    badStep = True
                    break
                (loss / float(gradAccum)).backward()
                accumLoss += metrics["loss"] / float(gradAccum)
                accumAcc += metrics["tokAcc"] / float(gradAccum)

            if badStep or not bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(trainParams, float(args.grad_clip)))):
                opt.zero_grad(set_to_none=True)
                skippedNan += 1
                consecNan += 1
                if consecNan > 10:
                    raise RuntimeError(f"Aborted Orchestra LoRA training on runaway NaN (consec={consecNan})")
                continue

            opt.step()
            lastCompleted = step
            consecNan = 0
            history.append(accumLoss)
            if step == 1 or step % max(1, int(args.log_every)) == 0 or step == int(args.steps):
                print(f"[YMT3-ORCH:{args.target_family}] step={step}/{args.steps} lr={stepLr:.2e} loss={accumLoss:.4f} acc={accumAcc:.3f} nanSkip={skippedNan}", flush=True)

            if step % valEvery == 0 or step == int(args.steps):
                model.eval()
                vVals: list[float] = []
                with torch.no_grad():
                    for xV, yV in valBatches:
                        vL, _ = computeOrchestraChannelSlicedLoss(
                            model, xV.to(device), yV.to(device), ORCHESTRA_TRAIN_CHANNELS, targetFamily=str(args.target_family), useBf16=useBf16
                        )
                        vVals.append(float(vL.detach().item()))
                vMean = float(np.mean(vVals))
                print(f"[YMT3-ORCH-VAL] step={step}/{args.steps} valLoss={vMean:.4f}", flush=True)
                if vMean < bestValLoss:
                    bestValLoss = vMean
                    _atomicSaveSafetensors(extractYourmt3AdapterStateDict(model), bestPath)
                    bestSaved = True

            if step == 50 or step % saveEvery == 0:
                _atomicSaveSafetensors(extractYourmt3AdapterStateDict(model), outPath)
                if resumeCkpt:
                    _atomicSaveTorchCheckpoint({"step": step, "adapter": extractYourmt3AdapterStateDict(model), "opt": opt.state_dict(), "bestValLoss": bestValLoss}, Path(resumeCkpt))

        if bestSaved and bestPath.is_file():
            restoreYourmt3AdapterStateDict(model, load_file(str(bestPath), device="cpu"))
        _atomicSaveSafetensors(extractYourmt3AdapterStateDict(model), outPath)
        metaPath = outPath.with_suffix(".meta.json")
        _atomicWriteJson(
            {
                "preset_scope": "full_orchestra", "target_family": str(args.target_family),
                "channels": list(ORCHESTRA_TRAIN_CHANNELS), "base_ckpt_sha256": baseSha,
                "task_name": taskName, "lora_rank": int(args.lora_rank), "lora_alpha": float(args.lora_alpha),
                "trainable_params": paramStats["trainableParams"], "steps_completed": lastCompleted,
                "best_val_loss": bestValLoss, "status": status,
            },
            metaPath,
        )
        report = {
            "status": status, "stepsCompleted": lastCompleted, "bestValLoss": bestValLoss,
            "finalLoss": history[-1] if history else float("nan"), "output": str(outPath), "meta": str(metaPath),
        }
        return report
    finally:
        elapsed = time.perf_counter() - tStart
        if args.quota_ledger:
            try:
                _updateQuotaLedger(str(args.quota_ledger), f"ymt3_orch_{args.target_family}_{int(time.time())}", elapsed, burnRate, status, {"bestValLoss": report.get("bestValLoss"), "stepsCompleted": report.get("stepsCompleted")})
            except OSError as exc:
                print(f"[YMT3-ORCH-QUOTA] Ledger write skipped ({exc})", flush=True)
        if not bool(args.no_unassign):
            _unassignColabRuntime()


def buildArgParser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train or CPU-preflight YourMT3+ Multi-Family Orchestra Pure-LoRA.")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--data-dir", type=str, default="")
    p.add_argument("--target-family", type=str, default="all", choices=("all", "brass", "woodwinds", "timpani", "strings"))
    p.add_argument("--checkpoint", type=str, default=str(ROOT / DEFAULT_YOURMT3_CKPT_REL))
    p.add_argument("--output", type=str, default="data/models/yourmt3/orchestra_lora_v1.safetensors")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--val-every", type=int, default=300)
    p.add_argument("--val-batches", type=int, default=4)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--max-compute-units", type=float, default=60.0)
    p.add_argument("--unit-burn-rate", type=float, default=5.5)
    p.add_argument("--quota-ledger", type=str, default=DEFAULT_ORCH_QUOTA_LEDGER)
    p.add_argument("--max-wall-minutes", type=float, default=0.0)
    p.add_argument("--stop-file", type=str, default="")
    p.add_argument("--resume-checkpoint", type=str, default="")
    p.add_argument("--no-unassign", action="store_true")
    return p


def main() -> None:
    args = buildArgParser().parse_args()
    if args.smoke_test:
        with tempfile.TemporaryDirectory() as tmp:
            rep = runOrchestraCpuSmokeTest(
                Path(args.checkpoint), Path(tmp) / "smoke_orch_lora.safetensors",
                loraRank=int(args.lora_rank), loraAlpha=float(args.lora_alpha),
            )
        print(json.dumps(rep, indent=2))
        return
    if not str(args.data_dir).strip():
        raise ValueError("Provide --data-dir (or pass --smoke-test)")
    print(json.dumps(runOrchestraTraining(args), indent=2))


if __name__ == "__main__":
    main()
