"""Train, bundle, and CPU-preflight the YourMT3+ Pure-LoRA Solo Cello adapter (`mc13_full_plus_256`)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import importlib.util
import json
import math
import os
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
from scipy.signal import butter, fftconvolve, sosfilt
import soundfile as sf
import soxr
import torch
from safetensors.torch import load_file, save_file

from engine.Config import loadPreset
from engine.coupled.YourMT3CacheBridge import computeFileSha256, transcribeYourmt3WithCache
from engine.coupled.YourMT3LogitController import CodecTokenLayout
from engine.dna.CorpusCatalog import isHeldOutPath, verifyDatasetHoldoutFirewall
from engine.ingress.FFmpegLoader import decodeAudio, toMonoFiniteFloat32
from engine.neural.yourmt3.inference_loader import load_model_for_inference
from engine.neural.yourmt3.YourMT3Runner import YourMT3NativeRunner, resolveYourmt3TaskName
from engine.spectral.TranskunAdapter import LoraLinear
from engine.spectral.YourMT3Adapter import (
    DEFAULT_YOURMT3_CKPT_REL,
    SOLO_CELLO_CHANNEL,
    SOLO_CELLO_GM_PROGRAM,
    SOLO_CELLO_TRAIN_CHANNELS,
    attachYourmt3TrainableLora,
    computeYourmt3ChannelSlicedLoss,
    extractYourmt3AdapterStateDict,
    forwardYourmt3ChannelSlicedLogits,
    restoreYourmt3AdapterStateDict,
    setYourmt3AdapterTrainModes,
)

SAMPLE_RATE_16K: int = 16000
SEGMENT_FRAMES: int = 32767
SEGMENT_DUR_SEC: float = SEGMENT_FRAMES / float(SAMPLE_RATE_16K)
TPS: int = 100
MIN_CELLO_NOTE_DUR_SEC: float = 0.035
DEFAULT_QUOTA_LEDGER_PATH: str = "/content/drive/MyDrive/SaveMyMusic_GPU_Checkpoints/quota_ledger_cello.json"

DEFAULT_REGIME_WEIGHTS: dict[str, float] = {
    "arco_real_musicnet": 0.26,
    "arco_dry_urmp": 0.16,
    "scordatura_low_b1": 0.14,
    "multistop_rolled_chords": 0.16,
    "pizzicato_solo_and_chords": 0.14,
    "high_register_detache_staccato": 0.14,
}
_ALL_REGIMES: tuple[str, ...] = tuple(DEFAULT_REGIME_WEIGHTS.keys())
_AUDIO_EXTS: tuple[str, ...] = (".flac", ".wav", ".aif", ".aiff")
_NOTE_BASE_PC: dict[str, int] = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_TINYSOL_RX = re.compile(r"^Vc-[^-]+-([A-Ga-g][#b]?-?\d+)-([a-z]+)-([1-4]c)-", re.IGNORECASE)
_UIOWA_RX = re.compile(r"^Cello\.(pizz|arco)\.([a-z]+)\.sul([CGDA])\.([A-Ga-g][b#]?\d+)\.", re.IGNORECASE)
_TINYSOL_STRING_MAP: dict[str, str] = {"4c": "C", "3c": "G", "2c": "D", "1c": "A"}
_STOP_REQUESTED: bool = False


@dataclass(frozen=True)
class CelloNote:
    onsetSec: float
    offsetSec: float
    midiPitch: int
    gmProgram: int = SOLO_CELLO_GM_PROGRAM


@dataclass(frozen=True)
class ContinuousTrackEntry:
    trackId: str
    source: str
    audioPath: Path
    labelPath: Path
    labelKind: str
    isDry: bool
    durationSec: float


@dataclass(frozen=True)
class IsolatedSampleEntry:
    sampleId: str
    source: str
    audioPath: Path
    technique: str
    midiPitch: int
    dynamic: str
    stringName: str
    activeStartSec: float
    activeEndSec: float


@dataclass
class CelloCorpusSplit:
    musicnet: list[ContinuousTrackEntry]
    urmp: list[ContinuousTrackEntry]
    arcoSamples: list[IsolatedSampleEntry]
    pizzSamples: list[IsolatedSampleEntry]


def _handleStopSignal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[YMT3-CELLO-QUOTA] Signal {signum} received; stopping cleanly after current step.", flush=True)


def parseScientificPitchName(name: str) -> int:
    """Convert scientific pitch notation (`C2=36`, `A#3=58`, `Ab4=68`) to MIDI pitch."""
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d+)", name.strip())
    if m is None:
        raise ValueError(f"Unparseable pitch token: {name!r}")
    letter = m.group(1).lower()
    acc = m.group(2)
    octave = int(m.group(3))
    pc = _NOTE_BASE_PC[letter] + (1 if acc == "#" else (-1 if acc == "b" else 0))
    midi = (octave + 1) * 12 + pc
    if not (0 <= midi <= 127):
        raise ValueError(f"Parsed MIDI pitch out of range [0, 127]: {name!r} -> {midi}")
    return midi


def trimOverlappingSamePitch(notes: list[CelloNote], *, minDurSec: float = 0.01) -> list[CelloNote]:
    """Enforce non-overlapping intervals per `(gmProgram, midiPitch)` matching YourMT3+ FastCodec grammar."""
    if not notes:
        return []
    grouped: dict[tuple[int, int], list[CelloNote]] = {}
    for n in notes:
        if not (0 <= int(n.midiPitch) <= 127):
            continue
        if not (math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec)):
            continue
        onset = max(0.0, float(n.onsetSec))
        offset = float(n.offsetSec)
        if offset <= onset:
            continue
        grouped.setdefault((int(n.gmProgram), int(n.midiPitch)), []).append(
            CelloNote(onsetSec=onset, offsetSec=offset, midiPitch=int(n.midiPitch), gmProgram=int(n.gmProgram))
        )

    cleaned: list[CelloNote] = []
    for keyNotes in grouped.values():
        keyNotes.sort(key=lambda item: (item.onsetSec, item.offsetSec))
        for idx, cur in enumerate(keyNotes):
            effOff = cur.offsetSec
            if idx + 1 < len(keyNotes) and effOff > keyNotes[idx + 1].onsetSec:
                effOff = keyNotes[idx + 1].onsetSec
            if effOff - cur.onsetSec >= minDurSec:
                cleaned.append(CelloNote(cur.onsetSec, effOff, cur.midiPitch, cur.gmProgram))
    cleaned.sort(key=lambda item: (item.onsetSec, item.gmProgram, item.midiPitch, item.offsetSec))
    return cleaned


def encodeSoloCelloSegmentTokens(
    notes: list[CelloNote],
    segStartSec: float,
    segDurSec: float,
    layout: CodecTokenLayout,
    *,
    activeChannels: tuple[int, ...] | list[int] = SOLO_CELLO_TRAIN_CHANNELS,
    primaryChannelId: int = SOLO_CELLO_CHANNEL,
    maxTokenLen: int = 256,
    tps: int = TPS,
    minNoteDurSec: float = MIN_CELLO_NOTE_DUR_SEC,
) -> np.ndarray:
    """Exact 2.0479s FastCodec tokenizer fixing vendored `note2event.py:313-317` full-window tie drop."""
    chList = [int(c) for c in activeChannels]
    if int(primaryChannelId) not in chList:
        raise ValueError(f"primaryChannelId={primaryChannelId} missing from activeChannels={chList}")
    if segDurSec <= 0.0 or maxTokenLen < 4 or tps <= 0:
        raise ValueError(f"Invalid segment tokenizer params: segDurSec={segDurSec}, maxTokenLen={maxTokenLen}, tps={tps}")

    out = np.full((len(chList), int(maxTokenLen)), int(layout.padId), dtype=np.int64)
    primaryPos = chList.index(int(primaryChannelId))
    for idx in range(len(chList)):
        if idx != primaryPos:
            out[idx, 0] = int(layout.tieId)
            out[idx, 1] = int(layout.eosId)

    floored: list[CelloNote] = []
    for n in notes:
        if not (0 <= int(n.midiPitch) <= 127):
            continue
        if not (math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec)):
            continue
        onset = max(0.0, float(n.onsetSec))
        offset = max(float(n.offsetSec), onset + float(minNoteDurSec))
        floored.append(CelloNote(onsetSec=onset, offsetSec=offset, midiPitch=int(n.midiPitch), gmProgram=int(n.gmProgram)))
    cleanNotes = trimOverlappingSamePitch(floored, minDurSec=0.01)

    segStart = float(segStartSec)
    segEnd = segStart + float(segDurSec)
    maxShift = int(layout.shiftEnd - layout.shiftStart)

    tieByKey: dict[tuple[int, int], CelloNote] = {}
    eventsByTick: list[tuple[int, int, int, int]] = []
    for n in cleanNotes:
        if n.onsetSec < segStart and n.offsetSec > segStart + 0.005:
            tieByKey[(n.gmProgram, n.midiPitch)] = n
            if n.offsetSec < segEnd:
                offTick = max(1, min(maxShift, int(round((n.offsetSec - segStart) * tps))))
                eventsByTick.append((offTick, 0, n.gmProgram, n.midiPitch))
        elif segStart <= n.onsetSec < segEnd - 0.005:
            onTick = max(0, min(maxShift, int(round((n.onsetSec - segStart) * tps))))
            eventsByTick.append((onTick, 1, n.gmProgram, n.midiPitch))
            if n.offsetSec < segEnd:
                offTick = max(0, min(maxShift, int(round((n.offsetSec - segStart) * tps))))
                if offTick <= onTick:
                    if onTick < maxShift:
                        offTick = onTick + 1
                    else:
                        continue
                eventsByTick.append((offTick, 0, n.gmProgram, n.midiPitch))

    tieNotes = sorted(tieByKey.values(), key=lambda item: (item.gmProgram, item.midiPitch))
    eventsByTick.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    toks: list[int] = []
    progState: int | None = None
    activePairs: set[tuple[int, int]] = set()
    for tn in tieNotes:
        if tn.gmProgram != progState:
            toks.append(int(layout.progStart + tn.gmProgram))
            progState = tn.gmProgram
        toks.append(int(layout.pitchStart + tn.midiPitch))
        activePairs.add((tn.gmProgram, tn.midiPitch))
    toks.append(int(layout.tieId))

    curTick = 0
    velState: int | None = None
    for relTick, vel, prog, pitch in eventsByTick:
        pair = (prog, pitch)
        if vel == 0 and pair not in activePairs:
            continue
        if vel == 1 and pair in activePairs:
            if relTick > curTick:
                toks.append(int(layout.shiftStart + relTick))
                curTick = relTick
            if prog != progState:
                toks.append(int(layout.progStart + prog))
                progState = prog
            if velState != 0:
                toks.append(int(layout.velOffId))
                velState = 0
            toks.append(int(layout.pitchStart + pitch))
            activePairs.discard(pair)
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
    out[primaryPos, : len(toks)] = toks
    return out


def parseMidiToCelloNotes(midiPath: Path, *, gmProgram: int = SOLO_CELLO_GM_PROGRAM) -> list[CelloNote]:
    """Parse aligned MIDI (e.g. MusicNet-EM) into absolute-time `CelloNote` list normalized to `gmProgram`."""
    mid = mido.MidiFile(str(midiPath))
    merged = mido.merge_tracks(mid.tracks)
    tempoUs = 500000
    tpb = max(1, int(mid.ticks_per_beat))
    curSec = 0.0
    active: dict[tuple[int, int], list[float]] = {}
    notes: list[CelloNote] = []

    for msg in merged:
        if msg.time > 0:
            curSec += float(mido.tick2second(msg.time, tpb, tempoUs))
        if msg.type == "set_tempo":
            tempoUs = int(msg.tempo)
        elif msg.type == "note_on" and getattr(msg, "channel", 0) != 9:
            key = (int(msg.channel), int(msg.note))
            if int(msg.velocity) > 0:
                active.setdefault(key, []).append(curSec)
            else:
                starts = active.get(key)
                if starts:
                    onset = starts.pop(0)
                    if curSec > onset:
                        notes.append(CelloNote(onsetSec=onset, offsetSec=curSec, midiPitch=int(msg.note), gmProgram=gmProgram))
        elif msg.type == "note_off" and getattr(msg, "channel", 0) != 9:
            key = (int(msg.channel), int(msg.note))
            starts = active.get(key)
            if starts:
                onset = starts.pop(0)
                if curSec > onset:
                    notes.append(CelloNote(onsetSec=onset, offsetSec=curSec, midiPitch=int(msg.note), gmProgram=gmProgram))
    for (_, pitch), starts in active.items():
        for onset in starts:
            if curSec > onset + 0.01:
                notes.append(CelloNote(onsetSec=onset, offsetSec=curSec, midiPitch=int(pitch), gmProgram=gmProgram))
    return trimOverlappingSamePitch(notes, minDurSec=0.01)


def parseUrmpNotesTxt(notesTxtPath: Path, *, gmProgram: int = SOLO_CELLO_GM_PROGRAM) -> list[CelloNote]:
    """Parse URMP `Notes_*_vc_*.txt` (`onset_sec freq_hz dur_sec`) to `CelloNote` list."""
    notes: list[CelloNote] = []
    for rawLine in notesTxtPath.read_text(encoding="utf-8").splitlines():
        parts = rawLine.strip().split()
        if len(parts) < 3:
            continue
        onset = float(parts[0])
        hz = float(parts[1])
        dur = float(parts[2])
        if not (math.isfinite(onset) and math.isfinite(hz) and math.isfinite(dur)):
            continue
        if hz <= 20.0 or dur <= 0.0:
            continue
        midiPitch = int(round(69.0 + 12.0 * math.log2(hz / 440.0)))
        if 21 <= midiPitch <= 108:
            notes.append(CelloNote(onsetSec=max(0.0, onset), offsetSec=max(0.0, onset) + dur, midiPitch=midiPitch, gmProgram=gmProgram))
    return trimOverlappingSamePitch(notes, minDurSec=0.01)


def detectActiveSampleBounds(audio: np.ndarray, sr: int, *, isPizz: bool) -> tuple[float, float]:
    """Locate active onset/offset bounds on an isolated acoustic sample to trim anechoic silence."""
    y = toMonoFiniteFloat32(audio)
    if y.size == 0 or sr <= 0:
        return 0.0, 0.0
    peak = float(np.max(np.abs(y)))
    if peak < 1e-6:
        return 0.0, float(y.size) / float(sr)
    win = max(64, int(round(0.010 * sr)))
    hop = max(32, win // 2)
    if y.size < win:
        return 0.0, float(y.size) / float(sr)
    nFrames = 1 + (y.size - win) // hop
    sq = y.astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(nFrames) * hop
    rms = np.sqrt(np.maximum((csum[starts + win] - csum[starts]) / float(win), 0.0))
    rmsPeak = float(np.max(rms))
    if rmsPeak < 1e-7:
        return 0.0, float(y.size) / float(sr)
    onThr = rmsPeak * (10.0 ** (-34.0 / 20.0))
    offThr = rmsPeak * (10.0 ** (-30.0 / 20.0))
    onIdx = np.flatnonzero(rms >= onThr)
    offIdx = np.flatnonzero(rms >= offThr)
    tStart = max(0.0, (int(onIdx[0]) * hop) / float(sr) - (0.008 if isPizz else 0.015)) if onIdx.size else 0.0
    tEndRaw = ((int(offIdx[-1]) * hop + win) / float(sr)) if offIdx.size else (float(y.size) / float(sr))
    minLen = 0.060 if isPizz else 0.140
    tEnd = min(float(y.size) / float(sr), max(tStart + minLen, tEndRaw))
    return round(tStart, 4), round(tEnd, 4)


def _findAudioWithPreferredExt(directory: Path, stem: str) -> Path | None:
    for ext in _AUDIO_EXTS:
        cand = directory / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def _probeAudioDurationSec(audioPath: Path) -> float:
    try:
        info = sf.info(str(audioPath))
        if int(info.samplerate) > 0 and int(info.frames) > 0:
            return float(info.frames) / float(info.samplerate)
    except (sf.LibsndfileError, RuntimeError, OSError, ValueError):
        pass
    wav, sr = decodeAudio(audioPath, sampleRate=SAMPLE_RATE_16K)
    return float(wav.size) / float(max(1, sr))


def _loadAudio16kMono(audioPath: Path) -> np.ndarray:
    if audioPath.suffix.lower() in (".flac", ".wav"):
        try:
            info = sf.info(str(audioPath))
            if int(info.samplerate) == SAMPLE_RATE_16K and 1 <= int(info.channels) <= 2:
                data, _ = sf.read(str(audioPath), dtype="float32", always_2d=True)
                return np.ascontiguousarray(data.mean(axis=1, dtype=np.float32), dtype=np.float32)
        except (sf.LibsndfileError, RuntimeError, OSError, ValueError):
            pass
    y, _ = decodeAudio(audioPath, sampleRate=SAMPLE_RATE_16K)
    return y


def _discoverRawSoloCelloAssets(datasetRoot: Path) -> CelloCorpusSplit:
    if not datasetRoot.is_dir():
        raise FileNotFoundError(f"Solo cello dataset root not found: {datasetRoot}")
    musicnetTracks: list[ContinuousTrackEntry] = []
    urmpTracks: list[ContinuousTrackEntry] = []
    arcoSamples: list[IsolatedSampleEntry] = []
    pizzSamples: list[IsolatedSampleEntry] = []

    mnDir = datasetRoot / "musicnet_solo_cello"
    if mnDir.is_dir():
        for midPath in sorted(mnDir.glob("*_em.mid")):
            trackId = midPath.stem[:-3]
            if isHeldOutPath(f"musicnet {trackId}") or isHeldOutPath(str(midPath)):
                raise ValueError(f"Holdout track detected in musicnet_solo_cello: {midPath}")
            audPath = _findAudioWithPreferredExt(mnDir, trackId)
            if audPath is None:
                raise FileNotFoundError(f"Missing audio file for MusicNet track {trackId} in {mnDir}")
            musicnetTracks.append(
                ContinuousTrackEntry(
                    trackId=f"musicnet_{trackId}",
                    source="musicnet",
                    audioPath=audPath,
                    labelPath=midPath,
                    labelKind="midi",
                    isDry=False,
                    durationSec=_probeAudioDurationSec(audPath),
                )
            )

    urmpDir = datasetRoot / "urmp_cello_train"
    if urmpDir.is_dir():
        for pieceDir in sorted(p for p in urmpDir.iterdir() if p.is_dir()):
            if isHeldOutPath(f"urmp {pieceDir.name}") or isHeldOutPath(str(pieceDir)):
                raise ValueError(f"Holdout piece detected in urmp_cello_train: {pieceDir}")
            notesTxts = sorted(pieceDir.glob("Notes_*_vc_*.txt"))
            if not notesTxts:
                raise FileNotFoundError(f"Missing Notes_*_vc_*.txt in {pieceDir}")
            audCands = [p for ext in _AUDIO_EXTS for p in sorted(pieceDir.glob(f"AuSep_*_vc_*{ext}"))]
            if not audCands:
                raise FileNotFoundError(f"Missing AuSep_*_vc_* audio in {pieceDir}")
            urmpTracks.append(
                ContinuousTrackEntry(
                    trackId=f"urmp_{pieceDir.name}",
                    source="urmp",
                    audioPath=audCands[0],
                    labelPath=notesTxts[0],
                    labelKind="urmp_notes",
                    isDry=True,
                    durationSec=_probeAudioDurationSec(audCands[0]),
                )
            )

    tsDir = datasetRoot / "tinysol_cello"
    if tsDir.is_dir():
        for audPath in sorted(p for p in tsDir.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_EXTS):
            if isHeldOutPath(str(audPath)):
                raise ValueError(f"Holdout file detected in tinysol_cello: {audPath}")
            m = _TINYSOL_RX.match(audPath.name)
            if m is None:
                raise ValueError(f"Unrecognized TinySOL cello filename: {audPath.name}")
            pitch = parseScientificPitchName(m.group(1))
            dyn = m.group(2).lower()
            sName = _TINYSOL_STRING_MAP[m.group(3).lower()]
            y = _loadAudio16kMono(audPath)
            t0, t1 = detectActiveSampleBounds(y, SAMPLE_RATE_16K, isPizz=False)
            arcoSamples.append(
                IsolatedSampleEntry(
                    sampleId=f"tinysol_{audPath.stem}",
                    source="tinysol",
                    audioPath=audPath,
                    technique="arco",
                    midiPitch=pitch,
                    dynamic=dyn,
                    stringName=sName,
                    activeStartSec=t0,
                    activeEndSec=t1,
                )
            )

    for folderName in ("uiowa_cello_pizz", "uiowa_cello_arco"):
        uDir = datasetRoot / folderName
        if not uDir.is_dir():
            continue
        for audPath in sorted(p for p in uDir.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_EXTS):
            if isHeldOutPath(str(audPath)):
                raise ValueError(f"Holdout file detected in {folderName}: {audPath}")
            m = _UIOWA_RX.match(audPath.name)
            if m is None:
                raise ValueError(f"Unrecognized UIowa cello filename: {audPath.name}")
            tech = m.group(1).lower()
            dyn = m.group(2).lower()
            sName = m.group(3).upper()
            pitch = parseScientificPitchName(m.group(4))
            y = _loadAudio16kMono(audPath)
            t0, t1 = detectActiveSampleBounds(y, SAMPLE_RATE_16K, isPizz=(tech == "pizz"))
            entry = IsolatedSampleEntry(
                sampleId=f"uiowa_{tech}_{audPath.stem}",
                source=f"uiowa_{tech}",
                audioPath=audPath,
                technique=tech,
                midiPitch=pitch,
                dynamic=dyn,
                stringName=sName,
                activeStartSec=t0,
                activeEndSec=t1,
            )
            if tech == "pizz":
                pizzSamples.append(entry)
            else:
                arcoSamples.append(entry)

    return CelloCorpusSplit(
        musicnet=musicnetTracks,
        urmp=urmpTracks,
        arcoSamples=arcoSamples,
        pizzSamples=pizzSamples,
    )


def buildColabBundle(datasetRoot: Path, bundleDir: Path) -> dict[str, Any]:
    """Convert raw 5-corpus cello dataset to compact 16 kHz mono FLAC + firewall-verified manifest."""
    assets = _discoverRawSoloCelloAssets(datasetRoot)
    totalAssets = len(assets.musicnet) + len(assets.urmp) + len(assets.arcoSamples) + len(assets.pizzSamples)
    if totalAssets == 0:
        raise ValueError(f"No valid solo cello training assets found under {datasetRoot}")

    bundleDir.mkdir(parents=True, exist_ok=True)
    manifestRows: list[dict[str, Any]] = []

    def _exportAudioFlac(srcPath: Path, relDest: Path) -> tuple[Path, float, str]:
        dst = bundleDir / relDest
        dst.parent.mkdir(parents=True, exist_ok=True)
        y = _loadAudio16kMono(srcPath)
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 0.99:
            y = (y * (0.98 / peak)).astype(np.float32)
        tmpPath = dst.with_name(f"{dst.stem}.tmp.flac")
        sf.write(str(tmpPath), np.clip(y, -1.0, 1.0), SAMPLE_RATE_16K, format="FLAC", subtype="PCM_16")
        os.replace(str(tmpPath), str(dst))
        return dst, float(y.size) / float(SAMPLE_RATE_16K), computeFileSha256(dst)

    for tr in [*assets.musicnet, *assets.urmp]:
        relAud = Path("continuous") / tr.source / f"{tr.trackId}.flac"
        _, durSec, sha = _exportAudioFlac(tr.audioPath, relAud)
        relLbl = Path("continuous") / tr.source / f"{tr.trackId}{tr.labelPath.suffix.lower()}"
        lblDst = bundleDir / relLbl
        lblDst.parent.mkdir(parents=True, exist_ok=True)
        lblDst.write_bytes(tr.labelPath.read_bytes())
        manifestRows.append(
            {
                "kind": "continuous",
                "piece_id": tr.trackId,
                "dataset": tr.source,
                "split": "train",
                "audio_path": relAud.as_posix(),
                "label_path": relLbl.as_posix(),
                "label_kind": tr.labelKind,
                "is_dry": tr.isDry,
                "duration_sec": round(durSec, 4),
                "audio_sha256": sha,
            }
        )

    for smp in [*assets.arcoSamples, *assets.pizzSamples]:
        relAud = Path("samples") / smp.source / f"{smp.sampleId}.flac"
        _, _, sha = _exportAudioFlac(smp.audioPath, relAud)
        manifestRows.append(
            {
                "kind": "isolated_sample",
                "piece_id": smp.sampleId,
                "dataset": smp.source,
                "split": "train",
                "technique": smp.technique,
                "midi_pitch": smp.midiPitch,
                "dynamic": smp.dynamic,
                "string_name": smp.stringName,
                "active_start_sec": smp.activeStartSec,
                "active_end_sec": smp.activeEndSec,
                "audio_path": relAud.as_posix(),
                "audio_sha256": sha,
            }
        )

    manifestPath = bundleDir / "manifest.json"
    tmpMan = manifestPath.with_name("manifest.json.tmp")
    tmpMan.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sample_rate": SAMPLE_RATE_16K,
                "items": manifestRows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(str(tmpMan), str(manifestPath))
    firewallRes = verifyDatasetHoldoutFirewall(manifestPath)
    totalBytes = sum(p.stat().st_size for p in bundleDir.rglob("*") if p.is_file())
    return {
        "status": "ok",
        "bundleDir": str(bundleDir),
        "manifestPath": str(manifestPath),
        "musicnetCount": len(assets.musicnet),
        "urmpCount": len(assets.urmp),
        "arcoSampleCount": len(assets.arcoSamples),
        "pizzSampleCount": len(assets.pizzSamples),
        "totalBundleMb": round(totalBytes / (1024.0 * 1024.0), 2),
        "firewall": firewallRes,
    }


def loadCelloCorpus(dataDir: Path) -> CelloCorpusSplit:
    """Load either a pre-built `manifest.json` Colab bundle OR raw 5-corpus `solo_cello_train/` root."""
    manifestPath = dataDir / "manifest.json"
    if not manifestPath.is_file():
        return _discoverRawSoloCelloAssets(dataDir)

    verifyDatasetHoldoutFirewall(manifestPath)
    raw = json.loads(manifestPath.read_text(encoding="utf-8"))
    items = raw.get("items", [])
    if not isinstance(items, list) or not items:
        raise ValueError(f"Empty solo cello manifest at {manifestPath}")

    musicnet: list[ContinuousTrackEntry] = []
    urmp: list[ContinuousTrackEntry] = []
    arcoSamples: list[IsolatedSampleEntry] = []
    pizzSamples: list[IsolatedSampleEntry] = []
    for row in items:
        kind = str(row["kind"])
        audPath = dataDir / str(row["audio_path"])
        if not audPath.is_file():
            raise FileNotFoundError(f"Bundle audio missing: {audPath}")
        if kind == "continuous":
            lblPath = dataDir / str(row["label_path"])
            if not lblPath.is_file():
                raise FileNotFoundError(f"Bundle label missing: {lblPath}")
            tr = ContinuousTrackEntry(
                trackId=str(row["piece_id"]),
                source=str(row["dataset"]),
                audioPath=audPath,
                labelPath=lblPath,
                labelKind=str(row["label_kind"]),
                isDry=bool(row["is_dry"]),
                durationSec=float(row["duration_sec"]),
            )
            if tr.source == "musicnet":
                musicnet.append(tr)
            else:
                urmp.append(tr)
        elif kind == "isolated_sample":
            smp = IsolatedSampleEntry(
                sampleId=str(row["piece_id"]),
                source=str(row["dataset"]),
                audioPath=audPath,
                technique=str(row["technique"]),
                midiPitch=int(row["midi_pitch"]),
                dynamic=str(row["dynamic"]),
                stringName=str(row["string_name"]),
                activeStartSec=float(row["active_start_sec"]),
                activeEndSec=float(row["active_end_sec"]),
            )
            if smp.technique == "pizz":
                pizzSamples.append(smp)
            else:
                arcoSamples.append(smp)
        else:
            raise ValueError(f"Unknown manifest row kind: {kind!r}")
    return CelloCorpusSplit(musicnet=musicnet, urmp=urmp, arcoSamples=arcoSamples, pizzSamples=pizzSamples)


def splitTrainAndValCorpus(full: CelloCorpusSplit) -> tuple[CelloCorpusSplit, CelloCorpusSplit]:
    """Deterministic track/sample-level train/val split with zero window overlap."""

    def _splitList(items: list[Any], valCount: int) -> tuple[list[Any], list[Any]]:
        if len(items) < 2:
            return list(items), []
        nVal = min(valCount, max(1, len(items) // 5))
        return list(items[:-nVal]), list(items[-nVal:])

    def _splitStridedSamples(samples: list[IsolatedSampleEntry]) -> tuple[list[IsolatedSampleEntry], list[IsolatedSampleEntry]]:
        if len(samples) < 6:
            return list(samples), []
        trOut: list[IsolatedSampleEntry] = []
        valOut: list[IsolatedSampleEntry] = []
        for idx, s in enumerate(samples):
            if idx % 10 == 9:
                valOut.append(s)
            else:
                trOut.append(s)
        return trOut, valOut

    mnTrain, mnVal = _splitList(full.musicnet, 2)
    urmpTrain, urmpVal = _splitList(full.urmp, 1)
    arcoTrain, arcoVal = _splitStridedSamples(full.arcoSamples)
    pizzTrain, pizzVal = _splitStridedSamples(full.pizzSamples)
    trainSplit = CelloCorpusSplit(musicnet=mnTrain, urmp=urmpTrain, arcoSamples=arcoTrain, pizzSamples=pizzTrain)
    valSplit = CelloCorpusSplit(musicnet=mnVal, urmp=urmpVal, arcoSamples=arcoVal, pizzSamples=pizzVal)
    return trainSplit, valSplit


def _applyBiquadShelf(audio: np.ndarray, sr: int, cutoffHz: float, gainDb: float, *, highShelf: bool) -> np.ndarray:
    if abs(gainDb) < 0.25 or audio.size == 0:
        return audio
    nyq = 0.5 * float(sr)
    normCut = float(np.clip(cutoffHz / max(nyq, 1.0), 0.01, 0.90))
    sos = butter(2, normCut, btype="highpass" if highShelf else "lowpass", output="sos")
    band = sosfilt(sos, audio.astype(np.float64))
    scale = (10.0 ** (gainDb / 20.0)) - 1.0
    return (audio.astype(np.float64) + scale * band).astype(np.float32)


def _applyHallRir(audio: np.ndarray, sr: int, rng: np.random.Generator, *, rt60Range: tuple[float, float], wetRange: tuple[float, float]) -> np.ndarray:
    if audio.size < 256:
        return audio
    rt60 = float(rng.uniform(rt60Range[0], rt60Range[1]))
    preDelaySamp = max(1, int(round(float(rng.uniform(6.0, 32.0)) * 1e-3 * sr)))
    wet = float(rng.uniform(wetRange[0], wetRange[1]))
    nTail = min(int(round(min(rt60, 1.6) * sr)), max(256, audio.size))
    tArr = np.arange(nTail, dtype=np.float64) / float(sr)
    rir = rng.standard_normal(nTail) * np.exp(-6.907755 * tArr / max(0.15, rt60))
    rir /= float(np.linalg.norm(rir)) + 1e-9
    rev = fftconvolve(audio.astype(np.float64), rir, mode="full")[: audio.size]
    shifted = np.zeros_like(rev)
    if preDelaySamp < rev.size:
        shifted[preDelaySamp:] = rev[:-preDelaySamp]
    return ((1.0 - wet) * audio.astype(np.float64) + wet * shifted).astype(np.float32)


def _applyResamplePitchShift(
    audio: np.ndarray,
    notes: list[CelloNote],
    sr: int,
    semitones: float,
    *,
    shiftLabelsBySemitones: int = 0,
    minValidPitch: int = 35,
    maxValidPitch: int = 96,
) -> tuple[np.ndarray, list[CelloNote]]:
    if abs(semitones) < 1e-3 or audio.size == 0:
        return audio, list(notes)
    ratio = 2.0 ** (float(semitones) / 12.0)
    outAud = soxr.resample(audio.astype(np.float32), float(sr) * ratio, float(sr), quality="HQ").astype(np.float32)
    invRatio = 1.0 / ratio
    shiftedNotes: list[CelloNote] = []
    for n in notes:
        newPitch = int(n.midiPitch) + int(shiftLabelsBySemitones)
        if not (minValidPitch <= newPitch <= maxValidPitch):
            continue
        s = max(0.0, float(n.onsetSec) * invRatio)
        e = max(s + 0.01, float(n.offsetSec) * invRatio)
        shiftedNotes.append(CelloNote(onsetSec=s, offsetSec=e, midiPitch=newPitch, gmProgram=n.gmProgram))
    return outAud, trimOverlappingSamePitch(shiftedNotes, minDurSec=0.01)


def _applySubWindowDynamicRamp(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply smooth crescendo/diminuendo/fp ramp inside a clip without distorting pitch or onset timestamps."""
    nSamp = int(audio.size)
    if nSamp < 256:
        return audio
    dbStart = float(rng.uniform(-12.0, 0.0))
    dbEnd = float(rng.uniform(-12.0, 0.0))
    if abs(dbEnd - dbStart) < 3.0:
        dbEnd = max(-14.0, min(0.0, dbStart + float(rng.choice([-8.0, 8.0]))))
    g0 = 10.0 ** (dbStart / 20.0)
    g1 = 10.0 ** (dbEnd / 20.0)
    ramp = np.linspace(g0, g1, nSamp, dtype=np.float32)
    return (audio * ramp).astype(np.float32)


def _applyAdditiveNoise(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    snrDb = float(rng.uniform(24.0, 44.0))
    sigRms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)) + 1e-8)
    noiseRms = sigRms / (10.0 ** (snrDb / 20.0))
    noise = rng.standard_normal(audio.size).astype(np.float32)
    if rng.random() < 0.5:
        sos = butter(1, 0.15, btype="lowpass", output="sos")
        noise = sosfilt(sos, noise).astype(np.float32)
    noise = noise * (noiseRms / float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)) + 1e-8))
    return (audio + noise).astype(np.float32)


def _finalizeClipAmplitude(segAudio: np.ndarray, rng: np.random.Generator, *, augment: bool) -> np.ndarray:
    y = np.asarray(segAudio, dtype=np.float32)
    if y.size < SEGMENT_FRAMES:
        padded = np.zeros(SEGMENT_FRAMES, dtype=np.float32)
        padded[: y.size] = y
        y = padded
    elif y.size > SEGMENT_FRAMES:
        y = y[:SEGMENT_FRAMES]
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        if augment:
            targetPeak = float(rng.uniform(0.08, 0.92))
            y = (y * (targetPeak / peak)).astype(np.float32)
        elif peak > 0.95:
            y = (y * (0.90 / peak)).astype(np.float32)
    return np.ascontiguousarray(np.clip(y, -1.0, 1.0), dtype=np.float32)


class CelloAudioCache:
    """In-memory 16 kHz mono audio & note cache for fast zero-I/O training steps on Colab L4."""

    def __init__(self) -> None:
        self._audioByPath: dict[Path, np.ndarray] = {}
        self._notesByTrack: dict[str, list[CelloNote]] = {}

    def getAudio(self, path: Path) -> np.ndarray:
        cached = self._audioByPath.get(path)
        if cached is None:
            cached = _loadAudio16kMono(path)
            self._audioByPath[path] = cached
        return cached

    def getTrackNotes(self, tr: ContinuousTrackEntry) -> list[CelloNote]:
        cached = self._notesByTrack.get(tr.trackId)
        if cached is None:
            if tr.labelKind == "midi":
                cached = parseMidiToCelloNotes(tr.labelPath)
            elif tr.labelKind == "urmp_notes":
                cached = parseUrmpNotesTxt(tr.labelPath)
            else:
                raise ValueError(f"Unsupported labelKind: {tr.labelKind!r}")
            self._notesByTrack[tr.trackId] = cached
        return cached

    def getActiveSampleSlice(self, smp: IsolatedSampleEntry) -> np.ndarray:
        full = self.getAudio(smp.audioPath)
        i0 = max(0, min(full.size, int(round(smp.activeStartSec * SAMPLE_RATE_16K))))
        i1 = max(i0 + 1, min(full.size, int(round(smp.activeEndSec * SAMPLE_RATE_16K))))
        slc = full[i0:i1].copy()
        peak = float(np.max(np.abs(slc))) if slc.size else 0.0
        if peak > 1e-6:
            slc = (slc / peak).astype(np.float32)
        return slc


def _extractParentClipFromTrack(
    tr: ContinuousTrackEntry,
    cache: CelloAudioCache,
    rng: np.random.Generator,
    *,
    parentSec: float = 6.0,
    preferLowNotes: bool = False,
) -> tuple[np.ndarray, list[CelloNote]]:
    fullAud = cache.getAudio(tr.audioPath)
    fullNotes = cache.getTrackNotes(tr)
    durSec = float(fullAud.size) / float(SAMPLE_RATE_16K)
    if durSec <= parentSec + 0.05:
        pStart = 0.0
        pEnd = durSec
    else:
        candidates = [n for n in fullNotes if n.midiPitch <= 43] if preferLowNotes else fullNotes
        if candidates and rng.random() < 0.80:
            anchor = candidates[int(rng.integers(0, len(candidates)))]
            offsetBias = float(rng.uniform(0.5, max(0.6, parentSec - 1.5)))
            pStart = float(np.clip(anchor.onsetSec - offsetBias, 0.0, max(0.0, durSec - parentSec)))
        else:
            pStart = float(rng.uniform(0.0, max(0.0, durSec - parentSec)))
        pEnd = min(durSec, pStart + parentSec)

    s0 = int(round(pStart * SAMPLE_RATE_16K))
    s1 = min(fullAud.size, int(round(pEnd * SAMPLE_RATE_16K)))
    clipAud = fullAud[s0:s1].copy()
    clipNotes: list[CelloNote] = []
    for n in fullNotes:
        if n.offsetSec <= pStart or n.onsetSec >= pEnd:
            continue
        clipNotes.append(
            CelloNote(
                onsetSec=max(0.0, n.onsetSec - pStart),
                offsetSec=min(pEnd - pStart, n.offsetSec - pStart),
                midiPitch=n.midiPitch,
                gmProgram=n.gmProgram,
            )
        )
    return clipAud, trimOverlappingSamePitch(clipNotes, minDurSec=0.01)


def _cropAugmentedParentToSegment(
    parentAud: np.ndarray,
    parentNotes: list[CelloNote],
    rng: np.random.Generator,
    *,
    forceHallRir: bool,
    augment: bool,
) -> tuple[np.ndarray, list[CelloNote], float]:
    y = parentAud.copy()
    notes = list(parentNotes)
    if augment:
        if rng.random() < 0.70:
            cents = float(rng.uniform(-20.0, 20.0))
            y, notes = _applyResamplePitchShift(y, notes, SAMPLE_RATE_16K, cents / 100.0, shiftLabelsBySemitones=0)
        if rng.random() < 0.65:
            y = _applyBiquadShelf(y, SAMPLE_RATE_16K, float(rng.uniform(110.0, 300.0)), float(rng.uniform(-4.5, 4.5)), highShelf=False)
            y = _applyBiquadShelf(y, SAMPLE_RATE_16K, float(rng.uniform(1800.0, 4800.0)), float(rng.uniform(-5.0, 4.5)), highShelf=True)
        if forceHallRir or rng.random() < 0.45:
            rtRange = (0.35, 2.35) if forceHallRir else (0.30, 1.45)
            wetRange = (0.16, 0.52) if forceHallRir else (0.08, 0.28)
            y = _applyHallRir(y, SAMPLE_RATE_16K, rng, rt60Range=rtRange, wetRange=wetRange)
        if rng.random() < 0.40:
            y = _applySubWindowDynamicRamp(y, rng)
        if rng.random() < 0.65:
            y = _applyAdditiveNoise(y, rng)
    elif forceHallRir:
        y = _applyHallRir(y, SAMPLE_RATE_16K, rng, rt60Range=(0.75, 0.85), wetRange=(0.24, 0.26))

    parentDur = float(y.size) / float(SAMPLE_RATE_16K)
    maxCropStart = max(0.0, parentDur - SEGMENT_DUR_SEC)
    if maxCropStart <= 0.01:
        cropStart = 0.0
    elif notes and rng.random() < 0.55:
        anchor = notes[int(rng.integers(0, len(notes)))]
        midT = 0.5 * (anchor.onsetSec + anchor.offsetSec)
        cropStart = float(np.clip(midT - float(rng.uniform(0.0, 0.45)), 0.0, maxCropStart))
    else:
        cropStart = float(rng.uniform(0.0, maxCropStart))

    c0 = int(round(cropStart * SAMPLE_RATE_16K))
    segAud = _finalizeClipAmplitude(y[c0 : c0 + SEGMENT_FRAMES], rng, augment=augment)
    return segAud, notes, cropStart


def _mixSampleIntoBuffer(
    buf: np.ndarray,
    sampleAud: np.ndarray,
    onsetSec: float,
    durSec: float,
    gain: float,
    *,
    isPizz: bool,
    bowSwellDip: bool = False,
) -> float:
    """Place an acoustic cello sample into `buf` with clean attack/release envelope; returns actual endSec."""
    nTotal = int(buf.size)
    i0 = max(0, int(round(onsetSec * SAMPLE_RATE_16K)))
    if i0 >= nTotal or sampleAud.size < 32:
        return onsetSec
    wantLen = max(int(round(MIN_CELLO_NOTE_DUR_SEC * SAMPLE_RATE_16K)), int(round(durSec * SAMPLE_RATE_16K)))
    useLen = min(wantLen, sampleAud.size, nTotal - i0)
    if useLen < 32:
        return onsetSec

    seg = sampleAud[:useLen].astype(np.float32, copy=True)
    fadeIn = min(useLen // 5, int(round((0.004 if isPizz else 0.014) * SAMPLE_RATE_16K)))
    fadeOut = min(useLen // 3, int(round((0.025 if isPizz else 0.045) * SAMPLE_RATE_16K)))
    if fadeIn > 1:
        seg[:fadeIn] *= np.linspace(0.0, 1.0, fadeIn, dtype=np.float32)
    if fadeOut > 1:
        seg[-fadeOut:] *= np.linspace(1.0, 0.0, fadeOut, dtype=np.float32)

    if bowSwellDip and useLen > int(0.45 * SAMPLE_RATE_16K):
        t = np.linspace(0.0, 1.0, useLen, dtype=np.float32)
        dipCenter = 0.5
        dipWidth = 0.14
        dipDepth = 0.58
        env = 1.0 - dipDepth * np.exp(-0.5 * ((t - dipCenter) / dipWidth) ** 2)
        seg *= env.astype(np.float32)

    buf[i0 : i0 + useLen] += seg * float(gain)
    return float(i0 + useLen) / float(SAMPLE_RATE_16K)


def _composeMultistopRolledClip(
    arcoSamples: list[IsolatedSampleEntry],
    cache: CelloAudioCache,
    rng: np.random.Generator,
    *,
    augment: bool,
) -> tuple[np.ndarray, list[CelloNote], float]:
    """Synthesize 2/3/4-string simultaneous & rolled cello chords across physical strings (incl. B1=35)."""
    parentSec = 4.6
    buf = np.zeros(int(round(parentSec * SAMPLE_RATE_16K)), dtype=np.float32)
    byString: dict[str, list[IsolatedSampleEntry]] = {"C": [], "G": [], "D": [], "A": []}
    for s in arcoSamples:
        if s.stringName in byString:
            byString[s.stringName].append(s)

    notes: list[CelloNote] = []
    nChords = int(rng.integers(2, 5))
    cursor = float(rng.uniform(0.15, 0.70))
    for _ in range(nChords):
        if cursor >= parentSec - 0.55:
            break
        nVoices = int(rng.choice([2, 3, 4], p=[0.35, 0.35, 0.30]))
        isRolled = bool(rng.random() < 0.70)
        availStrings = [st for st in ("C", "G", "D", "A") if byString[st]]
        if len(availStrings) >= nVoices:
            startStrIdx = int(rng.integers(0, len(availStrings) - nVoices + 1))
            chosenStrings = availStrings[startStrIdx : startStrIdx + nVoices]
        else:
            chosenStrings = [availStrings[i % len(availStrings)] for i in range(nVoices)]

        picked: list[IsolatedSampleEntry] = []
        usedPitches: set[int] = set()
        for stName in chosenStrings:
            pool = byString[stName]
            cand = pool[int(rng.integers(0, len(pool)))]
            if cand.midiPitch not in usedPitches:
                picked.append(cand)
                usedPitches.add(cand.midiPitch)
        picked.sort(key=lambda item: item.midiPitch)

        stepSpread = float(rng.uniform(0.028, 0.095)) if isRolled else float(rng.uniform(0.0, 0.015))
        baseDur = float(rng.uniform(0.55, 1.55))
        for vIdx, smp in enumerate(picked):
            onset = cursor + vIdx * stepSpread
            isLowerRolled = isRolled and len(picked) >= 3 and vIdx < len(picked) - 2
            dur = float(rng.uniform(0.22, 0.55)) if isLowerRolled else baseDur
            aud = cache.getActiveSampleSlice(smp)
            gain = float(rng.uniform(0.45, 0.90))
            endSec = _mixSampleIntoBuffer(buf, aud, onset, dur, gain, isPizz=False)
            if endSec - onset >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(onsetSec=onset, offsetSec=endSec, midiPitch=smp.midiPitch))
        cursor += float(rng.uniform(0.65, 1.35))

    if augment and rng.random() < 0.35:
        shiftSt = int(rng.choice([-1, -2]))
        buf, notes = _applyResamplePitchShift(
            buf, notes, SAMPLE_RATE_16K, float(shiftSt), shiftLabelsBySemitones=shiftSt, minValidPitch=35, maxValidPitch=91
        )
    return _cropAugmentedParentToSegment(buf, notes, rng, forceHallRir=True, augment=augment)


def _composePizzicatoClip(
    pizzSamples: list[IsolatedSampleEntry],
    arcoSamples: list[IsolatedSampleEntry],
    cache: CelloAudioCache,
    rng: np.random.Generator,
    *,
    augment: bool,
) -> tuple[np.ndarray, list[CelloNote], float]:
    """Compose solo pizzicato, 2/3/4-note pizzicato chords, and mixed pizz<->arco transitions."""
    parentSec = 4.6
    buf = np.zeros(int(round(parentSec * SAMPLE_RATE_16K)), dtype=np.float32)
    notes: list[CelloNote] = []
    cursor = float(rng.uniform(0.10, 0.55))
    mixWithArco = bool(arcoSamples) and bool(rng.random() < 0.30)

    while cursor < parentSec - 0.35:
        if mixWithArco and rng.random() < 0.25:
            smp = arcoSamples[int(rng.integers(0, len(arcoSamples)))]
            dur = float(rng.uniform(0.28, 0.85))
            aud = cache.getActiveSampleSlice(smp)
            endSec = _mixSampleIntoBuffer(buf, aud, cursor, dur, float(rng.uniform(0.5, 0.9)), isPizz=False)
            if endSec - cursor >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(onsetSec=cursor, offsetSec=endSec, midiPitch=smp.midiPitch))
            cursor += float(rng.uniform(0.32, 0.78))
            continue

        isChord = bool(rng.random() < 0.42)
        nPlucks = int(rng.choice([2, 3, 4], p=[0.45, 0.35, 0.20])) if isChord else 1
        spread = float(rng.uniform(0.0, 0.040)) if isChord else 0.0
        usedPitches: set[int] = set()
        for k in range(nPlucks):
            smp = pizzSamples[int(rng.integers(0, len(pizzSamples)))]
            if smp.midiPitch in usedPitches:
                continue
            usedPitches.add(smp.midiPitch)
            onset = cursor + k * spread
            aud = cache.getActiveSampleSlice(smp)
            dur = float(rng.uniform(0.12, 0.45))
            endSec = _mixSampleIntoBuffer(buf, aud, onset, dur, float(rng.uniform(0.50, 0.95)), isPizz=True)
            if endSec - onset >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(onsetSec=onset, offsetSec=endSec, midiPitch=smp.midiPitch))
        cursor += float(rng.uniform(0.14, 0.52))

    if augment and rng.random() < 0.25:
        shiftSt = int(rng.choice([-1, -2]))
        buf, notes = _applyResamplePitchShift(
            buf, notes, SAMPLE_RATE_16K, float(shiftSt), shiftLabelsBySemitones=shiftSt, minValidPitch=35, maxValidPitch=91
        )
    return _cropAugmentedParentToSegment(buf, notes, rng, forceHallRir=True, augment=augment)


def _composeHighRegisterDetacheOrSwellClip(
    arcoSamples: list[IsolatedSampleEntry],
    cache: CelloAudioCache,
    rng: np.random.Generator,
    *,
    augment: bool,
) -> tuple[np.ndarray, list[CelloNote], float]:
    """Cover high thumb-position/harmonics (`G4..G6=67..91`), crisp détaché/staccato, and sustained bow-swells."""
    parentSec = 4.6
    buf = np.zeros(int(round(parentSec * SAMPLE_RATE_16K)), dtype=np.float32)
    notes: list[CelloNote] = []
    mode = str(rng.choice(["high_harmonics", "rapid_detache", "sustained_swell"], p=[0.36, 0.36, 0.28]))

    if mode == "high_harmonics":
        highPool = [s for s in arcoSamples if s.midiPitch >= 67] or arcoSamples
        cursor = float(rng.uniform(0.10, 0.50))
        while cursor < parentSec - 0.40:
            smp = highPool[int(rng.integers(0, len(highPool)))]
            aud = cache.getActiveSampleSlice(smp)
            pitch = smp.midiPitch
            if pitch >= 74 and rng.random() < 0.45:
                upSt = int(rng.integers(1, min(8, 92 - pitch)))
                if upSt > 0:
                    ratio = 2.0 ** (float(upSt) / 12.0)
                    aud = soxr.resample(aud, float(SAMPLE_RATE_16K) * ratio, float(SAMPLE_RATE_16K), quality="HQ").astype(np.float32)
                    pitch += upSt
            if rng.random() < 0.35:
                aud = _applyBiquadShelf(aud, SAMPLE_RATE_16K, 2400.0, -7.5, highShelf=True)
            dur = float(rng.uniform(0.22, 0.95))
            endSec = _mixSampleIntoBuffer(buf, aud, cursor, dur, float(rng.uniform(0.45, 0.90)), isPizz=False)
            if endSec - cursor >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(onsetSec=cursor, offsetSec=endSec, midiPitch=pitch))
            cursor += float(rng.uniform(0.24, 0.72))
    elif mode == "rapid_detache":
        cursor = float(rng.uniform(0.15, 0.55))
        baseSmp = arcoSamples[int(rng.integers(0, len(arcoSamples)))]
        ioi = float(rng.uniform(0.085, 0.165))
        isTremoloSamePitch = bool(rng.random() < 0.50)
        nHits = int(rng.integers(8, 22))
        for _ in range(nHits):
            if cursor >= parentSec - 0.25:
                break
            smp = baseSmp if isTremoloSamePitch else arcoSamples[int(rng.integers(0, len(arcoSamples)))]
            aud = cache.getActiveSampleSlice(smp)
            dur = min(ioi * float(rng.uniform(0.55, 0.88)), max(MIN_CELLO_NOTE_DUR_SEC, ioi - 0.015))
            endSec = _mixSampleIntoBuffer(buf, aud, cursor, dur, float(rng.uniform(0.48, 0.92)), isPizz=False)
            if endSec - cursor >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(onsetSec=cursor, offsetSec=endSec, midiPitch=smp.midiPitch))
            cursor += ioi
    else:
        cursor = float(rng.uniform(0.10, 0.45))
        while cursor < parentSec - 0.85:
            smp = arcoSamples[int(rng.integers(0, len(arcoSamples)))]
            aud = cache.getActiveSampleSlice(smp)
            dur = float(rng.uniform(1.05, 2.35))
            endSec = _mixSampleIntoBuffer(
                buf, aud, cursor, dur, float(rng.uniform(0.55, 0.92)), isPizz=False, bowSwellDip=True
            )
            if endSec - cursor >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(onsetSec=cursor, offsetSec=endSec, midiPitch=smp.midiPitch))
            cursor = endSec + float(rng.uniform(0.02, 0.18))

    return _cropAugmentedParentToSegment(buf, notes, rng, forceHallRir=True, augment=augment)


def _sampleRegimeExample(
    regime: str,
    corpus: CelloCorpusSplit,
    cache: CelloAudioCache,
    rng: np.random.Generator,
    *,
    augment: bool,
) -> tuple[np.ndarray, list[CelloNote], float]:
    if regime == "arco_real_musicnet":
        pool = corpus.musicnet or corpus.urmp
        tr = pool[int(rng.integers(0, len(pool)))]
        pAud, pNotes = _extractParentClipFromTrack(tr, cache, rng, parentSec=6.0)
        return _cropAugmentedParentToSegment(pAud, pNotes, rng, forceHallRir=tr.isDry, augment=augment)

    if regime == "arco_dry_urmp":
        pool = corpus.urmp or corpus.musicnet
        tr = pool[int(rng.integers(0, len(pool)))]
        pAud, pNotes = _extractParentClipFromTrack(tr, cache, rng, parentSec=6.0)
        return _cropAugmentedParentToSegment(pAud, pNotes, rng, forceHallRir=True, augment=augment)

    if regime == "scordatura_low_b1":
        useRealTrack = bool(corpus.musicnet or corpus.urmp) and (not corpus.arcoSamples or rng.random() < 0.60)
        shiftSt = int(rng.choice([-1, -2]))
        if useRealTrack:
            pool = [*corpus.musicnet, *corpus.urmp]
            tr = pool[int(rng.integers(0, len(pool)))]
            pAud, pNotes = _extractParentClipFromTrack(tr, cache, rng, parentSec=6.2, preferLowNotes=True)
            pAud, pNotes = _applyResamplePitchShift(
                pAud, pNotes, SAMPLE_RATE_16K, float(shiftSt), shiftLabelsBySemitones=shiftSt, minValidPitch=35, maxValidPitch=91
            )
            return _cropAugmentedParentToSegment(pAud, pNotes, rng, forceHallRir=True, augment=augment)
        lowPool = [s for s in corpus.arcoSamples if s.midiPitch <= 48] or corpus.arcoSamples
        parentSec = 4.6
        buf = np.zeros(int(round(parentSec * SAMPLE_RATE_16K)), dtype=np.float32)
        notes: list[CelloNote] = []
        cursor = float(rng.uniform(0.10, 0.45))
        while cursor < parentSec - 0.50:
            smp = lowPool[int(rng.integers(0, len(lowPool)))]
            aud = cache.getActiveSampleSlice(smp)
            dur = float(rng.uniform(0.45, 1.35))
            endSec = _mixSampleIntoBuffer(buf, aud, cursor, dur, float(rng.uniform(0.55, 0.92)), isPizz=False)
            if endSec - cursor >= MIN_CELLO_NOTE_DUR_SEC:
                notes.append(CelloNote(onsetSec=cursor, offsetSec=endSec, midiPitch=smp.midiPitch))
            cursor += float(rng.uniform(0.40, 0.95))
        buf, notes = _applyResamplePitchShift(
            buf, notes, SAMPLE_RATE_16K, float(shiftSt), shiftLabelsBySemitones=shiftSt, minValidPitch=35, maxValidPitch=91
        )
        return _cropAugmentedParentToSegment(buf, notes, rng, forceHallRir=True, augment=augment)

    if regime == "multistop_rolled_chords":
        return _composeMultistopRolledClip(corpus.arcoSamples, cache, rng, augment=augment)

    if regime == "pizzicato_solo_and_chords":
        return _composePizzicatoClip(corpus.pizzSamples, corpus.arcoSamples, cache, rng, augment=augment)

    if regime == "high_register_detache_staccato":
        return _composeHighRegisterDetacheOrSwellClip(corpus.arcoSamples, cache, rng, augment=augment)

    raise ValueError(f"Unknown cello training regime: {regime!r}")


def _resolveAvailableRegimeWeights(corpus: CelloCorpusSplit, requested: dict[str, float]) -> tuple[list[str], np.ndarray]:
    avail: list[str] = []
    weights: list[float] = []
    for reg, w in requested.items():
        if w <= 0.0:
            continue
        if reg == "arco_real_musicnet" and not (corpus.musicnet or corpus.urmp):
            continue
        if reg == "arco_dry_urmp" and not (corpus.urmp or corpus.musicnet):
            continue
        if reg == "scordatura_low_b1" and not (corpus.musicnet or corpus.urmp or corpus.arcoSamples):
            continue
        if reg == "multistop_rolled_chords" and not corpus.arcoSamples:
            continue
        if reg == "pizzicato_solo_and_chords" and not corpus.pizzSamples:
            continue
        if reg == "high_register_detache_staccato" and not corpus.arcoSamples:
            continue
        avail.append(reg)
        weights.append(float(w))
    if not avail:
        raise ValueError("No eligible cello training regimes available for the provided corpus")
    probs = np.asarray(weights, dtype=np.float64)
    probs /= float(np.sum(probs))
    return avail, probs


def sampleCelloBatch(
    corpus: CelloCorpusSplit,
    cache: CelloAudioCache,
    layout: CodecTokenLayout,
    batchSize: int,
    rng: np.random.Generator,
    *,
    regimeWeights: dict[str, float],
    activeChannels: tuple[int, ...] = SOLO_CELLO_TRAIN_CHANNELS,
    maxTokenLen: int = 256,
    augment: bool = True,
    forcedRegime: str | None = None,
) -> tuple[torch.FloatTensor, torch.LongTensor]:
    """Sample a multi-technique solo cello batch `(xBatch [B,1,32767], targetTokens [B,C_act,L])`."""
    regNames, regProbs = _resolveAvailableRegimeWeights(corpus, regimeWeights)
    xList: list[np.ndarray] = []
    yList: list[np.ndarray] = []
    for _ in range(int(batchSize)):
        regime = forcedRegime if forcedRegime is not None else str(rng.choice(regNames, p=regProbs))
        segAud, parentNotes, cropStart = _sampleRegimeExample(regime, corpus, cache, rng, augment=augment)
        toks = encodeSoloCelloSegmentTokens(
            parentNotes,
            cropStart,
            SEGMENT_DUR_SEC,
            layout,
            activeChannels=activeChannels,
            primaryChannelId=SOLO_CELLO_CHANNEL,
            maxTokenLen=maxTokenLen,
        )
        xList.append(segAud[np.newaxis, :])
        yList.append(toks)
    xTensor = torch.from_numpy(np.stack(xList, axis=0)).float()
    yTensor = torch.from_numpy(np.stack(yList, axis=0)).long()
    return xTensor, yTensor


def resolveEffectiveBf16(
    requested: bool,
    deviceStr: str,
    allowCpuBf16: bool = False,
    bf16Supported: bool | None = None,
) -> bool:
    if not requested:
        return False
    if str(deviceStr).startswith("cuda"):
        if bf16Supported is not None:
            return bool(bf16Supported)
        return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    return bool(allowCpuBf16)


def _computeStepLr(step: int, totalSteps: int, warmupSteps: int, baseLr: float, minLrRatio: float = 0.05) -> float:
    if step <= warmupSteps:
        return baseLr * float(step) / float(max(1, warmupSteps))
    prog = float(step - warmupSteps) / float(max(1, totalSteps - warmupSteps))
    prog = min(1.0, max(0.0, prog))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return baseLr * (minLrRatio + (1.0 - minLrRatio) * cosine)


def _atomicSaveSafetensors(stateDict: dict[str, torch.Tensor], outPath: Path) -> None:
    outPath.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = outPath.with_name(f"{outPath.name}.tmp")
    save_file(stateDict, str(tmpPath))
    os.replace(str(tmpPath), str(outPath))


def _atomicSaveTorchCheckpoint(payload: dict[str, Any], ckptPath: Path) -> None:
    ckptPath.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = ckptPath.with_name(f"{ckptPath.name}.tmp")
    torch.save(payload, str(tmpPath))
    os.replace(str(tmpPath), str(ckptPath))


def _atomicSaveJson(payload: dict[str, Any], outPath: Path) -> None:
    outPath.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = outPath.with_name(f"{outPath.name}.tmp")
    tmpPath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(str(tmpPath), str(outPath))


def _checkQuotaOrStop(
    tStart: float, maxWallSec: float, stopFile: str, maxUnits: float, burnRate: float,
) -> str | None:
    if _STOP_REQUESTED:
        return "signal"
    if stopFile and Path(stopFile).exists():
        return "stop_file"
    elapsed = time.perf_counter() - tStart
    if maxWallSec > 0.0 and elapsed >= maxWallSec:
        return "max_wall_minutes"
    usedUnits = (elapsed / 3600.0) * max(0.0, burnRate)
    if maxUnits > 0.0 and usedUnits >= maxUnits:
        return "max_compute_units"
    return None


def _updateQuotaLedger(
    ledgerPath: str, runId: str, elapsedSec: float, burnRatePerHour: float, status: str, metrics: dict[str, Any],
) -> None:
    if not ledgerPath:
        return
    p = Path(ledgerPath)
    p.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"runs": [], "total_units": 0.0}
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
    usedUnits = round((elapsedSec / 3600.0) * max(0.0, float(burnRatePerHour)), 4)
    runs = list(data.get("runs", []))
    runs.append({"run_id": runId, "elapsed_sec": round(elapsedSec, 2), "units_used": usedUnits, "status": status, "metrics": metrics})
    data["runs"] = runs
    data["total_units"] = round(sum(float(r.get("units_used", 0.0)) for r in runs), 4)
    _atomicSaveJson(data, p)


def _unassignColabRuntime() -> None:
    if importlib.util.find_spec("google.colab.runtime") is not None:
        mod = importlib.import_module("google.colab.runtime")
        unassignFn = getattr(mod, "unassign", None)
        if callable(unassignFn):
            unassignFn()


def _snapshotPreEncoderBnStats(model: torch.nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    preEnc = getattr(model, "pre_encoder", None)
    if preEnc is None:
        return stats
    for name, mod in preEnc.named_modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            stats[name] = (mod.running_mean.detach().cpu().clone(), mod.running_var.detach().cpu().clone())
    return stats


def runCpuPreflightSmokeTest(
    checkpointPath: Path,
    outAdapterPath: Path,
    *,
    loraRank: int = 8,
    loraAlpha: float = 16.0,
    useBf16: bool = False,
) -> dict[str, Any]:
    """$0 CPU preflight verifying zero-init parity, BN freeze, grad isolation, save/reload merge parity & FSM decode."""
    ckpt = Path(checkpointPath)
    if not ckpt.is_file():
        raise FileNotFoundError(f"YourMT3+ checkpoint missing for preflight: {ckpt}")
    taskName = resolveYourmt3TaskName(ckpt)
    model = load_model_for_inference(ckpt, device="cpu", task_name=taskName)
    layout = CodecTokenLayout.fromTaskManager(model.task_manager)

    tArr = np.arange(SEGMENT_FRAMES, dtype=np.float32) / float(SAMPLE_RATE_16K)
    synthWave = (
        0.25 * np.sin(2.0 * math.pi * 61.74 * tArr)
        + 0.20 * np.sin(2.0 * math.pi * 123.47 * tArr)
        + 0.15 * np.sin(2.0 * math.pi * 185.00 * tArr)
        + 0.15 * np.sin(2.0 * math.pi * 293.66 * tArr)
    ).astype(np.float32)
    synthNotes = [
        CelloNote(onsetSec=0.0, offsetSec=3.5, midiPitch=50),
        CelloNote(onsetSec=0.60, offsetSec=1.80, midiPitch=35),
        CelloNote(onsetSec=0.66, offsetSec=1.85, midiPitch=42),
    ]
    tokArr = encodeSoloCelloSegmentTokens(
        synthNotes,
        segStartSec=0.50,
        segDurSec=SEGMENT_DUR_SEC,
        layout=layout,
        activeChannels=SOLO_CELLO_TRAIN_CHANNELS,
        primaryChannelId=SOLO_CELLO_CHANNEL,
        maxTokenLen=int(model.max_total_token_length),
    )
    primPos = SOLO_CELLO_TRAIN_CHANNELS.index(SOLO_CELLO_CHANNEL)
    decEvents, decTies, _, decErr = model.task_manager.detokenize(tokArr[primPos].tolist(), start_time=0.50)
    if sum(int(v) for v in decErr.values()) != 0:
        raise RuntimeError(f"Segment tokenizer round-trip produced decoding errors: {dict(decErr)}")
    if not any(int(t.pitch) == 50 and int(t.program) == SOLO_CELLO_GM_PROGRAM for t in decTies):
        raise RuntimeError("Segment tokenizer failed to preserve full-window spanning tie note (MIDI 50)")

    xBatch = torch.from_numpy(synthWave[np.newaxis, np.newaxis, :]).float()
    yBatch = torch.from_numpy(tokArr[np.newaxis, :, :]).long()

    with torch.no_grad():
        baseLogits, _ = forwardYourmt3ChannelSlicedLogits(model, xBatch, yBatch, SOLO_CELLO_TRAIN_CHANNELS, useBf16=False)

    paramStats = attachYourmt3TrainableLora(model, loraRank=loraRank, loraAlpha=loraAlpha)
    setYourmt3AdapterTrainModes(model)
    if model.training or model.encoder.training or model.decoder.training:
        raise RuntimeError("Base YourMT3+ modules must remain in eval() to disable @torch.compile and freeze BN")

    bnBefore = _snapshotPreEncoderBnStats(model)
    with torch.no_grad():
        zeroInitLogits, _ = forwardYourmt3ChannelSlicedLogits(model, xBatch, yBatch, SOLO_CELLO_TRAIN_CHANNELS, useBf16=False)
    zeroInitMaxDiff = float((baseLogits.float() - zeroInitLogits.float()).abs().max().item())
    if zeroInitMaxDiff > 1e-5:
        raise RuntimeError(f"Zero-init LoRA parity failed: maxDiff={zeroInitMaxDiff}")

    trainParams = [p for p in model.parameters() if p.requires_grad]
    frozenParams = [p for p in model.parameters() if not p.requires_grad]
    opt = torch.optim.AdamW(trainParams, lr=1e-3, weight_decay=0.0)
    losses: list[float] = []
    gradALayers = 0
    gradBLayers = 0
    for stepIdx in range(2):
        setYourmt3AdapterTrainModes(model)
        opt.zero_grad(set_to_none=True)
        loss, _ = computeYourmt3ChannelSlicedLoss(
            model, xBatch, yBatch, SOLO_CELLO_TRAIN_CHANNELS, primaryChannelId=SOLO_CELLO_CHANNEL, useBf16=useBf16
        )
        lossVal = float(loss.detach().item())
        if not math.isfinite(lossVal):
            raise RuntimeError(f"Non-finite smoke-test loss at step {stepIdx + 1}: {lossVal!r}")
        loss.backward()
        if any(p.grad is not None for p in frozenParams):
            raise RuntimeError("Frozen base parameter unexpectedly received gradient")
        if stepIdx == 1:
            for mod in model.modules():
                if isinstance(mod, LoraLinear):
                    if mod.lora_A.grad is not None and bool(torch.isfinite(mod.lora_A.grad).all().item()) and float(mod.lora_A.grad.abs().sum().item()) > 0.0:
                        gradALayers += 1
                    if mod.lora_B.grad is not None and bool(torch.isfinite(mod.lora_B.grad).all().item()) and float(mod.lora_B.grad.abs().sum().item()) > 0.0:
                        gradBLayers += 1
        opt.step()
        losses.append(lossVal)

    bnAfter = _snapshotPreEncoderBnStats(model)
    maxBnDrift = 0.0
    for bnName, (m0, v0) in bnBefore.items():
        m1, v1 = bnAfter[bnName]
        maxBnDrift = max(maxBnDrift, float((m0 - m1).abs().max().item()), float((v0 - v1).abs().max().item()))
    if maxBnDrift > 0.0:
        raise RuntimeError(f"pre_encoder BatchNorm2d running stats mutated during LoRA training: maxDrift={maxBnDrift}")

    stateDict = extractYourmt3AdapterStateDict(model)
    _atomicSaveSafetensors(stateDict, outAdapterPath)
    model.eval()
    with torch.no_grad():
        trainLogitsAfter, _ = forwardYourmt3ChannelSlicedLogits(model, xBatch, yBatch, SOLO_CELLO_TRAIN_CHANNELS, useBf16=False)

    reloaded = load_model_for_inference(ckpt, device="cpu", task_name=taskName, adapter_path=outAdapterPath)
    with torch.no_grad():
        mergedLogitsAfter, _ = forwardYourmt3ChannelSlicedLogits(reloaded, xBatch, yBatch, SOLO_CELLO_TRAIN_CHANNELS, useBf16=False)
    mergeMaxDiff = float((trainLogitsAfter.float() - mergedLogitsAfter.float()).abs().max().item())
    if mergeMaxDiff > 1e-4:
        raise RuntimeError(f"Train-vs-merged LoRA logit parity failed: maxDiff={mergeMaxDiff}")

    runner = YourMT3NativeRunner(model=reloaded, device="cpu", batchSize=1, adapterPath=outAdapterPath)
    soloCelloPreset = loadPreset("solo_cello")
    decodeRes = transcribeYourmt3WithCache(
        runner=runner,
        audio16k=synthWave,
        sr=SAMPLE_RATE_16K,
        preset=soloCelloPreset,
        useFsm=True,
        soloOverlapStride=False,
    )
    if decodeRes.activeChannels != [SOLO_CELLO_CHANNEL]:
        raise RuntimeError(f"Expected adapted solo_cello activeChannels=[5], got {decodeRes.activeChannels}")

    return {
        "status": "ok",
        "taskName": taskName,
        "paramStats": paramStats,
        "adapterKeyCount": len(stateDict),
        "adapterBytes": int(outAdapterPath.stat().st_size),
        "zeroInitMaxDiff": zeroInitMaxDiff,
        "mergeMaxDiff": mergeMaxDiff,
        "maxBnDrift": maxBnDrift,
        "gradALayers": gradALayers,
        "gradBLayers": gradBLayers,
        "losses": [round(v, 5) for v in losses],
        "decodedActiveChannels": decodeRes.activeChannels,
        "decodedNotesCount": len(decodeRes.notes),
    }


def _evaluateBalancedValidation(
    model: Any,
    valBatchesByRegime: dict[str, list[tuple[torch.FloatTensor, torch.LongTensor]]],
    device: str,
    useBf16: bool,
    distractorWeight: float,
    tieOffWeight: float,
) -> tuple[float, dict[str, float]]:
    model.eval()
    perRegimeLoss: dict[str, float] = {}
    with torch.no_grad():
        for regName, batches in valBatchesByRegime.items():
            vals: list[float] = []
            for xB, yB in batches:
                loss, _ = computeYourmt3ChannelSlicedLoss(
                    model,
                    xB.to(device),
                    yB.to(device),
                    SOLO_CELLO_TRAIN_CHANNELS,
                    primaryChannelId=SOLO_CELLO_CHANNEL,
                    useBf16=useBf16,
                    distractorWeight=distractorWeight,
                    tieOffWeight=tieOffWeight,
                )
                v = float(loss.detach().item())
                if not math.isfinite(v):
                    raise RuntimeError(f"Non-finite validation loss in regime '{regName}': {v!r}")
                vals.append(v)
            if vals:
                perRegimeLoss[regName] = float(np.mean(vals))
    composite = float(np.mean(list(perRegimeLoss.values()))) if perRegimeLoss else float("inf")
    return composite, perRegimeLoss


def runFullTraining(args: argparse.Namespace) -> dict[str, Any]:
    global _STOP_REQUESTED
    _STOP_REQUESTED = False
    signal.signal(signal.SIGTERM, _handleStopSignal)
    signal.signal(signal.SIGINT, _handleStopSignal)
    tStart = time.perf_counter()

    maxUnits = float(args.max_compute_units)
    burnRate = float(args.unit_burn_rate)
    if float(args.max_wall_minutes) > 0.0:
        maxWallSec = float(args.max_wall_minutes) * 60.0
    elif maxUnits > 0.0:
        maxWallSec = (maxUnits / max(1e-4, burnRate)) * 3600.0
    else:
        maxWallSec = 0.0

    status = "ok"
    report: dict[str, Any] = {}
    try:
        dataDir = Path(args.data_dir)
        fullCorpus = loadCelloCorpus(dataDir)
        trainCorpus, valCorpus = splitTrainAndValCorpus(fullCorpus)
        regimeWeights = dict(DEFAULT_REGIME_WEIGHTS)
        if args.regime_weights:
            parsedWeights = json.loads(str(args.regime_weights))
            if not isinstance(parsedWeights, dict) or not parsedWeights:
                raise ValueError("--regime-weights must be a non-empty JSON object")
            unknown = sorted(set(parsedWeights.keys()) - set(_ALL_REGIMES))
            if unknown:
                raise ValueError(f"Unknown regime keys in --regime-weights: {unknown}")
            regimeWeights = {k: float(parsedWeights.get(k, 0.0)) for k in _ALL_REGIMES}

        ckptPath = Path(args.checkpoint)
        taskName = resolveYourmt3TaskName(ckptPath)
        baseCkptSha = computeFileSha256(ckptPath)
        device = str(args.device)
        model = load_model_for_inference(ckptPath, device=device, task_name=taskName)
        paramStats = attachYourmt3TrainableLora(model, loraRank=int(args.lora_rank), loraAlpha=float(args.lora_alpha))
        setYourmt3AdapterTrainModes(model)

        trainParams = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainParams, lr=float(args.lr), weight_decay=float(args.weight_decay))
        useBf16 = resolveEffectiveBf16(bool(args.bf16), device, allowCpuBf16=bool(args.allow_cpu_bf16))
        layout = CodecTokenLayout.fromTaskManager(model.task_manager)
        cache = CelloAudioCache()
        rng = np.random.default_rng(int(args.seed))
        valRng = np.random.default_rng(int(args.seed) + 777)

        valBatchesByRegime: dict[str, list[tuple[torch.FloatTensor, torch.LongTensor]]] = {}
        valRegNames, _ = _resolveAvailableRegimeWeights(valCorpus, regimeWeights)
        valBatchSize = max(1, min(int(args.batch_size), 8))
        for regName in valRegNames:
            valBatchesByRegime[regName] = [
                sampleCelloBatch(
                    valCorpus,
                    cache,
                    layout,
                    valBatchSize,
                    valRng,
                    regimeWeights=regimeWeights,
                    maxTokenLen=int(model.max_total_token_length),
                    augment=(regName != "arco_real_musicnet"),
                    forcedRegime=regName,
                )
                for _ in range(int(args.val_batches_per_regime))
            ]

        outPath = Path(args.output)
        outPath.parent.mkdir(parents=True, exist_ok=True)
        bestPath = outPath.with_suffix(".best.safetensors")
        resumeCkpt = str(args.resume_checkpoint or "")
        startStep = 1
        bestValLoss = float("inf")
        bestPerRegime: dict[str, float] = {}
        bestSaved = False
        if resumeCkpt and Path(resumeCkpt).is_file():
            ckptState = torch.load(resumeCkpt, map_location=device, weights_only=True)
            restoreYourmt3AdapterStateDict(model, ckptState["adapter"])
            opt.load_state_dict(ckptState["opt"])
            startStep = int(ckptState.get("step", 0)) + 1
            bestValLoss = float(ckptState.get("bestValLoss", float("inf")))
            bestSaved = bestPath.is_file()

        gradAccum = max(1, int(args.grad_accum))
        warmupSteps = max(1, int(args.warmup_steps))
        valEvery = max(1, int(args.val_every))
        saveEvery = max(1, int(args.save_every))
        maxTotalNan = max(20, int(0.05 * int(args.steps)))
        skippedNan = 0
        consecNan = 0
        lastCompletedStep = startStep - 1
        history: list[float] = []

        for step in range(startStep, int(args.steps) + 1):
            reason = _checkQuotaOrStop(tStart, maxWallSec, str(args.stop_file or ""), maxUnits, burnRate)
            if reason is not None:
                status = f"early_stop:{reason}"
                print(f"[YMT3-CELLO-QUOTA] Early stop ({reason}) at step {step}/{args.steps}", flush=True)
                if resumeCkpt and lastCompletedStep >= startStep and (lastCompletedStep % saveEvery != 0):
                    _atomicSaveTorchCheckpoint(
                        {
                            "step": lastCompletedStep,
                            "adapter": extractYourmt3AdapterStateDict(model),
                            "opt": opt.state_dict(),
                            "bestValLoss": bestValLoss,
                        },
                        Path(resumeCkpt),
                    )
                break

            stepLr = _computeStepLr(step, int(args.steps), warmupSteps, float(args.lr))
            for pg in opt.param_groups:
                pg["lr"] = stepLr

            setYourmt3AdapterTrainModes(model)
            opt.zero_grad(set_to_none=True)
            accumLossVal = 0.0
            accumPrimAcc = 0.0
            badStep = False
            for _ in range(gradAccum):
                xBatch, yBatch = sampleCelloBatch(
                    trainCorpus,
                    cache,
                    layout,
                    int(args.batch_size),
                    rng,
                    regimeWeights=regimeWeights,
                    maxTokenLen=int(model.max_total_token_length),
                    augment=True,
                )
                loss, stepMetrics = computeYourmt3ChannelSlicedLoss(
                    model,
                    xBatch.to(device),
                    yBatch.to(device),
                    SOLO_CELLO_TRAIN_CHANNELS,
                    primaryChannelId=SOLO_CELLO_CHANNEL,
                    useBf16=useBf16,
                    distractorWeight=float(args.distractor_weight),
                    tieOffWeight=float(args.tie_off_weight),
                )
                if not bool(torch.isfinite(loss)):
                    badStep = True
                    break
                (loss / float(gradAccum)).backward()
                accumLossVal += stepMetrics["loss"] / float(gradAccum)
                accumPrimAcc += stepMetrics["primaryAcc"] / float(gradAccum)

            if badStep:
                opt.zero_grad(set_to_none=True)
                skippedNan += 1
                consecNan += 1
                if consecNan > 10 or skippedNan > maxTotalNan:
                    raise RuntimeError(f"Aborted YourMT3+ Cello training on runaway NaN loss (consec={consecNan}, total={skippedNan})")
                continue

            totalNorm = torch.nn.utils.clip_grad_norm_(trainParams, float(args.grad_clip))
            if not bool(torch.isfinite(totalNorm)):
                opt.zero_grad(set_to_none=True)
                skippedNan += 1
                consecNan += 1
                if consecNan > 10 or skippedNan > maxTotalNan:
                    raise RuntimeError(f"Aborted YourMT3+ Cello training on runaway NaN grad (consec={consecNan}, total={skippedNan})")
                continue

            opt.step()
            lastCompletedStep = step
            consecNan = 0
            history.append(accumLossVal)
            if step == 1 or step % max(1, int(args.log_every)) == 0 or step == int(args.steps):
                print(
                    f"[YMT3-CELLO] step={step}/{args.steps} lr={stepLr:.2e} "
                    f"loss={accumLossVal:.4f} primAcc={accumPrimAcc:.3f} nanSkip={skippedNan}",
                    flush=True,
                )

            if valBatchesByRegime and (step % valEvery == 0 or step == int(args.steps)):
                vComp, vPerReg = _evaluateBalancedValidation(
                    model,
                    valBatchesByRegime,
                    device,
                    useBf16,
                    float(args.distractor_weight),
                    float(args.tie_off_weight),
                )
                regStr = " ".join(f"{k}={v:.3f}" for k, v in sorted(vPerReg.items()))
                print(f"[YMT3-CELLO-VAL] step={step}/{args.steps} comp={vComp:.4f} ({regStr})", flush=True)
                if vComp < bestValLoss:
                    bestValLoss = vComp
                    bestPerRegime = dict(vPerReg)
                    _atomicSaveSafetensors(extractYourmt3AdapterStateDict(model), bestPath)
                    bestSaved = True

            if step % saveEvery == 0:
                _atomicSaveSafetensors(extractYourmt3AdapterStateDict(model), outPath)
                if resumeCkpt:
                    _atomicSaveTorchCheckpoint(
                        {
                            "step": step,
                            "adapter": extractYourmt3AdapterStateDict(model),
                            "opt": opt.state_dict(),
                            "bestValLoss": bestValLoss,
                        },
                        Path(resumeCkpt),
                    )

        if bestSaved and bestPath.is_file():
            bestPayload = load_file(str(bestPath), device="cpu")
            restoreYourmt3AdapterStateDict(model, bestPayload)
        finalState = extractYourmt3AdapterStateDict(model)
        _atomicSaveSafetensors(finalState, outPath)
        metaPath = outPath.with_suffix(".meta.json")
        metaPayload = {
            "preset_scope": "solo_cello",
            "base_ckpt_sha256": baseCkptSha,
            "base_ckpt_name": ckptPath.name,
            "task_name": taskName,
            "lora_rank": int(args.lora_rank),
            "lora_alpha": float(args.lora_alpha),
            "target_layers": paramStats["targetLayers"],
            "trainable_params": paramStats["trainableParams"],
            "steps_completed": lastCompletedStep,
            "regime_weights": regimeWeights,
            "best_val_loss": bestValLoss,
            "best_val_per_regime": bestPerRegime,
            "status": status,
        }
        _atomicSaveJson(metaPayload, metaPath)
        report = {
            "status": status,
            "stepsCompleted": lastCompletedStep,
            "paramStats": paramStats,
            "finalLoss": history[-1] if history else float("nan"),
            "bestValLoss": bestValLoss,
            "bestValPerRegime": bestPerRegime,
            "skippedNanSteps": skippedNan,
            "output": str(outPath),
            "meta": str(metaPath),
        }
        return report
    finally:
        elapsed = time.perf_counter() - tStart
        if args.quota_ledger:
            try:
                _updateQuotaLedger(
                    str(args.quota_ledger),
                    f"ymt3_cello_{int(time.time())}",
                    elapsed,
                    burnRate,
                    status,
                    {"bestValLoss": report.get("bestValLoss"), "stepsCompleted": report.get("stepsCompleted")},
                )
            except OSError as exc:
                print(f"[YMT3-CELLO-QUOTA] Quota ledger write skipped ({exc})", flush=True)
        if not bool(args.no_unassign):
            _unassignColabRuntime()


def buildArgParser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train, bundle, or CPU-preflight YourMT3+ Solo Cello Pure-LoRA adapter.")
    p.add_argument("--smoke-test", action="store_true", help="Run $0 CPU 2-step preflight against real YourMT3+ checkpoint.")
    p.add_argument("--build-colab-bundle", action="store_true", help="Build compact 16 kHz FLAC + manifest bundle for Colab.")
    p.add_argument("--dataset-root", type=str, default=r"D:\SaveMyMusicDatasets\solo_cello_train")
    p.add_argument("--bundle-dir", type=str, default=r"D:\SaveMyMusicDatasets\cello_colab_bundle")
    p.add_argument("--data-dir", type=str, default="", help="Path to Colab bundle dir or raw solo_cello_train dir.")
    p.add_argument("--checkpoint", type=str, default=str(ROOT / DEFAULT_YOURMT3_CKPT_REL))
    p.add_argument("--output", type=str, default="data/models/yourmt3/solo_cello_lora_v1.safetensors")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--val-every", type=int, default=400)
    p.add_argument("--val-batches-per-regime", type=int, default=2)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--distractor-weight", type=float, default=0.15)
    p.add_argument("--tie-off-weight", type=float, default=1.5)
    p.add_argument("--regime-weights", type=str, default="", help="Optional JSON override for 6 cello regime weights.")
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--allow-cpu-bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--max-compute-units", type=float, default=20.0)
    p.add_argument("--unit-burn-rate", type=float, default=2.0)
    p.add_argument("--quota-ledger", type=str, default=DEFAULT_QUOTA_LEDGER_PATH)
    p.add_argument("--max-wall-minutes", type=float, default=0.0)
    p.add_argument("--stop-file", type=str, default="")
    p.add_argument("--resume-checkpoint", type=str, default="")
    p.add_argument("--no-unassign", action="store_true")
    return p


def main() -> None:
    args = buildArgParser().parse_args()
    if args.build_colab_bundle:
        rep = buildColabBundle(Path(args.dataset_root), Path(args.bundle_dir))
        print(json.dumps(rep, indent=2))
        return
    if args.smoke_test:
        with tempfile.TemporaryDirectory() as tmp:
            outPath = Path(tmp) / "smoke_solo_cello_lora.safetensors"
            rep = runCpuPreflightSmokeTest(
                Path(args.checkpoint),
                outPath,
                loraRank=int(args.lora_rank),
                loraAlpha=float(args.lora_alpha),
                useBf16=bool(args.allow_cpu_bf16),
            )
        print(json.dumps(rep, indent=2))
        return
    if not str(args.data_dir).strip():
        raise ValueError("Provide --data-dir (or pass --smoke-test / --build-colab-bundle)")
    rep = runFullTraining(args)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
