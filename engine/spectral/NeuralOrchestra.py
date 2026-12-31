"""YourMT3+ MoE neural orchestra & solo cello transcription with family/tessitura routing."""
from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import librosa
import numpy as np
from pydantic import Field, model_validator

from engine.Config import DATA_DIR
from engine.coupled.YourMT3CacheBridge import buildYourmt3CacheKey, transcribeYourmt3WithCache
from engine.ingress.FFmpegLoader import prepareAudio16kForYourmt3, toMonoFiniteFloat32
from engine.Schema import CandidateNoteGraph, FrozenCamelModel, InstrumentSpec, InstrumentationPreset, NoteEvent, StructureMap
from engine.spectral.PianoHandSplitter import _velocityToInitialDynamic

if TYPE_CHECKING:
    from engine.coupled.StateTensor import StateTensor

_B80_PS2_REL = Path("mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2") / "model.ckpt"
_B36_NOPS_REL = Path("mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops") / "last.ckpt"

_TESSITURA_CENTERS: dict[str, float] = {
    "contrabass": 37.0,
    "cello": 49.0,
    "viola": 60.0,
    "violin": 74.0,
    "tuba": 38.0,
    "trombone": 50.0,
    "horn": 60.0,
    "trumpet": 71.0,
    "bassoon": 46.0,
    "clarinet": 62.0,
    "oboe": 69.0,
    "flute": 79.0,
    "timpani": 47.0,
}
_FAMILY_FALLBACK_ORDER: dict[str, int] = {
    "strings": 0,
    "woodwinds": 1,
    "brass": 2,
    "keyboard": 3,
    "percussion": 4,
}


def _resolveDefaultYourmt3Ckpt() -> Path:
    envPath = os.environ.get("SMM_YOURMT3_CKPT", "").strip()
    if envPath:
        return Path(envPath)
    return DATA_DIR / "models" / "yourmt3" / _B80_PS2_REL


DEFAULT_YOURMT3_CKPT = _resolveDefaultYourmt3Ckpt()
_YOURMT3_CACHE_LOCK = threading.Lock()
_CACHED_YOURMT3: Any | None = None
_CACHED_YOURMT3_KEY: tuple[str, str, str] | None = None


def resolveExistingYourmt3Ckpt(ckptPath: Path | None = None) -> Path | None:
    """Resolve the active YourMT3+ checkpoint across explicit path, env vars, and repo data dir."""
    if ckptPath is not None:
        explicit = Path(ckptPath)
        return explicit if explicit.is_file() else None
    envCkpt = os.environ.get("SMM_YOURMT3_CKPT", "").strip()
    if envCkpt:
        p = Path(envCkpt)
        return p if p.is_file() else None
    searchDirs: list[Path] = [DATA_DIR / "models" / "yourmt3"]
    envModelsDir = os.environ.get("SMM_YOURMT3_MODELS_DIR", "").strip()
    if envModelsDir:
        searchDirs.append(Path(envModelsDir))
    for relPath in (_B80_PS2_REL, _B36_NOPS_REL):
        for rootDir in searchDirs:
            candidate = rootDir / relPath
            if candidate.is_file():
                return candidate
    return None


def hasAvailableYourmt3Ckpt(ckptPath: Path | None = None) -> bool:
    return resolveExistingYourmt3Ckpt(ckptPath) is not None


def getCachedYourmt3Key() -> tuple[str, str, str] | None:
    return _CACHED_YOURMT3_KEY


class RawMT3Note(FrozenCamelModel):
    gmProgram: int = Field(ge=0, le=127)
    isDrum: bool
    midiPitch: int = Field(ge=0, le=127)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    velocity: int = Field(ge=1, le=127)
    channelId: int = -1
    tokenLogProb: float | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validateSpan(self) -> RawMT3Note:
        if self.offsetSec <= self.onsetSec:
            raise ValueError(f"RawMT3Note offsetSec ({self.offsetSec}) must exceed onsetSec ({self.onsetSec})")
        return self


def confidenceFromLogProb(tokenLogProb: float | None) -> float:
    if tokenLogProb is None or not math.isfinite(float(tokenLogProb)):
        return 0.5
    prob = math.exp(max(-20.0, min(0.0, float(tokenLogProb))))
    return round(float(np.clip(prob, 0.05, 0.999)), 4)


def _gmFixedFamily(gmProg: int) -> str | None:
    if gmProg == 47 or 8 <= gmProg <= 15 or 112 <= gmProg <= 119:
        return "percussion"
    if 16 <= gmProg <= 23:
        return "keyboard"
    if 52 <= gmProg <= 55 or 64 <= gmProg <= 79:
        return "woodwinds"
    if 56 <= gmProg <= 63:
        return "brass"
    if 24 <= gmProg <= 51:
        return "strings"
    return None


def _gmToTargetFamily(
    gmProg: int,
    hasPiano: bool = False,
    pianoFamily: str = "keyboard",
) -> str:
    if hasPiano and (0 <= gmProg <= 7 or 16 <= gmProg <= 23):
        return pianoFamily
    return _gmFixedFamily(gmProg) or "strings"


def _hasIntervalOverlap(spans: list[tuple[float, float]], onsetSec: float, offsetSec: float) -> bool:
    return any(onsetSec < off - 0.002 and offsetSec > on + 0.002 for on, off in spans)


def _countConcurrentSpans(spans: list[tuple[float, float]], onsetSec: float, offsetSec: float) -> int:
    return sum(1 for on, off in spans if onsetSec < off - 0.002 and offsetSec > on + 0.002)


def _matchExactGmSpecs(
    gmProgram: int,
    pitch: int,
    specById: dict[str, InstrumentSpec],
    gmExactMap: dict[int, list[InstrumentSpec]],
    usedPitchInst: dict[tuple[str, int], list[tuple[float, float]]] | None,
    onsetSec: float,
    offsetSec: float,
    fullIds: set[str] | None = None,
) -> InstrumentSpec | None:
    cands = gmExactMap.get(gmProgram)
    if not cands:
        return None
    blocked = fullIds or set()
    playable = [s for s in cands if s.id in specById and s.id not in blocked and s.midiMin <= pitch <= s.midiMax]
    if not playable:
        return None
    if len(playable) == 1:
        return playable[0]
    ids = {s.id for s in playable}
    if "piano_rh" in ids and "piano_lh" in ids:
        targetId = "piano_rh" if pitch >= 60 else "piano_lh"
        return sorted(playable, key=lambda s: 0 if s.id == targetId else 1)[0]
    if usedPitchInst is not None:
        activeIds = {
            iid
            for (iid, _), spans in usedPitchInst.items()
            if _hasIntervalOverlap(spans, onsetSec, offsetSec)
        }
        for s in playable:
            if s.id not in activeIds:
                return s
        for s in playable:
            if not _hasIntervalOverlap(usedPitchInst.get((s.id, pitch), []), onsetSec, offsetSec):
                return s
    return playable[0]


def _registerStratifiedChoice(
    midiPitch: int,
    specsLowToHigh: list[InstrumentSpec],
    usedPitchInst: dict[tuple[str, int], list[tuple[float, float]]],
    onsetSec: float = 0.0,
    offsetSec: float = 0.05,
    fullIds: set[str] | None = None,
) -> InstrumentSpec | None:
    blocked = fullIds or set()
    inRange = [s for s in specsLowToHigh if s.id not in blocked and s.midiMin <= midiPitch <= s.midiMax]
    if not inRange:
        return None
    busyPitch = {
        iid
        for (iid, usedPitch), spans in usedPitchInst.items()
        if usedPitch == midiPitch and _hasIntervalOverlap(spans, onsetSec, offsetSec)
    }
    usedIds = {
        iid
        for (iid, _), spans in usedPitchInst.items()
        if _hasIntervalOverlap(spans, onsetSec, offsetSec)
    }
    free = [s for s in inRange if s.id not in busyPitch] or inRange
    if len(free) == 1:
        return free[0]
    return min(
        free,
        key=lambda s: (
            abs(float(midiPitch) - _TESSITURA_CENTERS.get(s.id, 0.5 * (s.midiMin + s.midiMax)))
            + (5.5 if s.id in usedIds else 0.0)
        ),
    )


def _assignFamilyClusterToSpecs(
    cluster: list[RawMT3Note],
    familySpecs: list[InstrumentSpec],
    gmExactMap: dict[int, InstrumentSpec | list[InstrumentSpec]],
) -> list[tuple[RawMT3Note, InstrumentSpec]]:
    if not familySpecs:
        return []
    specsLowToHigh = sorted(familySpecs, key=lambda s: (s.midiMin + s.midiMax, s.midiMin))
    specById = {s.id: s for s in specsLowToHigh}
    out: list[tuple[RawMT3Note, InstrumentSpec]] = []
    usedPitchInst: dict[tuple[str, int], list[tuple[float, float]]] = {}
    activeByInst: dict[str, list[tuple[float, float]]] = {}
    singleCapped = len(specsLowToHigh) == 1 and specsLowToHigh[0].maxPolyphony is not None
    if singleCapped:
        ordered = sorted(
            cluster,
            key=lambda x: (
                -(x.confidence if x.confidence is not None else confidenceFromLogProb(x.tokenLogProb)),
                -(x.offsetSec - x.onsetSec),
                -x.velocity,
                -x.midiPitch,
                x.onsetSec,
            ),
        )
    else:
        ordered = sorted(
            cluster,
            key=lambda x: (
                -x.midiPitch,
                -(x.confidence if x.confidence is not None else confidenceFromLogProb(x.tokenLogProb)),
                -(x.offsetSec - x.onsetSec),
                -x.velocity,
                x.onsetSec,
            ),
        )
    for rn in ordered:
        fullIds = {
            s.id
            for s in specsLowToHigh
            if s.maxPolyphony is not None
            and _countConcurrentSpans(activeByInst.get(s.id, []), rn.onsetSec, rn.offsetSec) >= s.maxPolyphony
        }
        chosen = _matchExactGmSpecs(
            rn.gmProgram, rn.midiPitch, specById, gmExactMap, usedPitchInst, rn.onsetSec, rn.offsetSec, fullIds=fullIds
        )
        if chosen is None:
            chosen = _registerStratifiedChoice(
                rn.midiPitch, specsLowToHigh, usedPitchInst, rn.onsetSec, rn.offsetSec, fullIds=fullIds
            )
        if chosen is None:
            continue
        spans = usedPitchInst.setdefault((chosen.id, rn.midiPitch), [])
        if _hasIntervalOverlap(spans, rn.onsetSec, rn.offsetSec):
            continue
        spans.append((rn.onsetSec, rn.offsetSec))
        activeByInst.setdefault(chosen.id, []).append((rn.onsetSec, rn.offsetSec))
        out.append((rn, chosen))
    return out


def _bucketNotesByFamily(
    rawNotes: list[RawMT3Note],
    preset: InstrumentationPreset,
    byFamily: dict[str, list[InstrumentSpec]],
) -> dict[str, list[RawMT3Note]]:
    pianoInst = next((i for i in preset.instruments if i.family == "keyboard" or "piano" in i.id), None)
    hasPiano = pianoInst is not None
    pianoFamily = pianoInst.family if pianoInst is not None else "keyboard"
    fallbackFam = "strings" if "strings" in byFamily else preset.instruments[0].family
    famBuckets: dict[str, list[RawMT3Note]] = {}
    for rn in rawNotes:
        fam = _gmToTargetFamily(rn.gmProgram, hasPiano=hasPiano, pianoFamily=pianoFamily)
        target = fam if fam in byFamily else fallbackFam
        if target in byFamily and any(s.midiMin <= rn.midiPitch <= s.midiMax for s in byFamily[target]):
            playableFam = target
        else:
            playable = [
                f for f, specs in byFamily.items() if any(s.midiMin <= rn.midiPitch <= s.midiMax for s in specs)
            ]
            if not playable:
                continue
            playableFam = min(
                playable,
                key=lambda f: (0 if f == fallbackFam else 1, _FAMILY_FALLBACK_ORDER.get(f, 99), f),
            )
        famBuckets.setdefault(playableFam, []).append(rn)
    return famBuckets


def _clusterSimultaneousOnsets(fNotes: list[RawMT3Note]) -> list[list[RawMT3Note]]:
    if not fNotes:
        return []
    ordered = sorted(fNotes, key=lambda x: (x.onsetSec, x.midiPitch))
    clusters: list[list[RawMT3Note]] = [[ordered[0]]]
    t0 = ordered[0].onsetSec
    for rn in ordered[1:]:
        if rn.onsetSec - t0 <= 0.040:
            clusters[-1].append(rn)
        else:
            clusters.append([rn])
            t0 = rn.onsetSec
    return clusters


def _routeFamilyNotes(
    fNotes: list[RawMT3Note],
    fSpecs: list[InstrumentSpec],
    gmExactMap: dict[int, list[InstrumentSpec]],
) -> list[NoteEvent]:
    routed: list[NoteEvent] = []
    for cl in _clusterSimultaneousOnsets(fNotes):
        for rn, spec in _assignFamilyClusterToSpecs(cl, fSpecs, gmExactMap):
            offsetSec = max(rn.onsetSec + 0.025, rn.offsetSec)
            if rn.confidence is not None and math.isfinite(rn.confidence):
                conf = float(np.clip(rn.confidence, 0.05, 0.999))
            else:
                conf = confidenceFromLogProb(rn.tokenLogProb)
            routed.append(
                NoteEvent(
                    instrumentId=spec.id,
                    midiPitch=rn.midiPitch,
                    onsetSec=rn.onsetSec,
                    offsetSec=offsetSec,
                    velocity=rn.velocity,
                    rawDurationSec=round(offsetSec - rn.onsetSec, 4),
                    confidence=conf,
                    voice=1,
                    dynamic=_velocityToInitialDynamic(rn.velocity),
                    articulation="none",
                    source="neural_orchestra",
                )
            )
    return routed


def _dedupeOverlappingNotes(routed: list[NoteEvent]) -> list[NoteEvent]:
    if not routed:
        return []
    deduped: list[NoteEvent] = []
    for n in sorted(routed, key=lambda item: (item.instrumentId, item.midiPitch, item.onsetSec)):
        prev = deduped[-1] if deduped else None
        isSameOverlap = (
            prev is not None
            and prev.instrumentId == n.instrumentId
            and prev.midiPitch == n.midiPitch
            and abs(n.onsetSec - prev.onsetSec) <= 0.040
            and n.onsetSec < prev.offsetSec - 0.002
        )
        if isSameOverlap and prev is not None:
            newOff = max(prev.offsetSec, n.offsetSec)
            newVel = max(prev.velocity, n.velocity)
            deduped[-1] = prev.model_copy(
                update={
                    "offsetSec": newOff,
                    "rawDurationSec": round(newOff - prev.onsetSec, 4),
                    "velocity": newVel,
                    "rawVelocity": max(prev.rawVelocity or prev.velocity, n.rawVelocity or n.velocity),
                    "dynamic": _velocityToInitialDynamic(newVel),
                    "confidence": max(prev.confidence, n.confidence),
                }
            )
            continue
        deduped.append(n)
    return sorted(deduped, key=lambda item: (item.onsetSec, item.instrumentId, -item.midiPitch))


def mapYourmt3ToOrchestraPreset(rawNotes: list[RawMT3Note], preset: InstrumentationPreset) -> list[NoteEvent]:
    if not rawNotes or not preset.instruments:
        return []
    byFamily: dict[str, list[InstrumentSpec]] = {}
    gmExactMap: dict[int, list[InstrumentSpec]] = {}
    for inst in preset.instruments:
        byFamily.setdefault(inst.family, []).append(inst)
        gmExactMap.setdefault(max(0, inst.midiProgram - 1), []).append(inst)
    routed: list[NoteEvent] = []
    for fam, fNotes in _bucketNotesByFamily(rawNotes, preset, byFamily).items():
        routed.extend(_routeFamilyNotes(fNotes, byFamily[fam], gmExactMap))
    return _dedupeOverlappingNotes(routed)


def _loadYourmt3Model(
    device: str = "cpu",
    ckptPath: Path = DEFAULT_YOURMT3_CKPT,
    adapterPath: Path | None = None,
) -> Any:
    global _CACHED_YOURMT3, _CACHED_YOURMT3_KEY
    if ckptPath is None:
        raise ValueError("ckptPath must be a valid Path, got None")
    resolved = resolveExistingYourmt3Ckpt(ckptPath)
    if resolved is None:
        raise FileNotFoundError(f"YourMT3+ checkpoint not found: {ckptPath}")
    cacheKey = buildYourmt3CacheKey(resolved, device=device, adapterPath=adapterPath)
    with _YOURMT3_CACHE_LOCK:
        if _CACHED_YOURMT3 is not None and _CACHED_YOURMT3_KEY == cacheKey:
            return _CACHED_YOURMT3
        from engine.neural.yourmt3.YourMT3Runner import loadYourmt3Native

        _CACHED_YOURMT3 = None
        _CACHED_YOURMT3_KEY = None
        _CACHED_YOURMT3 = loadYourmt3Native(checkpointPath=resolved, device=device, adapterPath=adapterPath)
        _CACHED_YOURMT3_KEY = cacheKey
        return _CACHED_YOURMT3


def _calibratedVelocityFromRms(
    t0: float,
    t1: float,
    rmsDb: np.ndarray,
    refPeakDb: float,
    sampleRate: int,
) -> int:
    if rmsDb.size == 0 or sampleRate <= 0:
        return 72
    f0 = max(0, min(len(rmsDb) - 1, int(round(t0 * sampleRate / 512.0))))
    f1 = max(f0 + 1, min(len(rmsDb), int(round(t1 * sampleRate / 512.0))))
    fin = rmsDb[f0:f1][np.isfinite(rmsDb[f0:f1])]
    if fin.size == 0:
        return 72
    rawVel = 112.0 + 3.2 * (float(np.percentile(fin, 75)) - refPeakDb)
    return int(round(np.clip(rawVel, 24.0, 122.0)))


def transcribeOrchestraRawYourmt3(
    audio: np.ndarray,
    sampleRate: int = 44100,
    minDurationSec: float = 0.025,
    device: str = "cpu",
    ckptPath: Path = DEFAULT_YOURMT3_CKPT,
    preset: InstrumentationPreset | None = None,
    stateTensor: StateTensor | None = None,
    useFsm: bool = True,
    soloOverlapStride: bool | None = None,
    adapterPath: Path | None = None,
) -> list[RawMT3Note]:
    mono = toMonoFiniteFloat32(audio)
    if mono.size < 2048 or float(np.max(np.abs(mono))) < 1e-6:
        return []
    rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=512)[0].astype(np.float64)
    rmsDb = 20.0 * np.log10(np.maximum(rms, 1e-7))
    activeDb = rmsDb[rms > 1e-4]
    if len(activeDb) >= 8:
        refPeakDb = float(np.percentile(activeDb, 95))
    elif rmsDb.size > 0:
        refPeakDb = float(np.max(rmsDb))
    else:
        refPeakDb = -60.0
    y16 = prepareAudio16kForYourmt3(mono, sampleRate=sampleRate, targetSr=16000, applyQuietGain=True)
    audioEndSec = float(len(y16)) / 16000.0
    runner = _loadYourmt3Model(device=device, ckptPath=ckptPath, adapterPath=adapterPath)
    decoded = transcribeYourmt3WithCache(
        runner=runner,
        audio16k=y16,
        sr=16000,
        preset=preset,
        stateTensor=stateTensor,
        useFsm=useFsm,
        soloOverlapStride=soloOverlapStride,
        preNormalized=True,
    )
    rawNotes: list[RawMT3Note] = []
    for n in decoded.notes:
        if n.isDrum or not (math.isfinite(float(n.onsetSec)) and math.isfinite(float(n.offsetSec))):
            continue
        p = int(n.midiPitch)
        t0 = max(0.0, float(n.onsetSec))
        t1 = min(audioEndSec, float(n.offsetSec))
        onR = round(t0, 4)
        offR = round(t1, 4)
        if not (21 <= p <= 108) or (t1 - t0) < minDurationSec or offR <= onR or t0 >= audioEndSec:
            continue
        lp: float | None = None
        if n.tokenLogProb is not None and math.isfinite(float(n.tokenLogProb)):
            lp = float(n.tokenLogProb)
        rawNotes.append(
            RawMT3Note(
                gmProgram=max(0, min(127, int(n.gmProgram))),
                isDrum=False,
                midiPitch=p,
                onsetSec=onR,
                offsetSec=offR,
                velocity=_calibratedVelocityFromRms(t0, t1, rmsDb, refPeakDb, sampleRate),
                channelId=int(n.channelId),
                tokenLogProb=round(lp, 5) if lp is not None else None,
                confidence=confidenceFromLogProb(lp),
            )
        )
    rawNotes.sort(key=lambda x: (x.onsetSec, x.gmProgram, x.midiPitch))
    return rawNotes


def transcribeOrchestraNeural(
    audio: np.ndarray,
    structure: StructureMap,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
    device: str = "cpu",
    ckptPath: Path = DEFAULT_YOURMT3_CKPT,
    stateTensor: StateTensor | None = None,
    useFsm: bool = True,
    adapterPath: Path | None = None,
) -> CandidateNoteGraph:
    rawNotes = transcribeOrchestraRawYourmt3(
        audio=audio,
        sampleRate=sampleRate,
        device=device,
        ckptPath=ckptPath,
        preset=preset,
        stateTensor=stateTensor,
        useFsm=useFsm,
        adapterPath=adapterPath,
    )
    notes = mapYourmt3ToOrchestraPreset(rawNotes, preset)
    counts = {i.id: 0 for i in preset.instruments}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return CandidateNoteGraph(
        presetName=preset.name,
        durationSec=structure.durationSec,
        tempoBpm=structure.globalTempoBpm,
        timeSigNum=structure.globalTimeSigNum,
        timeSigDen=structure.globalTimeSigDen,
        keyFifths=structure.globalKeyFifths,
        keyMode=structure.globalKeyMode,
        notes=notes,
        notesPerInstrument=counts,
    )
