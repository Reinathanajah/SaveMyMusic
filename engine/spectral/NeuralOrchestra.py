from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import httpx
import librosa
import numpy as np
import pretty_midi

from engine.Config import DATA_DIR
from engine.Schema import CandidateNoteGraph, FrozenCamelModel, InstrumentSpec, InstrumentationPreset, NoteEvent, StructureMap

DEFAULT_YOURMT3_CKPT = (
    DATA_DIR
    / "models"
    / "yourmt3"
    / "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"
    / "last.ckpt"
)
_YOURMT3_HF_URL = (
    "https://huggingface.co/spaces/mimbres/YourMT3/resolve/main/amt/logs/2024/"
    "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops/checkpoints/last.ckpt"
)

_CACHED_YOURMT3: Any | None = None
_CACHED_YOURMT3_KEY: tuple[str, str] | None = None


class RawMT3Note(FrozenCamelModel):
    gmProgram: int
    isDrum: bool
    midiPitch: int
    onsetSec: float
    offsetSec: float
    velocity: int


def ensureYourmt3Checkpoint(ckptPath: Path = DEFAULT_YOURMT3_CKPT) -> Path:
    """Ensure the pretrained YourMT3+ MoE checkpoint exists locally (downloads once if missing)."""
    if ckptPath.exists() and ckptPath.stat().st_size > 100_000_000:
        return ckptPath
    ckptPath.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=240.0, follow_redirects=True) as client:
        with client.stream("GET", _YOURMT3_HF_URL) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"Failed downloading YourMT3+ checkpoint: HTTP {resp.status_code}")
            tmp = ckptPath.with_suffix(".part")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    fh.write(chunk)
            tmp.replace(ckptPath)
    return ckptPath


def _loadYourmt3Model(device: str = "cpu", ckptPath: Path = DEFAULT_YOURMT3_CKPT) -> Any:
    """Load and cache in-repo YourMT3+ MoE (`engine.neural.yourmt3`) from local `.ckpt`."""
    global _CACHED_YOURMT3, _CACHED_YOURMT3_KEY
    path = ensureYourmt3Checkpoint(ckptPath)
    cacheKey = (str(path.resolve()), str(device))
    if _CACHED_YOURMT3 is not None and _CACHED_YOURMT3_KEY == cacheKey:
        return _CACHED_YOURMT3

    from engine.neural.yourmt3.YourMT3Runner import loadYourmt3Native

    _CACHED_YOURMT3 = None
    _CACHED_YOURMT3 = loadYourmt3Native(checkpointPath=path, device=device)
    _CACHED_YOURMT3_KEY = cacheKey
    return _CACHED_YOURMT3


def transcribeOrchestraRawYourmt3(
    audio: np.ndarray,
    sampleRate: int = 44100,
    minDurationSec: float = 0.035,
    device: str = "cpu",
    ckptPath: Path = DEFAULT_YOURMT3_CKPT,
) -> list[RawMT3Note]:
    """
    Transcribe multi-instrument orchestral audio using pretrained YourMT3+ MoE (YPTF.MoE+Multi).
    Returns raw General MIDI multi-track notes with acoustic RMS-calibrated velocities.
    """
    if len(audio) < 2048 or float(np.max(np.abs(audio))) < 1e-6:
        return []

    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:
        y = np.mean(y, axis=1).astype(np.float32)

    # Compute global RMS dB envelope at original sample_rate for calibrated note velocity
    hopRms = 512
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hopRms)[0].astype(np.float64)
    rmsDb = 20.0 * np.log10(np.maximum(rms, 1e-7))
    activeDb = rmsDb[rms > 1e-4]
    refPeakDb = float(np.percentile(activeDb, 95)) if len(activeDb) >= 8 else float(np.max(rmsDb))

    # Resample to YourMT3+ native 16 kHz
    targetSr = 16000
    if sampleRate != targetSr:
        import soxr

        y16 = soxr.resample(y, sampleRate, targetSr).astype(np.float32)
    else:
        y16 = y

    # Gentle peak normalization for consistent transformer input scale
    peak = float(np.max(np.abs(y16)))
    if peak > 1e-6 and (peak > 1.0 or peak < 0.25):
        y16 = (y16 / peak * 0.90).astype(np.float32)

    model = _loadYourmt3Model(device=device, ckptPath=ckptPath)
    midiObj = model.transcribe(y16, sr=targetSr)

    buf = io.BytesIO()
    midiObj.save(file=buf)
    buf.seek(0)
    pm = pretty_midi.PrettyMIDI(buf)

    rawNotes: list[RawMT3Note] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        prog = int(inst.program)
        for n in inst.notes:
            p = int(n.pitch)
            t0 = max(0.0, float(n.start))
            t1 = float(n.end)
            if not (21 <= p <= 108) or (t1 - t0) < minDurationSec:
                continue
            # Estimate real acoustic velocity from global recording RMS dB at [t0..t1]
            f0 = max(0, min(len(rmsDb) - 1, int(round(t0 * sampleRate / hopRms))))
            f1 = max(f0 + 1, min(len(rmsDb), int(round(t1 * sampleRate / hopRms))))
            localDb = float(np.percentile(rmsDb[f0:f1], 75))
            relDb = localDb - refPeakDb  # ~[-28 dB .. +2 dB]
            vel = int(round(np.clip(112.0 + 3.2 * relDb, 24.0, 122.0)))
            rawNotes.append(
                RawMT3Note(
                    gmProgram=prog,
                    isDrum=False,
                    midiPitch=p,
                    onsetSec=round(t0, 4),
                    offsetSec=round(t1, 4),
                    velocity=vel,
                )
            )

    rawNotes.sort(key=lambda x: (x.onsetSec, x.gmProgram, x.midiPitch))
    return rawNotes


def _gmFixedFamily(gmProg: int) -> str | None:
    if gmProg == 47:
        return "percussion"
    if 56 <= gmProg <= 63:
        return "brass"
    if 64 <= gmProg <= 79:
        return "woodwinds"
    if 24 <= gmProg <= 51:
        return "strings"
    return None


def _gmLoudClimaxFamily(gmProg: int, midiPitch: int, velocity: int, hasPercussion: bool) -> str | None:
    # GM 16..23 (Organ): sustained brass chorale / full wind wall in loud orchestral tutti
    if 16 <= gmProg <= 23 and velocity >= 82:
        return "woodwinds" if midiPitch >= 78 else "brass"
    # GM 80..95 (Synth Lead/Pad): loud low/mid brass or high woodwind lead in climax
    if 80 <= gmProg <= 95 and velocity >= 82:
        return "woodwinds" if midiPitch >= 79 else "brass"
    # GM 0..15 (Piano / Percussive mallet): in loud climax, low booms -> timpani,
    # bright upper bursts -> woodwinds, mid forceful accents -> brass
    if 0 <= gmProg <= 15 and velocity >= 88:
        if hasPercussion and midiPitch <= 48:
            return "percussion"
        if midiPitch >= 75:
            return "woodwinds"
        if midiPitch >= 50:
            return "brass"
    return None


def _gmToTargetFamily(
    gmProg: int,
    midiPitch: int,
    velocity: int,
    hasPiano: bool,
    hasPercussion: bool,
) -> str:
    """
    Map YourMT3+ `mc13` / General MIDI program (0..127) cleanly onto SaveMyMusic orchestral families.
    In `mc13` (13-class MT3 vocabulary), loud symphonic tutti brass, timpani impacts, and high
    woodwind/piccolo bursts are frequently tokenized under GM 0 (Piano/percussive), 16 (Organ/brass wall),
    and 80 (Synth Lead). When the target preset is a symphony orchestra without piano/organ, we route
    those loud climax classes by register & velocity while keeping quiet passages pure strings/woodwinds.
    """
    fixed = _gmFixedFamily(gmProg)
    if fixed is not None:
        return fixed
    if not hasPiano:
        climax = _gmLoudClimaxFamily(gmProg, midiPitch, velocity, hasPercussion)
        if climax is not None:
            return climax
    return "strings"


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


def _fitPitchToSpec(p: int, spec: InstrumentSpec) -> int:
    """Clamp gently into the instrument's physical playable bounds by octave if needed."""
    pFit = p
    while pFit < spec.midiMin:
        pFit += 12
    while pFit > spec.midiMax:
        pFit -= 12
    return max(spec.midiMin, min(spec.midiMax, pFit))


def _specialGmChoice(
    rn: RawMT3Note,
    quietSection: bool,
    specById: dict[str, InstrumentSpec],
    gmExactMap: dict[int, InstrumentSpec],
) -> InstrumentSpec | None:
    """
    Special orchestral realism rules for YourMT3+ GM classes:
      - Warm sustained mid-register Brass (<= 68) in quiet pp/p passages -> Horn in F
      - Low Reed (GM 64..71, pitch <= 55) -> Bassoon
    """
    p = rn.midiPitch
    if rn.gmProgram in (56, 59, 61) and quietSection and p <= 69 and "horn" in specById:
        return specById["horn"]
    if 64 <= rn.gmProgram <= 71 and p <= 56 and "bassoon" in specById:
        return specById["bassoon"]
    if rn.gmProgram in (72, 73, 74, 75) and "flute" in specById and p >= 60:
        return specById["flute"]
    cand = gmExactMap.get(rn.gmProgram)
    if cand is not None and cand.midiMin <= p <= cand.midiMax:
        return cand
    return None


def _registerStratifiedChoice(
    p: int,
    specsLowToHigh: list[InstrumentSpec],
    usedPitchInst: set[tuple[str, int]],
) -> InstrumentSpec:
    """Register-stratified assignment within family (handles String Ensemble GM 48/49, Brass Section GM 61, etc.)."""
    inRange = [s for s in specsLowToHigh if s.midiMin <= p <= s.midiMax]
    if not inRange:
        # Pick nearest playable instrument in family
        return min(specsLowToHigh, key=lambda s: min(abs(p - s.midiMin), abs(p - s.midiMax)))
    if len(inRange) == 1:
        return inRange[0]
    usedIds = {instId for instId, _ in usedPitchInst}

    # Prefer canonical orchestral tessitura boundaries over raw midpoint
    # Strings: Contrabass (< 43), Cello (36..56), Viola (53..67), Violin (>= 64)
    # Brass: Tuba (< 43), Trombone (43..55), Horn (50..67), Trumpet (>= 64)
    # Woodwinds: Bassoon (< 55), Clarinet (53..68), Oboe (62..76), Flute (>= 72)
    def _tessituraCost(s: InstrumentSpec) -> float:
        c = _TESSITURA_CENTERS.get(s.id, 0.5 * (s.midiMin + s.midiMax))
        cost = abs(float(p) - c)
        # Mild penalty if instrument already used in this exact cluster at a different pitch
        # (encourages octaves like B1+B2 to spread cleanly into Contrabass + Cello!)
        return cost + 5.5 if s.id in usedIds else cost

    return min(inRange, key=_tessituraCost)


def _assignFamilyClusterToSpecs(
    cluster: list[RawMT3Note],
    familySpecs: list[InstrumentSpec],
    gmExactMap: dict[int, InstrumentSpec],
    quietSection: bool = False,
) -> list[tuple[RawMT3Note, InstrumentSpec]]:
    """
    Assign a simultaneous cluster of notes belonging to one orchestral family onto
    playable preset `InstrumentSpec`s with zero pitch duplication and natural bottom-to-top
    voice stratification (e.g., Contrabass <= Cello <= Viola <= Violin).
    """
    if not familySpecs:
        return []

    # Sort instruments from lowest register to highest register
    specsLowToHigh = sorted(familySpecs, key=lambda s: (s.midiMin + s.midiMax, s.midiMin))
    specById = {s.id: s for s in specsLowToHigh}
    out: list[tuple[RawMT3Note, InstrumentSpec]] = []
    usedPitchInst: set[tuple[str, int]] = set()

    for rn in sorted(cluster, key=lambda x: x.midiPitch):
        chosen = _specialGmChoice(rn, quietSection, specById, gmExactMap)
        if chosen is None:
            chosen = _registerStratifiedChoice(rn.midiPitch, specsLowToHigh, usedPitchInst)
        pFit = _fitPitchToSpec(rn.midiPitch, chosen)
        if (chosen.id, pFit) in usedPitchInst:
            continue
        usedPitchInst.add((chosen.id, pFit))
        out.append((rn, chosen))
    return out


def _bucketNotesByFamily(
    rawNotes: list[RawMT3Note],
    preset: InstrumentationPreset,
    byFamily: dict[str, list[InstrumentSpec]],
) -> dict[str, list[RawMT3Note]]:
    hasPiano = any(inst.family == "keyboard" or "piano" in inst.id for inst in preset.instruments)
    hasPercussion = "percussion" in byFamily
    famBuckets: dict[str, list[RawMT3Note]] = {}
    for rn in rawNotes:
        fam = _gmToTargetFamily(
            rn.gmProgram,
            midiPitch=rn.midiPitch,
            velocity=rn.velocity,
            hasPiano=hasPiano,
            hasPercussion=hasPercussion,
        )
        if fam not in byFamily:
            fam = "strings" if "strings" in byFamily else preset.instruments[0].family
        famBuckets.setdefault(fam, []).append(rn)
    return famBuckets


def _clusterSimultaneousOnsets(fNotes: list[RawMT3Note]) -> list[list[RawMT3Note]]:
    """Cluster simultaneous onsets within 40 ms (anchored to the first onset of each cluster)."""
    fNotes.sort(key=lambda x: (x.onsetSec, x.midiPitch))
    clusters: list[list[RawMT3Note]] = []
    cur = [fNotes[0]]
    t0 = fNotes[0].onsetSec
    for rn in fNotes[1:]:
        if rn.onsetSec - t0 <= 0.040:
            cur.append(rn)
        else:
            clusters.append(cur)
            cur = [rn]
            t0 = rn.onsetSec
    clusters.append(cur)
    return clusters


def _routeFamilyNotes(
    fNotes: list[RawMT3Note],
    fSpecs: list[InstrumentSpec],
    gmExactMap: dict[int, InstrumentSpec],
) -> list[NoteEvent]:
    routed: list[NoteEvent] = []
    for cl in _clusterSimultaneousOnsets(fNotes):
        quietSec = float(np.mean([x.velocity for x in cl])) < 58.0
        for rn, spec in _assignFamilyClusterToSpecs(cl, fSpecs, gmExactMap, quietSection=quietSec):
            routed.append(
                NoteEvent(
                    instrumentId=spec.id,
                    midiPitch=_fitPitchToSpec(rn.midiPitch, spec),
                    onsetSec=rn.onsetSec,
                    offsetSec=max(rn.onsetSec + 0.035, rn.offsetSec),
                    velocity=rn.velocity,
                    confidence=0.88,
                    voice=1,
                    dynamic="mf",
                    articulation="none",
                    source="neural_orchestra",
                )
            )
    return routed


def _pruneMicroBleed(routed: list[NoteEvent], preset: InstrumentationPreset) -> list[NoteEvent]:
    """
    Prune isolated micro-bleed tracks: if a heavy brass/timpani instrument has < 3 notes total
    across an entire > 30s piece (and is NOT an opening sustained horn call >= 1.5s), drop stray 1-note bleed.
    """
    durSpan = max((n.offsetSec for n in routed), default=0.0)
    if durSpan <= 30.0:
        return routed
    counts: dict[str, int] = {}
    maxDurs: dict[str, float] = {}
    for n in routed:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
        maxDurs[n.instrumentId] = max(maxDurs.get(n.instrumentId, 0.0), n.durationSec)
    specMap = {i.id: i for i in preset.instruments}

    def _isStrayBleed(n: NoteEvent) -> bool:
        return (
            counts.get(n.instrumentId, 0) <= 2
            and maxDurs.get(n.instrumentId, 0.0) < 1.2
            and specMap[n.instrumentId].family in ("brass", "percussion")
        )

    return [n for n in routed if not _isStrayBleed(n)]


def _dedupeOverlappingNotes(routed: list[NoteEvent]) -> list[NoteEvent]:
    """Deduplicate overlapping identical (instrument_id, midi_pitch) notes within 40 ms."""
    routed.sort(key=lambda n: (n.instrumentId, n.midiPitch, n.onsetSec))
    deduped: list[NoteEvent] = []
    for n in routed:
        prev = deduped[-1] if deduped else None
        if (
            prev is not None
            and prev.instrumentId == n.instrumentId
            and prev.midiPitch == n.midiPitch
            and abs(n.onsetSec - prev.onsetSec) <= 0.040
        ):
            if n.offsetSec > prev.offsetSec:
                deduped[-1] = prev.model_copy(update={"offsetSec": n.offsetSec})
            continue
        deduped.append(n)
    deduped.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return deduped


def mapYourmt3ToOrchestraPreset(
    rawNotes: list[RawMT3Note],
    preset: InstrumentationPreset,
) -> list[NoteEvent]:
    """
    Route raw multi-track YourMT3+ notes into `preset` instruments with:
      - Family-aware GM routing (Strings, Woodwinds, Brass, Timpani)
      - Quiet-passage brass/percussion bleed filtering (prevents stray single-note brass/timpani clutter)
      - Octave-aware register stratification (e.g., B1 -> Contrabass, B2 -> Cello, D3 -> Bassoon)
      - Strict same-instrument deduplication
    """
    if not rawNotes or not preset.instruments:
        return []

    byFamily: dict[str, list[InstrumentSpec]] = {}
    gmExactMap: dict[int, InstrumentSpec] = {}
    for inst in preset.instruments:
        byFamily.setdefault(inst.family, []).append(inst)
        # MusicXML preset uses 1-based MIDI program; pretty_midi uses 0-based (prog - 1)
        gmExactMap[max(0, inst.midiProgram - 1)] = inst

    famBuckets = _bucketNotesByFamily(rawNotes, preset, byFamily)
    routed: list[NoteEvent] = []
    for fam, fNotes in famBuckets.items():
        routed.extend(_routeFamilyNotes(fNotes, byFamily[fam], gmExactMap))

    return _dedupeOverlappingNotes(_pruneMicroBleed(routed, preset))


def transcribeOrchestraNeural(
    audio: np.ndarray,
    structure: StructureMap,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
    device: str = "cpu",
    ckptPath: Path = DEFAULT_YOURMT3_CKPT,
) -> CandidateNoteGraph:
    """
    Gate 5 Multi-Instrument Orchestral Neural AMT Frontend:
    Runs pretrained YourMT3+ MoE (YPTF.MoE+Multi) + family/tessitura orchestral routing
    with acoustic global RMS velocity calibration.
    """
    rawNotes = transcribeOrchestraRawYourmt3(
        audio=audio,
        sampleRate=sampleRate,
        device=device,
        ckptPath=ckptPath,
    )
    notes = mapYourmt3ToOrchestraPreset(rawNotes, preset)

    counts: dict[str, int] = {i.id: 0 for i in preset.instruments}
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
        nmfReconstructionError=0.0,
        notesPerInstrument=counts,
    )
