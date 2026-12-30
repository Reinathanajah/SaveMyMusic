from __future__ import annotations

import math

import numpy as np
from pydantic import Field

from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CamelModel, CandidateNoteGraph, FrozenCamelModel, NoteEvent
from engine.structure.BarGridSSOT import beatsPerBarForMeter, resolveBeatStepForMeter

_PIANO_REF_BANDS: tuple[float, float, float] = (0.34, 0.54, 0.12)
_DEFAULT_CENTROID_HZ: float = 1200.0
_ACTIVE_FRAME_RMS_FLOOR: float = 0.008
_ACTIVE_BAR_DB_FLOOR: float = -60.0
_MIN_BPM: float = 15.0
_MAX_BPM: float = 235.0


class SphereBarNode(FrozenCamelModel):
    """
    One musical bar embedded on the continuous emotional manifold `S^2 x R_+`:
      - `thetaRad` in `[0, pi]`: polar rubato / agogic time-warp angle
      - `phiRad` in `[-pi, pi]`: equatorial phrasing tension & voicing phase
      - `radius`: radial acoustic energy & hall-depth intensity
      - `meanBpm`: exact time-conserving harmonic mean tempo across this bar
      - `beatBpms`: exact per-beat hidden playback tempos for MuseScore 4.7.8
      - `rmsDb`: live audio RMS intensity in this bar
    """

    measureNumber: int = Field(ge=1)
    thetaRad: float = Field(ge=0.0, le=math.pi)
    phiRad: float = Field(ge=-math.pi, le=math.pi)
    radius: float = Field(ge=0.0)
    meanBpm: float = Field(gt=0.0)
    beatBpms: list[float] = Field(default_factory=list)
    rmsDb: float = -30.0
    velocityScale: float = Field(default=1.0, ge=0.4, le=1.8)


class VirtualAcousticMixTarget(FrozenCamelModel):
    """
    Calibrated virtual environment target linking live recording acoustics to
    MuseScore 4.7.8's native Mixer (`Muse Reverb` aux send/return + EQ tilt + master level).
    """

    hallRt60Sec: float = Field(default=1.2, ge=0.0, le=15.0)
    wetDryRatio: float = Field(default=0.30, ge=0.0, le=1.0)
    hfDampingRatio: float = Field(default=0.75, ge=0.0, le=1.0)
    reverbAuxSend: float = Field(default=0.35, ge=0.0, le=1.0)
    reverbAuxReturnDb: float = Field(default=0.0, ge=-18.0, le=8.0)
    masterVolumeDb: float = Field(default=0.0, ge=-12.0, le=6.0)
    lowShelfDb: float = Field(default=0.0, ge=-10.0, le=10.0)
    midGainDb: float = Field(default=0.0, ge=-8.0, le=8.0)
    trebleShelfDb: float = Field(default=0.0, ge=-12.0, le=12.0)
    liveSpectralCentroidHz: float = Field(default=_DEFAULT_CENTROID_HZ, ge=0.0, le=24000.0)
    lowBandRatio: float = Field(default=_PIANO_REF_BANDS[0], ge=0.0, le=1.0)
    midBandRatio: float = Field(default=_PIANO_REF_BANDS[1], ge=0.0, le=1.0)
    trebleBandRatio: float = Field(default=_PIANO_REF_BANDS[2], ge=0.0, le=1.0)


class SphereManifoldProfile(CamelModel):
    """Full-score Sphere Emotional Manifold (`S^2 x R_+`) + Virtual Acoustic Mix Target."""

    totalBeats: int = 0
    totalBars: int = 0
    beatTemposBpm: list[float] = Field(default_factory=list)
    meanPolarThetaRad: float = 1.5708
    rubatoStdPct: float = 0.0
    dynamicRangeDb: float = 0.0
    bars: list[SphereBarNode] = Field(default_factory=list)
    acousticMix: VirtualAcousticMixTarget = Field(default_factory=VirtualAcousticMixTarget)


def _toMonoFiniteAudio(audio: np.ndarray) -> np.ndarray:
    """Fold 1D or 2D (`(N, C)` / `(C, N)`) audio to finite 1D `float64`; fail-loud on NaN/Inf."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("audio contains non-finite values (NaN or Inf)")
    if arr.ndim == 2:
        if arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]:
            return np.mean(arr, axis=1)
        return np.mean(arr, axis=0)
    if arr.ndim > 2:
        return arr.reshape(-1)
    return arr


def _harmonicMeanBpm(bpms: list[float], fallback: float = 120.0) -> float:
    """Exact time-conserving harmonic mean tempo `K / sum(1 / bpm_k)`."""
    valid = [max(_MIN_BPM, float(b)) for b in bpms if math.isfinite(float(b)) and float(b) > 0.0]
    if not valid:
        return float(np.clip(fallback if math.isfinite(fallback) else 120.0, _MIN_BPM, _MAX_BPM))
    return float(len(valid) / sum(1.0 / b for b in valid))


def _validateSampleRate(sampleRate: int) -> None:
    if isinstance(sampleRate, bool) or not isinstance(sampleRate, (int, np.integer)) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be a positive int, got {sampleRate!r}")


def _analyzeAudioSpectrum(
    mono: np.ndarray,
    sampleRate: int,
) -> tuple[float, float, float, float, float, bool]:
    """
    Vectorized active-frame 3-band spectral profile & active RMS (dBFS).
    Returns `(lowR, midR, hiR, centroidHz, activeRmsDb, hasActive)`.
    """
    _validateSampleRate(sampleRate)
    nFft = 4096
    if len(mono) < nFft:
        return (*_PIANO_REF_BANDS, _DEFAULT_CENTROID_HZ, -19.0, False)

    nAvail = max(1, (len(mono) - nFft) // 2048 + 1)
    stride = max(1, nAvail // 64)
    starts = np.arange(0, nAvail, stride, dtype=np.int64) * 2048
    starts = starts[starts + nFft <= len(mono)]
    if len(starts) == 0:
        return (*_PIANO_REF_BANDS, _DEFAULT_CENTROID_HZ, -19.0, False)

    idxMat = starts[:, None] + np.arange(nFft, dtype=np.int64)[None, :]
    frames = mono[idxMat]
    frameRms = np.sqrt(np.mean(frames * frames, axis=1))
    activeMask = frameRms >= _ACTIVE_FRAME_RMS_FLOOR
    if not np.any(activeMask):
        return (*_PIANO_REF_BANDS, _DEFAULT_CENTROID_HZ, -19.0, False)

    activeFrames = frames[activeMask]
    activeRmsDb = float(20.0 * math.log10(max(1e-5, float(np.sqrt(np.mean(activeFrames * activeFrames))))))
    win = np.hanning(nFft).astype(np.float64)[None, :]
    mag = np.abs(np.fft.rfft(activeFrames * win, axis=1))
    accPower = np.sum(mag * mag, axis=0)

    freqs = np.fft.rfftfreq(nFft, d=1.0 / float(sampleRate))
    lowM = (freqs >= 55.0) & (freqs < 250.0)
    midM = (freqs >= 250.0) & (freqs < 2000.0)
    hiM = (freqs >= 2000.0) & (freqs <= 10000.0)
    allM = (freqs >= 55.0) & (freqs <= 10000.0)

    allEnergy = float(np.sum(accPower[allM]))
    if allEnergy < 1e-12:
        return (*_PIANO_REF_BANDS, _DEFAULT_CENTROID_HZ, activeRmsDb, False)

    eLow = float(np.sum(accPower[lowM]))
    eMid = float(np.sum(accPower[midM]))
    eHi = float(np.sum(accPower[hiM]))
    tot = eLow + eMid + eHi + 1e-12
    centroid = float(np.sum(freqs[allM] * accPower[allM]) / allEnergy)
    return eLow / tot, eMid / tot, eHi / tot, centroid, activeRmsDb, True


def _compute3bandSpectralProfile(
    audio: np.ndarray,
    sampleRate: int,
) -> tuple[float, float, float, float]:
    """
    Compute energy-weighted 3-band spectral distribution (Low 55..250 Hz, Mid 250..2000 Hz,
    Treble 2000..10000 Hz) and spectral centroid of the live concert recording.
    """
    mono = _toMonoFiniteAudio(audio)
    lowR, midR, hiR, centroid, _, _ = _analyzeAudioSpectrum(mono, sampleRate)
    return lowR, midR, hiR, centroid


def _smoothTempoOutliersConservingTime(
    rawBpms: list[float],
    fermataBeatSet: set[int],
    safeFb: float,
    dtMin: float,
    dtMax: float,
) -> list[float]:
    """Damp single-beat jitter spikes while conserving 3-beat cumulative duration."""
    cleaned = list(rawBpms)
    for k in range(1, len(rawBpms) - 1):
        if k in fermataBeatSet or (k - 1) in fermataBeatSet or (k + 1) in fermataBeatSet:
            continue
        p, c, nx = cleaned[k - 1], cleaned[k], cleaned[k + 1]
        if max(p / max(1e-3, nx), nx / max(1e-3, p)) >= 1.25:
            continue
        nbrMid = _harmonicMeanBpm([p, nx], safeFb)
        if c > 1.42 * nbrMid or c < 0.65 * nbrMid:
            cNew = float(np.clip(0.65 * nbrMid + 0.35 * c, _MIN_BPM, _MAX_BPM))
            deltaDt = (60.0 / cNew) - (60.0 / c)
            pDtNew, nxDtNew = (60.0 / p) - 0.5 * deltaDt, (60.0 / nx) - 0.5 * deltaDt
            if dtMin <= pDtNew <= dtMax and dtMin <= nxDtNew <= dtMax:
                cleaned[k - 1], cleaned[k], cleaned[k + 1] = 60.0 / pDtNew, cNew, 60.0 / nxDtNew
            else:
                cleaned[k] = cNew
    return cleaned


def _computeBeatTemposFromGrid(
    beatTimesSec: list[float], fallbackBpm: float, fermataMeasures: set[int], beatsPerBar: int,
    durationSec: float = 0.0, leadInSec: float = 0.0, unitScale: float = 1.0,
) -> list[float]:
    """Compute per-beat quarter-note playback tempos (`beatTemposBpm[k]`) from inter-beat durations."""
    safeFb = float(np.clip(fallbackBpm if math.isfinite(fallbackBpm) else 120.0, _MIN_BPM, _MAX_BPM))
    safeScale = float(unitScale) if (math.isfinite(float(unitScale)) and float(unitScale) > 0.0) else 1.0
    n = len(beatTimesSec)
    if n < 2:
        effDur = max(0.0, float(durationSec) - max(0.0, float(leadInSec)))
        estBeats = max(1, int(round(effDur / ((60.0 * safeScale) / safeFb)))) if effDur > 0.0 else 1
        return [round(safeFb, 2)] * estBeats

    fermataBeatSet = {
        fmM * beatsPerBar - 1 for fmM in fermataMeasures if 0 <= fmM * beatsPerBar - 1 < n
    }
    dtMin, dtMax = 60.0 / _MAX_BPM, 60.0 / _MIN_BPM
    rawDtMin, rawDtMax = dtMin * safeScale, dtMax * safeScale
    rawBpms: list[float] = []
    for k in range(n - 1):
        dt = float(beatTimesSec[k + 1]) - float(beatTimesSec[k])
        if not math.isfinite(dt):
            raise ValueError(f"Non-finite beat interval at beat {k}: dt={dt!r}")
        rawBpms.append(float(np.clip((60.0 * safeScale) / max(rawDtMin, min(rawDtMax, dt)), _MIN_BPM, _MAX_BPM)))
    if (n - 2) in fermataBeatSet:
        nonFerm = [b for idx, b in enumerate(rawBpms) if idx not in fermataBeatSet]
        rawBpms.append(_harmonicMeanBpm(nonFerm, safeFb))
    else:
        rawBpms.append(rawBpms[-1] if rawBpms else safeFb)

    cleaned = _smoothTempoOutliersConservingTime(rawBpms, fermataBeatSet, safeFb, dtMin, dtMax)
    return [round(float(np.clip(b, _MIN_BPM, _MAX_BPM)), 2) for b in cleaned]


def _extractBarRmsAndSpans(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    sampleRate: int,
    nBars: int,
    beatsPerBar: int,
    tailDt: float,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Per-bar live audio RMS energy envelope (dB) and `(t0, t1)` time spans."""
    _validateSampleRate(sampleRate)
    mono = _toMonoFiniteAudio(audio)
    nSamples = len(mono)
    bts = graph.beatTimesSec
    leadIn = max(0.0, float(graph.leadInSec))
    barS = beatsPerBar * (60.0 / max(_MIN_BPM, float(graph.tempoBpm)))
    barRmsVals: list[float] = []
    barTimeSpans: list[tuple[float, float]] = []

    for mIdx in range(nBars):
        b0, b1 = mIdx * beatsPerBar, (mIdx + 1) * beatsPerBar
        if len(bts) >= 2 and b0 < len(bts):
            t0 = float(bts[b0])
            t1 = (
                float(bts[b1])
                if b1 < len(bts)
                else min(graph.durationSec, float(bts[-1]) + (b1 - (len(bts) - 1)) * tailDt)
            )
        else:
            t0 = leadIn + mIdx * barS
            t1 = min(graph.durationSec, leadIn + (mIdx + 1) * barS)
        t1 = max(t0 + 1e-3, t1)
        barTimeSpans.append((t0, t1))

        s0 = int(round(t0 * sampleRate))
        s1 = int(round(t1 * sampleRate))
        if nSamples == 0 or s0 >= nSamples or s1 <= max(0, s0):
            rms = 1e-5
        else:
            seg = mono[max(0, s0) : min(nSamples, s1)]
            rms = max(1e-5, float(np.sqrt(np.mean(seg * seg)))) if len(seg) else 1e-5
        barRmsVals.append(rms)

    rmsDbArr = 20.0 * np.log10(np.maximum(np.asarray(barRmsVals, dtype=np.float64), 1e-5))
    return rmsDbArr, barTimeSpans


def _indexNotesByBar(
    notes: list[NoteEvent],
    barTimeSpans: list[tuple[float, float]],
    nBars: int,
) -> dict[int, list[NoteEvent]]:
    """Bucket notes into 1-based bar numbers in `O(N log M)` via `np.searchsorted`."""
    if not notes or not barTimeSpans or nBars <= 0:
        return {}
    barStarts = np.asarray([span[0] for span in barTimeSpans], dtype=np.float64)
    onsets = np.asarray([float(n.onsetSec) for n in notes], dtype=np.float64)
    # Clamp -1 (anacrusis / pickup before bar 1 start) to 0 -> Bar 1 (never wrap to last bar!)
    barIndices = np.clip(np.searchsorted(barStarts, onsets + 1e-6, side="right") - 1, 0, nBars - 1)
    notesByBar: dict[int, list[NoteEvent]] = {}
    for note, bIdx in zip(notes, barIndices.tolist()):
        notesByBar.setdefault(bIdx + 1, []).append(note)
    return notesByBar


def _barPitchSlope(mNotes: list[NoteEvent]) -> float:
    """Order-invariant melodic pitch slope across distinct onset clusters (static chords -> 0.0)."""
    if len(mNotes) < 2:
        return 0.0
    clusters: dict[int, int] = {}
    for n in mNotes:
        key = int(round(float(n.onsetSec) / 0.025))
        prev = clusters.get(key)
        clusters[key] = n.midiPitch if prev is None else max(prev, n.midiPitch)
    if len(clusters) < 2:
        return 0.0
    orderedKeys = sorted(clusters)
    return float(clusters[orderedKeys[-1]] - clusters[orderedKeys[0]]) / 24.0


def _buildBarNodes(
    nBars: int,
    beatsPerBar: int,
    beatBpms: list[float],
    refBpmGlobal: float,
    rmsDbArr: np.ndarray,
    rmsP10: float,
    dynRangeDb: float,
    rmsMedDb: float,
    notesByBar: dict[int, list[NoteEvent]],
) -> tuple[list[SphereBarNode], list[float], list[float]]:
    """Build per-bar `SphereBarNode` coordinates `(theta, phi, radius)` on `S^2 x R_+`."""
    nBeats = len(beatBpms)
    barMeanBpms = [
        _harmonicMeanBpm(
            beatBpms[k * beatsPerBar : min(nBeats, (k + 1) * beatsPerBar)],
            refBpmGlobal,
        )
        if k * beatsPerBar < nBeats
        else refBpmGlobal
        for k in range(nBars)
    ]
    barNodes: list[SphereBarNode] = []
    thetas: list[float] = []
    rubatoDevs: list[float] = []

    for mIdx in range(nBars):
        mNum = mIdx + 1
        b0, b1 = mIdx * beatsPerBar, min(nBeats, (mIdx + 1) * beatsPerBar)
        mBpms = beatBpms[b0:b1] if b0 < nBeats else [refBpmGlobal]
        meanBpm = barMeanBpms[mIdx]

        nbrBpms = barMeanBpms[max(0, mIdx - 2) : min(nBars, mIdx + 3)]
        locRef = float(np.median(nbrBpms)) if nbrBpms else refBpmGlobal
        bpmRatio = meanBpm / max(_MIN_BPM, locRef)
        theta = (math.pi / 2.0) + math.atan(2.5 * math.log(max(0.25, bpmRatio)))
        theta = float(np.clip(theta, 0.0, math.pi))
        thetas.append(theta)
        rubatoDevs.append(abs(bpmRatio - 1.0) * 100.0)

        dRmsPrev = float(rmsDbArr[mIdx] - rmsDbArr[max(0, mIdx - 1)])
        dRmsNext = float(rmsDbArr[min(nBars - 1, mIdx + 1)] - rmsDbArr[mIdx])
        pitchSlope = _barPitchSlope(notesByBar.get(mNum, []))
        phiRaw = math.atan2(dRmsNext - 0.5 * dRmsPrev, 3.0 + abs(pitchSlope) * 4.0) + 0.35 * math.tanh(pitchSlope)
        if not math.isfinite(phiRaw):
            raise ValueError(f"Non-finite phiRad ({phiRaw!r}) at measure {mNum}")
        phi = max(-math.pi, min(math.pi, float(phiRaw)))

        normE = float(np.clip((rmsDbArr[mIdx] - rmsP10) / max(1.0, dynRangeDb), 0.0, 1.0))
        velScale = float(np.clip(1.0 + 0.018 * (rmsDbArr[mIdx] - rmsMedDb), 0.78, 1.24))
        barNodes.append(
            SphereBarNode(
                measureNumber=mNum,
                thetaRad=round(theta, 4),
                phiRad=round(phi, 4),
                radius=round(0.20 + 1.20 * normE, 4),
                meanBpm=round(meanBpm, 2),
                beatBpms=mBpms,
                rmsDb=round(float(rmsDbArr[mIdx]), 2),
                velocityScale=round(velScale, 4),
            )
        )
    return barNodes, thetas, rubatoDevs


def _safeHallFloat(data: dict, key: str, default: float, lo: float, hi: float) -> float:
    raw = data.get(key, default)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        raise ValueError(f"Non-finite hallProfile[{key!r}] = {raw!r}")
    return float(np.clip(val, lo, hi))


def _resolveHallScalars(
    hallProfile: HallAcousticProfile | None,
    graph: CandidateNoteGraph,
) -> tuple[float, float, float]:
    """Extract finite bounded `(rt60Sec, wetDryRatio, hfDampingRatio)` with fallback defaults."""
    if hallProfile is not None:
        return (
            float(np.clip(hallProfile.rt60Sec, 0.0, 15.0)),
            float(np.clip(hallProfile.wetDryRatio, 0.0, 1.0)),
            float(np.clip(hallProfile.hfDampingRatio, 0.0, 1.0)),
        )
    if graph.hallProfile:
        return (
            _safeHallFloat(graph.hallProfile, "rt60_sec", 1.2, 0.0, 15.0),
            _safeHallFloat(graph.hallProfile, "wet_dry_ratio", 0.30, 0.0, 1.0),
            _safeHallFloat(graph.hallProfile, "hf_damping_ratio", 0.75, 0.0, 1.0),
        )
    return 1.2, 0.30, 0.75


def _buildVirtualAcousticMix(
    audio: np.ndarray,
    sampleRate: int,
    hallProfile: HallAcousticProfile | None,
    graph: CandidateNoteGraph,
    referenceDryAudio: np.ndarray | None,
) -> VirtualAcousticMixTarget:
    """Compute 3-band spectral tilt & calibrated Virtual Acoustic Mix Target for MuseScore 4.7.8."""
    mono = _toMonoFiniteAudio(audio)
    lowR, midR, hiR, liveCent, activeRmsDb, hasActive = _analyzeAudioSpectrum(mono, sampleRate)

    if not hasActive:
        lowShelfDb, midGainDb, trebleShelfDb, masterDb = 0.0, 0.0, 0.0, 0.0
    else:
        if referenceDryAudio is not None:
            refMono = _toMonoFiniteAudio(referenceDryAudio)
            refLow, refMid, refHi, _, _, refActive = _analyzeAudioSpectrum(refMono, sampleRate)
            if not refActive:
                refLow, refMid, refHi = lowR, midR, hiR
        elif "piano" in graph.presetName.lower():
            refLow, refMid, refHi = _PIANO_REF_BANDS
        else:
            # Non-piano / orchestral presets without dry reference stay EQ-neutral (no piano coloration!)
            refLow, refMid, refHi = lowR, midR, hiR

        lowShelfDb = float(np.clip(10.0 * math.log10(max(1e-3, lowR) / max(1e-3, refLow)), -6.0, 6.0))
        midGainDb = float(np.clip(10.0 * math.log10(max(1e-3, midR) / max(1e-3, refMid)), -4.5, 4.5))
        if sampleRate < 20000 and referenceDryAudio is None:
            trebleShelfDb = 0.0
        else:
            trebleShelfDb = float(np.clip(10.0 * math.log10(max(1e-3, hiR) / max(1e-3, refHi)), -8.0, 8.0))
        masterDb = float(np.clip(0.35 * (activeRmsDb + 19.0), -4.0, 3.5))

    rt60, wetDry, hfDamp = _resolveHallScalars(hallProfile, graph)
    rtFactor = float(np.clip((rt60 - 0.30) / 2.20, 0.0, 1.0))
    wetFactor = float(np.clip(wetDry / 0.65, 0.0, 1.0))
    reverbSend = float(np.clip(0.14 + 0.34 * rtFactor + 0.32 * wetFactor, 0.08, 0.85))
    reverbReturnDb = float(np.clip(-5.0 + 4.8 * rtFactor + 3.2 * wetFactor, -8.0, 4.5))

    return VirtualAcousticMixTarget(
        hallRt60Sec=round(rt60, 3),
        wetDryRatio=round(wetDry, 3),
        hfDampingRatio=round(hfDamp, 3),
        reverbAuxSend=round(reverbSend, 3),
        reverbAuxReturnDb=round(reverbReturnDb, 2),
        masterVolumeDb=round(masterDb, 2),
        lowShelfDb=round(lowShelfDb, 2),
        midGainDb=round(midGainDb, 2),
        trebleShelfDb=round(trebleShelfDb, 2),
        liveSpectralCentroidHz=round(liveCent, 1),
        lowBandRatio=round(lowR, 4),
        midBandRatio=round(midR, 4),
        trebleBandRatio=round(hiR, 4),
    )


def buildSphereEmotionalManifold(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    sampleRate: int = 44100,
    hallProfile: HallAcousticProfile | None = None,
    referenceDryAudio: np.ndarray | None = None,
) -> tuple[CandidateNoteGraph, SphereManifoldProfile]:
    """
    Construct the `S^2 x R_+` Sphere Emotional Manifold per bar & beat and derive:
      1. Hidden per-beat rubato trajectory `beatTemposBpm` (polar angle `thetaRad`)
         -> consumed by `MusicXMLWriter` for expressive hidden `<sound tempo="..."/>`.
      2. Per-bar manifold coordinates (`thetaRad`, `phiRad`, `radius`, `meanBpm`, `rmsDb`)
         -> consumed by `GlobalController` for phrasing & dynamic shaping.
      3. Calibrated `VirtualAcousticMixTarget` (`reverbAuxSend`, `reverbAuxReturnDb`,
         3-band EQ tilt, `masterVolumeDb`) -> consumed by `MuseScoreAdapter` & `GaussNewtonSolver`.
    """
    _validateSampleRate(sampleRate)
    mono = _toMonoFiniteAudio(audio)

    den = max(1, int(graph.timeSigDen))
    bts = graph.beatTimesSec
    beatsPerBar = max(1, int(round(resolveBeatStepForMeter(max(1, int(graph.timeSigNum)), den, bts, 60.0 / max(_MIN_BPM, float(graph.tempoBpm)), None))))
    unitScale = beatsPerBarForMeter(max(1, int(graph.timeSigNum)), den) / float(beatsPerBar)
    fermataMeasures = {fm.measureNumber for fm in graph.formMarkers if fm.markerType == "fermata"}

    beatBpms = _computeBeatTemposFromGrid(
        beatTimesSec=bts,
        fallbackBpm=graph.tempoBpm,
        fermataMeasures=fermataMeasures,
        beatsPerBar=beatsPerBar,
        durationSec=graph.durationSec,
        leadInSec=graph.leadInSec,
        unitScale=unitScale,
    )
    nBeats = len(beatBpms)
    nBars = max(1, int(math.ceil(nBeats / float(beatsPerBar))))
    tailDt = (
        max(0.20, float(bts[-1] - bts[-2]))
        if len(bts) >= 2
        else (60.0 / max(_MIN_BPM, float(graph.tempoBpm)))
    )

    rmsDbArr, barTimeSpans = _extractBarRmsAndSpans(graph, mono, sampleRate, nBars, beatsPerBar, tailDt)
    activeMask = rmsDbArr > _ACTIVE_BAR_DB_FLOOR
    activeRms = rmsDbArr[activeMask] if np.any(activeMask) else rmsDbArr
    rmsP10 = float(np.percentile(activeRms, 10))
    dynRangeDb = max(1.0, float(np.percentile(activeRms, 95)) - rmsP10)
    rmsMedDb = float(np.median(activeRms))

    notesByBar = _indexNotesByBar(graph.notes, barTimeSpans, nBars)
    barNodes, thetas, rubatoDevs = _buildBarNodes(
        nBars=nBars,
        beatsPerBar=beatsPerBar,
        beatBpms=beatBpms,
        refBpmGlobal=max(_MIN_BPM, float(graph.tempoBpm)),
        rmsDbArr=rmsDbArr,
        rmsP10=rmsP10,
        dynRangeDb=dynRangeDb,
        rmsMedDb=rmsMedDb,
        notesByBar=notesByBar,
    )
    mixTarget = _buildVirtualAcousticMix(mono, sampleRate, hallProfile, graph, referenceDryAudio)

    profile = SphereManifoldProfile(
        totalBeats=nBeats,
        totalBars=nBars,
        beatTemposBpm=beatBpms,
        meanPolarThetaRad=round(float(np.mean(thetas)) if thetas else math.pi / 2.0, 4),
        rubatoStdPct=round(float(np.std(rubatoDevs)) if rubatoDevs else 0.0, 2),
        dynamicRangeDb=round(dynRangeDb, 2),
        bars=barNodes,
        acousticMix=mixTarget,
    )
    updatedGraph = graph.model_copy(
        update={
            "beatTemposBpm": beatBpms,
            "sphereProfile": profile.model_dump(),
        }
    )
    return updatedGraph, profile
