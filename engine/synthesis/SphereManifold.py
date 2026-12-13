from __future__ import annotations

import math

import numpy as np
from pydantic import Field

from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CamelModel, CandidateNoteGraph, NoteEvent
from engine.synthesis.SphereVelocityShaper import shapeNoteVelocities


class SphereBarNode(CamelModel):
    """
    One musical bar embedded on the continuous emotional manifold `S^2 x R_+`:
      - `theta_rad` in [0, pi]: polar rubato / agogic time-warp angle
      - `phi_rad` in [-pi, pi]: equatorial phrasing tension & voicing phase
      - `radius`: radial acoustic energy & hall-depth intensity
      - `mean_bpm`: exact human-performed mean tempo across this bar
      - `beat_bpms`: exact per-beat hidden playback tempos for MuseScore 4.7.8
      - `rms_db`: live audio RMS intensity in this bar
    """

    measureNumber: int = Field(ge=1)
    thetaRad: float
    phiRad: float
    radius: float = Field(ge=0.0)
    meanBpm: float = Field(gt=0.0)
    beatBpms: list[float] = Field(default_factory=list)
    rmsDb: float = -30.0
    velocityScale: float = Field(default=1.0, ge=0.4, le=1.8)


class VirtualAcousticMixTarget(CamelModel):
    """
    Calibrated virtual environment target linking live recording acoustics to
    MuseScore 4.7.8's native Mixer (`Muse Reverb` aux send/return + EQ tilt + master level).
    """

    hallRt60Sec: float = 1.2
    wetDryRatio: float = 0.30
    hfDampingRatio: float = 0.75
    reverbAuxSend: float = Field(default=0.35, ge=0.0, le=1.0)
    reverbAuxReturnDb: float = Field(default=0.0, ge=-18.0, le=8.0)
    masterVolumeDb: float = Field(default=0.0, ge=-12.0, le=6.0)
    lowShelfDb: float = Field(default=0.0, ge=-10.0, le=10.0)
    midGainDb: float = Field(default=0.0, ge=-8.0, le=8.0)
    trebleShelfDb: float = Field(default=0.0, ge=-12.0, le=12.0)
    liveSpectralCentroidHz: float = 1200.0
    lowBandRatio: float = 0.33
    midBandRatio: float = 0.50
    trebleBandRatio: float = 0.17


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


def _compute3bandSpectralProfile(
    audio: np.ndarray,
    sampleRate: int,
) -> tuple[float, float, float, float]:
    """
    Compute energy-weighted 3-band spectral distribution (Low 55..250 Hz, Mid 250..2000 Hz,
    Treble 2000..10000 Hz) and spectral centroid of the live concert recording.
    """
    if len(audio) < 4096:
        return 0.33, 0.50, 0.17, 1200.0

    # Sample up to 60 evenly-spaced 4096-sample Hann frames across active regions for speed + precision
    nFft = 4096
    nAvail = max(1, (len(audio) - nFft) // 2048)
    stride = max(1, nAvail // 64)
    win = np.hanning(nFft).astype(np.float64)
    freqs = np.fft.rfftfreq(nFft, d=1.0 / float(sampleRate))
    lowM = (freqs >= 55.0) & (freqs < 250.0)
    midM = (freqs >= 250.0) & (freqs < 2000.0)
    hiM = (freqs >= 2000.0) & (freqs <= 10000.0)
    allM = (freqs >= 55.0) & (freqs <= 10000.0)

    accPower = np.zeros_like(freqs, dtype=np.float64)
    used = 0
    for idx in range(0, nAvail, stride):
        s0 = idx * 2048
        seg = audio[s0 : s0 + nFft].astype(np.float64)
        if float(np.sqrt(np.mean(seg * seg))) < 0.008:
            continue
        mag = np.abs(np.fft.rfft(seg * win))
        accPower += mag * mag
        used += 1

    if used == 0 or float(np.sum(accPower[allM])) < 1e-12:
        return 0.33, 0.50, 0.17, 1200.0

    eLow = float(np.sum(accPower[lowM]))
    eMid = float(np.sum(accPower[midM]))
    eHi = float(np.sum(accPower[hiM]))
    tot = eLow + eMid + eHi + 1e-12
    centroid = float(np.sum(freqs[allM] * accPower[allM]) / (np.sum(accPower[allM]) + 1e-12))
    return eLow / tot, eMid / tot, eHi / tot, centroid


def _computeBeatTemposFromGrid(
    beatTimesSec: list[float],
    fallbackBpm: float,
    fermataMeasures: set[int],
    beatsPerBar: int,
) -> list[float]:
    """
    Compute exact smooth-yet-faithful per-beat human playback tempos (`beat_tempos_bpm[k]`)
    directly from inter-beat durations `dt_k = t_{k+1} - t_k`.
    Fermata beats are stored at their TRUE undistorted human BPM (`60 / dt_k`, floor 15 BPM
    for dramatic holds up to 4.5s) and protected from outlier smoothing; exact duration-aware
    `2.0x` MuseScore 4.7.8 `<fermata/>` stretch compensation happens at token-realization time
    in `musicxml_writer.py` (works identically for 8th, quarter, half, and whole fermatas!).
    """
    n = len(beatTimesSec)
    if n < 2:
        return [round(float(fallbackBpm), 2)]

    fermataBeatSet = {
        fmM * beatsPerBar - 1 for fmM in fermataMeasures if 0 <= fmM * beatsPerBar - 1 < n
    }

    rawBpms: list[float] = []
    for k in range(n - 1):
        dt = max(0.18, min(4.50, float(beatTimesSec[k + 1]) - float(beatTimesSec[k])))
        rawBpms.append(float(np.clip(60.0 / dt, 15.0, 240.0)))
    rawBpms.append(rawBpms[-1] if rawBpms else float(fallbackBpm))

    # Gentle outlier guard: suppress single-beat 1-frame micro-jitter spikes (> 1.45x both neighbors)
    cleaned = list(rawBpms)
    for k in range(1, len(rawBpms) - 1):
        if k in fermataBeatSet or (k - 1) in fermataBeatSet or (k + 1) in fermataBeatSet:
            continue
        p, c, nx = rawBpms[k - 1], rawBpms[k], rawBpms[k + 1]
        nbrRatio = max(p / max(1e-3, nx), nx / max(1e-3, p))
        if nbrRatio < 1.25:
            nbrMid = 0.5 * (p + nx)
            if c > 1.42 * nbrMid or c < 0.65 * nbrMid:
                cleaned[k] = 0.65 * nbrMid + 0.35 * c

    return [round(float(np.clip(b, 15.0, 235.0)), 2) for b in cleaned]


def _extractBarRmsAndSpans(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    sampleRate: int,
    nBars: int,
    beatsPerBar: int,
    tailDt: float,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Per-bar live audio RMS energy envelope (dB) and `(t0, t1)` time spans."""
    bts = graph.beatTimesSec
    barS = beatsPerBar * (60.0 / max(20.0, float(graph.tempoBpm)))
    barRmsVals: list[float] = []
    barTimeSpans: list[tuple[float, float]] = []
    for mIdx in range(nBars):
        b0, b1 = mIdx * beatsPerBar, (mIdx + 1) * beatsPerBar
        if bts and b0 < len(bts):
            t0 = float(bts[b0])
            t1 = (
                float(bts[b1])
                if b1 < len(bts)
                else min(graph.durationSec, float(bts[-1]) + (b1 - (len(bts) - 1)) * tailDt)
            )
        else:
            t0 = mIdx * barS
            t1 = min(graph.durationSec, (mIdx + 1) * barS)
        t1 = max(t0 + 0.1, t1)
        barTimeSpans.append((t0, t1))
        s0 = max(0, min(len(audio) - 1, int(round(t0 * sampleRate))))
        s1 = max(s0 + 1, min(len(audio), int(round(t1 * sampleRate))))
        seg = audio[s0:s1]
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if len(seg) else 1e-5
        barRmsVals.append(max(1e-5, rms))
    rmsDbArr = 20.0 * np.log10(np.maximum(np.asarray(barRmsVals, dtype=np.float64), 1e-5))
    return rmsDbArr, barTimeSpans


def _indexNotesByBar(
    notes: list[NoteEvent],
    barTimeSpans: list[tuple[float, float]],
    nBars: int,
) -> dict[int, list[NoteEvent]]:
    """Bucket notes into 1-based bar numbers using `bar_time_spans`."""
    notesByBar: dict[int, list[NoteEvent]] = {}
    for n in notes:
        mNum = nBars
        for mI, (t0, t1) in enumerate(barTimeSpans):
            if t0 <= n.onsetSec < t1:
                mNum = mI + 1
                break
        notesByBar.setdefault(mNum, []).append(n)
    return notesByBar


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
    barNodes: list[SphereBarNode] = []
    thetas: list[float] = []
    rubatoDevs: list[float] = []

    for mIdx in range(nBars):
        mNum = mIdx + 1
        b0, b1 = mIdx * beatsPerBar, min(nBeats, (mIdx + 1) * beatsPerBar)
        mBpms = beatBpms[b0:b1] if b0 < nBeats else [refBpmGlobal]
        meanBpm = float(np.mean(mBpms))

        # Local reference BPM across a +-2 bar neighborhood for expressive rubato polar angle
        nbrBpms = [
            float(np.mean(beatBpms[k * beatsPerBar : min(nBeats, (k + 1) * beatsPerBar)]))
            for k in range(max(0, mIdx - 2), min(nBars, mIdx + 3))
            if k * beatsPerBar < nBeats
        ]
        locRef = float(np.median(nbrBpms)) if nbrBpms else refBpmGlobal
        bpmRatio = meanBpm / max(20.0, locRef)
        theta = (math.pi / 2.0) + math.atan(2.5 * math.log(max(0.25, bpmRatio)))
        thetas.append(theta)
        rubatoDevs.append(abs(bpmRatio - 1.0) * 100.0)

        # Equatorial phase phi: combines RMS gradient (crescendo/diminuendo arc) & pitch contour
        dRmsPrev = float(rmsDbArr[mIdx] - rmsDbArr[max(0, mIdx - 1)])
        dRmsNext = float(rmsDbArr[min(nBars - 1, mIdx + 1)] - rmsDbArr[mIdx])
        mNotes = notesByBar.get(mNum, [])
        if len(mNotes) >= 2:
            pitches = [n.midiPitch for n in sorted(mNotes, key=lambda x: x.onsetSec)]
            pitchSlope = float(pitches[-1] - pitches[0]) / 24.0
        else:
            pitchSlope = 0.0
        phi = float(
            math.atan2(dRmsNext - 0.5 * dRmsPrev, 3.0 + abs(pitchSlope) * 4.0) + 0.35 * math.tanh(pitchSlope)
        )
        phi = max(-math.pi, min(math.pi, phi))

        normE = float(np.clip((rmsDbArr[mIdx] - rmsP10) / dynRangeDb, 0.0, 1.0))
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


def _resolveHallScalars(
    hallProfile: HallAcousticProfile | None,
    graph: CandidateNoteGraph,
) -> tuple[float, float, float]:
    """Extract `(rt60_sec, wet_dry_ratio, hf_damping_ratio)` with fallback defaults."""
    if hallProfile is not None:
        return float(hallProfile.rt60Sec), float(hallProfile.wetDryRatio), float(hallProfile.hfDampingRatio)
    if graph.hallProfile:
        return (
            float(graph.hallProfile.get("rt60_sec", 1.2)),
            float(graph.hallProfile.get("wet_dry_ratio", 0.30)),
            float(graph.hallProfile.get("hf_damping_ratio", 0.75)),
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
    lowR, midR, hiR, liveCent = _compute3bandSpectralProfile(audio, sampleRate)
    if referenceDryAudio is not None and len(referenceDryAudio) >= 4096:
        refLow, refMid, refHi, _ = _compute3bandSpectralProfile(referenceDryAudio, sampleRate)
    else:
        # Empirically calibrated dry MuseSounds Piano baseline
        refLow, refMid, refHi = 0.34, 0.54, 0.12

    lowShelfDb = float(np.clip(10.0 * math.log10(max(1e-3, lowR) / max(1e-3, refLow)), -6.0, 6.0))
    midGainDb = float(np.clip(10.0 * math.log10(max(1e-3, midR) / max(1e-3, refMid)), -4.5, 4.5))
    trebleShelfDb = float(np.clip(10.0 * math.log10(max(1e-3, hiR) / max(1e-3, refHi)), -8.0, 8.0))

    rt60, wetDry, hfDamp = _resolveHallScalars(hallProfile, graph)
    # Calibrated physical mapping to MuseScore 4.7.8 Muse Reverb (RT60=2.2s native chamber)
    rtFactor = float(np.clip((rt60 - 0.30) / 2.20, 0.0, 1.0))
    wetFactor = float(np.clip(wetDry / 0.65, 0.0, 1.0))
    reverbSend = float(np.clip(0.14 + 0.34 * rtFactor + 0.32 * wetFactor, 0.08, 0.85))
    reverbReturnDb = float(np.clip(-5.0 + 4.8 * rtFactor + 3.2 * wetFactor, -8.0, 4.5))

    # Master volume trim anchored to live RMS (target nominal -19 dBFS RMS)
    overallRmsDb = 20.0 * math.log10(max(1e-5, float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))))
    masterDb = float(np.clip(0.35 * (overallRmsDb + 19.0), -4.0, 3.5))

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
      1. Hidden per-beat rubato trajectory `beat_tempos_bpm` (polar angle theta(t))
         -> written as invisible `<sound tempo="..."/>` inside MusicXML so MuseScore 4.7.8
         breathes 1:1 with the human performer while keeping the printed page 100% Urtext!
      2. Refined human per-note phrasing velocity (equatorial phase phi(t))
         -> written as invisible `<note dynamics="..."/>` so MuseSounds Core renders exact
         human touch, melody voicing, and micro-crescendi without dynamic clutter!
      3. Calibrated Virtual Acoustic Mix Target (`reverb_aux_send`, `reverb_aux_return_db`,
         3-band `low/mid/treble` EQ tilt) -> fed straight into `musescore_adapter.py` and
         the Gauss-Newton continuous acoustic optimizer!
    """
    beatsPerBar = max(1, int(round(graph.timeSigNum * (4.0 / graph.timeSigDen))))
    bts = graph.beatTimesSec
    fermataMeasures = {fm.measureNumber for fm in graph.formMarkers if fm.markerType == "fermata"}

    beatBpms = _computeBeatTemposFromGrid(
        beatTimesSec=bts,
        fallbackBpm=graph.tempoBpm,
        fermataMeasures=fermataMeasures,
        beatsPerBar=beatsPerBar,
    )
    nBeats = len(beatBpms)
    nBars = max(1, int(math.ceil(nBeats / float(beatsPerBar))))
    tailDt = (
        max(0.20, float(bts[-1] - bts[-2]))
        if len(bts) >= 2
        else (60.0 / max(20.0, float(graph.tempoBpm)))
    )

    rmsDbArr, barTimeSpans = _extractBarRmsAndSpans(graph, audio, sampleRate, nBars, beatsPerBar, tailDt)
    rmsP10 = float(np.percentile(rmsDbArr, 10))
    dynRangeDb = max(1.0, float(np.percentile(rmsDbArr, 95)) - rmsP10)
    rmsMedDb = float(np.median(rmsDbArr))

    notesByBar = _indexNotesByBar(graph.notes, barTimeSpans, nBars)
    barNodes, thetas, rubatoDevs = _buildBarNodes(
        nBars=nBars,
        beatsPerBar=beatsPerBar,
        beatBpms=beatBpms,
        refBpmGlobal=max(20.0, float(graph.tempoBpm)),
        rmsDbArr=rmsDbArr,
        rmsP10=rmsP10,
        dynRangeDb=dynRangeDb,
        rmsMedDb=rmsMedDb,
        notesByBar=notesByBar,
    )
    mixTarget = _buildVirtualAcousticMix(audio, sampleRate, hallProfile, graph, referenceDryAudio)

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
    calibratedNotes = shapeNoteVelocities(
        graph=graph,
        audio=audio,
        sampleRate=sampleRate,
        barPhiByIdx=[bn.phiRad for bn in barNodes],
        rmsDbArr=rmsDbArr,
        rmsP10=rmsP10,
        dynRangeDb=dynRangeDb,
        nBars=nBars,
        nBeats=nBeats,
        beatsPerBar=beatsPerBar,
        tailDt=tailDt,
    )
    updatedGraph = graph.model_copy(
        update={
            "notes": calibratedNotes,
            "beatTemposBpm": beatBpms,
            "sphereProfile": profile.model_dump(),
        }
    )
    return updatedGraph, profile
