from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from engine.Config import CQTConfig
from engine.dna.LaplaceShard import (
    _computeOnsetSharpness,
    _estimateBandDampingSigma,
    _estimateBandVibratoDomega,
    _estimateLeadF0,
    _extractHarmonicBands,
    _findAttackPeakIdx,
    _truncateDecaySegment,
    complexShardDistance,
    extractLaplaceShard,
)
from engine.dna.Schema import LaplaceComplexShard
from engine.Schema import DeTailRecord, NoteEvent


def _makeNote(
    pitch: int,
    onset: float,
    offset: float,
    vel: int = 80,
    inst: str = "piano",
    art: str = "none",
) -> NoteEvent:
    return NoteEvent(
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        velocity=vel,
        confidence=0.95,
        instrumentId=inst,
        articulation=art,
    )


def test_fx154_1a_onset_sharpness_staccato_exceeds_legato() -> None:
    """[FX154.1 / F-01] 16 crisp staccato attacks must score HIGHER onsetSharpness than 1 gentle legato note."""
    nBins, nFrames = 60, 86
    vLegato = np.zeros((nBins, nFrames), dtype=np.float64)
    # 1 gentle legato note: slow 6-frame ramp to amp=0.5 then flat sustain
    vLegato[20, 0:6] = np.linspace(0.05, 0.5, 6)
    vLegato[20, 6:80] = 0.5
    vLegato[20, 80:86] = np.linspace(0.5, 0.05, 6)

    vStaccato = np.zeros((nBins, nFrames), dtype=np.float64)
    # 16 sharp staccato impulses (amp=5.0) spaced every 5 frames
    for idx in range(16):
        t0 = idx * 5 + 1
        if t0 < nFrames:
            vStaccato[20, t0] = 5.0
        if t0 + 1 < nFrames:
            vStaccato[20, t0 + 1] = 1.0
        if t0 + 2 < nFrames:
            vStaccato[20, t0 + 2] = 0.2

    sharpLeg = _computeOnsetSharpness(vLegato)
    sharpStacc = _computeOnsetSharpness(vStaccato)
    assert 0.0 <= sharpLeg <= 1.0
    assert 0.0 <= sharpStacc <= 1.0
    assert sharpStacc > sharpLeg, f"Inversion! staccato={sharpStacc} <= legato={sharpLeg}"
    assert sharpStacc - sharpLeg >= 0.20

    vNan = vLegato.copy()
    vNan[20, 10] = float("nan")
    with pytest.raises(ValueError):
        _computeOnsetSharpness(vNan)


def test_fx154_1b_piano_zero_vibrato_sidelobe_and_cqt_fmax_cap() -> None:
    """[FX154.1 / F-02, F-05] Non-vibrato instruments get domega=0, C4->C#4 bleed != 33c vibrato, and harmonics cap at CQT fmax."""
    # (1) Symbolic path: non-vibrato instruments must have domega == 0.0
    legNotes = [_makeNote(60, 0.0, 1.8, vel=88, inst="piano", art="legato")]
    for iid in ("piano", "piano_rh", "harpsichord", "organ"):
        shard = extractLaplaceShard(None, 44100, legNotes, instrumentId=iid)
        assert max(shard.freqModDomega) == 0.0, f"{iid} got false vibrato {shard.freqModDomega}"
        assert shard.meanVibratoCents == 0.0

    # Vibrato-capable instrument retains non-zero vibrato estimate on legato
    vlnNotes = [_makeNote(69, 0.0, 1.8, vel=88, inst="violin", art="legato")]
    vlnShard = extractLaplaceShard(None, 44100, vlnNotes, instrumentId="violin")
    assert vlnShard.meanVibratoCents > 0.0

    # (2) Audio vibrato: non-vibrato C4 -> C#4 semitone sidelobe bleed must NOT yield 33.3 cents
    ccfg = CQTConfig(sampleRate=44100)
    bC4 = 117
    vBleed = np.zeros((ccfg.nBins, 60), dtype=np.float64)
    # Frames 0..29: pure C4
    vBleed[bC4, 0:30] = 1.0
    vBleed[bC4 - 1, 0:30] = 0.2
    vBleed[bC4 + 1, 0:30] = 0.2
    # Frames 30..59: pure C#4 (+3 bins) leaking sidelobe into bC4+2
    vBleed[bC4 + 3, 30:60] = 1.0
    vBleed[bC4 + 2, 30:60] = 0.45
    vBleed[bC4 + 1, 30:60] = 0.05
    domBleed = _estimateBandVibratoDomega(vBleed, bC4, ccfg.binsPerOctave)
    assert domBleed <= 0.03, f"Semitone sidelobe faked vibrato: {domBleed * 100.0:.2f} cents"

    # Real sinusoidal vibrato (+/- 25 cents at ~5.5 Hz) stays detectable
    tArr = np.arange(60, dtype=np.float64) * ccfg.frameDurationSec
    deltaBins = 0.75 * np.sin(2.0 * math.pi * 5.5 * tArr)
    vVib = np.zeros((ccfg.nBins, 60), dtype=np.float64)
    for idx, db in enumerate(deltaBins):
        for off in (-1, 0, 1):
            vVib[bC4 + off, idx] = math.exp(-0.5 * ((off - db) / 0.75) ** 2)
    domVib = _estimateBandVibratoDomega(vVib, bC4, ccfg.binsPerOctave)
    assert domVib >= 0.05, f"Real vibrato lost: {domVib}"

    # (3) Symbolic CQT/Nyquist fmax harmonic cap (Flute C7 = 2093 Hz -> k=3..8 exceed fmax ~4350 Hz)
    fluteNotes = [_makeNote(96, 0.0, 1.5, vel=90, inst="flute", art="legato")]
    fluteSym = extractLaplaceShard(None, 44100, fluteNotes, cqtCfg=ccfg, instrumentId="flute")
    assert fluteSym.magnitudes[0] > 0.5
    assert fluteSym.magnitudes[1] > 0.0
    assert fluteSym.magnitudes[2:] == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Matching synthetic audio CQT for Flute C7 -> audio vs symbolic distance must NOT have 0.54 domain shift
    fmin = 440.0 * (2.0 ** ((ccfg.fminMidi - 69) / 12.0))
    f0 = 440.0 * (2.0 ** ((96 - 69) / 12.0))
    vFlute = np.zeros((ccfg.nBins, 65), dtype=np.float64)
    tFlute = np.arange(65, dtype=np.float64) * ccfg.frameDurationSec
    decay = np.exp(-1.5 * tFlute)
    for k, amp in ((1, 1.0), (2, 0.6)):
        bIdx = int(round(ccfg.binsPerOctave * math.log2((f0 * k) / fmin)))
        vFlute[bIdx, :] = amp * decay
    fluteAudio = extractLaplaceShard(
        None, 44100, fluteNotes, cqtCfg=ccfg, precomputedCqt=vFlute, instrumentId="flute"
    )
    dist = complexShardDistance(fluteAudio, fluteSym)
    assert dist < 0.30, f"Audio vs symbolic domain shift too large: dist={dist}"


def test_fx154_2_lead_f0_bar_overlap_and_h1_no_percentile_collapse() -> None:
    """[FX154.2 / F-03] _estimateLeadF0 weights by in-bar overlap, and melodic bars do not collapse H1 to 0."""
    ccfg = CQTConfig(sampleRate=44100)
    fmin = 440.0 * (2.0 ** ((ccfg.fminMidi - 69) / 12.0))
    nFrames = int(round(2.0 / ccfg.frameDurationSec))  # 2.0 s bar [8.0, 10.0]
    vBar = np.zeros((ccfg.nBins, nFrames), dtype=np.float64)

    # Prior-bar 8.0s bass C2 overlapping Bar 2 by only 1 ms vs Bar 2 C4 lasting 1.8 s
    nPrev = _makeNote(36, 0.0, 8.001, vel=100, inst="piano")
    nCur = _makeNote(60, 8.0, 9.8, vel=90, inst="piano")
    f0 = _estimateLeadF0([nPrev, nCur], vBar, ccfg, fmin)
    assert abs(f0 - 261.63) < 5.0, f"Prior-bar 1ms tail hijacked lead f0: {f0:.2f} Hz"

    # 8-note melodic bar where lead C4 occupies 12.8% (< 20%) of bar frames
    fC4 = 440.0 * (2.0 ** ((60 - 69) / 12.0))
    bH1 = int(round(ccfg.binsPerOctave * math.log2(fC4 / fmin)))
    bH2 = int(round(ccfg.binsPerOctave * math.log2((2.0 * fC4) / fmin)))
    vMel = np.zeros((ccfg.nBins, 86), dtype=np.float64)
    # Lead pitch C4 active only in frames 0..10 (11/86 = 12.8% < 20%!)
    vMel[bH1, 0:11] = 1.0
    vMel[bH2, 0:11] = 0.5
    # Another melody note later occupies bH2 for 30 frames (> 20%)
    vMel[bH2, 20:50] = 0.8

    rawMags, _, _ = _extractHarmonicBands(vMel, fC4, ccfg, fmin, ccfg.frameDurationSec)
    assert rawMags[0] > 0.5, f"80th-percentile collapsed melodic fundamental H1 to {rawMags[0]}"


def test_fx154_3_decay_seg1_pickup_late_reverb_and_guards() -> None:
    """[FX154.3 / F-04, F-06, F-07, H-01, H-03, H-04] Decay truncation, short/late bars, reverb re-attack, and guards."""
    frameSec = CQTConfig(sampleRate=44100).frameDurationSec

    # (1) seg[1] valley + seg[2] re-attack must be truncated before seg[2]
    segValley = np.array([1.0, 0.30, 0.95, 0.90, 0.85], dtype=np.float64)
    trunc = _truncateDecaySegment(segValley, anchorVal=1.0, floor=0.06)
    assert len(trunc) == 2, f"Missed seg[1] valley / seg[2] re-attack: len={len(trunc)}, trunc={trunc}"

    # Floor crossing at seg[1] must also be caught
    segFloor = np.array([1.0, 0.04, 0.04, 0.04, 0.04], dtype=np.float64)
    truncFloor = _truncateDecaySegment(segFloor, anchorVal=1.0, floor=0.06)
    assert len(truncFloor) == 2, f"Missed seg[1] floor crossing: len={len(truncFloor)}"

    # (2) Short pickup bar (0.23 s) with -8.0/s decay must not collapse to 0.0
    nPickup = max(5, int(round(0.23 / frameSec)))
    envPickup = np.exp(-8.0 * np.arange(nPickup, dtype=np.float64) * frameSec)
    sigPickup = _estimateBandDampingSigma(envPickup, frameSec)
    assert sigPickup < -4.0, f"Pickup bar collapsed to {sigPickup}"

    # (3) Late-bar note entering at 1.22 s inside 1.51 s bar must not collapse to 0.0
    nLate = int(round(1.51 / frameSec))
    envLate = np.zeros(nLate, dtype=np.float64)
    startIdx = int(round(1.22 / frameSec))
    envLate[startIdx:] = np.exp(-8.0 * np.arange(nLate - startIdx, dtype=np.float64) * frameSec)
    sigLate = _estimateBandDampingSigma(envLate, frameSec)
    assert sigLate < -4.0, f"Late-bar note collapsed to {sigLate}"

    # (4) Repeated staccato (-10/s) on 0.55*peak hall reverb floor must cut at re-attack
    tRep = np.arange(nLate, dtype=np.float64) * frameSec
    phase = np.mod(tRep, 0.25)
    envReverb = 0.55 + 0.45 * np.exp(-10.0 * phase)
    sigReverb = _estimateBandDampingSigma(envReverb, frameSec)
    assert sigReverb < -2.0, f"Reverb re-attack failed to truncate: sigma={sigReverb}"

    # (5) Runtime/NaN/OOB guards (H-01, H-03, H-04, F-06)
    with pytest.raises(ValueError):
        _estimateBandDampingSigma(envPickup, frameSec=0.0)

    assert _findAttackPeakIdx(np.array([0.5, 1.0], dtype=np.float64), 1.0, frameSec) == 1

    vSmall = np.ones((10, 10), dtype=np.float64)
    assert _estimateBandVibratoDomega(vSmall, 5, binsPerOctave=0) == 0.0

    envNan = envPickup.copy()
    envNan[3] = float("nan")
    with pytest.raises(ValueError):
        _estimateBandDampingSigma(envNan, frameSec)

    # Corrupt DeTailRecord (bypassing Pydantic via model_construct) must not yield NaN/negative mags
    badRec = DeTailRecord.model_construct(
        instrumentId="piano",
        midiPitch=60,
        harmonicRatios=[1.0, -2.0, float("nan"), 0.5],
        tailDecaySec=-0.5,
    )
    shardSan = extractLaplaceShard(
        None,
        44100,
        [_makeNote(60, 0.0, 1.0, inst="piano")],
        recMap={("piano", 60): badRec},
        instrumentId="piano",
    )
    assert all(math.isfinite(m) and m >= 0.0 for m in shardSan.magnitudes)
    assert math.isfinite(shardSan.meanDampingSigma)

    # precomputedCqt with shape[0] != ccfg.nBins and empty barNotes must not crash IndexError
    vWide = np.zeros((300, 10), dtype=np.float64)
    vWide[299, :] = 1.0
    shardWide = extractLaplaceShard(None, 44100, [], precomputedCqt=vWide)
    assert len(shardWide.magnitudes) == 8

    # complexShardDistance must reject NaN poles instead of returning fake 0.0
    class _NanShard:
        meanDampingSigma = 0.0
        onsetSharpness = 0.0

        def toComplexArray(self) -> np.ndarray:
            return np.full(8, float("nan") + 0.0j, dtype=np.complex128)

    with pytest.raises(ValueError):
        complexShardDistance(_NanShard(), LaplaceComplexShard())  # type: ignore[arg-type]

    # (6) F-07: Importing LaplaceShard must NOT eagerly drag librosa into sys.modules
    proc = subprocess.run(
        [sys.executable, "-c", "import sys; import engine.dna.LaplaceShard; assert 'librosa' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"LaplaceShard eagerly imported librosa: {proc.stderr}"


def test_rf2b4_22_symbolic_fallback_uses_bar_window_and_v_none_infer_window() -> None:
    """[RF2B4-22|HIGH] Symbolic LaplaceShard must forward barStartSec/barEndSec to lead F0 & articulation stats, and fix V=None window."""
    ccfg = CQTConfig(sampleRate=44100)
    fmin = 440.0 * (2.0 ** ((ccfg.fminMidi - 69) / 12.0))
    nPrev = _makeNote(36, 0.0, 8.001, vel=100, inst="flute", art="legato")
    nCur = _makeNote(96, 8.0, 8.20, vel=90, inst="flute", art="staccato")

    f0None = _estimateLeadF0([nPrev, nCur], None, ccfg, fmin)
    assert abs(f0None - 2093.0) < 20.0, f"V=None fallback let 1ms prior-bar tail hijack f0: {f0None:.1f} Hz"

    shardBounded = extractLaplaceShard(
        None, 44100, [nPrev, nCur], cqtCfg=ccfg, instrumentId="flute", barStartSec=8.0, barEndSec=10.0,
    )
    assert shardBounded.magnitudes[2:] == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (
        f"Symbolic fallback ignored barStartSec/barEndSec (picked low C2 instead of C7): {shardBounded.magnitudes}"
    )

    nLongTail = _makeNote(60, 0.0, 8.05, vel=80, inst="piano", art="none")
    nShortCur = _makeNote(64, 8.0, 8.15, vel=80, inst="piano", art="staccato")
    shInBar = extractLaplaceShard(
        None, 44100, [nLongTail, nShortCur], cqtCfg=ccfg, instrumentId="piano", barStartSec=8.0, barEndSec=10.0,
    )
    shUnclipped = extractLaplaceShard(
        None, 44100, [_makeNote(60, 8.0, 16.05, vel=80, inst="piano"), nShortCur], cqtCfg=ccfg, instrumentId="piano",
    )
    assert shInBar.meanDampingSigma < shUnclipped.meanDampingSigma - 0.5, (
        f"In-bar articulation overlap duration not used in symbolic fallback: {shInBar.meanDampingSigma} vs {shUnclipped.meanDampingSigma}"
    )

    from engine.Config import loadPreset
    from engine.dna.BarPacker import packGraphToBarFootprints
    from engine.Schema import CandidateNoteGraph

    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0,
        notes=[
            _makeNote(36, 0.0, 2.001, vel=100, inst="piano_rh", art="none"),
            _makeNote(96, 2.0, 2.25, vel=90, inst="piano_rh", art="staccato"),
        ],
    )
    nodes = packGraphToBarFootprints(g, loadPreset("solo_piano"), pieceId="rf2b4_22", styleLabel="chopin")
    bar2Rh = [nd for nd in nodes if nd.measureNumber == 2 and nd.instrumentId == "piano_rh"][0]
    assert bar2Rh.laplaceShard.magnitudes[2:] == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (
        f"BarPacker did not pass barStartSec/barEndSec to extractLaplaceShard: {bar2Rh.laplaceShard.magnitudes}"
    )

