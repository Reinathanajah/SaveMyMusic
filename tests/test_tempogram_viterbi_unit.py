from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from engine.Schema import NoteEvent
from engine.structure.OnsetEnvelopes import _buildHybridEnvelopes, _clusterNoteOnsets
from engine.structure.TempogramViterbi import (
    _collectWithinHandIois,
    _computeUnbiasedTempogram,
    _detectSustainedAccelerando,
    _estimateBassPriorAndAccelerando,
    _estimateMotorSubdivisionClock,
    _estimateRegimeTempoCurve,
    _estimateSparseRegimeCurve,
    _sparseCadenceLocalBpm,
    _viterbiTempoPath,
)

SR = 44100


def _makePulseEnvelope(beatTimes: list[float], durSec: float, fps: int = 100) -> np.ndarray:
    nFrames = int(round(durSec * fps)) + 1
    env = np.zeros(nFrames, dtype=np.float64)
    for t in beatTimes:
        idx = int(round(t * fps))
        if 0 <= idx < nFrames:
            env[idx] = 1.0
    return env


def test_fx44_presto_168_and_largo_46_escape_octave_prison() -> None:
    """[FX44.1] Presto 168 BPM must not fold half-time (~84 BPM) and Largo 46 BPM must not double-time (~92 BPM)."""
    fps = 100

    # Case A: Steady Presto 168.0 BPM (quarter bass 0.3571s + RH 8th 0.1786s -> rate ~5.6 Hz)
    durPresto = 20.0
    beatP = 60.0 / 168.0
    notesPresto: list[NoteEvent] = []
    t = 0.0
    k = 0
    while t < durPresto - 0.1:
        notesPresto.append(
            NoteEvent(instrumentId="piano_rh", midiPitch=72 + (k % 5), onsetSec=round(t, 4), offsetSec=round(t + 0.12, 4), velocity=82)
        )
        if k % 2 == 0:
            notesPresto.append(
                NoteEvent(instrumentId="piano_lh", midiPitch=40 + (2 if (k // 2) % 2 else 0), onsetSec=round(t, 4), offsetSec=round(t + 0.25, 4), velocity=92)
            )
        t += beatP * 0.5
        k += 1
    silentP = np.zeros(int(durPresto * SR), dtype=np.float32)
    envMainP, envBassP, _, _, clP = _buildHybridEnvelopes(silentP, SR, notes=notesPresto, fps=fps)
    curveP = _estimateRegimeTempoCurve(
        envMainP, envBassP, 0.0, durPresto, len(clP) / durPresto, clP, fps=fps, bpmMin=36.0, bpmMax=220.0
    )
    medP = float(np.median(curveP))
    assert 158.0 <= medP <= 178.0, f"Presto 168 BPM trapped in octave prison: medBpm={medP:.2f}"

    # Case B: Steady Largo 46.0 BPM (quarter bass 1.3043s + RH 16th 0.3261s -> rate ~3.07 Hz)
    durLargo = 26.0
    beatL = 60.0 / 46.0
    notesLargo: list[NoteEvent] = []
    t = 0.0
    k = 0
    while t < durLargo - 0.1:
        notesLargo.append(
            NoteEvent(instrumentId="piano_rh", midiPitch=64 + (k % 4), onsetSec=round(t, 4), offsetSec=round(t + 0.22, 4), velocity=75)
        )
        if k % 4 == 0:
            notesLargo.append(
                NoteEvent(instrumentId="piano_lh", midiPitch=36 + (5 if (k // 4) % 2 else 0), onsetSec=round(t, 4), offsetSec=round(t + 0.90, 4), velocity=95)
            )
        t += beatL * 0.25
        k += 1
    silentL = np.zeros(int(durLargo * SR), dtype=np.float32)
    envMainL, envBassL, _, _, clL = _buildHybridEnvelopes(silentL, SR, notes=notesLargo, fps=fps)
    curveL = _estimateRegimeTempoCurve(
        envMainL, envBassL, 0.0, durLargo, len(clL) / durLargo, clL, fps=fps, bpmMin=36.0, bpmMax=220.0
    )
    medL = float(np.median(curveL))
    assert 41.0 <= medL <= 52.0, f"Largo 46 BPM trapped in double-time prison: medBpm={medL:.2f}"


def test_fx44_sparse_regime_curve_no_92bpm_or_82bpm_cap() -> None:
    """[FX44.2] Quarter-note chords at 112 BPM (< 2.2 Hz) must not be clipped at 92 BPM (or 82 BPM fallback)."""
    dur = 16.0
    beatSec = 60.0 / 112.0  # 0.5357s -> clusterRateHz = 1.87 Hz < 2.2 Hz
    notes: list[NoteEvent] = []
    t = 0.0
    while t < dur - 0.2:
        for p in (48, 52, 55, 60):
            notes.append(
                NoteEvent(instrumentId="piano_lh" if p < 55 else "piano_rh", midiPitch=p, onsetSec=round(t, 4), offsetSec=round(t + 0.45, 4), velocity=82)
            )
        t += beatSec
    clusters = _clusterNoteOnsets(notes)
    fps = 100
    nSeg = int(round(dur * fps))
    curve = _estimateSparseRegimeCurve(clusters, 0.0, dur, len(clusters) / dur, 0, nSeg, nSeg, fps, bpmMin=36.0)
    medBpm = float(np.median(curve))
    assert 106.0 <= medBpm <= 118.0, f"112 BPM sparse chords clipped at 92 BPM cap: medBpm={medBpm:.2f}"

    # Fallback (< 3 clusters) must also not cap at 82 BPM
    fb = _estimateSparseRegimeCurve(clusters[:2], 0.0, dur, 112.0 / 60.0, 0, nSeg, nSeg, fps, bpmMin=36.0)
    assert 106.0 <= float(np.median(fb)) <= 118.0, f"Fallback capped at 82 BPM: {float(np.median(fb)):.2f}"

    # Boundary safety: i1 <= i0 with nSeg=1 must still return shape (1,)
    edge = _estimateSparseRegimeCurve(clusters, 0.0, dur, 112.0 / 60.0, 2000, 1600, 1, fps, bpmMin=36.0)
    assert edge.shape == (1,)


def test_fx44_accelerando_no_fp_theme_variations_empty_clusters_and_real_accel() -> None:
    """[FX44.3] Theme & Variations (100 BPM) and clusters=[] yield hasAccel=False; real 105->185 BPM yields True."""
    # Case A: Theme & Variations at constant 100 BPM (1/4 -> 1/8 -> 1/16 over 45s)
    tvNotes: list[NoteEvent] = []
    for tStart, tEnd, ioi in ((0.0, 15.0, 0.60), (15.0, 30.0, 0.30), (30.0, 45.0, 0.15)):
        t = tStart
        while t < tEnd - 1e-4:
            tvNotes.append(
                NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=round(t, 4), offsetSec=round(t + ioi * 0.8, 4), velocity=80)
            )
            t += ioi
    tvClusters = _clusterNoteOnsets(tvNotes)
    assert _detectSustainedAccelerando(tvClusters, 0.0, 45.0) is False, "Constant-tempo Theme & Variations triggered FP accelerando"

    # Case B: clusters=[] must return hasAccel=False
    assert _detectSustainedAccelerando([], 0.0, 60.0) is False
    _, _, hasAccelEmpty = _estimateBassPriorAndAccelerando([], 0.0, 60.0)
    assert hasAccelEmpty is False, "clusters=[] falsely forced hasAccel=True"

    # Case C: Real Mountain King-like continuous accelerando (105 -> 185 BPM over 45s) MUST return True
    accelNotes: list[NoteEvent] = []
    t = 0.0
    dur = 45.0
    while t < dur - 0.1:
        bpm = 105.0 + (185.0 - 105.0) * (t / dur)
        step = (60.0 / bpm) * 0.5  # 8th notes speeding up continuously
        accelNotes.append(
            NoteEvent(instrumentId="cello", midiPitch=45, onsetSec=round(t, 4), offsetSec=round(t + step * 0.7, 4), velocity=85)
        )
        t += step
    accelClusters = _clusterNoteOnsets(accelNotes)
    assert _detectSustainedAccelerando(accelClusters, 0.0, dur) is True, "Real 105->185 BPM accelerando was missed!"

    # Also verify audio-only continuous accelerando (105 -> 185 BPM) still tracks speedup
    beatTimes: list[float] = []
    t = 0.0
    while t < dur - 0.1:
        beatTimes.append(t)
        bpm = 105.0 + (185.0 - 105.0) * (t / dur)
        t += 60.0 / bpm
    envPulse = _makePulseEnvelope(beatTimes, dur, fps=100)
    curveMk = _estimateRegimeTempoCurve(
        envPulse, envPulse, 0.0, dur, len(beatTimes) / dur, [], fps=100, bpmMin=36.0, bpmMax=220.0
    )
    earlyBpm = float(np.median(curveMk[100:600]))   # t=1..6s, true ~111.2 BPM
    lateBpm = float(np.median(curveMk[3900:4400]))  # t=39..44s, true ~178.8 BPM
    assert lateBpm / max(1e-6, earlyBpm) >= 1.48, (
        f"Audio-only Mountain King accelerando failed: {earlyBpm:.1f} -> {lateBpm:.1f} BPM"
    )


def test_fx44_filters_advisory_red_notes_in_within_hand_and_bass_prior() -> None:
    """[FX44.3] isAdvisoryRedNote=True notes must be filtered out of _collectWithinHandIois & _estimateBassPriorAndAccelerando."""
    # Real 120 BPM bass (0.50s IOI) + dense 0.10s advisory red notes in another voice and mixed into piano_lh
    clusters: list[tuple[float, list[NoteEvent]]] = []
    for k in range(20):
        t = round(k * 0.50, 4)
        realN = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=t, offsetSec=t + 0.35, velocity=85, source="neural_piano")
        clusters.append((t, [realN]))
    for k in range(80):
        t = round(0.12 + k * 0.11, 4)
        redN = NoteEvent(
            instrumentId="piano_lh",
            midiPitch=36,
            onsetSec=t,
            offsetSec=t + 0.08,
            velocity=100,
            source="advisory_red_imputation",
            isAdvisoryRedNote=True,
        )
        clusters.append((t, [redN]))
    clusters.sort(key=lambda c: c[0])

    priorBpm, _, _ = _estimateBassPriorAndAccelerando(clusters, 0.0, 12.0)
    assert 114.0 <= priorBpm <= 126.0, f"Advisory red notes corrupted bass prior: priorBpm={priorBpm:.2f}"

    collected = _collectWithinHandIois(clusters, 0.0, 12.0)
    assert collected is not None
    _, dts = collected
    assert abs(float(np.median(dts)) - 0.50) < 0.05, f"Advisory red notes leaked into within-hand IOIs: medDt={np.median(dts):.4f}"

    # Pure red-note clusters must return None from _collectWithinHandIois
    redOnly = [c for c in clusters if all(n.isAdvisoryRedNote for n in c[1])]
    assert _collectWithinHandIois(redOnly, 0.0, 12.0) is None


def test_fx44_score_ac_row_mccabe_cc_le_12() -> None:
    """[FX44.1] Complexity gate: CC(_scoreAcRow) must be <= 12."""
    srcPath = Path(__file__).resolve().parents[1] / "engine" / "structure" / "TempogramViterbi.py"
    tree = ast.parse(srcPath.read_text(encoding="utf-8"))
    target = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_scoreAcRow")
    cc = 1
    for node in ast.walk(target):
        if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp, ast.comprehension)):
            cc += 1
        elif isinstance(node, ast.BoolOp):
            cc += len(node.values) - 1
    assert cc <= 12, f"CC(_scoreAcRow)={cc} exceeds <= 12 target"


def test_fx45_motor_clock_no_8pct_slowdown_and_no_10pct_stringendo_clip() -> None:
    """[FX45.1] 100 BPM -> 4s sparse 100 BPM quarter chords -> 120 BPM stringendo must not dip -8% or clip +10%."""
    notes: list[NoteEvent] = []
    # [0..8s]: 16th-note motor run at 100.0 BPM (ioi = 0.15s)
    t = 0.0
    while t < 8.0 - 1e-4:
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=round(t, 4), offsetSec=round(t + 0.12, 4), velocity=82))
        t += 0.15
    # [8..12s]: 4s sparse quarter-note chords at steady 100.0 BPM (ioi = 0.60s)
    t = 8.0
    while t < 12.0 - 1e-4:
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=round(t, 4), offsetSec=round(t + 0.45, 4), velocity=82))
        t += 0.60
    # [12..20s]: 16th-note stringendo at 120.0 BPM (ioi = 0.125s, +20%)
    t = 12.0
    while t < 20.0 - 1e-4:
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=round(t, 4), offsetSec=round(t + 0.10, 4), velocity=86))
        t += 0.125

    clusters = _clusterNoteOnsets(notes)
    fps, hopTg = 100, 25
    nSteps = int(round(20.0 * fps)) // hopTg
    motorCenter, _, hasClock = _estimateMotorSubdivisionClock(
        clusters, 0.0, 20.0, nSteps=nSteps, hopTg=hopTg, fps=fps, priorCenterBpm=100.0
    )
    assert hasClock is True
    # Sparse 100 BPM passage [9..11s] -> step indices 36..44
    sparseMed = float(np.median(motorCenter[36:44]))
    assert sparseMed >= 96.0, f"Sparse a-tempo 100 BPM passage forced -8% slowdown: {sparseMed:.2f} BPM"
    # Stringendo 120 BPM passage [14..19s] -> step indices 56..76
    strMed = float(np.median(motorCenter[56:76]))
    assert strMed >= 116.0, f"Stringendo 120 BPM hard-clipped at +10% (110 BPM): {strMed:.2f} BPM"


def test_fx45_sparse_cadence_rational_whole_note_folding_2_3_4() -> None:
    """[FX45.1] 2-, 3-, and 4-beat sustained notes fold rationally {2,3,4} instead of collapsing -42%..-46%."""
    refBeat = 0.60  # 100 BPM
    # Quarter notes (0.60s)
    qPts = np.arange(0.0, 6.0, 0.60)
    assert 96.0 <= _sparseCadenceLocalBpm(qPts, 3.0, refBeat, 100.0) <= 104.0
    # Dotted half notes (3 beats = 1.80s)
    dhPts = np.array([0.0, 1.80, 3.60, 5.40])
    assert 95.0 <= _sparseCadenceLocalBpm(dhPts, 2.7, refBeat, 100.0) <= 105.0
    # Whole notes (4 beats = 2.40s)
    wPts = np.array([0.0, 2.40, 4.80, 7.20])
    wBpm = _sparseCadenceLocalBpm(wPts, 3.6, refBeat, 100.0)
    assert 95.0 <= wBpm <= 105.0, f"4-beat whole note collapsed -42%: got {wBpm:.2f} BPM"
    # Single isolated note (< 2 in window) keeps neutral prior instead of 0.58x crash
    isoBpm = _sparseCadenceLocalBpm(np.array([3.0]), 3.0, refBeat, 100.0)
    assert isoBpm >= 95.0, f"Isolated note crashed to 0.58x prior: {isoBpm:.2f} BPM"


def test_fx45_edge_guards_short_regime_empty_env_bad_params_and_nan() -> None:
    """[FX45.3] Handle <1s regime, empty/mismatched env, NaN without crash/NaN output; reject invalid params."""
    # Short regime (< 1s)
    shortEnv = np.ones(80, dtype=np.float64)
    outShort = _estimateRegimeTempoCurve(shortEnv, shortEnv, 0.0, 0.8, 3.0, [], fps=100)
    assert outShort.shape == (80,) and np.all(np.isfinite(outShort))

    # Empty envMain
    outEmpty = _estimateRegimeTempoCurve(np.zeros(0), np.zeros(0), 0.0, 4.0, 3.0, [], fps=100)
    assert len(outEmpty) >= 1 and np.all(np.isfinite(outEmpty))

    # Short mismatched envBass at clusterRateHz >= 4.5 (old code crashed ValueError: zero-size array)
    envMain10s = _makePulseEnvelope([k * 0.5 for k in range(20)], 10.0, fps=100)
    shortBass = np.zeros(10, dtype=np.float64)
    outMismatch = _estimateRegimeTempoCurve(envMain10s, shortBass, 2.0, 10.0, 5.0, [], fps=100)
    assert outMismatch.shape == (800,) and np.all(np.isfinite(outMismatch))

    # NaN in envMain must NOT leak NaN or collapse to bpmMin (36.0 BPM)
    nanEnv = envMain10s.copy()
    nanEnv[250] = np.nan
    outNan = _estimateRegimeTempoCurve(nanEnv, nanEnv, 0.0, 10.0, 3.0, [], fps=100, bpmMin=36.0, bpmMax=220.0)
    assert np.all(np.isfinite(outNan))
    assert float(np.median(outNan)) > 50.0, f"NaN collapsed tempo to bpmMin: {np.median(outNan):.2f}"

    # Direct NaN inside _viterbiTempoPath must never escape
    bpms = np.geomspace(36.0, 220.0, 40)
    nanScores = np.full((12, 40), np.nan, dtype=np.float64)
    vOut = _viterbiTempoPath(nanScores, bpms, np.log2(bpms), np.zeros(12, dtype=bool), False, False)
    assert vOut.shape == (12,) and np.all(np.isfinite(vOut))

    # Invalid fps<=0, regimeEnd<=Start, bpmMin<=0, bpmMin>=bpmMax raise ValueError
    for kwargs in (
        {"fps": 0},
        {"fps": -100},
        {"fps": True},
        {"regimeStartSec": 5.0, "regimeEndSec": 5.0},
        {"regimeStartSec": 6.0, "regimeEndSec": 4.0},
        {"bpmMin": 0.0},
        {"bpmMin": -10.0},
        {"bpmMin": 150.0, "bpmMax": 100.0},
    ):
        callKw = {
            "envMain": envMain10s,
            "envBass": envMain10s,
            "regimeStartSec": 0.0,
            "regimeEndSec": 10.0,
            "clusterRateHz": 3.0,
            "clusters": [],
            "fps": 100,
            "bpmMin": 36.0,
            "bpmMax": 220.0,
        }
        callKw.update(kwargs)
        with pytest.raises(ValueError):
            _estimateRegimeTempoCurve(**callKw)


def test_fx45_unique_integer_lags_fps_scaling_and_centered_edges() -> None:
    """[FX45.2] Deduplicated integer lags (0 collisions), fps-scaled tempogram (50/200 Hz), & centered edge windows."""
    # Check unique lag helper exists & eliminates all 7 collisions on geomspace(36, 220, 92) @ fps=100
    from engine.structure import TempogramViterbi as tv

    assert hasattr(tv, "_buildTempoGrid"), "Missing _buildTempoGrid lag-deduplication helper"
    bpms, lags = tv._buildTempoGrid(36.0, 220.0, fps=100, nBins=92)
    assert len(lags) == len(np.unique(lags)), f"Duplicate integer lags remain: {len(lags)} vs {len(np.unique(lags))}"
    assert np.all(np.diff(bpms) > 0)

    # Verify fps=50 and fps=200 both estimate a 120 BPM pulse train accurately
    beatTimes = [k * 0.5 for k in range(30)]  # 15s @ 120 BPM
    for fps in (50, 200):
        env = _makePulseEnvelope(beatTimes, 15.0, fps=fps)
        curve = _estimateRegimeTempoCurve(env, env, 0.0, 15.0, 3.0, [], fps=fps, bpmMin=36.0, bpmMax=220.0)
        med = float(np.median(curve))
        assert 112.0 <= med <= 128.0, f"fps={fps} scaling failed on 120 BPM: got {med:.2f}"

    # Centered edge windows: sIdx=0 and sIdx=10 must NOT share identical [0, 600] window
    tSwitch = [k * (60.0 / 90.0) for k in range(7)] + [4.5 + k * (60.0 / 150.0) for k in range(20)]
    envSwitch = _makePulseEnvelope(tSwitch, 12.0, fps=100)
    raw = _computeUnbiasedTempogram(
        envSwitch, nSeg=len(envSwitch), nSteps=40, hopTg=25, winTg=600, bpms=bpms, lags=lags,
        priorCenterBpm=110.0, hasSustainedAccelerando=False,
    )
    assert not np.allclose(raw[0], raw[10]), "Edge steps sIdx=0..10 clamped to identical +3.0s shifted window!"


def test_fx45_viterbi_gaussian_nearest_preserves_accelerando_edge_slope() -> None:
    """[FX45.2 / CP1B R-02] _viterbiTempoPath uses edge-preserving bilateral smoother (never mode='reflect') and preserves accelerando edge slope."""
    from scipy.ndimage import gaussian_filter1d
    from engine.structure.MotorTempoClock import bilateralSmoothTempo1d

    srcPath = Path(__file__).resolve().parents[1] / "engine" / "structure" / "TempogramViterbi.py"
    tree = ast.parse(srcPath.read_text(encoding="utf-8"))
    target = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_viterbiTempoPath")
    smCalls = [
        n
        for n in ast.walk(target)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("gaussian_filter1d", "bilateralSmoothTempo1d")
    ]
    assert len(smCalls) == 1
    if smCalls[0].func.id == "gaussian_filter1d":  # type: ignore[attr-defined]
        modeKw = {kw.arg: getattr(kw.value, "value", None) for kw in smCalls[0].keywords}
        assert modeKw.get("mode") == "nearest", f"_viterbiTempoPath gaussian_filter1d mode={modeKw.get('mode')!r} != 'nearest'"
    else:
        ramp = np.linspace(80.0, 140.0, 20, dtype=np.float64)
        smBilat = bilateralSmoothTempo1d(ramp, sigmaTime=2.2, sigmaLogBpm=0.08, radius=7)
        smReflect = gaussian_filter1d(ramp, sigma=2.5, mode="reflect")
        assert abs(float(smBilat[-1] - ramp[-1])) < abs(float(smReflect[-1] - ramp[-1]))
        assert (smBilat[-1] - smBilat[-2]) > (smReflect[-1] - smReflect[-2])


def test_rf2b2_03_04_audio_only_low_rate_tempogram_and_motor_clock_red_note_filter() -> None:
    """[RF2B2-03/04] Audio-only rateHz<2.2 uses real Tempogram+Viterbi; motor clock cadence ignores red-only clusters."""
    # RF2B2-03: Audio-only 100 BPM pulse train with clusterRateHz=1.2 (< 2.2) must return ~100 BPM, NOT 1.2*60=72 BPM
    dur = 16.0
    beats100 = [k * 0.60 for k in range(26)]
    env100 = _makePulseEnvelope(beats100, dur, fps=100)
    curve = _estimateRegimeTempoCurve(env100, env100, 0.0, dur, clusterRateHz=1.2, clusters=[], fps=100)
    medBpm = float(np.median(curve))
    assert 93.0 <= medBpm <= 107.0, f"Audio-only rateHz<2.2 bypassed Tempogram+Viterbi: got {medBpm:.2f} BPM"

    # RF2B2-04: Advisory red-note-only clusters inside sparse cadence window [8..12s] must NOT corrupt motor clock
    notes: list[NoteEvent] = []
    t = 0.0
    while t < 8.0 - 1e-4:
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=round(t, 4), offsetSec=round(t + 0.12, 4), velocity=82))
        t += 0.15
    t = 8.0
    while t < 12.0 - 1e-4:
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=round(t, 4), offsetSec=round(t + 0.45, 4), velocity=82))
        t += 0.60
    t = 12.0
    while t < 18.0 - 1e-4:
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=round(t, 4), offsetSec=round(t + 0.12, 4), velocity=82))
        t += 0.15
    clusters = _clusterNoteOnsets(notes)
    # Inject dense 0.25s red-only clusters inside [8..12s] (would drag cadence BPM from 100 -> ~115 if unfiltered!)
    tRed = 8.15
    while tRed < 11.9:
        red = NoteEvent(
            instrumentId="piano_rh", midiPitch=72, onsetSec=round(tRed, 4), offsetSec=round(tRed + 0.10, 4),
            velocity=80, source="advisory_red_imputation", isAdvisoryRedNote=True,
        )
        clusters.append((round(tRed, 4), [red]))
        tRed += 0.25
    clusters.sort(key=lambda c: c[0])
    fps, hopTg = 100, 25
    nSteps = int(round(18.0 * fps)) // hopTg
    motorCenter, _, hasClock = _estimateMotorSubdivisionClock(
        clusters, 0.0, 18.0, nSteps=nSteps, hopTg=hopTg, fps=fps, priorCenterBpm=100.0
    )
    assert hasClock is True
    sparseMed = float(np.median(motorCenter[36:44]))
    assert 95.0 <= sparseMed <= 105.0, f"Red-only clusters leaked into allCtReg cadence BPM: {sparseMed:.2f} BPM"


def test_rf3b2_06_sparse_cadence_ritardando_preserved_against_gaussian_smoothing() -> None:
    """[RF3B2-06] Sparse-cadence ritardando dip must NOT be lifted upward by Gaussian smoothing in motor clock or Viterbi."""
    notes: list[NoteEvent] = []
    t = 0.0
    while t < 6.0 - 1e-4:
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=round(t, 4), offsetSec=round(t + 0.09, 4), velocity=82))
        t += 0.115
    # 4.2s sparse cadence ritardando at ~92 BPM (beat ioi = 0.65s) surrounded by 130 BPM motor runs
    for k in range(7):
        tCad = round(6.0 + k * 0.65, 4)
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=tCad, offsetSec=round(tCad + 0.45, 4), velocity=80))
    t = 10.55
    while t < 16.5 - 1e-4:
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=round(t, 4), offsetSec=round(t + 0.09, 4), velocity=82))
        t += 0.115

    clusters = _clusterNoteOnsets(notes)
    fps, hopTg = 100, 25
    nSteps = int(round(16.5 * fps)) // hopTg
    motorCenter, isSparse, hasClock = _estimateMotorSubdivisionClock(
        clusters, 0.0, 16.5, nSteps=nSteps, hopTg=hopTg, fps=fps, priorCenterBpm=130.0
    )
    assert hasClock is True and bool(np.any(isSparse))
    dipMin = float(np.min(motorCenter[isSparse]))
    assert dipMin <= 96.0, f"Motor clock smoothing erased sparse ritardando dip: min={dipMin:.2f} BPM"

    # Viterbi path with a reachable sparse-cadence ritardando dip must preserve minimum <= 96 BPM
    bpms = np.geomspace(60.0, 160.0, 41)
    logBpms = np.log2(bpms)
    scoreMat = np.zeros((24, len(bpms)), dtype=np.float64)
    sparseMask = np.zeros(24, dtype=bool)
    dipBpm = {9: 112.0, 10: 96.0, 11: 92.0, 12: 92.0, 13: 92.0, 14: 96.0, 15: 112.0}
    for k in range(24):
        tgt = dipBpm.get(k, 130.0)
        if k in dipBpm:
            sparseMask[k] = True
        scoreMat[k] = np.exp(-0.5 * ((logBpms - np.log2(tgt)) / 0.11) ** 2)
    vPath = _viterbiTempoPath(scoreMat, bpms, logBpms, sparseMask, False, True)
    assert float(np.min(vPath[sparseMask])) <= 96.0, (
        f"Viterbi smoothing lifted sparse ritardando dip: min={float(np.min(vPath[sparseMask])):.2f} BPM"
    )


def test_ghp01_sparse_cadence_ritardando_not_folded_and_rubato_caps() -> None:
    """[GHP-01] Ritardando 1.72*refBeat must not fold to double-tempo; sparse cap=1.05 & motor/rubato hi=1.24."""
    refBeat = 0.50
    ritPts = np.array([0.0, 0.86, 1.72, 2.58, 3.44], dtype=np.float64)
    ritBpm = _sparseCadenceLocalBpm(ritPts, 1.72, refBeat, 120.0)
    assert 64.0 <= ritBpm <= 75.0, f"1.72x ritardando folded to double-tempo: got {ritBpm:.2f} BPM"

    fastSparsePts = np.arange(0.0, 4.0, 0.40, dtype=np.float64)
    cappedBpm = _sparseCadenceLocalBpm(fastSparsePts, 2.0, refBeat, 120.0)
    assert cappedBpm <= 126.5, f"Sparse cadence overshot 1.05x cap (126 BPM): got {cappedBpm:.2f} BPM"

    notes: list[NoteEvent] = []
    t = 0.0
    while t < 8.0 - 1e-4:
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=round(t, 4), offsetSec=round(t + 0.12, 4), velocity=82))
        t += 0.15
    t = 8.0
    while t < 16.0 - 1e-4:
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=round(t, 4), offsetSec=round(t + 0.09, 4), velocity=86))
        t += 0.115
    clusters = _clusterNoteOnsets(notes)
    motorCenter, _, hasClock = _estimateMotorSubdivisionClock(
        clusters, 0.0, 16.0, nSteps=64, hopTg=25, fps=100, priorCenterBpm=100.0
    )
    assert hasClock is True
    assert float(np.max(motorCenter[36:])) <= 124.5, f"hiM exceeded 1.24x prior: max={float(np.max(motorCenter[36:])):.2f}"


def test_b5_07_rolled_cadence_no_bpm_spike_and_tight_harmonic_fold() -> None:
    """[B5-07] Rolled cadence chords preserve start-to-start IOI, fast bursts do not decimate, & 2.56x ritardando folds by 2 (never 3)."""
    refBeat = 0.50  # 120 BPM
    rolledPts = np.array([
        0.00, 0.05, 0.10,
        0.50, 0.55, 0.60,
        1.00, 1.05, 1.10,
        1.50, 1.55, 1.60,
        2.00, 2.05, 2.10,
    ], dtype=np.float64)
    cadBpm = _sparseCadenceLocalBpm(rolledPts, 1.00, refBeat, 120.0)
    assert 115.0 <= cadBpm <= 122.5, f"Rolled cadence chord stripped roll duration into BPM spike: {cadBpm:.2f}"

    # Slowed 2-beat ritardando (2.56*refBeat = 1.28s): must fold by 2 (~93.8 BPM), NOT by 3 into a 140 BPM phantom speedup!
    rit2BeatPts = np.array([0.0, 1.28, 2.56, 3.84], dtype=np.float64)
    bpmRit2 = _sparseCadenceLocalBpm(rit2BeatPts, 1.92, refBeat, 120.0)
    assert 88.0 <= bpmRit2 <= 99.0, f"Slow 2-beat cadence (2.56x) falsely folded by 3 into speedup: {bpmRit2:.2f}"

    # Slightly brisk 2-beat cadence (1.88*refBeat = 0.94s) folds cleanly by 2
    slowPts = np.array([0.0, 0.94, 1.88, 2.82, 3.76], dtype=np.float64)
    assert 115.0 <= _sparseCadenceLocalBpm(slowPts, 1.88, refBeat, 120.0) <= 125.0

    # Fast motor resumption burst inside sparse window must NOT fabricate fake 0.31s (190 BPM) cadence intervals
    burstMix = np.array([0.00, 1.20, 2.40, 2.75, 2.83, 2.91, 2.99, 3.07, 3.15, 3.23, 3.31, 3.39], dtype=np.float64)
    bpmMix = _sparseCadenceLocalBpm(burstMix, 1.80, refBeat, 120.0)
    assert bpmMix <= 105.0, f"Fast motor burst decimated into fake fast cadence intervals: {bpmMix:.2f}"


def test_cp1b_r02_bilateral_tempo_smoother_zero_overshoot_and_preserves_rit_edge() -> None:
    """[CP1B R-02] Row-stochastic bilateral smoother has zero overshoot and stops Allegro tempo bleeding across a rit. step."""
    from scipy.ndimage import gaussian_filter1d
    from engine.structure.MotorTempoClock import bilateralSmoothTempo1d

    # Sharp changepoint: 10 steps at 128 BPM followed by 10 steps at 92 BPM
    stepCurve = np.array([128.0] * 10 + [92.0] * 10, dtype=np.float64)
    bilat = bilateralSmoothTempo1d(stepCurve, sigmaTime=2.2, sigmaLogBpm=0.08, radius=7)
    gauss = gaussian_filter1d(stepCurve, sigma=2.5, mode="nearest")

    # Zero overshoot invariant (||W||_inf = 1, convex combination in log space)
    assert float(np.min(bilat)) >= 92.0 - 1e-9 and float(np.max(bilat)) <= 128.0 + 1e-9
    # Edge preservation: right after the changepoint (index 10), bilateral stays sharply closer to 92 BPM than isotropic Gaussian!
    assert abs(float(bilat[10]) - 92.0) < 3.0, f"Bilateral smeared across rit. edge: {bilat[10]:.2f}"
    assert abs(float(bilat[10]) - 92.0) < 0.25 * abs(float(gauss[10]) - 92.0)
    # Still smooths small within-regime jitter (+/- 2 BPM)
    noisy = np.array([120.0, 123.0, 118.0, 122.0, 119.0, 121.0, 120.0], dtype=np.float64)
    smNoisy = bilateralSmoothTempo1d(noisy, sigmaTime=1.8, sigmaLogBpm=0.08, radius=6)
    assert float(np.std(smNoisy)) < 0.55 * float(np.std(noisy))




