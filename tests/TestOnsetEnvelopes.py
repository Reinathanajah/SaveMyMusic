from __future__ import annotations

import numpy as np
import pytest

from engine.Schema import NoteEvent
from engine.structure.OnsetEnvelopes import (
    _accumulateSymbolicEnvelopes,
    _buildHarmonicChangeEnvelope,
    _buildHybridEnvelopes,
    _classifyBassClusterRoles,
    _clusterNoteOnsets,
    _coalesceSparseBeatAnchors,
    _computeAcousticOnsetEnv,
    _detectMacroRegimes,
    _smoothAndNormEnv,
    _tagBassClusters,
)

SR = 44100


def _chord(freqsHz: list[float], durSec: float, amp: float = 0.2, sr: int = SR) -> np.ndarray:
    t = np.arange(int(round(durSec * sr)), dtype=np.float64) / float(sr)
    sig = sum(amp * np.sin(2.0 * np.pi * f * t) for f in freqsHz)
    return sig.astype(np.float32)


def test_fx42_harmonic_change_hiss_gate_and_tuning_stability() -> None:
    """[FX42.1] -75 dBFS hiss must yield 0.0 (no 181% spike) while real chord changes stay strong across tunings."""
    rng = np.random.default_rng(42)
    hissOnly = (10.0 ** (-75.0 / 20.0) * rng.standard_normal(3 * SR)).astype(np.float32)
    envPureHiss = _buildHarmonicChangeEnvelope(hissOnly, SR, nFrames=301, fps=100)
    assert np.all(np.isfinite(envPureHiss))
    assert float(np.max(envPureHiss)) == 0.0, f"Pure -75 dBFS hiss spiked envHarm: max={np.max(envPureHiss):.4f}"

    # Hiss [0..2s] + C major [2..4s] + G major [4..6s] + Hiss [6..8s] across A=440, A=432, A=446 Hz
    for ratio in (1.0, 432.0 / 440.0, 446.0 / 440.0):
        leadHiss = (10.0 ** (-75.0 / 20.0) * rng.standard_normal(2 * SR)).astype(np.float32)
        trailHiss = (10.0 ** (-75.0 / 20.0) * rng.standard_normal(2 * SR)).astype(np.float32)
        cMaj = _chord([261.63 * ratio, 329.63 * ratio, 392.00 * ratio], 2.0, amp=0.2)
        gMaj = _chord([196.00 * ratio, 246.94 * ratio, 293.66 * ratio], 2.0, amp=0.2)
        audio = np.concatenate([leadHiss, cMaj, gMaj, trailHiss])
        envH = _buildHarmonicChangeEnvelope(audio, SR, nFrames=801, fps=100)

        hissPeak = max(float(np.max(envH[10:180])), float(np.max(envH[620:790])))
        chordChangePeak = float(np.max(envH[380:425]))
        assert hissPeak == 0.0, f"Hiss leaked into envHarm (ratio={ratio:.4f}): hissPeak={hissPeak:.4f}"
        assert chordChangePeak >= 0.8, (
            f"Real chord change peak collapsed (ratio={ratio:.4f}): peak={chordChangePeak:.4f}"
        )


def test_fx42_alberti_bass_and_solo_treble_produce_nonzero_symdeep() -> None:
    """[FX42.2] Mozart 140 BPM Alberti bass (107ms IOI) & solo violin/flute must produce symDeep > 0."""
    silent = np.zeros(int(5.0 * SR), dtype=np.float32)
    ioi = 60.0 / 140.0 / 4.0  # ~0.1071 s (16th notes @ 140 BPM)

    # Case A: Alberti bass C3-G3-E3-G3 AND middle-register Mozart K.545 C4-G4-E4-G4
    for pattern in ([48, 55, 52, 55], [60, 67, 64, 67]):
        albertiNotes = [
            NoteEvent(
                instrumentId="piano_lh",
                midiPitch=pattern[k % 4],
                onsetSec=round(k * ioi, 4),
                offsetSec=round(k * ioi + 0.09, 4),
                velocity=82,
                source="neural_piano",
            )
            for k in range(32)
        ]
        _, _, envDeep, _, _ = _buildHybridEnvelopes(silent, SR, notes=albertiNotes, fps=100)
        # Check strictly after t=0.35s so it's not just the initial note at t=0
        tailMax = float(np.max(envDeep[35:]))
        assert tailMax > 0.5, f"Alberti bass pattern={pattern} killed symDeep after t=0.35s: max={tailMax:.6f}"

    # Case B: Solo Violin (G3=55..E6=88) and Solo Flute (C4=60..C7=96)
    for instId, pitches in (
        ("violin", [55, 62, 67, 74, 57, 64, 69, 76, 55, 67, 79, 88, 55, 62, 67, 71]),
        ("flute", [60, 67, 72, 79, 62, 69, 74, 81, 60, 72, 84, 96, 60, 64, 67, 72]),
    ):
        trebleNotes = [
            NoteEvent(
                instrumentId=instId,
                midiPitch=p,
                onsetSec=round(k * 0.25, 4),
                offsetSec=round(k * 0.25 + 0.20, 4),
                velocity=80,
                source="neural_orchestra",
            )
            for k, p in enumerate(pitches)
        ]
        clusters = _clusterNoteOnsets(trebleNotes)
        flags, bassIdx = _tagBassClusters(clusters)
        assert len(bassIdx) > 0 and any(flags), f"{instId} produced 0 tagged register anchors"
        _, _, envDeep, _, _ = _buildHybridEnvelopes(silent, SR, notes=trebleNotes, fps=100)
        assert float(np.max(envDeep)) > 0.5, f"{instId} symDeep died: max={np.max(envDeep):.6f}"


def test_fx42_in_rapid_run_resets_after_pause_for_genuine_pickup() -> None:
    """[FX42.2] Sticky inRapidRun must reset after >= 0.5 s pause so a genuine pickup is tagged 'pickup'."""
    notes: list[NoteEvent] = []
    # Rapid bass run: 10 notes every 0.14 s (t=0.00..1.26 s)
    for k in range(10):
        t = round(k * 0.14, 4)
        notes.append(
            NoteEvent(instrumentId="piano_lh", midiPitch=40, onsetSec=t, offsetSec=t + 0.10, velocity=85)
        )
    # Pause of 0.80 s (>= 0.5 s), then genuine dotted-16th pickup (2.06 s) -> landing anchor (2.20 s) -> beat (2.70 s)
    notes.extend(
        [
            NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=2.06, offsetSec=2.16, velocity=82),
            NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=2.20, offsetSec=2.65, velocity=92),
            NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=2.70, offsetSec=3.15, velocity=85),
        ]
    )
    clusters = _clusterNoteOnsets(notes)
    _, roles = _classifyBassClusterRoles(clusters)
    assert roles[10] == "pickup", f"Sticky inRapidRun blocked genuine pickup after 0.80s pause: role={roles[10]!r}"
    assert roles[11] == "anchor"


def test_fx42_frame_collision_accumulates_energy() -> None:
    """[FX42.3] Two distinct clusters colliding on the same envelope frame accumulate energy instead of max-overwriting."""
    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.000, offsetSec=1.10, velocity=80)
    n2 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.004, offsetSec=1.10, velocity=80)
    nSolo = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=3.000, offsetSec=3.10, velocity=80)
    # Pass 3 separate clusters where clusters 0 & 1 collide onto frame 100 at fps=100
    clusters = [(1.000, [n1]), (1.004, [n2]), (3.000, [nSolo])]
    bassFlags = [False, False, False]
    symAll, symBass, _ = _accumulateSymbolicEnvelopes(clusters, bassFlags, {}, nFrames=401, fps=100)
    assert float(symAll[100]) > 1.4 * float(symAll[300]), (
        f"Colliding frame overwritten instead of accumulated: f100={symAll[100]:.4f} vs f300={symAll[300]:.4f}"
    )
    assert float(symBass[100]) > 1.4 * float(symBass[300])


def test_fx42_stereo_nan_and_invalid_rate_guards() -> None:
    """[FX42.3] 2D stereo (N,2)/(2,N) and NaN are handled safely; sr<=0, fps<=0, nFrames<0, 3D raise ValueError."""
    cMaj = _chord([261.63, 329.63, 392.00], 1.5, amp=0.25)
    gMaj = _chord([196.00, 246.94, 293.66], 1.5, amp=0.25)
    mono = np.concatenate([cMaj, gMaj])

    # Stereo (N, 2) and (2, N)
    stereoNC = np.stack([np.zeros_like(mono), mono], axis=1)
    stereoCN = stereoNC.T.copy()
    for arr in (stereoNC, stereoCN):
        ac = _computeAcousticOnsetEnv(arr, SR, nFrames=301, fps=100)
        assert ac.shape == (301,) and np.all(np.isfinite(ac))
        eh = _buildHarmonicChangeEnvelope(arr, SR, nFrames=301, fps=100)
        assert eh.shape == (301,) and np.all(np.isfinite(eh))
        eb, ebass, edeep, aenv, _ = _buildHybridEnvelopes(arr, SR, notes=None, fps=100)
        assert eb.ndim == 1 and np.all(np.isfinite(eb)) and np.all(np.isfinite(aenv))
        assert ebass.shape == eb.shape and edeep.shape == eb.shape

    # NaN / Inf in audio must never poison envelopes
    dirty = mono.copy()
    dirty[100] = np.nan
    dirty[200] = np.inf
    assert np.all(np.isfinite(_computeAcousticOnsetEnv(dirty, SR, nFrames=301, fps=100)))
    assert np.all(np.isfinite(_buildHarmonicChangeEnvelope(dirty, SR, nFrames=301, fps=100)))
    ebDirty, _, _, _, _ = _buildHybridEnvelopes(dirty, SR, notes=None, fps=100)
    assert np.all(np.isfinite(ebDirty))

    # Invalid rates / shapes fail loud with ValueError
    with pytest.raises(ValueError):
        _computeAcousticOnsetEnv(np.zeros((2, 2, 100), dtype=np.float32), SR, nFrames=10, fps=100)
    for badSr in (0, -44100, True):
        with pytest.raises(ValueError):
            _computeAcousticOnsetEnv(mono, badSr, nFrames=100, fps=100)
        with pytest.raises(ValueError):
            _buildHarmonicChangeEnvelope(mono, badSr, nFrames=100, fps=100)
        with pytest.raises(ValueError):
            _buildHybridEnvelopes(mono, badSr, notes=None, fps=100)
    for badFps in (0, -100, True):
        with pytest.raises(ValueError):
            _computeAcousticOnsetEnv(mono, SR, nFrames=100, fps=badFps)
        with pytest.raises(ValueError):
            _buildHarmonicChangeEnvelope(mono, SR, nFrames=100, fps=badFps)
        with pytest.raises(ValueError):
            _buildHybridEnvelopes(mono, SR, notes=None, fps=badFps)
    with pytest.raises(ValueError):
        _computeAcousticOnsetEnv(mono, SR, nFrames=-1, fps=100)
    with pytest.raises(ValueError):
        _buildHarmonicChangeEnvelope(mono, SR, nFrames=-1, fps=100)


def test_fx43_coalesce_sparse_whole_note_fast_tempo_unsorted_and_nan() -> None:
    """[FX43.1] Whole-note 4-beat subdivision, anti-ratchet, >=158 BPM preservation, unsorted cT, and NaN safety."""
    # Case A: 4-beat whole note / fermata (4.0 s @ 60 BPM, > 3.75x) must subdivide into 4 beats
    wholeNoteT = np.array([0.0, 1.0, 2.0, 3.0, 7.0, 8.0, 9.0], dtype=np.float64)
    expWhole, subWhole = _coalesceSparseBeatAnchors(wholeNoteT)
    assert isinstance(expWhole, np.ndarray) and isinstance(subWhole, np.ndarray)
    assert float(np.max(np.diff(expWhole))) <= 1.25, f"4-beat whole note left hole: {expWhole}"
    assert len(expWhole) == 10

    # Case B: Audit #78 TEST 6a ratchet — 67 BPM (0.90s), rubato 1.50s, then 2.40s whole note must subdivide
    ratchetT = np.array([0.0, 0.90, 1.80, 2.70, 4.20, 6.60, 7.50], dtype=np.float64)
    expRatchet, _ = _coalesceSparseBeatAnchors(ratchetT)
    assert float(np.max(np.diff(expRatchet))) <= 1.60, f"localRef ratchet failed to subdivide 2.40s: {expRatchet}"

    # Case C: Fast tempos 160-190 BPM (dt=0.375s & 0.333s) must NOT be halved to 80-95 BPM
    for dt in (0.375, 0.333):
        fastT = np.arange(12, dtype=np.float64) * dt
        expFast, _ = _coalesceSparseBeatAnchors(fastT)
        assert len(expFast) == 12, f"Fast tempo dt={dt} halved: got {len(expFast)} beats"
        assert abs(float(np.median(np.diff(expFast))) - dt) < 0.02

    # Case D: Unsorted cT must sort cleanly
    unsortedT = np.array([3.0, 0.0, 2.0, 1.0, 4.0], dtype=np.float64)
    expUnsorted, _ = _coalesceSparseBeatAnchors(unsortedT)
    assert np.all(np.diff(expUnsorted) > 0)
    assert len(expUnsorted) == 5

    # Case E: NaN/Inf must never coerce to 1.75s or leak non-finite outputs
    allNan = np.array([np.nan, np.nan, np.inf], dtype=np.float64)
    expNan, subNan = _coalesceSparseBeatAnchors(allNan)
    assert len(expNan) == 0 and len(subNan) == 0

    mixedNan = np.array([0.0, np.nan, 1.0, 2.0, 3.0], dtype=np.float64)
    expMixed, subMixed = _coalesceSparseBeatAnchors(mixedNan)
    assert np.all(np.isfinite(expMixed)) and np.all(np.isfinite(subMixed))
    assert len(expMixed) == 4


def test_fx43_detect_macro_regimes_tail_grand_pause_rrate_and_andante_presto() -> None:
    """[FX43.2] No grand-pause false split, no tail truncation, no 15x rRate inflation, detects Andante->Presto."""
    dummyEnv = np.zeros(2401, dtype=np.float64)

    def _clustersAt(times: list[float]) -> list[tuple[float, list[NoteEvent]]]:
        return [
            (t, [NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=t, offsetSec=t + 0.08, velocity=80)])
            for t in times
        ]

    # Case A: Grand pause 4.0s inside uniform 5.0 Hz Allegro must NOT false-split
    allegroTimes = [round(k * 0.2, 4) for k in range(50)] + [round(14.0 + k * 0.2, 4) for k in range(50)]
    regPause = _detectMacroRegimes(24.0, _clustersAt(allegroTimes), dummyEnv, fps=100)
    assert len(regPause) == 1, f"4.0s grand pause triggered false regime split: {regPause}"
    assert regPause[0][0] == 0.0 and regPause[-1][1] == 24.0

    # Case B: 15s sparse piece with 4-note ornament in 0.3s must NOT inflate rRate 15x to 4.0 Hz
    ornTimes = [5.0, 5.1, 5.2, 5.3]
    regOrn = _detectMacroRegimes(15.0, _clustersAt(ornTimes), np.zeros(1501, dtype=np.float64), fps=100)
    assert len(regOrn) == 1
    assert regOrn[0][2] < 1.0, f"Short ornament inflated rRate: {regOrn[0][2]:.3f} Hz"

    # Case C: Andante (2.2 Hz) -> Presto (9.0 Hz) transition at t=12s must be detected (not blind!)
    andanteTimes = [round(k / 2.2, 4) for k in range(26)]  # 0..11.36s
    prestoTimes = [round(12.0 + k / 9.0, 4) for k in range(108)]  # 12.0..23.89s
    regAndPre = _detectMacroRegimes(24.0, _clustersAt(andanteTimes + prestoTimes), dummyEnv, fps=100)
    assert len(regAndPre) == 2, f"Missed Andante(2.2Hz)->Presto(9.0Hz) transition: {regAndPre}"
    assert 10.5 <= regAndPre[0][1] <= 13.5
    assert regAndPre[-1][1] == 24.0

    # Case D: Transition leaving a short tail (e.g. t=18.5s on 20.0s) must NEVER drop the tail [18.5, 20.0]
    slowEndTimes = [round(k * 1.0, 4) for k in range(18)] + [round(18.5 + k * 0.12, 4) for k in range(10)]
    regTail = _detectMacroRegimes(20.0, _clustersAt(slowEndTimes), np.zeros(2001, dtype=np.float64), fps=100)
    assert regTail[0][0] == 0.0 and regTail[-1][1] == 20.0, f"Tail truncated before durationSec: {regTail}"


def test_fx43_acoustic_phase_alignment_and_zero_t0_double_peak() -> None:
    """[FX43.3] Acoustic onset phase aligns <=10 ms with symbolic onsetSec & t=0 has no 1.90x reflection spike."""
    fps = 100
    durSec = 3.0
    audio = np.zeros(int(durSec * SR), dtype=np.float32)
    onsets = (0.5, 1.0, 1.5, 2.0)
    for tOn in onsets:
        i0 = int(round(tOn * SR))
        t = np.arange(int(0.25 * SR), dtype=np.float64) / float(SR)
        env = np.minimum(1.0, t / 0.004) * np.exp(-t / 0.10)
        tone = (0.35 * env * (np.sin(2.0 * np.pi * 440.0 * t) + 0.5 * np.sin(2.0 * np.pi * 880.0 * t))).astype(
            np.float32
        )
        audio[i0 : i0 + len(tone)] += tone

    audioEnv = _computeAcousticOnsetEnv(audio, SR, nFrames=int(durSec * fps) + 1, fps=fps)
    for tOn in onsets:
        lo, hi = int((tOn - 0.06) * fps), int((tOn + 0.06) * fps)
        peakT = (lo + int(np.argmax(audioEnv[lo:hi]))) / float(fps)
        errMs = abs(peakT - tOn) * 1000.0
        assert errMs < 8.0, f"Acoustic onset phase lag at {tOn}s: peak={peakT:.3f}s (err={errMs:.1f}ms)"

    # Equal impulses at t=0 (idx=0) and t=2.0s (idx=200) must NOT double-peak 1.90x at idx=0
    imp = np.zeros(301, dtype=np.float64)
    imp[0] = 1.0
    imp[200] = 1.0
    sm = _smoothAndNormEnv(imp, sigma=2.2)
    assert abs(float(sm[0]) - float(sm[200])) / max(1e-9, float(sm[200])) < 0.05, (
        f"Edge reflection double-peak at t=0: sm[0]={sm[0]:.4f} vs sm[200]={sm[200]:.4f}"
    )

    # Soft pp impulse (vel=14 -> raw ~0.05) must still normalize cleanly (no 105x collapse)
    soft = np.zeros(301, dtype=np.float64)
    soft[100] = 0.05
    smSoft = _smoothAndNormEnv(soft, sigma=2.2)
    assert float(np.max(smSoft)) >= 0.8


def test_rf2b2_01_02_detect_macro_regimes_guards_short_audio_and_narrow_reject_suppression() -> None:
    """[RF2B2-01/02] Guard non-finite/<=0 durationSec, compute audio-only rate for <12s, and narrow rejected suppression."""
    dummyEnv = np.zeros(1001, dtype=np.float64)
    for badDur in (0.0, -5.0, float("nan"), float("inf")):
        assert _detectMacroRegimes(badDur, [], dummyEnv, fps=100) == []

    # RF2B2-01: Audio-only < 12s (10s @ 2.0 Hz = 20 peaks) must report non-zero acoustic onset rate
    audioEnv10 = np.zeros(1001, dtype=np.float64)
    for k in range(20):
        idx = int(round((0.25 + k * 0.50) * 100))
        if idx < len(audioEnv10):
            audioEnv10[idx] = 1.0
    regShort = _detectMacroRegimes(10.0, [], audioEnv10, fps=100)
    assert len(regShort) == 1 and regShort[0][2] >= 1.5, f"Audio-only <12s returned bogus rate: {regShort}"

    # RF2B2-02: Rejected grand-pause candidate near t=10s must NOT suppress a real slow->fast transition 6s later (t=16s)
    # [0..5s]: slow 1.0 Hz, [5..8.5s]: 3.5s grand pause, [8.5..16s]: slow 1.0 Hz, [16..28s]: fast 6.0 Hz
    # Actually make a stronger false jump at t=10s: fast 8Hz [0..6s], 4s pause [6..10s], fast 8Hz [10..16s], slow 1Hz [16..28s]
    def _cl(ts: list[float]) -> list[tuple[float, list[NoteEvent]]]:
        return [(t, [NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=t, offsetSec=t + 0.05, velocity=80)]) for t in ts]

    seg1 = [round(k * 0.125, 4) for k in range(48)]            # 0.0..5.875s (8 Hz)
    seg2 = [round(10.0 + k * 0.125, 4) for k in range(48)]     # 10.0..15.875s (8 Hz; 4.125s pause -> huge jump score ~22.8 at t=10s, rejected!)
    seg3 = [round(16.5 + k * 0.80, 4) for k in range(15)]      # 16.5..27.7s (1.25 Hz; real transition at t=16s, score ~6.4 < 22.8!)
    regNar = _detectMacroRegimes(28.0, _cl(seg1 + seg2 + seg3), np.zeros(2801, dtype=np.float64), fps=100)
    assert len(regNar) >= 2, f"Rejected +-10s suppression blinded real transition at t=16s: {regNar}"
    assert any(14.5 <= r[1] <= 17.5 for r in regNar[:-1]), f"Expected boundary near 16s, got {regNar}"


def test_rf3b2_02_coalesce_sparse_preserves_final_fermata_without_virtual_split() -> None:
    """[RF3B2-02] Do not split the final fermata/ritardando span at the end of a sparse regime into extra virtual beats."""
    kissinLento = np.array(
        [
            0.817, 1.638, 2.220, 2.431, 3.279,
            4.135, 5.102, 6.295, 8.911,
            9.852, 10.477, 10.757, 10.779, 11.643,
            12.635, 12.671, 13.655, 15.081, 16.762,
        ],
        dtype=np.float64,
    )
    anc, _ = _coalesceSparseBeatAnchors(kissinLento)
    assert len(anc) == 16, f"Final fermata span split into extra virtual beat(s): len={len(anc)}, anc={anc.tolist()}"
    assert any(7.2 <= float(t) <= 8.0 for t in anc), f"Interior Bar-2 half-note subdivision lost: {anc.tolist()}"
    assert not any(15.2 < float(t) < 16.6 for t in anc), f"Spurious virtual beat inside final span: {anc.tolist()}"

    longFermata = np.array(list(kissinLento[:-1]) + [18.581], dtype=np.float64)
    ancLong, _ = _coalesceSparseBeatAnchors(longFermata)
    assert len(ancLong) == 16, f"Stretched 3.5s final fermata inflated beat count to {len(ancLong)}: {ancLong.tolist()}"


def test_ghp02_long_piece_tail_margin_and_lento_local_ref() -> None:
    """[GHP-02] Long pieces (span>=30s) keep 12s coda tail margin; Lento medBeat>=0.70s preserves rubato localRef."""
    from engine.structure.OnsetEnvelopes import _computeDensityJumpScores

    allegro = np.arange(0.0, 72.0, 1.0 / 6.0, dtype=np.float64)
    coda = np.arange(72.0, 80.5, 1.0, dtype=np.float64)
    cTimes = np.concatenate([allegro, coda])
    tGrid = np.arange(0.0, 80.5, 0.25, dtype=np.float64)
    scores = _computeDensityJumpScores(cTimes, tGrid, win=4.0)
    tailScores = scores[tGrid >= 68.5]
    assert float(np.max(tailScores)) == 0.0, f"Coda allargando triggered false tail jump: max={float(np.max(tailScores)):.2f}"

    lentoRubato = np.array([0.0, 1.0, 2.0, 3.0, 4.30, 6.18, 7.18], dtype=np.float64)
    anc, _ = _coalesceSparseBeatAnchors(lentoRubato)
    assert len(anc) == len(lentoRubato), f"Lento expressive 1.88s beat after 1.30s rubato falsely split: {anc.tolist()}"


def test_fermata_adagio_hold_caps_virtual_beats_and_preserves_tempo_band() -> None:
    fermataT = np.array([0.0, 1.0, 2.0, 3.0, 9.5, 10.5, 11.5, 12.5], dtype=np.float64)
    anc, subIois = _coalesceSparseBeatAnchors(fermataT)
    holdBeats = [t for t in anc if 3.0 < float(t) < 9.5]
    assert len(holdBeats) == 3, f"6.5s fermata hold should insert 3 interior beats (4-beat cap), got {len(holdBeats)}"
    assert len(subIois) > 0 and float(np.max(subIois)) <= 1.35


def test_detect_macro_regimes_slow_to_moderate_sustained_without_brief_false_split() -> None:
    """Detect sustained Largo(0.8Hz)->Moderato(2.4Hz) transition while rejecting brief 2.5s cadence flourishes."""
    def _cl(ts: list[float]) -> list[tuple[float, list[NoteEvent]]]:
        return [(t, [NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=t, offsetSec=t + 0.08, velocity=80)]) for t in ts]

    largo = [round(k * 1.25, 4) for k in range(16)]             # 0..18.75s (0.8 Hz)
    moderato = [round(20.0 + k * 0.40, 4) for k in range(50)]  # 20..39.6s (2.5 Hz)
    regSust = _detectMacroRegimes(42.0, _cl(largo + moderato), np.zeros(4201, dtype=np.float64), fps=100)
    assert len(regSust) == 2, f"Missed sustained Largo->Moderato regime jump: {regSust}"
    assert 17.5 <= regSust[0][1] <= 21.5

    # Brief 2.4s flourish inside uniform 1.2 Hz piece must NOT split regimes
    steady1 = [round(k * 0.80, 4) for k in range(15)]           # 0..11.2s
    flourish = [round(12.0 + k * 0.30, 4) for k in range(8)]    # 12.0..14.1s
    steady2 = [round(14.9 + k * 0.80, 4) for k in range(25)]    # 14.9..34.1s
    regBrief = _detectMacroRegimes(36.0, _cl(steady1 + flourish + steady2), np.zeros(3601, dtype=np.float64), fps=100)
    assert len(regBrief) == 1, f"Brief 2.4s flourish triggered false regime split: {regBrief}"


def test_refine_regime_cliff_fast_to_slow_advances_to_arrival_downbeat() -> None:
    """Fast-to-slow regime cliff must snap to the slow arrival note, not the final 16th note preceding it."""
    from engine.structure.OnsetEnvelopes import _refineRegimeCliffTime

    cTimes = np.array(
        [42.00, 42.14, 42.30, 42.44, 42.59, 42.74, 42.94, 43.04, 43.23, 44.40, 45.01, 45.60, 46.21, 46.81],
        dtype=np.float64,
    )
    tSplit = _refineRegimeCliffTime(cTimes, 43.00)
    assert abs(tSplit - 43.23) < 1e-6, f"Fast-to-slow cliff trapped on final 16th note: got {tSplit}"

