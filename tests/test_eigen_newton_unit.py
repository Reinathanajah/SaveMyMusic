"""Unit tests for FX65 (Audit #32): EigenNewton multi-window missing notes, cross-bar dedup, treble >=105, & bass H1/H2 parity."""
from __future__ import annotations

import librosa
import numpy as np
import pytest

from engine.Config import CQTConfig, loadPreset
from engine.Schema import NoteEvent, ResidualBar
from engine.spectral.EigenModels import MissingNoteEigenCandidate, SpuriousNoteEigenCandidate
from engine.spectral.EigenNewton import (
    _EigenContext,
    _detectMissingInBar,
    _evaluateSpuriousNote,
    _harmonicCombHits,
    _isSympatheticOvertone,
    _observedNoteEnergy,
    _pairSwapCandidates,
)


class _StubHotDb:
    def __init__(self, T: int, coherence: float = 0.85, fluxVal: float = 3.0) -> None:
        self.coherence = coherence
        self.transientFlux = np.full(T, fluxVal, dtype=np.float32)

    def pitchPhaseCoherence(self, midiPitch: int, f0: int, f1: int) -> float:
        return self.coherence


def _makeCtx(
    Vo: np.ndarray,
    vPred: np.ndarray,
    pitches: list[int],
    fsec: float = 0.02,
    coherence: float = 0.85,
) -> _EigenContext:
    cqtCfg = CQTConfig()
    nBins, T = Vo.shape
    bpo = float(cqtCfg.binsPerOctave)
    fminHz = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    wPitch = np.zeros((nBins, 88), dtype=np.float64)
    pitchHasCol = np.zeros(88, dtype=bool)
    for p in pitches:
        b = int(round((p - 21) * (bpo / 12.0)))
        if 0 <= b < nBins:
            wPitch[max(0, b - 1) : min(nBins, b + 2), p - 21] = 1.0
            wPitch[:, p - 21] /= np.linalg.norm(wPitch[:, p - 21]) + 1e-12
            pitchHasCol[p - 21] = True
    return _EigenContext(
        hotDb=_StubHotDb(T=T, coherence=coherence, fluxVal=3.0),  # type: ignore[arg-type]
        Vo=Vo,
        vPred=vPred,
        rSigned=Vo - vPred,
        nBins=nBins,
        T=T,
        wPitch=wPitch,
        pitchHasCol=pitchHasCol,
        fsec=fsec,
        fluxMed=1.0,
        noiseFloor=1e-4,
        bpo=bpo,
        fminHz=fminHz,
    )


def _paintTone(mat: np.ndarray, ctx: _EigenContext, pitch: int, f0: int, f1: int, amp: float = 1.0) -> None:
    f0Hz = float(librosa.midi_to_hz(pitch))
    for hk, mult in ((1, 1.0), (2, 0.5), (3, 0.3)):
        bk = ctx.hzBin(f0Hz * hk)
        if 0 <= bk < ctx.nBins:
            mat[max(0, bk - 1) : min(ctx.nBins, bk + 2), f0:f1] = np.maximum(
                mat[max(0, bk - 1) : min(ctx.nBins, bk + 2), f0:f1], amp * mult
            )


def test_fx65_multi_window_repeated_same_pitch_and_top_k_not_blocked_by_argmax() -> None:
    """[FX65.1] Repeated same-pitch missing notes in 1 bar both detected & existing argmax does not blind 2nd pitch."""
    preset = loadPreset("solo_piano")
    nBins, T, fsec = 288, 60, 0.02  # 1.2s bar
    Vo = np.full((nBins, T), 1e-5, dtype=np.float64)
    vPred = np.full((nBins, T), 1e-5, dtype=np.float64)
    ctx = _makeCtx(Vo, vPred, pitches=[60, 64], fsec=fsec, coherence=0.88)

    # Two distinct repeated C4 (60) attacks separated by 0.30s (frames 6..12 and 21..27), with silent gap between
    _paintTone(Vo, ctx, 60, 6, 12, amp=1.0)
    _paintTone(Vo, ctx, 60, 21, 27, amp=1.0)
    # Stronger E4 (64) ALREADY in score overlapping the 1st window (must not blind C4 via single argmax!)
    _paintTone(Vo, ctx, 64, 6, 12, amp=1.5)
    ctx.rSigned = Vo - vPred

    rb = ResidualBar(measureNumber=1, startSec=0.0, endSec=1.2, cqtResidual=0.8, confidence=0.2, flagged=True)
    existing = [(0, NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.12, offsetSec=0.30, velocity=85))]
    missingCands: list[MissingNoteEigenCandidate] = []
    _detectMissingInBar(ctx, rb, 0, T, existing, preset, missingCands)

    c4Hits = [c for c in missingCands if c.midiPitch == 60]
    assert len(c4Hits) == 2, f"Expected 2 consecutive C4 missing notes, got {len(c4Hits)}: {c4Hits}"

    # Sympathetic overtone guard ignores whisper-quiet pp bass (vel=20) while blocking loud bass (vel=90)
    ppBass = [(0, NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=0.5, velocity=20, rawVelocity=20))]
    ffBass = [(0, NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=0.5, velocity=90, rawVelocity=90))]
    assert _isSympatheticOvertone(ppBass, 60, 0.1) is False
    assert _isSympatheticOvertone(ffBass, 60, 0.1) is True


def test_fx65_cross_bar_duplicate_note_index_deduplicated_strongest_evidence() -> None:
    """[FX65.2] Duplicate noteIndex from +-50ms bar overlap must collapse to strongest evidence & never double-swap."""
    from engine.spectral import EigenNewton as enMod

    assert hasattr(enMod, "_dedupSpuriousCandidates"), "Missing _dedupSpuriousCandidates helper"
    weak = SpuriousNoteEigenCandidate(
        noteIndex=5, measureNumber=2, instrumentId="piano_rh", midiPitch=66,
        onsetSec=1.0, offsetSec=1.3, velocity=80, deficitDb=-6.5, h1SupportRatio=0.07, phaseCoherence=0.45, confidence=0.62,
    )
    strong = SpuriousNoteEigenCandidate(
        noteIndex=5, measureNumber=1, instrumentId="piano_rh", midiPitch=66,
        onsetSec=1.0, offsetSec=1.3, velocity=80, deficitDb=-16.0, h1SupportRatio=0.005, phaseCoherence=0.10, confidence=0.95,
    )
    deduped = enMod._dedupSpuriousCandidates([weak, strong])
    assert len(deduped) == 1 and deduped[0].confidence == pytest.approx(0.95) and deduped[0].deficitDb == pytest.approx(-16.0)

    # Even if raw duplicate spurious candidates are passed directly to _pairSwapCandidates, never emit 2 swaps for noteIndex=5
    m1 = MissingNoteEigenCandidate(
        measureNumber=1, onsetSec=1.01, offsetSec=1.3, midiPitch=67, suggestedInstrumentId="piano_rh",
        surplusDb=12.0, harmonicCombScore=0.9, phaseCoherence=0.9, transientFluxRatio=3.0, confidence=0.9,
    )
    m2 = MissingNoteEigenCandidate(
        measureNumber=2, onsetSec=1.02, offsetSec=1.3, midiPitch=65, suggestedInstrumentId="piano_rh",
        surplusDb=10.0, harmonicCombScore=0.85, phaseCoherence=0.85, transientFluxRatio=2.5, confidence=0.85,
    )
    swaps = _pairSwapCandidates([weak, strong], [m1, m2])
    swapNoteIndices = [sw.noteIndex for sw in swaps]
    assert len(swapNoteIndices) == len(set(swapNoteIndices)) == 1
    assert swaps[0].toPitch == 67  # paired with strongest evidence (measure 1, conf=0.95)


def test_fx65_treble_midi_105_to_108_detectable() -> None:
    """[FX65.3] Extreme treble MIDI 105..108 (H2/H3 above CQT ceiling) must remain detectable."""
    preset = loadPreset("solo_piano")
    nBins, T, fsec = 288, 30, 0.02
    Vo = np.full((nBins, T), 1e-5, dtype=np.float64)
    vPred = np.full((nBins, T), 1e-5, dtype=np.float64)
    ctx = _makeCtx(Vo, vPred, pitches=[108], fsec=fsec, coherence=0.9)
    _paintTone(Vo, ctx, 108, 6, 14, amp=1.0)
    ctx.rSigned = Vo - vPred

    comb = _harmonicCombHits(ctx, 108, 6, 14, barPeak=1.0)
    assert comb >= 0.65, f"MIDI 108 comb score capped below 0.65 threshold: {comb:.3f}"

    rb = ResidualBar(measureNumber=1, startSec=0.0, endSec=0.6, cqtResidual=0.8, confidence=0.2, flagged=True)
    missingCands: list[MissingNoteEigenCandidate] = []
    _detectMissingInBar(ctx, rb, 0, T, [], preset, missingCands)
    assert any(c.midiPitch == 108 for c in missingCands), f"Failed to detect missing treble C8 (108): {missingCands}"


def test_fx65_bass_h1_h2_domain_parity_obs_vs_pred() -> None:
    """[FX65.3] For bass midiPitch <= 48, obsE and predE must both evaluate the same H1/H2 domain."""
    nBins, T, fsec = 288, 30, 0.02
    Vo = np.full((nBins, T), 1e-5, dtype=np.float64)
    vPred = np.full((nBins, T), 1e-5, dtype=np.float64)
    ctx = _makeCtx(Vo, vPred, pitches=[36], fsec=fsec, coherence=0.2)
    bH1 = ctx.midiBin(36)
    bH2 = ctx.hzBin(2.0 * float(librosa.midi_to_hz(36)))

    # 1. Identical H2-dominant bass signal in Vo and vPred -> obsE must equal predE (0 dB mismatch)
    Vo[bH1, :] = 0.05
    Vo[bH2, :] = 0.80
    vPred[bH1, :] = 0.05
    vPred[bH2, :] = 0.80
    bassNote = NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.1, offsetSec=0.4, velocity=70, rawVelocity=70)
    obsE, predE, _, _ = _observedNoteEnergy(ctx, bassNote, 5, 15)
    assert obsE == pytest.approx(predE, rel=1e-4), f"Bass H1/H2 domain mismatch: obsE={obsE:.4f} vs predE={predE:.4f}"

    # 2. Ghost bass note where vPred has strong H2 (0.80) and weak H1 (0.01) while Vo is vacuum (1e-5)
    Vo[:, :] = 1e-5
    Vo[100, :] = 1.0  # barPeakObs = 1.0 elsewhere
    vPred[:, :] = 1e-5
    vPred[bH1, :] = 0.01
    vPred[bH2, :] = 0.80
    rb = ResidualBar(measureNumber=1, startSec=0.0, endSec=0.6, cqtResidual=0.8, confidence=0.2, flagged=True)
    cand = _evaluateSpuriousNote(ctx, rb, 0, bassNote, barPeakObs=1.0, codecProfile="none")
    assert cand is not None and cand.deficitDb <= -12.0


def test_fx66_select_audit_bars_meter_stratified_and_flagged_only() -> None:
    """[FX66.1] _selectAuditBars respects 4.0/timeSigDen (6/8, 3/8), stratifies across long pieces, & filters clean bars."""
    from engine.Schema import CandidateNoteGraph
    from engine.spectral.EigenNewton import _selectAuditBars

    # 40 bars of 6/8 at 120 BPM -> 1.5s per bar (60.0s total)
    gLong68 = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=6, timeSigDen=8, durationSec=60.0, notes=[]
    )
    bars68 = _selectAuditBars(gLong68, flaggedBars=None, maxBarsToAudit=12)
    assert len(bars68) == 12
    assert (bars68[0].endSec - bars68[0].startSec) == pytest.approx(1.5, abs=1e-3)
    assert bars68[-1].measureNumber >= 35, f"Blindly truncated to first 12 bars: last={bars68[-1].measureNumber}"

    # 3/8 at 120 BPM -> 0.75s per bar
    g38 = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=3, timeSigDen=8, durationSec=3.0, notes=[]
    )
    bars38 = _selectAuditBars(g38, flaggedBars=None, maxBarsToAudit=12)
    assert len(bars38) == 4 and (bars38[0].endSec - bars38[0].startSec) == pytest.approx(0.75, abs=1e-3)

    # Clean unflagged bars should be filtered out
    cleanBars = [ResidualBar(measureNumber=i + 1, startSec=float(i), endSec=float(i + 1), cqtResidual=0.05, confidence=0.95, flagged=False) for i in range(4)]
    assert _selectAuditBars(g38, flaggedBars=cleanBars, maxBarsToAudit=12) == []
    assert _selectAuditBars(g38, flaggedBars=None, maxBarsToAudit=0) == []


def test_fx66_suggest_instrument_empty_preset_tessitura_and_bowed_strings_vibrato() -> None:
    """[FX66.1] _suggestInstrument guards empty preset, uses tessitura/active notes, & bowed_strings passes vibrato archetype."""
    from types import SimpleNamespace
    from engine.Schema import InstrumentationPreset, InstrumentSpec
    from engine.spectral.EigenNewton import _suggestInstrument

    # 1. Empty preset must not crash IndexError
    emptyPreset = SimpleNamespace(instruments=[])
    assert isinstance(_suggestInstrument(emptyPreset, 60), str)  # type: ignore[arg-type]

    # 2. Multi-instrument strings preset: C4 (60) should match viola (center 60) or active bar cello/viola, NOT blindly playable[0]=violin!
    stringsPreset = InstrumentationPreset(
        name="test_strings",
        instruments=[
            InstrumentSpec(id="violin", name="Violin", abbreviation="Vln.", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=103),
            InstrumentSpec(id="viola", name="Viola", abbreviation="Vla.", family="strings", musicxmlSound="strings.viola", midiProgram=42, midiMin=48, midiMax=84),
            InstrumentSpec(id="cello", name="Cello", abbreviation="Vc.", family="strings", musicxmlSound="strings.cello", midiProgram=43, midiMin=36, midiMax=76),
        ],
    )
    # Pitch 56 is in all 3 ranges (violin 55..103, viola 48..84, cello 36..76) -> cello center=56 (exact!), NOT violin!
    assert _suggestInstrument(stringsPreset, 56) == "cello"

    # 3. Bowed strings passes archetype="bowed_strings" to pitchPhaseCoherence
    seenArchetypes: list[str] = []

    class _SpyHotDb:
        transientFlux = np.full(30, 3.0, dtype=np.float32)

        def pitchPhaseCoherence(self, midiPitch: int, f0: int, f1: int, archetype: str = "hammered_plucked_poly") -> float:
            seenArchetypes.append(archetype)
            return 0.15 if archetype == "bowed_strings" else 0.90

    nBins, T, fsec = 288, 30, 0.02
    Vo = np.full((nBins, T), 1e-5, dtype=np.float64)
    Vo[10, :] = 1.0
    vPred = np.full((nBins, T), 0.5, dtype=np.float64)
    ctx = _makeCtx(Vo, vPred, pitches=[64], fsec=fsec)
    ctx.hotDb = _SpyHotDb()  # type: ignore[assignment]
    rb = ResidualBar(measureNumber=1, startSec=0.0, endSec=0.6, cqtResidual=0.8, confidence=0.2, flagged=True)
    vlnNote = NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=0.1, offsetSec=0.4, velocity=80, rawVelocity=80)
    cand = _evaluateSpuriousNote(ctx, rb, 0, vlnNote, barPeakObs=1.0, codecProfile="none")
    assert cand is not None
    assert "bowed_strings" in seenArchetypes, f"Expected archetype='bowed_strings' for violin, got {seenArchetypes}"


def test_fx66_no_double_codec_weighting_and_robust_noise_floor_and_sustain_norm() -> None:
    """[FX66.2] Eliminate weights^2 double-weighting in eProj, respect sustainCqtNorm, & prevent p25 noiseFloor collapse."""
    from types import SimpleNamespace
    from engine.spectral.EigenNewton import _buildEigenContext, _buildPitchEigenmodes
    from engine.spectral.GaussNewtonSolver import GaussNewtonAcousticSolution

    nBins, T = 120, 40
    # Two-bin template for pitch 60: low bin 20 (weight 1.0) and high bin 100 (weight 0.25)
    wS = np.zeros((nBins, 1), dtype=np.float32)
    wS[20, 0] = 1.0
    wS[100, 0] = 1.0
    weights = np.ones(nBins, dtype=np.float64)
    weights[100] = 0.25
    wPitch, _ = _buildPitchEigenmodes([("piano_rh", 60)], wS, weights, nBins)
    # wPitch must NOT multiply by codec weights (otherwise wPitch.T @ ((Vo - vPred) * weights) becomes weights^2!)
    assert abs(float(wPitch[100, 60 - 21]) - float(wPitch[20, 60 - 21])) < 1e-6, (
        f"Double weighting weights^2 still present in wPitch: low={wPitch[20, 39]:.4f}, high={wPitch[100, 39]:.4f}"
    )

    # Sparse recording (90% zeros) must not collapse noiseFloor to 1e-6
    Vo = np.zeros((nBins, T), dtype=np.float64)
    Vo[20:24, 5:9] = 10.0  # sparse strong notes
    vDry = Vo.copy()
    vWet = np.zeros_like(Vo)
    cqtCfg = CQTConfig()
    freqs = 27.5 * (2.0 ** (np.arange(nBins, dtype=np.float64) / float(cqtCfg.binsPerOctave)))
    hotDbStub = SimpleNamespace(cqtFreqsHz=freqs, transientFlux=np.ones(T, dtype=np.float32), frameDurationSec=0.02)
    gn = GaussNewtonAcousticSolution(
        alphaDry=1.0, betaWet=0.0, lowShelfDb=0.0, midGainDb=0.0, trebleShelfDb=0.0,
        velocityGamma=1.0, objectiveBefore=0.2, objectiveAfter=0.1, relativeImprovementPct=50.0, iterations=2, converged=True,
    )
    ctx = _buildEigenContext(hotDbStub, cqtCfg, gn, Vo, vDry, vWet, weights, [("piano_rh", 60)], wS)  # type: ignore[arg-type]
    assert ctx.noiseFloor > 1e-3, f"Sparse recording collapsed noiseFloor to {ctx.noiseFloor}"


def test_fx66_empty_t_zero_partial_override_nan_float16_overflow_and_dead_imports() -> None:
    """[FX66.3] Guard T==0/NaN, fail-loud partial override, clamp float16 overflow, & drop dead pydantic imports."""
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from engine.Schema import CandidateNoteGraph
    from engine.spectral.EigenNewton import (
        _buildEigenContext,
        _captureEigenPitchEnergy,
        analyzeEigenAnomaliesAndGaussNewton,
    )
    from engine.spectral.GaussNewtonSolver import GaussNewtonAcousticSolution

    # 1. Dead imports BaseModel/Field removed from EigenNewton.py
    src = Path("engine/spectral/EigenNewton.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert "BaseModel" not in imported and "Field" not in imported, f"Dead pydantic imports remain: {imported & {'BaseModel', 'Field'}}"

    # 2. float16 overflow clamp (> 65504 -> finite <= 65000, not inf) & NaN sanitization
    nBins, T = 288, 12
    Vo = np.full((nBins, T), 1e6, dtype=np.float64)
    Vo[0, 0] = float("nan")
    vPred = np.full((nBins, T), 1e6, dtype=np.float64)
    ctx = _makeCtx(Vo, vPred, pitches=[60])
    captured = _captureEigenPitchEnergy(ctx)
    assert captured.dtype == np.float16
    assert np.all(np.isfinite(captured)), "float16 overflow/NaN leaked into eigenPitchEnergy!"

    # 3. T == 0 empty spectrogram does not crash _buildEigenContext or _captureEigenPitchEnergy
    cqtCfg = CQTConfig()
    freqs = 27.5 * (2.0 ** (np.arange(nBins, dtype=np.float64) / float(cqtCfg.binsPerOctave)))
    hotEmpty = SimpleNamespace(cqtFreqsHz=freqs, transientFlux=np.zeros(0, dtype=np.float32), frameDurationSec=0.02)
    gn = GaussNewtonAcousticSolution(
        alphaDry=1.0, betaWet=0.0, lowShelfDb=0.0, midGainDb=0.0, trebleShelfDb=0.0,
        velocityGamma=1.0, objectiveBefore=0.0, objectiveAfter=0.0, relativeImprovementPct=0.0, iterations=0, converged=False,
    )
    emptyArr = np.zeros((nBins, 0), dtype=np.float64)
    ctxEmpty = _buildEigenContext(hotEmpty, cqtCfg, gn, emptyArr, emptyArr, emptyArr, np.ones(nBins), [], np.zeros((nBins, 0)))  # type: ignore[arg-type]
    capEmpty = _captureEigenPitchEnergy(ctxEmpty)
    assert capEmpty.shape == (2, 88, 0)

    # 4. Partial override (dry without wet) fails loud with ValueError
    preset = loadPreset("solo_piano")
    graph = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=2.0, notes=[])
    with pytest.raises(ValueError):
        analyzeEigenAnomaliesAndGaussNewton(
            graph=graph, hotDb=hotEmpty, preset=preset, store=None, cqtCfg=cqtCfg,  # type: ignore[arg-type]
            vSynDryOverride=np.ones((nBins, 10)), vSynWetOverride=None,
        )


def test_rf2b2_19_20_cross_barline_swap_and_piano_trio_instrument_suggestion() -> None:
    """[RF2B2-19/20] Pair cross-barline swaps within +-1 measure & stop solo-piano shortcut hijacking piano_trio."""
    from engine.Schema import InstrumentSpec, InstrumentationPreset
    from engine.spectral.EigenNewton import _isBowedStringInst, _suggestInstrument

    # RF2B2-19: spurious at end of bar 1 (0.98s) pairs with missing at start of bar 2 (1.01s)
    sp = SpuriousNoteEigenCandidate(
        noteIndex=3, measureNumber=1, instrumentId="piano_rh", midiPitch=66,
        onsetSec=0.98, offsetSec=1.25, velocity=80, deficitDb=-12.0, h1SupportRatio=0.02, phaseCoherence=0.15, confidence=0.88,
    )
    mcAdj = MissingNoteEigenCandidate(
        measureNumber=2, onsetSec=1.01, offsetSec=1.25, midiPitch=67, suggestedInstrumentId="piano_rh",
        surplusDb=11.0, harmonicCombScore=0.88, phaseCoherence=0.88, transientFluxRatio=2.8, confidence=0.86,
    )
    swaps = _pairSwapCandidates([sp], [mcAdj])
    assert len(swaps) == 1 and swaps[0].fromPitch == 66 and swaps[0].toPitch == 67

    mcFar = mcAdj.model_copy(update={"measureNumber": 3})
    assert _pairSwapCandidates([sp], [mcFar]) == []

    # RF2B2-20: piano_trio with piano_rh/piano_lh + violin + cello must allow violin/cello suggestion, & harp != bowed string
    trio = InstrumentationPreset(
        name="piano_trio",
        instruments=[
            InstrumentSpec(id="violin", name="Violin", abbreviation="Vln.", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=103),
            InstrumentSpec(id="cello", name="Cello", abbreviation="Vc.", family="strings", musicxmlSound="strings.cello", midiProgram=43, midiMin=36, midiMax=76),
            InstrumentSpec(id="piano_rh", name="Piano RH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, midiMin=48, midiMax=108),
            InstrumentSpec(id="piano_lh", name="Piano LH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=72),
        ],
    )
    vlnActive = [(0, NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=0.2, offsetSec=0.5, velocity=80))]
    celActive = [(0, NoteEvent(instrumentId="cello", midiPitch=55, onsetSec=0.2, offsetSec=0.5, velocity=80))]
    assert _suggestInstrument(trio, 79, barNotesIndexed=vlnActive) == "violin"
    assert _suggestInstrument(trio, 56, barNotesIndexed=celActive) == "cello"

    harpPreset = InstrumentationPreset(
        name="harp_test",
        instruments=[
            InstrumentSpec(id="harp", name="Concert Harp", abbreviation="Hp.", family="strings", musicxmlSound="pluck.harp", midiProgram=47, midiMin=24, midiMax=103),
        ],
    )
    assert _isBowedStringInst("harp", harpPreset) is False
    assert _isBowedStringInst("violin", trio) is True


def test_ghp27_unit_l2_eigenmodes_no_register_bias_and_unflagged_residual_fallback() -> None:
    """[GHP-27] _buildPitchEigenmodes uses equal unit-L2 (no sustainCqtNorm 9x bias) & unflagged >=0.45 fallback."""
    from types import SimpleNamespace
    from engine.Schema import CandidateNoteGraph
    from engine.spectral.EigenNewton import _buildPitchEigenmodes, _selectAuditBars

    nBins = 120
    wS = np.zeros((nBins, 2), dtype=np.float32)
    wS[20, 0] = 1.0
    wS[80, 1] = 1.0
    recs = [SimpleNamespace(sustainCqtNorm=2.24), SimpleNamespace(sustainCqtNorm=0.24)]
    wPitch, _ = _buildPitchEigenmodes(
        [("piano_lh", 60), ("piano_rh", 60)], wS, np.ones(nBins, dtype=np.float64), nBins, recs=recs,
    )
    assert abs(float(wPitch[20, 60 - 21]) - float(wPitch[80, 60 - 21])) < 1e-6, (
        f"sustainCqtNorm biased eigenmodes: {wPitch[20, 39]:.4f} vs {wPitch[80, 39]:.4f}"
    )

    g = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=10.0, notes=[])
    unflaggedHigh = [
        ResidualBar(measureNumber=i + 1, startSec=float(i * 2), endSec=float((i + 1) * 2), cqtResidual=r, confidence=0.5, flagged=False)
        for i, r in enumerate([0.30, 0.52, 0.46, 0.68, 0.59])
    ]
    picked = _selectAuditBars(g, flaggedBars=unflaggedHigh, maxBarsToAudit=6)
    assert [b.measureNumber for b in picked] == [2, 4, 5], f"Expected top-3 unflagged >=0.45 bars [2,4,5], got {picked}"


def test_cp1a_r01_treble_register_ref_peak_and_strict_gov3r_dna_monotonicity() -> None:
    """[CP1A R-01] Real treble F6(89) beside a +25 dB louder bass chord is preserved, true vacuum ghost still flagged, and Gov 3R rejects postObj > preObj."""
    from types import SimpleNamespace
    from engine.PipelineRefinement import _isDnaPruningRejected
    from engine.spectral.EigenNewton import _detectSpuriousInBar

    nBins, T, fsec = 288, 40, 0.02
    Vo = np.full((nBins, T), 1e-4, dtype=np.float64)
    vPred = np.full((nBins, T), 1e-4, dtype=np.float64)
    ctx = _makeCtx(Vo, vPred, pitches=[45, 76, 89], fsec=fsec, coherence=0.32)

    # Loud bass chord A2(45) at 5.5 + mid treble E5(76) at 2.5 + real fast F6(89) at 0.13 (trebleRel=0.052 > 0.02!)
    b45, b76, b89 = ctx.midiBin(45), ctx.midiBin(76), ctx.midiBin(89)
    Vo[max(0, b45 - 1) : min(nBins, b45 + 2), 4:30] = 5.5
    Vo[max(0, b76 - 1) : min(nBins, b76 + 2), 4:30] = 2.5
    Vo[max(0, b89 - 1) : min(nBins, b89 + 2), 4:10] = 0.13
    vPred[max(0, b89 - 1) : min(nBins, b89 + 2), 4:10] = 0.25
    ctx.rSigned = Vo - vPred

    rb = ResidualBar(measureNumber=6, startSec=0.0, endSec=0.8, cqtResidual=0.65, confidence=0.35, flagged=True)
    realF6 = NoteEvent(instrumentId="piano_rh", midiPitch=89, onsetSec=0.08, offsetSec=0.18, velocity=95, rawVelocity=95)
    spuriousReal: list[SpuriousNoteEigenCandidate] = []
    _detectSpuriousInBar(ctx, rb, 0, T, [(0, realF6)], codecProfile="none", spuriousCands=spuriousReal)
    assert spuriousReal == [], f"Real F6(89) beside louder bass chord falsely flagged as spurious: {spuriousReal}"

    # True treble acoustic-vacuum ghost (Vo[b89] == 1e-5) MUST STILL be flagged on lossless codec!
    Vo[max(0, b89 - 1) : min(nBins, b89 + 2), :] = 1e-5
    ctx.rSigned = Vo - vPred
    spuriousVac: list[SpuriousNoteEigenCandidate] = []
    _detectSpuriousInBar(ctx, rb, 0, T, [(0, realF6)], codecProfile="none", spuriousCands=spuriousVac)
    assert len(spuriousVac) == 1 and spuriousVac[0].midiPitch == 89

    # Lossy codec (social_lossy_mix, 2350 Hz knee) protects MIDI 86..89 whose H2 >= 2349 Hz
    spuriousCodec: list[SpuriousNoteEigenCandidate] = []
    _detectSpuriousInBar(ctx, rb, 0, T, [(0, realF6)], codecProfile="social_lossy_mix", spuriousCands=spuriousCodec)
    assert spuriousCodec == []

    # Gov 3R strict monotonicity: +0.002 objective increase MUST be rejected (no +0.004 slack!)
    preRep = SimpleNamespace(gaussNewton=SimpleNamespace(objectiveAfter=0.2500, converged=True))
    postWorse = SimpleNamespace(gaussNewton=SimpleNamespace(objectiveAfter=0.2520, converged=True))
    postBetter = SimpleNamespace(gaussNewton=SimpleNamespace(objectiveAfter=0.2495, converged=True))
    assert _isDnaPruningRejected(preRep, postWorse) is True  # type: ignore[arg-type]
    assert _isDnaPruningRejected(preRep, postBetter) is False  # type: ignore[arg-type]



