"""Unit tests for FX62 (Audit #99): EigenModels & PEP-562 lazy engine/spectral/__init__.py."""
from __future__ import annotations

import math
import subprocess
import sys

import pytest
from pydantic import ValidationError

from engine.spectral.EigenModels import (
    EigenAnomalyReport,
    MissingNoteEigenCandidate,
    PairedSwapEigenCandidate,
    SpuriousNoteEigenCandidate,
)
from engine.spectral.GaussNewtonSolver import GaussNewtonAcousticSolution


def _makeGn(**overrides: object) -> GaussNewtonAcousticSolution:
    base: dict[str, object] = {
        "alphaDry": 1.0,
        "betaWet": 0.25,
        "lowShelfDb": 0.0,
        "midGainDb": 0.0,
        "trebleShelfDb": 0.0,
        "velocityGamma": 1.0,
        "objectiveBefore": 0.5,
        "objectiveAfter": 0.3,
        "relativeImprovementPct": 40.0,
        "iterations": 4,
        "converged": True,
    }
    base.update(overrides)
    return GaussNewtonAcousticSolution(**base)  # type: ignore[arg-type]


def test_fx62_lazy_spectral_import_no_avalanche() -> None:
    """[FX62.2] Importing engine.spectral.EigenModels must NOT pull librosa/mido/scipy/GaussNewtonSolver."""
    code = (
        "import sys; "
        "import engine.spectral.EigenModels as em; "
        "banned = ('librosa', 'mido', 'scipy', 'engine.spectral.GaussNewtonSolver', "
        "'engine.spectral.CQTNMF', 'engine.spectral.MIDISeed'); "
        "loaded = [m for m in banned if m in sys.modules]; "
        "assert not loaded, f'Import avalanche loaded: {loaded}'; "
        "assert hasattr(em, 'EigenAnomalyReport')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"

    # Verify public lazy re-exports in engine.spectral still resolve cleanly
    from engine.spectral import computePhaseInvariantCqt, fuseSeedMidi, loadSeedMidi

    assert callable(computePhaseInvariantCqt)
    assert callable(loadSeedMidi)
    assert callable(fuseSeedMidi)


def test_fx62_anomaly_context_phase_coherence_confidence_sort_and_neg_slice() -> None:
    """[FX62.1] toAnomalyContext/toByokContext keeps phase_coherence+confidence, sorts before slice, & rejects max<0."""
    missing = [
        MissingNoteEigenCandidate(
            measureNumber=1,
            onsetSec=0.2,
            offsetSec=0.6,
            midiPitch=60,
            suggestedInstrumentId="piano_rh",
            surplusDb=8.0,
            harmonicCombScore=0.8,
            phaseCoherence=0.7,
            transientFluxRatio=2.1,
            confidence=0.51,
        ),
        MissingNoteEigenCandidate(
            measureNumber=2,
            onsetSec=1.2,
            offsetSec=1.6,
            midiPitch=64,
            suggestedInstrumentId="piano_rh",
            surplusDb=14.0,
            harmonicCombScore=0.95,
            phaseCoherence=0.9,
            transientFluxRatio=4.5,
            confidence=0.99,
        ),
    ]
    spurious = [
        SpuriousNoteEigenCandidate(
            noteIndex=5,
            measureNumber=2,
            instrumentId="piano_rh",
            midiPitch=66,
            onsetSec=1.0,
            offsetSec=1.4,
            velocity=90,
            deficitDb=-6.5,
            h1SupportRatio=0.07,
            phaseCoherence=0.45,
            confidence=0.62,
        ),
        SpuriousNoteEigenCandidate(
            noteIndex=5,
            measureNumber=1,
            instrumentId="piano_rh",
            midiPitch=66,
            onsetSec=0.98,
            offsetSec=1.4,
            velocity=90,
            deficitDb=-14.0,
            h1SupportRatio=0.01,
            phaseCoherence=0.12,
            confidence=0.95,
        ),
    ]
    swaps = [
        PairedSwapEigenCandidate(
            noteIndex=2,
            measureNumber=1,
            instrumentId="piano_rh",
            fromPitch=60,
            toPitch=61,
            swapKind="semitone",
            onsetSec=0.5,
            offsetSec=0.9,
            surplusDb=9.0,
            deficitDb=-11.0,
            coherenceDelta=0.4,
            confidence=0.60,
        ),
        PairedSwapEigenCandidate(
            noteIndex=3,
            measureNumber=2,
            instrumentId="piano_rh",
            fromPitch=60,
            toPitch=72,
            swapKind="octave",
            onsetSec=1.5,
            offsetSec=1.9,
            surplusDb=12.0,
            deficitDb=-14.0,
            coherenceDelta=0.6,
            confidence=0.94,
        ),
    ]
    report = EigenAnomalyReport(
        gaussNewton=_makeGn(),
        missingNoteCandidates=missing,
        spuriousNoteCandidates=spurious,
        pairedSwapCandidates=swaps,
        barsAudited=2,
    )
    assert hasattr(report, "toByokContext"), "Missing backward-compatible toByokContext alias"
    ctx = report.toAnomalyContext(maxMissing=1, maxSpurious=2, maxSwaps=1)
    assert ctx == report.toByokContext(maxMissing=1, maxSpurious=2, maxSwaps=1)

    # Sorted descending by confidence BEFORE slicing
    assert ctx["missing_note_candidates"][0]["midi"] == 64
    assert ctx["missing_note_candidates"][0]["confidence"] == pytest.approx(0.99)
    assert ctx["missing_note_candidates"][0]["transient_flux_ratio"] == pytest.approx(4.5)
    assert ctx["paired_swap_candidates"][0]["note_index"] == 3
    assert ctx["paired_swap_candidates"][0]["confidence"] == pytest.approx(0.94)
    assert ctx["paired_swap_candidates"][0]["offset_sec"] == pytest.approx(1.9)

    # Spurious keeps phase_coherence & confidence and deduplicates duplicate noteIndex keeping strongest evidence
    assert len(ctx["spurious_note_candidates"]) == 1
    sc = ctx["spurious_note_candidates"][0]
    assert sc["phase_coherence"] == pytest.approx(0.12)
    assert sc["confidence"] == pytest.approx(0.95)
    assert sc["deficit_db"] == pytest.approx(-14.0)

    # Gauss-Newton telemetry preserves convergence state & bars_audited
    gnCtx = ctx["gauss_newton_acoustics"]
    assert gnCtx["converged"] is True
    assert gnCtx["iterations"] == 4
    assert gnCtx["bars_audited"] == 2

    # Default caps do not silently amputate 16/16/12 EigenNewton output down to 10/10/8
    fullMissing = [
        MissingNoteEigenCandidate(
            measureNumber=1, onsetSec=0.1 * i, offsetSec=0.1 * i + 0.08, midiPitch=60 + (i % 12),
            suggestedInstrumentId="piano_rh", surplusDb=8.0, harmonicCombScore=0.8,
            phaseCoherence=0.8, transientFluxRatio=2.0, confidence=0.8,
        )
        for i in range(16)
    ]
    fullCtx = EigenAnomalyReport(gaussNewton=_makeGn(), missingNoteCandidates=fullMissing, barsAudited=1).toAnomalyContext()
    assert len(fullCtx["missing_note_candidates"]) == 16

    # Negative slice limits must raise ValueError (not Python [:-1] slice!)
    with pytest.raises(ValueError):
        report.toAnomalyContext(maxMissing=-1)
    with pytest.raises(ValueError):
        report.toAnomalyContext(maxSpurious=-1)
    with pytest.raises(ValueError):
        report.toAnomalyContext(maxSwaps=-1)


def test_fx62_reverb_wet_ratio_clamped_and_h1_4_decimal_precision() -> None:
    """[FX62.3 / RFB2-03] Single-SSOT GaussNewtonAcousticSolution, clamped wet ratio, & 4-dec h1_support."""
    import engine.spectral.EigenModels as emMod
    import engine.spectral.GaussNewtonSolver as gnMod

    assert emMod.GaussNewtonAcousticSolution is gnMod.GaussNewtonAcousticSolution
    with pytest.raises(ValidationError):
        _makeGn(alphaDry=-0.35)

    def _constructRawGn(**overrides: object) -> GaussNewtonAcousticSolution:
        fields: dict[str, object] = {
            "alphaDry": 1.0,
            "betaWet": 0.25,
            "lowShelfDb": 0.0,
            "midGainDb": 0.0,
            "trebleShelfDb": 0.0,
            "velocityGamma": 1.0,
            "objectiveBefore": 0.5,
            "objectiveAfter": 0.3,
            "relativeImprovementPct": 40.0,
            "iterations": 4,
            "converged": True,
        }
        fields.update(overrides)
        return GaussNewtonAcousticSolution.model_construct(**fields)

    sp = SpuriousNoteEigenCandidate(
        noteIndex=0,
        measureNumber=1,
        instrumentId="piano_rh",
        midiPitch=60,
        onsetSec=1.0001,
        offsetSec=1.0004,
        velocity=80,
        deficitDb=-15.0,
        h1SupportRatio=0.0196,
        phaseCoherence=0.2,
        confidence=0.9,
    )
    rep = EigenAnomalyReport.model_construct(
        gaussNewton=_constructRawGn(alphaDry=-0.35, betaWet=0.35, lowShelfDb=-0.0001),
        missingNoteCandidates=(),
        spuriousNoteCandidates=(sp,),
        pairedSwapCandidates=(),
        barsAudited=1,
    )
    ctx = rep.toAnomalyContext()
    wetRatio = ctx["gauss_newton_acoustics"]["reverb_wet_ratio"]
    assert 0.0 <= wetRatio <= 1.0, f"reverb_wet_ratio exploded: {wetRatio}"
    assert math.copysign(1.0, ctx["gauss_newton_acoustics"]["low_shelf_db"]) > 0.0

    repZero = EigenAnomalyReport.model_construct(
        gaussNewton=_constructRawGn(alphaDry=-0.5, betaWet=-0.5),
        missingNoteCandidates=(),
        spuriousNoteCandidates=(),
        pairedSwapCandidates=(),
        barsAudited=1,
    )
    assert repZero.toAnomalyContext()["gauss_newton_acoustics"]["reverb_wet_ratio"] == 0.0

    sc = ctx["spurious_note_candidates"][0]
    assert sc["h1_support"] == pytest.approx(0.0196, abs=1e-6)
    assert sc["h1_support"] < 0.02, "3-decimal rounding flipped <0.02 B7 threshold!"
    assert sc["offset_sec"] > sc["onset_sec"], "3-decimal rounding collapsed micro-duration to zero!"


def test_fx62_domain_validators_nan_empty_inst_and_frozen() -> None:
    """[FX62.3] 4 models reject offset<=onset, NaN/Inf, empty instrumentId, bad swapKind, & enforce immutability."""
    # offsetSec <= onsetSec rejected
    with pytest.raises(ValidationError):
        MissingNoteEigenCandidate(
            measureNumber=1, onsetSec=5.0, offsetSec=1.0, midiPitch=60, suggestedInstrumentId="piano_rh",
            surplusDb=8.0, harmonicCombScore=0.8, phaseCoherence=0.8, transientFluxRatio=2.0, confidence=0.8,
        )
    with pytest.raises(ValidationError):
        SpuriousNoteEigenCandidate(
            noteIndex=0, measureNumber=1, instrumentId="piano_rh", midiPitch=60, onsetSec=1.0, offsetSec=1.0,
            velocity=80, deficitDb=-12.0, h1SupportRatio=0.01, phaseCoherence=0.2, confidence=0.9,
        )
    # Empty instrumentId rejected
    with pytest.raises(ValidationError):
        SpuriousNoteEigenCandidate(
            noteIndex=0, measureNumber=1, instrumentId="   ", midiPitch=60, onsetSec=0.5, offsetSec=1.0,
            velocity=80, deficitDb=-12.0, h1SupportRatio=0.01, phaseCoherence=0.2, confidence=0.9,
        )
    # NaN / Inf rejected
    with pytest.raises(ValidationError):
        MissingNoteEigenCandidate(
            measureNumber=1, onsetSec=0.5, offsetSec=1.0, midiPitch=60, suggestedInstrumentId="piano_rh",
            surplusDb=float("nan"), harmonicCombScore=0.8, phaseCoherence=0.8, transientFluxRatio=2.0, confidence=0.8,
        )
    # Invalid swapKind / pitch delta / coherenceDelta rejected
    with pytest.raises(ValidationError):
        PairedSwapEigenCandidate(
            noteIndex=0, measureNumber=1, instrumentId="piano_rh", fromPitch=60, toPitch=60,
            swapKind="banana",  # type: ignore[arg-type]
            onsetSec=0.5, offsetSec=1.0, surplusDb=8.0, deficitDb=-12.0, coherenceDelta=2.0, confidence=0.9,
        )
    with pytest.raises(ValidationError):
        PairedSwapEigenCandidate(
            noteIndex=0, measureNumber=1, instrumentId="piano_rh", fromPitch=60, toPitch=65,
            swapKind="semitone", onsetSec=0.5, offsetSec=1.0, surplusDb=8.0, deficitDb=-12.0,
            coherenceDelta=0.2, confidence=0.9,
        )
    # Negative barsAudited rejected & FrozenCamelModel immutability enforced
    with pytest.raises(ValidationError):
        EigenAnomalyReport(gaussNewton=_makeGn(), barsAudited=-5)
    rep = EigenAnomalyReport(gaussNewton=_makeGn(), barsAudited=1)
    with pytest.raises((ValidationError, TypeError)):
        rep.barsAudited = 99  # type: ignore[misc]
    with pytest.raises((ValidationError, TypeError)):
        rep.gaussNewton.objectiveAfter = 0.01  # type: ignore[misc]
