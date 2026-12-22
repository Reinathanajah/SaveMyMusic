from __future__ import annotations

from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from engine.Schema import FrozenCamelModel, NonEmptyStr


def _cleanRound(val: float, ndigits: int) -> float:
    """Round float cleanly without negative-zero `-0.0` serialization."""
    r = round(float(val), ndigits)
    return 0.0 if r == 0.0 else r


def _roundSpan(onsetSec: float, offsetSec: float) -> tuple[float, float]:
    """Round `(onsetSec, offsetSec)` to 3 decimals, upgrading precision if rounding collapses duration."""
    onR, offR = _cleanRound(onsetSec, 3), _cleanRound(offsetSec, 3)
    if offR <= onR:
        onR, offR = _cleanRound(onsetSec, 4), _cleanRound(offsetSec, 4)
    return onR, offR


class GaussNewtonAcousticSolution(FrozenCamelModel):
    """Immutable summary of local Inner Continuous Gauss-Newton (TRF) acoustic alignment."""

    model_config = ConfigDict(frozen=True, from_attributes=True)

    alphaDry: float = Field(ge=0.0)
    betaWet: float = Field(ge=0.0)
    lowShelfDb: float
    midGainDb: float
    trebleShelfDb: float
    velocityGamma: float = Field(gt=0.0)
    objectiveBefore: float = Field(ge=0.0)
    objectiveAfter: float = Field(ge=0.0)
    relativeImprovementPct: float
    iterations: int = Field(ge=0)
    converged: bool


class MissingNoteEigenCandidate(FrozenCamelModel):
    """Physical surplus eigenmode anomaly indicating a likely missed note."""

    measureNumber: int = Field(ge=1)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    midiPitch: int = Field(ge=21, le=108)
    suggestedInstrumentId: NonEmptyStr
    surplusDb: float
    harmonicCombScore: float = Field(ge=0.0, le=1.0)
    phaseCoherence: float = Field(ge=0.0, le=1.0)
    transientFluxRatio: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validateSpan(self) -> MissingNoteEigenCandidate:
        if self.offsetSec <= self.onsetSec:
            raise ValueError(f"offsetSec ({self.offsetSec}) must exceed onsetSec ({self.onsetSec})")
        return self


class SpuriousNoteEigenCandidate(FrozenCamelModel):
    """Physical deficit eigenmode anomaly indicating a likely false-positive ghost note."""

    noteIndex: int = Field(ge=0)
    measureNumber: int = Field(ge=1)
    instrumentId: NonEmptyStr
    midiPitch: int = Field(ge=21, le=108)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    velocity: int = Field(ge=1, le=127)
    deficitDb: float
    h1SupportRatio: float = Field(ge=0.0, le=1.0)
    phaseCoherence: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validateSpan(self) -> SpuriousNoteEigenCandidate:
        if self.offsetSec <= self.onsetSec:
            raise ValueError(f"offsetSec ({self.offsetSec}) must exceed onsetSec ({self.onsetSec})")
        return self


class PairedSwapEigenCandidate(FrozenCamelModel):
    """F28 Paired +-1 semitone or +-12 octave swap diagnostic (Zero-Audio-Egress safe)."""

    noteIndex: int = Field(ge=0)
    measureNumber: int = Field(ge=1)
    instrumentId: NonEmptyStr
    fromPitch: int = Field(ge=21, le=108)
    toPitch: int = Field(ge=21, le=108)
    swapKind: Literal["semitone", "octave"]
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    surplusDb: float
    deficitDb: float
    coherenceDelta: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validateSwap(self) -> PairedSwapEigenCandidate:
        if self.offsetSec <= self.onsetSec:
            raise ValueError(f"offsetSec ({self.offsetSec}) must exceed onsetSec ({self.onsetSec})")
        expectedDelta = 1 if self.swapKind == "semitone" else 12
        if abs(self.toPitch - self.fromPitch) != expectedDelta:
            raise ValueError(
                f"swapKind={self.swapKind!r} requires |toPitch - fromPitch| == {expectedDelta}, "
                f"got {abs(self.toPitch - self.fromPitch)}"
            )
        return self


def _dedupSpuriousByNote(cands: tuple[SpuriousNoteEigenCandidate, ...]) -> list[SpuriousNoteEigenCandidate]:
    """Sort spurious candidates strongest-first and retain strongest evidence per `noteIndex`."""
    ordered = sorted(cands, key=lambda s: (-s.confidence, s.deficitDb, s.noteIndex))
    seen: set[int] = set()
    unique: list[SpuriousNoteEigenCandidate] = []
    for s in ordered:
        if s.noteIndex not in seen:
            seen.add(s.noteIndex)
            unique.append(s)
    return unique


class EigenAnomalyReport(FrozenCamelModel):
    """Compact immutable symbolic eigen-anomaly summary (Zero-Audio-Egress safe)."""

    gaussNewton: GaussNewtonAcousticSolution
    missingNoteCandidates: tuple[MissingNoteEigenCandidate, ...] = ()
    spuriousNoteCandidates: tuple[SpuriousNoteEigenCandidate, ...] = ()
    pairedSwapCandidates: tuple[PairedSwapEigenCandidate, ...] = ()
    barsAudited: int = Field(default=0, ge=0)

    def toAnomalyContext(self, maxMissing: int = 16, maxSpurious: int = 16, maxSwaps: int = 12) -> dict[str, Any]:
        """Serialize ONLY compact symbolic anomaly summaries (NEVER raw DFT/CQT arrays!)."""
        if maxMissing < 0 or maxSpurious < 0 or maxSwaps < 0:
            raise ValueError(f"Slice limits must be >= 0, got ({maxMissing}, {maxSpurious}, {maxSwaps})")
        gn = self.gaussNewton
        dry, wet = max(0.0, float(gn.alphaDry)), max(0.0, float(gn.betaWet))
        wetRatio = _cleanRound(wet / (dry + wet), 3) if (dry + wet) > 1e-9 else 0.0

        swaps = sorted(self.pairedSwapCandidates, key=lambda sw: (-sw.confidence, -sw.surplusDb, sw.noteIndex))[:maxSwaps]
        missing = sorted(
            self.missingNoteCandidates, key=lambda c: (-c.confidence, -c.surplusDb, c.measureNumber, c.midiPitch)
        )[:maxMissing]
        spurious = _dedupSpuriousByNote(self.spuriousNoteCandidates)[:maxSpurious]

        return {
            "gauss_newton_acoustics": {
                "objective_before": _cleanRound(gn.objectiveBefore, 5),
                "objective_after": _cleanRound(gn.objectiveAfter, 5),
                "improvement_pct": _cleanRound(gn.relativeImprovementPct, 2),
                "low_shelf_db": _cleanRound(gn.lowShelfDb, 2),
                "mid_gain_db": _cleanRound(gn.midGainDb, 2),
                "treble_shelf_db": _cleanRound(gn.trebleShelfDb, 2),
                "reverb_wet_ratio": wetRatio,
                "converged": gn.converged,
                "iterations": gn.iterations,
                "bars_audited": self.barsAudited,
            },
            "paired_swap_candidates": [
                {
                    "note_index": sw.noteIndex,
                    "measure": sw.measureNumber,
                    "inst": sw.instrumentId,
                    "from_pitch": sw.fromPitch,
                    "to_pitch": sw.toPitch,
                    "swap_kind": sw.swapKind,
                    "onset_sec": _roundSpan(sw.onsetSec, sw.offsetSec)[0],
                    "offset_sec": _roundSpan(sw.onsetSec, sw.offsetSec)[1],
                    "surplus_db": _cleanRound(sw.surplusDb, 2),
                    "deficit_db": _cleanRound(sw.deficitDb, 2),
                    "coherence_delta": _cleanRound(sw.coherenceDelta, 3),
                    "confidence": _cleanRound(sw.confidence, 3),
                }
                for sw in swaps
            ],
            "missing_note_candidates": [
                {
                    "measure": c.measureNumber,
                    "inst": c.suggestedInstrumentId,
                    "midi": c.midiPitch,
                    "onset_sec": _roundSpan(c.onsetSec, c.offsetSec)[0],
                    "offset_sec": _roundSpan(c.onsetSec, c.offsetSec)[1],
                    "surplus_db": _cleanRound(c.surplusDb, 2),
                    "harmonic_comb": _cleanRound(c.harmonicCombScore, 3),
                    "phase_coherence": _cleanRound(c.phaseCoherence, 3),
                    "transient_flux_ratio": _cleanRound(c.transientFluxRatio, 2),
                    "confidence": _cleanRound(c.confidence, 3),
                }
                for c in missing
            ],
            "spurious_note_candidates": [
                {
                    "note_index": s.noteIndex,
                    "measure": s.measureNumber,
                    "inst": s.instrumentId,
                    "midi": s.midiPitch,
                    "onset_sec": _roundSpan(s.onsetSec, s.offsetSec)[0],
                    "offset_sec": _roundSpan(s.onsetSec, s.offsetSec)[1],
                    "velocity": s.velocity,
                    "deficit_db": _cleanRound(s.deficitDb, 2),
                    "h1_support": _cleanRound(s.h1SupportRatio, 4),
                    "phase_coherence": _cleanRound(s.phaseCoherence, 3),
                    "confidence": _cleanRound(s.confidence, 3),
                }
                for s in spurious
            ],
        }

    toByokContext = toAnomalyContext
