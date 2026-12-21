from __future__ import annotations

from typing import Any

from pydantic import Field
from engine.Schema import CamelModel

from engine.spectral.GaussNewtonSolver import GaussNewtonAcousticSolution


class MissingNoteEigenCandidate(CamelModel):
    """Physical surplus eigenmode anomaly indicating a likely missed note."""

    measureNumber: int = Field(ge=1)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    midiPitch: int = Field(ge=21, le=108)
    suggestedInstrumentId: str
    surplusDb: float
    harmonicCombScore: float = Field(ge=0.0, le=1.0)
    phaseCoherence: float = Field(ge=0.0, le=1.0)
    transientFluxRatio: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)


class SpuriousNoteEigenCandidate(CamelModel):
    """Physical deficit eigenmode anomaly indicating a likely false-positive ghost note."""

    noteIndex: int = Field(ge=0)
    measureNumber: int = Field(ge=1)
    instrumentId: str
    midiPitch: int = Field(ge=21, le=108)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    velocity: int = Field(ge=1, le=127)
    deficitDb: float
    h1SupportRatio: float = Field(ge=0.0, le=1.0)
    phaseCoherence: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)


class PairedSwapEigenCandidate(CamelModel):
    """F28 Paired +-1 semitone or +-12 octave swap diagnostic (Zero-Audio-Egress safe)."""

    noteIndex: int = Field(ge=0)
    measureNumber: int = Field(ge=1)
    instrumentId: str
    fromPitch: int = Field(ge=21, le=108)
    toPitch: int = Field(ge=21, le=108)
    swapKind: str  # "semitone" or "octave"
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    surplusDb: float
    deficitDb: float
    coherenceDelta: float
    confidence: float = Field(ge=0.0, le=1.0)


class EigenAnomalyReport(CamelModel):
    """Compact symbolic eigen-anomaly summary (Zero-Audio-Egress safe)."""

    gaussNewton: GaussNewtonAcousticSolution
    missingNoteCandidates: list[MissingNoteEigenCandidate] = Field(default_factory=list)
    spuriousNoteCandidates: list[SpuriousNoteEigenCandidate] = Field(default_factory=list)
    pairedSwapCandidates: list[PairedSwapEigenCandidate] = Field(default_factory=list)
    barsAudited: int = 0

    def toAnomalyContext(self, maxMissing: int = 10, maxSpurious: int = 10, maxSwaps: int = 8) -> dict[str, Any]:
        """Serialize ONLY compact symbolic anomaly summaries (NEVER raw DFT/CQT arrays!)."""
        return {
            "gauss_newton_acoustics": {
                "objective_before": round(self.gaussNewton.objectiveBefore, 5),
                "objective_after": round(self.gaussNewton.objectiveAfter, 5),
                "improvement_pct": round(self.gaussNewton.relativeImprovementPct, 2),
                "low_shelf_db": round(self.gaussNewton.lowShelfDb, 2),
                "mid_gain_db": round(self.gaussNewton.midGainDb, 2),
                "treble_shelf_db": round(self.gaussNewton.trebleShelfDb, 2),
                "reverb_wet_ratio": round(
                    self.gaussNewton.betaWet
                    / max(1e-6, self.gaussNewton.alphaDry + self.gaussNewton.betaWet),
                    3,
                ),
            },
            "paired_swap_candidates": [
                {
                    "note_index": sw.noteIndex,
                    "measure": sw.measureNumber,
                    "inst": sw.instrumentId,
                    "from_pitch": sw.fromPitch,
                    "to_pitch": sw.toPitch,
                    "swap_kind": sw.swapKind,
                    "onset_sec": round(sw.onsetSec, 3),
                    "surplus_db": round(sw.surplusDb, 2),
                    "deficit_db": round(sw.deficitDb, 2),
                    "coherence_delta": round(sw.coherenceDelta, 3),
                }
                for sw in self.pairedSwapCandidates[:maxSwaps]
            ],
            "missing_note_candidates": [
                {
                    "measure": c.measureNumber,
                    "inst": c.suggestedInstrumentId,
                    "midi": c.midiPitch,
                    "onset_sec": round(c.onsetSec, 3),
                    "offset_sec": round(c.offsetSec, 3),
                    "surplus_db": round(c.surplusDb, 2),
                    "harmonic_comb": round(c.harmonicCombScore, 3),
                    "phase_coherence": round(c.phaseCoherence, 3),
                }
                for c in self.missingNoteCandidates[:maxMissing]
            ],
            "spurious_note_candidates": [
                {
                    "note_index": s.noteIndex,
                    "measure": s.measureNumber,
                    "inst": s.instrumentId,
                    "midi": s.midiPitch,
                    "onset_sec": round(s.onsetSec, 3),
                    "offset_sec": round(s.offsetSec, 3),
                    "velocity": s.velocity,
                    "deficit_db": round(s.deficitDb, 2),
                    "h1_support": round(s.h1SupportRatio, 3),
                    "phase_coherence": round(s.phaseCoherence, 3),
                }
                for s in self.spuriousNoteCandidates[:maxSpurious]
            ],
        }
