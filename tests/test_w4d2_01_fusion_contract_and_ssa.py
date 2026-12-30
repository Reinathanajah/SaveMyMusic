"""W4D2-01 tests: DomainFusionContract SSOT invariants, StateTensor SSA/lazy preUp, Config, Schema, NeuralPiano lock."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from engine.Config import DomainFusionFlags, EngineConfig, StructureConfig
from engine.coupled.DomainFusionContract import (
    DOMAIN_BUDGETS,
    OOD_ALPHA_FLOOR,
    OOD_ALPHA_FULL,
    calibrateLogitToLlr,
    computeDnaTrustWeight,
    computeHarmonicityGate,
    evaluate3TierCircuitBreaker,
    fuseInternalD1PrecisionWeighted,
    resolveInferenceDevice,
    resolveLocalSplitPitch,
    shouldVetoDeleteD1,
    smoothBoundLlr,
    verifyDomainBudgetInvariants,
    verifyModelManifestEntry,
)
from engine.coupled.StateTensor import StateTensor
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.spectral import NeuralPiano as npMod


def test_w4d2_01_c1_smoothstep_dna_trust_weight_and_lipschitz_bound() -> None:
    """C^1 smoothstep guarantees exact 0.0 at/below 0.15, no step jump at 0.151, and Lipschitz <= 3.76."""
    assert computeDnaTrustWeight(None, nBars=64) == 0.0
    assert computeDnaTrustWeight(0.149, nBars=64) == 0.0
    assert computeDnaTrustWeight(OOD_ALPHA_FLOOR, nBars=64) == 0.0
    assert computeDnaTrustWeight(0.151, nBars=64) < 1e-4
    assert computeDnaTrustWeight(OOD_ALPHA_FULL, nBars=32) == pytest.approx(32.0 / 48.0, rel=1e-6)
    assert computeDnaTrustWeight(0.90, nBars=64, familyMatch=0.0) == 0.0
    assert computeDnaTrustWeight(0.90, nBars=64, styleMargin=0.0) == 0.0

    grid = np.linspace(0.0, 1.0, 2001)
    vals = np.array([computeDnaTrustWeight(float(a), nBars=100000) for a in grid])
    maxSlope = float(np.max(np.abs(np.diff(vals) / np.diff(grid))))
    assert maxSlope <= 3.76, f"Smoothstep Lipschitz bound violated: maxSlope={maxSlope:.4f}"


def test_w4d2_01_anti_conspiracy_dominance_and_monotonic_smooth_bound() -> None:
    """Exhaustive corner check: D2 + D3 can NEVER flip a hard D1 decision (|l_D1| >= 3.5)."""
    verifyDomainBudgetInvariants()
    ne = DOMAIN_BUDGETS["note_existence"]
    b1, b2, b3, tauHard = ne["B1"], ne["B2"], ne["B3"], ne["tauHard"]
    for sgn in (-1.0, 1.0):
        l1 = smoothBoundLlr(sgn * tauHard * 1.4, b1)
        assert abs(l1) > b2 + b3
        for l2 in (-100.0, 0.0, 100.0):
            for l3 in (-100.0, 0.0, 100.0):
                tot = l1 + smoothBoundLlr(l2, b2) + smoothBoundLlr(l3, b3)
                assert (tot > 0.0) == (sgn > 0.0)

    assert smoothBoundLlr(12.0, b1) > smoothBoundLlr(5.0, b1)
    assert calibrateLogitToLlr(1.0, 1.0, temp=1.0, logPriorClass=-4.0, logPriorNull=0.0) == pytest.approx(4.0)
    assert shouldVetoDeleteD1(True, False) is True
    assert shouldVetoDeleteD1(False, True) is True
    assert shouldVetoDeleteD1(False, False) is False
    fusedMasked = fuseInternalD1PrecisionWeighted(s0Llr=6.0, hotLlr=-4.0, bmrDb=15.0)
    assert fusedMasked > 5.0
    assert computeHarmonicityGate(1.0, hRatio=0.10, sfm=0.80, cohS4=0.10) == 0.0
    assert computeHarmonicityGate(1.0, hRatio=0.80, sfm=0.10, cohS4=0.70) > 0.85


def test_w4d2_01_local_split_pitch_circuit_breaker_and_manifest(tmp_path: Path) -> None:
    """resolveLocalSplitPitch avoids C4=60 cliff; 3-tier breaker & manifest verification fail loud."""
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=84, onsetSec=0.0, offsetSec=0.5, velocity=80, noteUid=1),
        NoteEvent(instrumentId="piano_lh", midiPitch=72, onsetSec=0.0, offsetSec=0.5, velocity=80, noteUid=2),
    ]
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=notes)
    assert resolveLocalSplitPitch(1, g) == pytest.approx(78.0)
    priors = SimpleNamespace(handSplitPitchPriors={1: 74.5})
    assert resolveLocalSplitPitch(1, g, priors) == pytest.approx(74.5)

    assert evaluate3TierCircuitBreaker(barEdits=3)[0] is True
    assert evaluate3TierCircuitBreaker(d3OverrideBarFrac=0.15)[0] is True
    assert evaluate3TierCircuitBreaker(alphaBar=0.10)[0] is True
    assert evaluate3TierCircuitBreaker(barEdits=1, alphaBar=0.40)[0] is False

    art = tmp_path / "head.npz"
    art.write_bytes(b"weights")
    sha = hashlib.sha256(b"weights").hexdigest()
    goodMeta = {
        "schema_version": 2, "feature_version": 2, "sha256": sha,
        "val_ece": 0.03, "temperature": 1.1, "log_class_priors": [0.0, -3.0],
    }
    verifyModelManifestEntry(art, goodMeta)
    with pytest.raises(ValueError, match="val_ece"):
        verifyModelManifestEntry(art, {**goodMeta, "val_ece": 0.12})
    with pytest.raises(ValueError, match="SHA-256"):
        verifyModelManifestEntry(art, {**goodMeta, "sha256": "0" * 64})


def test_w4d2_01_state_tensor_lazy_preup_config_and_lock(tmp_path: Path) -> None:
    """StateTensor lazy preUp avoids disk writes when disabled; audit counts reads; Config & NeuralPiano lock wired."""
    cfg = EngineConfig()
    assert cfg.inferenceDevice == "auto"
    assert cfg.structure.bpmMax == pytest.approx(180.0)
    assert cfg.structure.neuralBpmMax == pytest.approx(260.0)
    assert isinstance(cfg.fusionFlags, DomainFusionFlags)
    assert cfg.fusionFlags.enableD1DiscreteBus is False
    assert cfg.fusionFlags.enablePass2PreUpCache is False
    assert resolveInferenceDevice("cpu") == "cpu"
    assert resolveInferenceDevice("auto") in ("cpu", "cuda")
    assert hasattr(npMod, "_TRANSKUN_CACHE_LOCK")

    with StateTensor.openRun("w4d2_01_lazy", scratchRoot=tmp_path, enablePreUpCache=False) as z:
        z.commitSlot("audioMeta", "Pipeline.ingress", {"sr": 44100})
        assert z.slotAuditReport() == {"audioMeta": 0}
        _ = z.readSlot("audioMeta", "StructureAnalyzer")
        assert z.slotAuditReport() == {"audioMeta": 1}
        with pytest.raises(RuntimeError, match="single-writer"):
            z.commitSlot("audioMeta", "Pipeline.ingress", {"sr": 48000})

        entry = z.storeTranskunPreUp(0, np.ones((1, 90, 4, 4), dtype=np.float32), 16, 0.0, [0] * 90)
        assert entry.memmapKey == ""
        assert z.tempDir is not None and list(z.tempDir.glob("*.mmap")) == []
