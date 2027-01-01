"""Tests for zero-compile Symbolic Style Prior, OOD neutral guard, FiLM scope, and runtime wiring."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from engine.CLI import buildParser
from engine.export.HarmonicPitchSpeller import spellPitchSequenceViterbi
from engine.Schema import NoteEvent
from engine.spectral.DilatedTcn import TcnBlockWeights, forwardTcnHidden, styleFilmScope
from engine.structure.MeterTempoMap import _stylePriorBicShift
from engine.style.StylePrior import (
    DEFAULT_STYLE_PRIOR_PATH,
    FILM_HEAD_DIMS,
    STYLE_FEATURE_DIM,
    STYLE_METERS,
    STYLE_TPC_OFFSET,
    STYLE_TPC_SIZE,
    StylePriorBundle,
    inferStyleContext,
    inferStyleMixture,
    loadStylePriorBundle,
    manifestPathForBundle,
    saveStylePriorBundle,
)


def _makeSyntheticBundle(tmp_path: Path) -> tuple[Path, StylePriorBundle]:
    k = 2
    nM = len(STYLE_METERS)
    protoMu = np.zeros((k, STYLE_FEATURE_DIM), dtype=np.float32)
    protoMu[0] = np.array([0.75, 0.15, 0.65, 0.10, 0.15, 0.35, 0.0, 0.7, 0.5, 0.35, 0.6, 0.05, 0.01, 0.10, 0.25, 0.90], dtype=np.float32)
    protoMu[1] = np.array([0.85, 0.40, 0.45, 0.30, 0.45, 0.70, 0.1, 1.3, 1.0, 0.75, 0.8, 0.35, 0.04, 0.18, 0.20, 0.85], dtype=np.float32)
    protoVar = np.full((k, STYLE_FEATURE_DIM), 0.15, dtype=np.float32)
    globalMu = np.mean(protoMu, axis=0)
    globalVar = np.full(STYLE_FEATURE_DIM, 0.20, dtype=np.float32)

    tpcNull = np.full((12, STYLE_TPC_SIZE), 1.0 / STYLE_TPC_SIZE, dtype=np.float32)
    tpcProb = np.broadcast_to(tpcNull[None, :, :], (k, 12, STYLE_TPC_SIZE)).copy()
    # Prototype 0 favors sharp F# (relTpc=+6), Prototype 1 favors flat Gb (relTpc=-6)
    tpcProb[0, 6, 6 + STYLE_TPC_OFFSET] = 0.60
    tpcProb[0, 6] /= np.sum(tpcProb[0, 6])
    tpcProb[1, 6, -6 + STYLE_TPC_OFFSET] = 0.60
    tpcProb[1, 6] /= np.sum(tpcProb[1, 6])

    meterNull = np.full(nM, 1.0 / nM, dtype=np.float32)
    meterProb = np.tile(meterNull[None, :], (k, 1))
    meterProb[0, 0] = 0.50
    meterProb[0] /= np.sum(meterProb[0])
    meterProb[1, 2] = 0.55
    meterProb[1] /= np.sum(meterProb[1])

    tensors: dict[str, np.ndarray] = {
        "proto_mu": protoMu,
        "proto_var": protoVar,
        "proto_prior": np.array([0.5, 0.5], dtype=np.float32),
        "global_mu": globalMu,
        "global_var": globalVar,
        "tpc_prob": tpcProb,
        "tpc_null": tpcNull,
        "meter_prob": meterProb,
        "meter_null": meterNull,
        "cadenza_prob": np.array([0.005, 0.08], dtype=np.float32),
        "cadenza_null": np.array([0.02], dtype=np.float32),
    }
    for hName, dim in FILM_HEAD_DIMS.items():
        g = np.ones((k, dim), dtype=np.float32)
        b = np.zeros((k, dim), dtype=np.float32)
        g[0] = 1.05
        b[0] = 0.02
        g[1] = 0.95
        b[1] = -0.02
        tensors[f"film_{hName}_gamma"] = g
        tensors[f"film_{hName}_beta"] = b

    manifest = {
        "prototypes": ["bach__solo_piano", "chopin__solo_piano"],
        "oodThreshold": 3.0,
        "holdoutAudit": {"leaks": 0},
    }
    outPath, _ = saveStylePriorBundle(tmp_path / "style_test.safetensors", tensors, manifest)
    return outPath, loadStylePriorBundle(outPath)


def test_bundle_sha256_and_holdout_gate_fail_loud(tmp_path: Path) -> None:
    bundlePath, loaded = _makeSyntheticBundle(tmp_path)
    assert loaded.prototypes == ("bach__solo_piano", "chopin__solo_piano")

    mPath = manifestPathForBundle(bundlePath)
    origMan = json.loads(mPath.read_text(encoding="utf-8"))

    # Tampered holdoutAudit.leaks must fail loud
    badHoldout = dict(origMan, holdoutAudit={"leaks": 1})
    mPath.write_text(json.dumps(badHoldout), encoding="utf-8")
    with pytest.raises(ValueError, match="holdoutAudit"):
        loadStylePriorBundle(bundlePath)

    # Tampered SHA-256 must fail loud
    badSha = dict(origMan, tensorsSha256="0" * 64)
    mPath.write_text(json.dumps(badSha), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        loadStylePriorBundle(bundlePath)


def test_ood_pop_loop_rejects_to_identity_and_anti_collapse_holds(tmp_path: Path) -> None:
    _, bundle = _makeSyntheticBundle(tmp_path)
    # 4-bar repetitive pop loop with backbeat chords triggers OOD w0 >= 0.90
    popFeats = np.tile(
        np.array([[0.30, 0.05, 0.20, 0.05, 0.85, 0.95, -0.3, 0.3, 0.3, 0.02, 0.30, 0.0, 0.70, 0.90, 0.99, 1.0]], dtype=np.float32),
        (16, 1),
    )
    w0, protoW = inferStyleMixture(popFeats, bundle)
    assert w0 >= 0.90
    assert float(np.sum(protoW)) <= 0.10

    # Anti-collapse across 40 windows (long 264-bar piece): midpoint between prototypes stays mixed
    midVec = 0.5 * (bundle.protoMu[0] + bundle.protoMu[1])
    longFeats = np.tile(midVec[None, :], (40, 1))
    w0Long, pLong = inferStyleMixture(longFeats, bundle)
    assert w0Long < 0.25
    assert float(np.max(pLong)) < 0.75
    assert float(np.min(pLong)) > 0.20


def test_style_film_scope_modulates_tcn_and_validates_shape() -> None:
    feats = np.ones((4, 3), dtype=np.float32)
    stemWT = np.eye(3, 6, dtype=np.float32)
    stemB = np.full(6, 0.5, dtype=np.float32)
    blk = TcnBlockWeights(
        dilation=1,
        dwW0=np.zeros(6, dtype=np.float32),
        dwW1=np.ones(6, dtype=np.float32),
        dwW2=np.zeros(6, dtype=np.float32),
        dwBias=np.zeros(6, dtype=np.float32),
        pwWeightT=np.eye(6, dtype=np.float32) * 0.1,
        pwBias=np.zeros(6, dtype=np.float32),
    )
    base = forwardTcnHidden(feats, stemWT, stemB, (blk,), headName="hand")
    gamma = np.full(6, 1.25, dtype=np.float32)
    beta = np.full(6, 0.50, dtype=np.float32)
    with styleFilmScope({"hand": (gamma, beta)}):
        mod = forwardTcnHidden(feats, stemWT, stemB, (blk,), headName="hand")
        unmatched = forwardTcnHidden(feats, stemWT, stemB, (blk,), headName="grid")
    np.testing.assert_allclose(mod, base * 1.25 + 0.50, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(unmatched, base, rtol=1e-6, atol=1e-6)

    with styleFilmScope({"hand": (np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32))}):
        with pytest.raises(ValueError, match="Invalid FiLM gamma"):
            forwardTcnHidden(feats, stemWT, stemB, (blk,), headName="hand")


def test_style_spelling_and_meter_priors_and_cli_flags(tmp_path: Path) -> None:
    _, bundle = _makeSyntheticBundle(tmp_path)
    # Single tritone F#/Gb in C major: positive TPC bias for Gb (-6) vs F# (+6) flips spelling cleanly
    spSharp = spellPitchSequenceViterbi([[66]], keyFifths=0, keyMode="major", styleTpcBias={6: 0.60, -6: -0.60})
    spFlat = spellPitchSequenceViterbi([[66]], keyFifths=0, keyMode="major", styleTpcBias={-6: 0.60, 6: -0.60})
    assert spSharp[0][0][:2] == ("F", 1)
    assert spFlat[0][0][:2] == ("G", -1)

    # Meter BIC shift favors (6, 8) when tripleRatio > 0.58 and m == 2
    assert _stylePriorBicShift(2, 0.72, {(6, 8): 0.80, (2, 4): -0.50}) == pytest.approx(-1.60)
    assert _stylePriorBicShift(2, 0.30, {(6, 8): 0.80, (2, 4): -0.50}) == pytest.approx(1.00)

    # End-to-end inferStyleContext on synthetic notes returns finite FiLM tensors of exact dimensions
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + (i % 12), onsetSec=0.25 * i, offsetSec=0.25 * i + 0.20, velocity=80)
        for i in range(48)
    ]
    ctx = inferStyleContext(notes, bundle, tempoBpm=120.0, totalMeasures=4)
    assert set(ctx.filmByHead.keys()) == set(FILM_HEAD_DIMS.keys())
    for hName, dim in FILM_HEAD_DIMS.items():
        g, b = ctx.filmByHead[hName]
        assert g.shape == (dim,) and b.shape == (dim,)
        assert bool(np.all(np.isfinite(g))) and bool(np.all(np.isfinite(b)))

    # CLI flags parsed cleanly
    parser = buildParser()
    args = parser.parse_args(["recover", "in.wav", "--no-style-prior", "--style-prior", "custom.safetensors"])
    assert args.no_style_prior is True
    assert args.style_prior == Path("custom.safetensors")


def test_live_style_prior_bundle_all_7_film_heads_are_active() -> None:
    bundle = loadStylePriorBundle(DEFAULT_STYLE_PRIOR_PATH)
    assert set(bundle.filmGamma.keys()) == set(FILM_HEAD_DIMS.keys())
    assert set(bundle.filmBeta.keys()) == set(FILM_HEAD_DIMS.keys())
    for hName, dim in FILM_HEAD_DIMS.items():
        g = bundle.filmGamma[hName]
        b = bundle.filmBeta[hName]
        assert g.shape == (len(bundle.prototypes), dim)
        assert b.shape == (len(bundle.prototypes), dim)
        assert float(np.max(np.abs(g - 1.0))) > 1e-4, f"FiLM gamma collapsed to identity for head '{hName}'"
        assert float(np.max(np.abs(b))) > 1e-4, f"FiLM beta collapsed to zero for head '{hName}'"
