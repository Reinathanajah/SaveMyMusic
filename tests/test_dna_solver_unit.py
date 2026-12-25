from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pytest

from engine.dna.BitstringCodec import encodeBitstringU64, encodeMortonU24
from engine.dna.DNASolver import (
    _accumulatePiecewiseBitstring,
    _barProtectsChromaticHarmony,
    _blendTop2AndKde,
    _buildBarLocalContext,
    _buildBarPosteriors,
    _dijkstraStyleTrajectory,
    _resolveBarExpression,
    _summarizeSongProfile,
    _universeSearchParams,
    solveSongDna,
)
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)
from engine.dna.ScoreParsers import STYLE_CATALOG
from engine.dna.VEBUniverse import DNAUniverseStore, UniverseManifest
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, InstrumentSpec, NoteEvent, TempoChangeEvent


def _makeNode(
    mNum: int = 1,
    inst: str = "piano_rh",
    start: float = 0.0,
    end: float = 2.0,
    nCnt: int = 4,
    chrom: float = 0.0,
    tens: float = 0.0,
    dyn: float = 0.6,
    style: str = "target",
) -> BarFootprintNode:
    b1 = Basis1MelodicVector(chromaticRatio=chrom, harmonicTension=tens)
    b2 = Basis2OrnamentVector(dynamicLevelNorm=dyn)
    b3 = Basis3SoundVector(familyOnehot5=(1.0, 0.0, 0.0, 0.0, 0.0))
    return BarFootprintNode(
        pieceId="t",
        styleLabel=style,
        measureNumber=mNum,
        instrumentId=inst,
        startSec=start,
        endSec=end,
        noteCount=nCnt,
        basis1=b1,
        basis2=b2,
        basis3=b3,
        laplaceShard=LaplaceComplexShard(),
        bitstringU64=encodeBitstringU64(b1, b2, b3),
        mortonU24=encodeMortonU24(b1, b2, b3),
    )


def test_fx158_1_same_era_matrix_top2_prior_logsumexp_and_posterior_sum() -> None:
    """[FX158.1 / F-01, F-02, F-05] Same-era transition costs, priorVec on top2 + underflow-free log-sum-exp, posterior sum == 1.0."""
    # (a) sameEraMat: Chopin -> Liszt (both Romantic) MUST cost LESS than Jazz Bebop -> Prog Metal!
    pStart = {"chopin": 0.90, "liszt": 0.10}
    pEnd = {"chopin": 0.10, "liszt": 0.90}
    _, _, costRom = _dijkstraStyleTrajectory([pStart, pEnd], ["chopin", "liszt"], switchPenalty=0.75, crossEraBonus=0.35)

    pExtStart = {"jazz_bebop": 0.90, "prog_metal": 0.10}
    pExtEnd = {"jazz_bebop": 0.10, "prog_metal": 0.90}
    _, _, costExt = _dijkstraStyleTrajectory([pExtStart, pExtEnd], ["jazz_bebop", "prog_metal"], switchPenalty=0.75, crossEraBonus=0.35)
    assert costRom < costExt, f"sameEraMat inverted! Chopin->Liszt ({costRom}) >= Jazz->Metal ({costExt})"

    # (b) _blendTop2AndKde must NOT collapse underflow at d >= 0.85 (sim = 5.7e-4 -> sim^4 = 1.1e-13)
    tau = 0.22
    for d in (0.85, 0.95, 1.00):
        sim = math.exp(-0.5 * (d / tau) ** 2)
        perTop2 = np.array([[sim, sim * 0.5, 0.0]], dtype=np.float64)
        perKde = np.array([[sim, sim * 0.5, 0.0]], dtype=np.float64)
        blended = _blendTop2AndKde(perTop2, perKde, np.array([1.0, 1.0, 1.0], dtype=np.float64))
        ratio = float(np.sum(blended[0])) / sim
        assert ratio > 0.95, f"Underflow collapse at d={d}: sum(blended)/peak={ratio:.4f}"

    # (c) _blendTop2AndKde MUST apply priorVec to BOTH perTop2 and perKde (preventing 99.8% large-corpus bias)
    # With equal top2/kde similarities and priorVec=[0.65, 1.50], style 1 must strictly outscore style 0 in BOTH branches
    eqTop2 = np.array([[0.80, 0.80]], dtype=np.float64)
    zeroKde = np.array([[0.0, 0.0]], dtype=np.float64)
    bPrior = _blendTop2AndKde(eqTop2, zeroKde, np.array([0.65, 1.50], dtype=np.float64))
    assert bPrior[0, 1] > bPrior[0, 0] * 1.5, f"priorVec ignored in perTop2 branch: {bPrior[0]}"

    # (d) Posterior sum == 1.0 even when barVotes has extra keys, and 0-count style gets 0.0 prior & 0.0 posterior
    extraVotes = {1: {"bach": 0.4, "chopin": 0.4, "extra_unlisted": 0.2}}
    post = _buildBarPosteriors([1], extraVotes, ["bach", "chopin"])[0]
    assert abs(sum(post.values()) - 1.0) < 1e-4, f"Posterior sum broken: {sum(post.values())}"

    mZero = UniverseManifest(
        compiledAtUtc="2026-01-01T00:00:00Z",
        presetName="solo_piano",
        codecProfile="none",
        totalNodes=100,
        styleCounts={"bach": 100, "mahler": 0},
        sha256Digest="a" * 64,
    )
    spw, _, _, _ = _universeSearchParams(mZero, ["bach", "mahler"], 8, 32)
    assert spw["mahler"] == 0.0, f"0-node style got non-zero priorWeight: {spw['mahler']}"


def test_fx158_2_per_staff_expression_and_chromatic_protection() -> None:
    """[FX158.2 / F-03, F-04] Per-staff nps prevents Bach/Adagio->con fuoco, and chromatic/atonal/external bars are protected."""
    # (a) Bach 4/4 @ 106 BPM with ONLY 1 whole note (barDur=2.264s) MUST stay 'semplice' (NOT 'con fuoco'!)
    bachWhole = [_makeNode(1, "piano_rh", 0.0, 2.264, nCnt=1, dyn=0.5)]
    assert _resolveBarExpression("bach", bachWhole, tempoBpm=106.0, keyMode="major") == "semplice"

    # (b) Calm Full Orchestra Adagio @ 60 BPM (13 instruments x 4 quarter notes = 52 notes total, 1.0 nps/staff!) MUST NOT be 'con fuoco'
    orchAdagio = [_makeNode(1, f"inst_{k}", 0.0, 4.0, nCnt=4, dyn=0.3) for k in range(13)]
    exprAdagio = _resolveBarExpression("mahler", orchAdagio, tempoBpm=60.0, keyMode="major")
    assert exprAdagio != "con fuoco", f"Calm 60 BPM orchestral Adagio turned into {exprAdagio!r}!"

    # (c) Mozart graceful Alberti @ 96 BPM (p/mp, 2 staves: LH 16 + RH 10 in 2.5s -> 5.2 nps/staff) stays 'grazioso'
    mozAlberti = [
        _makeNode(1, "piano_lh", 0.0, 2.5, nCnt=16, dyn=0.45),
        _makeNode(1, "piano_rh", 0.0, 2.5, nCnt=10, dyn=0.50),
    ]
    assert _resolveBarExpression("mozart", mozAlberti, tempoBpm=96.0, keyMode="major") == "grazioso"

    # (d) Chromatic protection recognizes Chopin, atonal_serial, late_romantic, and does NOT blindly protect C-major triad
    chopinChrom = [_makeNode(1, "piano_rh", 0.0, 2.0, nCnt=12, chrom=0.70, tens=0.60)]
    atonalChrom = [_makeNode(1, "piano_rh", 0.0, 2.0, nCnt=12, chrom=0.85, tens=0.80)]
    lateRomChrom = [_makeNode(1, "piano_rh", 0.0, 2.0, nCnt=10, chrom=0.35, tens=0.30)]
    extDiatonic = [_makeNode(1, "piano_rh", 0.0, 2.0, nCnt=4, chrom=0.0, tens=0.0)]

    assert _barProtectsChromaticHarmony("chopin", chopinChrom) is True
    assert _barProtectsChromaticHarmony("atonal_serial", atonalChrom) is True
    assert _barProtectsChromaticHarmony("late_romantic", lateRomChrom) is True
    assert _barProtectsChromaticHarmony("extended_modern", extDiatonic) is False

    # External atonal_serial chromaticTolerance must be high (>= 0.75), not classical fallback 0.35
    profAtonal = _summarizeSongProfile("p", "d", ["atonal_serial"], [0.9], 0.1, ([], [], {"atonal_serial": 1.0}, [], [], [], []))
    assert profAtonal.chromaticTolerance >= 0.75


def test_fx158_3_bitstring_respects_matched_and_solver_guards_audio_preset(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """[FX158.3 / F-06, F-07] _accumulatePiecewiseBitstring respects matchedBitstringU64/tie-0/NaN; solveSongDna preserves audio & warns preset mismatch."""
    # (a) 100% opposing matchedBitstringU64 on single pair MUST NOT produce fake certainty=0.2 or blindly copy target
    tU64 = 0x123456789ABCDEF0
    mInv = tU64 ^ ((1 << 64) - 1)
    outSolo, certSolo = _accumulatePiecewiseBitstring([(tU64, mInv, 0.9)])
    assert certSolo == 0.0, f"100% opposing matched bits gave non-zero certainty={certSolo}"
    assert outSolo != tU64, "Single pair ignored matchedBitstringU64 completely!"

    # Exact 50/50 tie MUST NOT bias all 64 bits to 0xFFFFFFFFFFFFFFFF
    outTie, certTie = _accumulatePiecewiseBitstring([(0, 0, 1.0), ((1 << 64) - 1, (1 << 64) - 1, 1.0)])
    assert outTie == 0 and certTie == 0.0

    # NaN weight must fail loud ValueError (not silent certainty=1.0)
    with pytest.raises(ValueError):
        _accumulatePiecewiseBitstring([(tU64, tU64, float("nan"))])

    # (b) solveSongDna logs presetName mismatch warning & forwards audio (does not drop audio unconditionally)
    db = tmp_path / "orch_db.smmdna"
    store = DNAUniverseStore(db)
    compiled = [
        (_makeNode(k + 1, "piano_rh", 0.0, 2.0, nCnt=8, style="bach"), f"bach_{k}") for k in range(4)
    ] + [
        (_makeNode(k + 1, "piano_rh", 0.0, 2.0, nCnt=10, chrom=0.4, tens=0.35, style="chopin"), f"chopin_{k}") for k in range(4)
    ]
    store.writeCompiledUniverse(compiled, STYLE_CATALOG, presetName="full_orchestra", codecProfile="clean")

    presetPiano = InstrumentationPreset(
        name="solo_piano",
        instruments=[
            InstrumentSpec(
                id="piano_rh", name="Piano RH", abbreviation="RH", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, clefSign="G", clefLine=2, midiMin=21, midiMax=108,
            )
        ],
    )
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=70.0,
        keyFifths=0,
        keyMode="minor",
        tempoChanges=[TempoChangeEvent(measureNumber=2, timeSec=2.0, tempoBpm=140.0)],
        notes=[
            NoteEvent(instrumentId="piano_rh", midiPitch=60 + (i % 5), onsetSec=i * 0.25, offsetSec=i * 0.25 + 0.2, velocity=80)
            for i in range(16)
        ],
    )
    with caplog.at_level(logging.WARNING):
        prof = solveSongDna(g, presetPiano, store, audio=None, pieceId="mismatch_test")
    assert prof.totalBarsAnalyzed >= 1
    assert any("preset" in rec.message.lower() for rec in caplog.records), "Preset mismatch produced no warning!"
    for b in prof.barDna:
        assert abs(sum(b.stylePosteriors.values()) - 1.0) < 1e-4


def test_rf2b4_29_30_linear_prior_zero_prior_peak_and_tuple_bar_local_keys() -> None:
    """[RF2B4-29|30] _blendTop2AndKde keeps priorRow linear & masks zero-prior peak; _buildBarLocalContext reads tuple[int, str]."""
    eqTop2 = np.array([[0.80, 0.80]], dtype=np.float64)
    zeroKde = np.array([[0.0, 0.0]], dtype=np.float64)
    blended = _blendTop2AndKde(eqTop2, zeroKde, np.array([0.65, 1.50], dtype=np.float64))
    ratio = float(blended[0, 1] / blended[0, 0])
    assert ratio == pytest.approx(1.50 / 0.65, rel=1e-4), f"priorRow distorted to power-4 ({ratio:.2f}x instead of 2.31x)"

    zeroPriorLeak = _blendTop2AndKde(
        np.array([[0.99, 0.05]], dtype=np.float64),
        np.array([[0.99, 0.05]], dtype=np.float64),
        np.array([0.0, 1.0], dtype=np.float64),
    )
    assert float(zeroPriorLeak[0, 1]) == pytest.approx(0.05, abs=1e-4), f"Zero-prior style leaked 0.99 peak: {zeroPriorLeak[0]}"

    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        keyMode="major",
        barLocalKeys={1: (0, "minor"), 2: (2, "major")},
    )
    _, barModes = _buildBarLocalContext(g, [1, 2])
    assert barModes == {1: "minor", 2: "major"}, f"barLocalKeys tuple[int, str] ignored: {barModes}"


def test_ghp35_solve_song_dna_skips_audio_and_f_dyn_0714_triggers_energetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[GHP-35] solveSongDna passes audio=None to packGraphToBarFootprints; 8-level f (5/7=0.7143) triggers energetic expr."""
    import engine.dna.DNASolver as ds

    assert ds._resolveEnergeticExpr("cantabile", perStaffNps=6.0, barDur=2.0, maxDyn=5.0 / 7.0, tempoBpm=120.0) == "con fuoco"
    assert ds._resolveEnergeticExpr("cantabile", perStaffNps=6.0, barDur=2.0, maxDyn=5.0 / 7.0, tempoBpm=90.0) == "appassionato"
    assert ds._resolveEnergeticExpr("semplice", perStaffNps=12.0, barDur=1.0, maxDyn=5.0 / 7.0, tempoBpm=120.0) == "con fuoco"

    db = tmp_path / "piano_db.smmdna"
    store = DNAUniverseStore(db)
    store.writeCompiledUniverse(
        [(_makeNode(1, "piano_rh", 0.0, 2.0, nCnt=8, style="chopin"), "c0")],
        STYLE_CATALOG,
        presetName="solo_piano",
        codecProfile="clean",
    )
    presetPiano = InstrumentationPreset(
        name="solo_piano",
        instruments=[
            InstrumentSpec(
                id="piano_rh", name="Piano RH", abbreviation="RH", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, clefSign="G", clefLine=2, midiMin=21, midiMax=108,
            )
        ],
    )
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80)],
    )
    seenAudio: list[object] = []
    origPack = ds.packGraphToBarFootprints

    def _spyPack(*args, **kwargs):
        seenAudio.append(kwargs.get("audio") if "audio" in kwargs else (args[2] if len(args) > 2 else None))
        return origPack(*args, **kwargs)

    monkeypatch.setattr(ds, "packGraphToBarFootprints", _spyPack)
    solveSongDna(g, presetPiano, store, audio=np.ones(8192, dtype=np.float32), pieceId="audio_skip_test")
    assert seenAudio == [None], f"solveSongDna forwarded live audio into symbolic packer: {seenAudio}"


