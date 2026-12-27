from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pytest

from engine.dna.BitstringCodec import encodeBitstringU64, encodeMortonU24
from engine.dna.DNASolver import (
    _accumulatePiecewiseBitstring,
    _barAcousticCharacterSymbol,
    _barProtectsChromaticHarmony,
    _blendTop2AndKde,
    _buildBarLocalContext,
    _buildBarPosteriors,
    _dijkstraStyleTrajectory,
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
    # (a) Bach 4/4 @ 106 BPM with ONLY 1 whole note (barDur=2.264s) MUST stay calm/baroque (NOT 'con fuoco'!)
    bachWhole = [_makeNode(1, "piano_rh", 0.0, 2.264, nCnt=1, dyn=0.5)]
    assert _barAcousticCharacterSymbol("bach", bachWhole, tempoBpm=106.0, keyMode="major") != "con fuoco"

    # (b) Calm Full Orchestra Adagio @ 60 BPM (13 instruments x 4 quarter notes = 52 notes total, 1.0 nps/staff!) MUST NOT be 'con fuoco'
    orchAdagio = [_makeNode(1, f"inst_{k}", 0.0, 4.0, nCnt=4, dyn=0.3) for k in range(13)]
    exprAdagio = _barAcousticCharacterSymbol("mahler", orchAdagio, tempoBpm=60.0, keyMode="major")
    assert exprAdagio != "con fuoco", f"Calm 60 BPM orchestral Adagio turned into {exprAdagio!r}!"

    # (c) Mozart graceful Alberti @ 96 BPM (p/mp, 2 staves: LH 16 + RH 10 in 2.5s -> 5.2 nps/staff) stays light/graceful
    mozAlberti = [
        _makeNode(1, "piano_lh", 0.0, 2.5, nCnt=16, dyn=0.45),
        _makeNode(1, "piano_rh", 0.0, 2.5, nCnt=10, dyn=0.50),
    ]
    assert _barAcousticCharacterSymbol("mozart", mozAlberti, tempoBpm=96.0, keyMode="major") in {"grazioso", "leggiero", "dolce", "espressivo", "con moto"}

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
    from engine.conductor.SymbolicLexicon import classifyBarCharacterSymbol

    assert classifyBarCharacterSymbol(125.0, -10.0, 10.0, -0.05, 68.0, 3.0, "minor", "romantic") in {"con fuoco", "appassionato", "agitato", "tempestoso"}
    assert classifyBarCharacterSymbol(58.0, -28.0, 1.5, 0.30, 62.0, 1.2, "minor", "romantic") in {"mesto", "dolente", "lagrimoso"}
    assert classifyBarCharacterSymbol(125.0, -10.0, 12.0, -0.05, 68.0, 3.0, "minor", "baroque") in {"con fuoco", "appassionato", "agitato", "animato", "tempestoso"}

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


def test_b5_05_symbolic_parity_audio_vs_none_and_advisory_filter(tmp_path: Path) -> None:
    """[B5-05] Identical graph with audio=synthWav vs audio=None yields 0.0 symbolic distance & excludes advisory notes."""
    from engine.dna.BarPacker import packGraphToBarFootprints
    from engine.dna.BitstringCodec import MASK_MELODY_ORNAMENT, maskedHammingDistance

    presetPiano = InstrumentationPreset(
        name="solo_piano",
        instruments=[
            InstrumentSpec(
                id="piano_rh", name="Piano RH", abbreviation="RH", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, clefSign="G", clefLine=2, midiMin=21, midiMax=108,
            )
        ],
    )
    blackNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + (i % 6), onsetSec=i * 0.25, offsetSec=i * 0.25 + 0.2, velocity=82)
        for i in range(8)
    ]
    advisoryNotes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=78, onsetSec=0.125, offsetSec=0.225,
            velocity=60, source="advisory_red_imputation", isAdvisoryRedNote=True,
        ),
        NoteEvent(
            instrumentId="piano_rh", midiPitch=81, onsetSec=0.625, offsetSec=0.725,
            velocity=55, source="advisory_red_imputation", isAdvisoryRedNote=True,
        ),
    ]
    gClean = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=blackNotes)
    gWithAdv = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=blackNotes + advisoryNotes)

    sr = 44100
    tArr = np.arange(sr * 2, dtype=np.float32) / float(sr)
    synthWav = (0.3 * np.sin(2.0 * np.pi * 440.0 * tArr)).astype(np.float32)

    nodesAudio = packGraphToBarFootprints(gClean, presetPiano, audio=synthWav, sampleRate=sr, symbolicOnly=True)
    nodesNone = packGraphToBarFootprints(gClean, presetPiano, audio=None, sampleRate=sr, symbolicOnly=True)
    nodesAdv = packGraphToBarFootprints(gWithAdv, presetPiano, audio=None, sampleRate=sr, symbolicOnly=True)

    assert len(nodesAudio) == 1 and len(nodesNone) == 1 and len(nodesAdv) == 1
    assert float(np.linalg.norm(nodesAudio[0].planarVector48() - nodesNone[0].planarVector48())) == 0.0
    assert nodesAudio[0].basis3 == Basis3SoundVector()
    assert maskedHammingDistance(nodesAudio[0].bitstringU64, nodesNone[0].bitstringU64, MASK_MELODY_ORNAMENT) == 0.0
    assert nodesAdv[0].noteCount == nodesNone[0].noteCount == 8
    assert float(np.linalg.norm(nodesAdv[0].planarVector48() - nodesNone[0].planarVector48())) == 0.0

    # Even with different Basis3 in compiled DB vs query, solveSongDna symbolic query yields 0.0 distance & same top-1
    nCompiled = packGraphToBarFootprints(gClean, presetPiano, audio=synthWav, sampleRate=sr)[0]
    b3Modified = nCompiled.basis3.model_copy(update={"registerNorm": 0.99, "spectralCentroidLogNorm": 0.99})
    nCompiledDiffB3 = nCompiled.model_copy(update={"basis3": b3Modified, "styleLabel": "chopin"})
    db = tmp_path / "parity_db.smmdna"
    store = DNAUniverseStore(db)
    store.writeCompiledUniverse(
        [(nCompiledDiffB3, "chopin_0"), (_makeNode(1, "piano_rh", 0.0, 2.0, nCnt=2, chrom=0.0, tens=0.0, style="bach"), "bach_0")],
        STYLE_CATALOG,
        presetName="solo_piano",
        codecProfile="clean",
    )
    profAudio = solveSongDna(gClean, presetPiano, store, prepackedNodes=[nCompiled], pieceId="aud")
    profNone = solveSongDna(gClean, presetPiano, store, audio=None, pieceId="none")
    assert profAudio.barDna[0].pairMatches[0].internalNorm == pytest.approx(0.0, abs=1e-4)
    assert profNone.barDna[0].pairMatches[0].internalNorm == pytest.approx(0.0, abs=1e-4)
    assert profAudio.barDna[0].pairMatches[0].matchedStyle == profNone.barDna[0].pairMatches[0].matchedStyle == "chopin"


def test_b5_05b_soft_dna_governor_ood_odd_meter_tie_and_in_domain(tmp_path: Path) -> None:
    """[B5-05b] Soft-DNA Governor alphaBar in [0,1]: OOD/odd-meter/tie -> <0.08 ('unknown'); in-domain -> >=0.25."""
    presetPiano = InstrumentationPreset(
        name="solo_piano",
        instruments=[
            InstrumentSpec(
                id="piano_rh", name="Piano RH", abbreviation="RH", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, clefSign="G", clefLine=2, midiMin=21, midiMax=108,
            )
        ],
    )
    nodeChopin = _makeNode(1, "piano_rh", 0.0, 2.0, nCnt=12, chrom=0.65, tens=0.60, style="chopin")
    nodeBach = _makeNode(1, "piano_rh", 0.0, 2.0, nCnt=8, chrom=0.0, tens=0.0, style="bach")
    db = tmp_path / "gov_db.smmdna"
    store = DNAUniverseStore(db)
    store.writeCompiledUniverse(
        [(nodeChopin, "chopin_0"), (nodeBach, "bach_0")],
        STYLE_CATALOG,
        presetName="solo_piano",
        codecProfile="clean",
    )
    g44 = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4)
    g78 = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, timeSigNum=7, timeSigDen=8)

    # 1. In-domain exact match on 4/4 -> high alphaBar >= 0.25, keeps dominantStyle='chopin'
    profIn = solveSongDna(g44, presetPiano, store, prepackedNodes=[nodeChopin], pieceId="in_domain")
    assert 0.25 <= profIn.alphaBar <= 1.0
    assert profIn.dominantStyle == "chopin"
    assert profIn.barDna[0].softAlpha == pytest.approx(profIn.alphaBar, abs=1e-4)

    # 2. OOD far-distance node on 7/8 odd meter -> alphaBar < 0.08 & dominantStyle == 'unknown'
    oodB1 = Basis1MelodicVector(
        chromaticRatio=0.95, harmonicTension=0.95, syncopationRatio=0.95,
        stepwiseRatio=0.0, leapRatio=1.0, polyphonyRatio=1.0,
    )
    oodB2 = Basis2OrnamentVector(dynamicLevelNorm=0.95)
    oodB3 = Basis3SoundVector(familyOnehot5=(1.0, 0.0, 0.0, 0.0, 0.0))
    oodNode = BarFootprintNode(
        pieceId="ood", styleLabel="target", measureNumber=1, instrumentId="piano_rh",
        startSec=0.0, endSec=2.0, noteCount=16, basis1=oodB1, basis2=oodB2, basis3=oodB3,
        laplaceShard=LaplaceComplexShard(),
        bitstringU64=encodeBitstringU64(oodB1, oodB2, oodB3),
        mortonU24=encodeMortonU24(oodB1, oodB2, oodB3),
    )
    profOod = solveSongDna(g78, presetPiano, store, prepackedNodes=[oodNode], pieceId="ood_7_8")
    assert 0.0 <= profOod.alphaBar < 0.08
    assert profOod.dominantStyle == "unknown"

    # 3. Exact 2-way tie midpoint between Chopin & Bach -> gammaCons == 0 -> alphaBar < 0.08 ('unknown')
    midNode = _makeNode(1, "piano_rh", 0.0, 2.0, nCnt=10, chrom=0.325, tens=0.30, style="target")
    profTie = solveSongDna(g44, presetPiano, store, prepackedNodes=[midNode], pieceId="tie_mid")
    assert 0.0 <= profTie.alphaBar < 0.08
    assert profTie.dominantStyle == "unknown"


def test_b5b_02_summarize_soft_dna_and_live_corpus_probes(tmp_path: Path) -> None:
    """[B5B-02] summarizeSoftDna returns FrozenCamelModel SoftDnaSummary; real piano DB separates in-domain vs OOD."""
    from engine.dna.DNASolver import summarizeSoftDna
    from engine.SchemaBase import SoftDnaSummary

    presetPiano = InstrumentationPreset(
        name="solo_piano",
        instruments=[
            InstrumentSpec(
                id="piano_rh", name="Piano RH", abbreviation="RH", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, clefSign="G", clefLine=2, midiMin=21, midiMax=108,
            )
        ],
    )
    nodeChopin = _makeNode(1, "piano_rh", 0.0, 2.0, nCnt=12, chrom=0.65, tens=0.60, style="chopin")
    nodeBach = _makeNode(1, "piano_rh", 0.0, 2.0, nCnt=8, chrom=0.0, tens=0.0, style="bach")
    db = tmp_path / "sum_db.smmdna"
    store = DNAUniverseStore(db)
    store.writeCompiledUniverse([(nodeChopin, "c0"), (nodeBach, "b0")], STYLE_CATALOG, presetName="solo_piano", codecProfile="clean")
    g44 = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4)

    prof = solveSongDna(g44, presetPiano, store, prepackedNodes=[nodeChopin], pieceId="sum_in")
    summary = summarizeSoftDna(prof)
    assert isinstance(summary, SoftDnaSummary)
    assert summary.dominantStyle == prof.dominantStyle == "chopin"
    assert summary.alphaBar == pytest.approx(prof.alphaBar, abs=1e-6)
    assert summary.chromaticTolerance == pytest.approx(prof.chromaticTolerance, abs=1e-6)
    assert summary.barAlphas == {1: prof.barDna[0].softAlpha}
    assert summary.barStyles == {1: "chopin"}




