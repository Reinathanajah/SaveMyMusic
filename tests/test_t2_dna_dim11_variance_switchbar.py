from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.Config import loadPreset
from engine.dna.BarPacker import estimateBarTripletRatioFromNotes, packGraphToBarFootprints
from engine.dna.BitstringCodec import MASK_ALL, encodeBitstringU64, encodeMortonU24
from engine.dna.CSRIndex import (
    buildCsrIndex,
    loadCsrCache,
    saveCsrCache,
    selectActiveStyleShelves,
)
from engine.dna.DNASolver import solveSongDna
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)
from engine.dna.VEBUniverse import DNAUniverseStore
from engine.Schema import CandidateNoteGraph, NoteEvent, QuantizedSlot


def _note(pitch: int, onset: float, offset: float, inst: str = "piano_rh") -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        velocity=84,
        voice=1,
    )


def _synthShelfNode(
    mNum: int,
    style: str,
    *,
    chrom: float,
    tens: float,
    sync: float,
    trip: float,
    step: float,
    leap: float,
    dens: float,
) -> BarFootprintNode:
    rem = max(0.0, 0.90 - step)
    b1 = Basis1MelodicVector(
        noteDensity=dens,
        pitchCenterNorm=0.52,
        pitchSpanNorm=0.55,
        contourUpRatio=0.45,
        contourDownRatio=0.45,
        contourRepeatRatio=0.10,
        stepwiseRatio=step,
        leapRatio=leap,
        chromaticRatio=chrom,
        harmonicTension=tens,
        syncopationRatio=sync,
        tripletRatio=trip,
        polyphonyRatio=0.40,
        pitchClassEntropy=0.60,
        intervalHist6=[0.10, step, round(0.45 * rem, 4), round(0.25 * rem, 4), round(0.15 * rem, 4), round(0.10 * rem, 4)],
    )
    b2 = Basis2OrnamentVector(dynamicLevelNorm=0.55, legatoRatio=0.25, durationDutyCycle=0.85)
    b3 = Basis3SoundVector(familyOnehot5=[0.0, 0.0, 0.0, 0.0, 1.0], registerNorm=0.50)
    return BarFootprintNode(
        pieceId=f"{style}_p",
        styleLabel=style,
        measureNumber=mNum,
        instrumentId="piano_rh",
        startSec=float((mNum - 1) * 2.0),
        endSec=float(mNum * 2.0),
        noteCount=12,
        basis1=b1,
        basis2=b2,
        basis3=b3,
        laplaceShard=LaplaceComplexShard(),
        bitstringU64=encodeBitstringU64(b1, b2, b3),
        mortonU24=encodeMortonU24(b1, b2, b3),
    )


def test_t2_01_dim11_ioi_triplet_estimator_multi_regime_and_quantized_consistency() -> None:
    for bpm in (60.0, 120.0, 220.0):
        spb = 60.0 / bpm
        straight16 = [_note(60 + (i % 8), i * 0.25 * spb, (i + 0.8) * 0.25 * spb) for i in range(16)]
        assert estimateBarTripletRatioFromNotes(straight16, spb) == 0.0

        straight8 = [_note(60 + (i % 8), i * 0.50 * spb, (i + 0.8) * 0.50 * spb) for i in range(8)]
        assert estimateBarTripletRatioFromNotes(straight8, spb) == 0.0

        dotted8 = [
            _note(60, 0.0, 0.7 * spb),
            _note(62, 0.75 * spb, 0.95 * spb),
            _note(64, 1.0 * spb, 1.7 * spb),
            _note(65, 1.75 * spb, 1.95 * spb),
        ]
        assert estimateBarTripletRatioFromNotes(dotted8, spb) == 0.0

        dotted16 = [
            _note(60, 0.0, 0.35 * spb),
            _note(62, 0.375 * spb, 0.48 * spb),
            _note(64, 0.50 * spb, 0.85 * spb),
            _note(65, 0.875 * spb, 0.98 * spb),
        ]
        assert estimateBarTripletRatioFromNotes(dotted16, spb) == 0.0

        triplets = [_note(60 + (i % 6), (i / 3.0) * spb, ((i + 0.85) / 3.0) * spb) for i in range(12)]
        assert estimateBarTripletRatioFromNotes(triplets, spb) >= 0.95

        sextuplets = [_note(60 + (i % 12), (i / 6.0) * spb, ((i + 0.85) / 6.0) * spb) for i in range(24)]
        assert estimateBarTripletRatioFromNotes(sextuplets, spb) >= 0.95

    spbRub = 0.5
    rubatoOffsets = [0.0, 0.31, 0.66, 1.00, 1.35, 1.67, 2.00, 2.32, 2.68, 3.00]
    rubatoTrip = [_note(64 + (i % 4), t * spbRub, (t + 0.25) * spbRub) for i, t in enumerate(rubatoOffsets)]
    assert estimateBarTripletRatioFromNotes(rubatoTrip, spbRub) >= 0.85

    mixedNotes = [
        *[_note(60 + i, i * 0.25 * spbRub, (i + 0.8) * 0.25 * spbRub) for i in range(8)],
        *[_note(72 + i, (2.0 + i / 3.0) * spbRub, (2.0 + (i + 0.8) / 3.0) * spbRub) for i in range(6)],
    ]
    mixedRatio = estimateBarTripletRatioFromNotes(mixedNotes, spbRub)
    assert 0.30 <= mixedRatio <= 0.65

    tripletChords = [
        _note(p, (i / 3.0) * spbRub, ((i + 0.8) / 3.0) * spbRub)
        for i in range(9)
        for p in (60, 64, 67)
    ]
    assert estimateBarTripletRatioFromNotes(tripletChords, spbRub) >= 0.95

    rolledQuarters = [
        _note(p, b * spbRub + k * 0.012, (b + 0.8) * spbRub)
        for b in range(4)
        for k, p in enumerate((48, 55, 64))
    ]
    assert estimateBarTripletRatioFromNotes(rolledQuarters, spbRub) == 0.0

    preset = loadPreset("solo_piano")
    tripBarNotes = [_note(60 + (i % 6), (i / 3.0) * 0.5, ((i + 0.85) / 3.0) * 0.5) for i in range(12)]
    gUnquant = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=2.0, notes=tripBarNotes,
    )
    slots = [
        QuantizedSlot(
            instrumentId="piano_rh", startDiv=i * 8, endDiv=(i + 1) * 8,
            midiPitch=60 + (i % 6), gridName="1/12",
        )
        for i in range(12)
    ]
    gQuant = gUnquant.model_copy(update={"quantizedSlots": slots})
    nUnq = packGraphToBarFootprints(gUnquant, preset, symbolicOnly=True)[0]
    nQnt = packGraphToBarFootprints(gQuant, preset, symbolicOnly=True)[0]
    assert nUnq.basis1.tripletRatio >= 0.95
    assert abs(nUnq.basis1.tripletRatio - nQnt.basis1.tripletRatio) <= 0.05


def test_t2_02_empirical_variance_masking_eliminates_dead_dims_and_roundtrips_cache(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    n = 128
    rawPiano = rng.uniform(0.05, 0.95, size=(n, 48)).astype(np.float32)
    rawPiano[:, 30] = 0.5
    rawPiano[:, 32:36] = 0.0
    rawPiano[:, 36] = 1.0

    idxPiano = buildCsrIndex(
        digest="c" * 64,
        styleNames=["bach", "chopin"],
        eraNames=["baroque", "romantic_lyric"],
        rawVec48=rawPiano,
        nodeIds=np.arange(1, n + 1, dtype=np.int32),
        styleIdx=(np.arange(n) % 2).astype(np.uint16),
        mortonU24=np.arange(n, dtype=np.uint32),
        bitstringU64=np.arange(n, dtype=np.uint64),
        instFamily=np.full(n, 4, dtype=np.uint8),
        measureNumber=np.ones(n, dtype=np.uint16),
        noteCount=np.full(n, 10, dtype=np.uint16),
    )
    assert idxPiano.activeDimCount == 42
    assert float(idxPiano.activeWeights48[30]) == 0.0
    assert np.all(idxPiano.activeWeights48[32:37] == 0.0)
    assert float(idxPiano.activeWeights48[11]) > 0.0

    qBase = rawPiano[:2].copy()
    qPert = qBase.copy()
    qPert[:, 30] = 0.95
    qPert[:, 32:37] = [1.0, 0.0, 0.0, 0.0, 0.0]
    u2 = np.zeros(2, dtype=np.uint64)
    _, normBase, _ = idxPiano.queryBatchTopK(qBase, u2, basisMask=MASK_ALL, topK=4)
    _, normPert, _ = idxPiano.queryBatchTopK(qPert, u2, basisMask=MASK_ALL, topK=4)
    assert np.allclose(normBase, normPert, atol=1e-6)

    cp = tmp_path / "piano_masked.smmcsr"
    saveCsrCache(idxPiano, cp)
    loaded = loadCsrCache(cp, "c" * 64, n)
    assert loaded is not None
    assert loaded.activeMaskInt == idxPiano.activeMaskInt
    assert np.array_equal(loaded.activeWeights48, idxPiano.activeWeights48)
    _, normLoaded, _ = loaded.queryBatchTopK(qPert, u2, basisMask=MASK_ALL, topK=4)
    assert np.allclose(normLoaded, normBase, atol=1e-6)

    rawOrch = rawPiano.copy()
    rawOrch[:, 32:37] = 0.0
    for i in range(n):
        rawOrch[i, 32 + (i % 5)] = 1.0
    idxOrch = buildCsrIndex(
        digest="d" * 64,
        styleNames=["mahler", "mozart"],
        eraNames=["late_romantic", "classical"],
        rawVec48=rawOrch,
        nodeIds=np.arange(1, n + 1, dtype=np.int32),
        styleIdx=(np.arange(n) % 2).astype(np.uint16),
        mortonU24=np.arange(n, dtype=np.uint32),
        bitstringU64=np.arange(n, dtype=np.uint64),
        instFamily=(np.arange(n) % 5).astype(np.uint8),
        measureNumber=np.ones(n, dtype=np.uint16),
        noteCount=np.full(n, 10, dtype=np.uint16),
    )
    assert np.all(idxOrch.activeWeights48[32:37] > 0.0)

    rawConst = np.full((n, 48), 0.5, dtype=np.float32)
    idxConst = buildCsrIndex(
        digest="e" * 64,
        styleNames=["bach"],
        eraNames=["baroque"],
        rawVec48=rawConst,
        nodeIds=np.arange(1, n + 1, dtype=np.int32),
        styleIdx=np.zeros(n, dtype=np.uint16),
        mortonU24=np.zeros(n, dtype=np.uint32),
        bitstringU64=np.zeros(n, dtype=np.uint64),
        instFamily=np.zeros(n, dtype=np.uint8),
        measureNumber=np.ones(n, dtype=np.uint16),
        noteCount=np.full(n, 4, dtype=np.uint16),
    )
    assert idxConst.activeDimCount == 48
    _, constNorm, _ = idxConst.queryBatchTopK(qBase, u2, basisMask=MASK_ALL, topK=4)
    assert bool(np.all(np.isfinite(constNorm)))


def test_t2_03_multi_shelf_switchbar_isolation_auto_routing_and_ood_neutrality(tmp_path: Path) -> None:
    dbPath = tmp_path / "multi_shelf.smmdna"
    store = DNAUniverseStore(dbPath)
    compiled: list[tuple[BarFootprintNode, str]] = []
    for k in range(1, 25):
        jitter = 0.005 * (k % 5)
        compiled.append((
            _synthShelfNode(
                k, "bach",
                chrom=0.04 + jitter, tens=0.06 + jitter, sync=0.03, trip=0.0,
                step=0.68, leap=0.10, dens=0.55,
            ),
            f"bach_{k}",
        ))
        compiled.append((
            _synthShelfNode(
                k, "chopin",
                chrom=0.38 + jitter, tens=0.32 + jitter, sync=0.08, trip=0.55,
                step=0.45, leap=0.25, dens=0.72,
            ),
            f"chopin_{k}",
        ))
        compiled.append((
            _synthShelfNode(
                k, "jazz_bebop",
                chrom=0.72 + jitter, tens=0.78 + jitter, sync=0.72, trip=0.65,
                step=0.25, leap=0.45, dens=0.64,
            ),
            f"jazz_{k}",
        ))
    catalog = {
        "bach": ("baroque", "Baroque counterpoint shelf"),
        "chopin": ("romantic_lyric", "Romantic piano shelf"),
        "jazz_bebop": ("jazz", "Bebop jazz piano shelf"),
    }
    store.writeCompiledUniverse(compiled, catalog, presetName="solo_piano", codecProfile="none")
    preset = loadPreset("solo_piano")
    g44 = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=8.0)

    bachQuery = [
        _synthShelfNode(m, "target", chrom=0.05, tens=0.07, sync=0.03, trip=0.0, step=0.68, leap=0.10, dens=0.55)
        for m in range(1, 5)
    ]
    jazzQuery = [
        _synthShelfNode(m, "target", chrom=0.73, tens=0.79, sync=0.70, trip=0.65, step=0.25, leap=0.45, dens=0.64)
        for m in range(1, 5)
    ]

    profForcedJazz = solveSongDna(
        g44, preset, store, prepackedNodes=bachQuery, allowedStyles={"jazz_bebop"}, pieceId="forced_jazz",
    )
    assert set(profForcedJazz.composerAffinity.keys()) <= {"jazz_bebop"}
    assert all(pm.matchedStyle == "jazz_bebop" for bd in profForcedJazz.barDna for pm in bd.pairMatches)

    profMissingShelf = solveSongDna(
        g44, preset, store, prepackedNodes=bachQuery, allowedStyles={"gamelan"}, pieceId="missing_shelf",
    )
    assert profMissingShelf.dominantStyle == "unknown"
    assert profMissingShelf.alphaBar == 0.0

    with pytest.raises(ValueError, match="allowedStyles"):
        solveSongDna(g44, preset, store, prepackedNodes=bachQuery, allowedStyles=set(), pieceId="empty_shelf")

    idx = store.getHotIndex()
    assert idx is not None
    qJazzMat = np.stack([n.planarVector48() for n in jazzQuery], axis=0).astype(np.float32)
    qBachMat = np.stack([n.planarVector48() for n in bachQuery], axis=0).astype(np.float32)
    assert selectActiveStyleShelves(idx, qJazzMat) == {"jazz_bebop"}
    assert selectActiveStyleShelves(idx, qBachMat) == {"bach", "chopin"}

    profAutoJazz = solveSongDna(g44, preset, store, prepackedNodes=jazzQuery, pieceId="auto_jazz")
    assert profAutoJazz.dominantStyle == "jazz_bebop"
    assert profAutoJazz.alphaBar >= 0.45

    profAutoBach = solveSongDna(g44, preset, store, prepackedNodes=bachQuery, pieceId="auto_bach")
    assert profAutoBach.dominantStyle == "bach"

    g78 = CandidateNoteGraph(presetName="solo_piano", tempoBpm=132.0, timeSigNum=7, timeSigDen=8, durationSec=8.0)
    oodNodes = [
        _synthShelfNode(m, "target", chrom=0.98, tens=0.01, sync=0.95, trip=0.95, step=0.02, leap=0.95, dens=0.10)
        for m in range(1, 5)
    ]
    profOod = solveSongDna(g78, preset, store, prepackedNodes=oodNodes, pieceId="ood_78")
    assert profOod.alphaBar < 0.20
