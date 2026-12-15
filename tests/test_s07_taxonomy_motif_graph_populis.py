from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from engine.conductor.PopulisConsensus import _runPopulisNodeConsensus
from engine.Config import loadPreset
from engine.coupled.ScoreMotifGraph import (
    FO_MIN_CHROMA_COS,
    FO_MIN_LRS,
    HUB_MAX_DF,
    HUB_MIN_DF,
    buildScoreMotifGraph,
    buildScoreMotifGraphFromArrays,
    encodeContourQ5Key,
    encodeExactQ4Key,
)
from engine.coupled.StateTensor import StateTensor
from engine.dna.InstrumentTaxonomy import (
    CANONICAL_INSTRUMENTS,
    INSTRUMENT_BY_ID,
    TOTAL_PROTOTYPE_BUDGET,
    UNPITCHED_RHYTHMIC_MASK_48,
    ProvenanceRecord,
    applyInstrumentFeatureMask,
    auditCoverageFloor,
    compileUniverseV2,
    empiricalBayesAlpha,
    isTierAGlobalPd,
    resolveCanonicalInstrumentId,
    shrinkToFamilySimilarity,
)
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.structure.FormAnalyzer import analyzeMusicalForm


def test_s07_instrument_taxonomy_18_instruments_mask_and_eb_shrinkage() -> None:
    assert len(CANONICAL_INSTRUMENTS) == 18
    assert [s.instId for s in CANONICAL_INSTRUMENTS] == list(range(1, 19))
    assert TOTAL_PROTOTYPE_BUDGET == 43800 <= 50000

    # Strict separation: 10=saxophone, 17=pitched_percussion, 18=unpitched_percussion (rhythmic-only)
    assert INSTRUMENT_BY_ID[10].canonicalName == "saxophone" and INSTRUMENT_BY_ID[10].rhythmicOnly is False
    assert INSTRUMENT_BY_ID[17].canonicalName == "pitched_percussion" and INSTRUMENT_BY_ID[17].rhythmicOnly is False
    assert INSTRUMENT_BY_ID[18].canonicalName == "unpitched_percussion" and INSTRUMENT_BY_ID[18].rhythmicOnly is True
    assert resolveCanonicalInstrumentId("alto_sax") == 10
    assert resolveCanonicalInstrumentId("clarinet") == 8
    assert resolveCanonicalInstrumentId("celesta") == 17
    assert resolveCanonicalInstrumentId("glockenspiel") == 17
    assert resolveCanonicalInstrumentId("snare_drum") == 18
    assert resolveCanonicalInstrumentId("", midiProgram=None, isDrumChannel=True) == 18
    assert resolveCanonicalInstrumentId("violin_1") == 2
    assert resolveCanonicalInstrumentId("violin_2") == 2
    assert resolveCanonicalInstrumentId("horn_3") == 11
    assert resolveCanonicalInstrumentId("piccolo") == 6
    assert resolveCanonicalInstrumentId("piano_lh") == 1

    # Rhythmic-only mask zeroes pitch/contour/harmonic dims on instId=18, identity on instId=17
    v = np.ones(48, dtype=np.float32)
    m17 = applyInstrumentFeatureMask(v, 17)
    m18 = applyInstrumentFeatureMask(v, 18)
    assert np.array_equal(m17, v)
    assert np.array_equal(m18, UNPITCHED_RHYTHMIC_MASK_48)
    assert m18[0] == 1.0 and m18[10] == 1.0 and m18[1] == 0.0 and m18[8] == 0.0 and m18[37] == 0.0

    # Empirical-Bayes family shrinkage: alpha = N / (N + 250)
    assert empiricalBayesAlpha(0) == 0.0
    assert abs(empiricalBayesAlpha(250) - 0.5) < 1e-9
    assert abs(empiricalBayesAlpha(100) - (100.0 / 350.0)) < 1e-9
    blended = shrinkToFamilySimilarity(0.90, 0.50, instPartitionCount=250)
    assert abs(float(blended) - 0.70) < 1e-9
    assert float(shrinkToFamilySimilarity(0.90, 0.50, instPartitionCount=400)) == 0.90


def test_s07_v2_compiler_tier_a_pd_floor_cap_zero_holdout_and_ram_budget() -> None:
    # 1. Tier-A Global PD check (d.<=1955 & pub<=1930 or CC0)
    assert isTierAGlobalPd(1750, 1722) is True
    assert isTierAGlobalPd(1955, 1930) is True
    assert isTierAGlobalPd(None, None, isCc0=True) is True
    assert isTierAGlobalPd(1975, 1928) is False  # Shostakovich d.1975
    assert isTierAGlobalPd(1951, 1935) is False  # pub > 1930

    # 2. Compiler enforces 0% holdout leak, Tier-A PD, K>=5 cross-era FLOOR (not cap!), per-composer cap <=200
    rng = np.random.default_rng(7)
    records: list[ProvenanceRecord] = []
    # 7 distinct Tier-A composers across 5 eras for horn (instId=11) -> >5 accepted (FLOOR, not cap!)
    hornComposers = [
        ("bach", "baroque", 1750, 1721, 300),       # 300 > cap=180 -> capped to 180
        ("mozart", "classical", 1791, 1786, 40),
        ("beethoven", "classical", 1827, 1808, 40),
        ("brahms", "romantic", 1897, 1876, 40),
        ("mahler", "late_romantic", 1911, 1904, 40),
        ("holst", "early_modern", 1934, 1921, 40),
        ("debussy", "impressionist", 1918, 1905, 40),
    ]
    for comp, era, dYr, pYr, cnt in hornComposers:
        for k in range(cnt):
            records.append(ProvenanceRecord(
                pieceId=f"{comp}_horn_{k}", sourcePath=f"pdmx/{comp}/horn_{k}.mxl",
                composer=comp, era=era, styleLabel="mahler" if era != "baroque" else "bach",
                instId=11, deathYear=dYr, pubYear=pYr, measureNumber=(k % 64) + 1, noteCount=6,
            ))
    # Add sparse tuba (instId=14, N=20 < 400 -> triggers EB shrinkage to brass family) & unpitched (instId=18)
    for k in range(20):
        records.append(ProvenanceRecord(
            pieceId=f"mahler_tuba_{k}", sourcePath=f"pdmx/mahler/tuba_{k}.mxl",
            composer="mahler", era="late_romantic", styleLabel="mahler",
            instId=14, deathYear=1911, pubYear=1905,
        ))
        records.append(ProvenanceRecord(
            pieceId=f"holst_snare_{k}", sourcePath=f"pdmx/holst/snare_{k}.mxl",
            composer="holst", era="early_modern", styleLabel="mahler",
            instId=18, deathYear=1934, pubYear=1921,
        ))
    # Inject forbidden holdouts + non-Tier-A copyright pieces (MUST be 100% rejected!)
    for badId, badPath in (
        ("chopin_winter_wind", "asap/chopin/etudes_op_25/11/score.mxl"),
        ("grieg_mountain_king", "pdmx/grieg/peer_gynt/mountain_king.mxl"),
        ("strauss_don_juan", "pdmx/strauss/don_juan.mxl"),
        ("kodaly_op8", "scores/kodaly/op8.mxl"),
        ("bach_bwv_1007", "mutopia/bach/bwv1007.mxl"),
        ("phenicx_beethoven", "phenicx/beethoven.mxl"),
        ("bach10_chorale", "bach10/01.mxl"),
        ("urmp_test_01", "urmp-test/01.mxl"),
    ):
        records.append(ProvenanceRecord(
            pieceId=badId, sourcePath=badPath, composer="bach", era="baroque",
            styleLabel="bach", instId=11, deathYear=1750, pubYear=1720,
        ))
    records.append(ProvenanceRecord(
        pieceId="shostakovich_sym5", sourcePath="scores/shostakovich/sym5.mxl",
        composer="shostakovich", era="modern", styleLabel="extended_modern",
        instId=11, deathYear=1975, pubYear=1937,
    ))

    nRec = len(records)
    raw48 = rng.uniform(0.1, 0.9, size=(nRec, 48)).astype(np.float32)
    bits64 = rng.integers(0, 1 << 62, size=nRec, dtype=np.uint64)
    mort24 = rng.integers(0, 1 << 24, size=nRec, dtype=np.uint32)
    uV2 = compileUniverseV2(raw48, bits64, mort24, records, perComposerCap=180, digest="a" * 64)

    assert uV2.rejectedHoldout == 8, f"Expected all 8 holdouts rejected, got {uV2.rejectedHoldout}"
    assert uV2.rejectedNonTierA == 1, f"Expected 1 non-Tier-A rejected, got {uV2.rejectedNonTierA}"
    # Horn: 180 (bach capped from 300) + 6 * 40 = 420 -> all 7 composers retained (FLOOR, not capped at 5!)
    assert uV2.instCounts[11] == 420
    nCompH, nEraH, okH = uV2.coverageAudit[11]
    assert nCompH == 7 and nEraH >= 5 and okH is True
    assert uV2.coverageAudit[14][2] is False  # tuba has only 1 composer -> below K>=5 floor
    # Unpitched rows have pitch/harmonic dims masked to 0 inside uX
    unpRows = uV2.csrIndex.uX[uV2.instIds == 18]
    assert unpRows.shape[0] == 20 and float(np.max(np.abs(unpRows[:, 1:10]))) == 0.0

    # Query branched with EB shrinkage (tuba N=20 < 400)
    q = rng.uniform(0.1, 0.9, size=(3, 48)).astype(np.float32)
    scTuba = uV2.queryBranchedPerIdiom(q, instId=14)
    scUnp = uV2.queryBranchedPerIdiom(q, instId=18)
    assert scTuba.shape == (3, uV2.csrIndex.nStyles) and np.all(np.isfinite(scTuba))
    assert scUnp.shape == (3, uV2.csrIndex.nStyles) and np.all(np.isfinite(scUnp))

    # 3. Measure exact 3pp.v2 RAM footprint at full 43,800 inst + 25,000 64D ensemble scale (~8.9 MB!)
    nFull = TOTAL_PROTOTYPE_BUDGET
    fullVecs = rng.uniform(0.0, 1.0, size=(nFull, 48)).astype(np.float32)
    fullBits = np.arange(nFull, dtype=np.uint64)
    fullMort = np.arange(nFull, dtype=np.uint32)
    ensFp16 = np.zeros((25000, 64), dtype=np.float16)
    from engine.dna.CSRIndex import buildCsrIndex
    from engine.dna.InstrumentTaxonomy import CompiledUniverseV2
    csrFull = buildCsrIndex(
        digest="b" * 64, styleNames=["bach", "mozart", "chopin", "liszt", "mahler", "extended_modern"],
        eraNames=["baroque", "classical", "romantic_lyric", "romantic_virtuoso", "late_romantic", "modern_extended"],
        rawVec48=fullVecs, nodeIds=np.arange(1, nFull + 1, dtype=np.int32),
        styleIdx=(np.arange(nFull) % 6).astype(np.uint16), mortonU24=fullMort,
        bitstringU64=fullBits, instFamily=(np.arange(nFull) % 5).astype(np.uint8),
        measureNumber=np.ones(nFull, dtype=np.uint16), noteCount=np.full(nFull, 6, dtype=np.uint16),
    )
    v2Full = CompiledUniverseV2(
        csrIndex=csrFull, instIds=((np.arange(nFull) % 18) + 1).astype(np.uint8),
        instCounts={}, coverageAudit={}, rejectedHoldout=0, rejectedNonTierA=0,
        ensemblePrototypesFp16=ensFp16,
    )
    ramMb = v2Full.ramBytes() / (1024.0 * 1024.0)
    print(f"\n[S07 3pp.v2 RAM] 43.8k inst + 25k 64D ens = {ramMb:.2f} MB (target ~8.9 MB)")
    assert 7.5 <= ramMb <= 9.5, f"3pp.v2 RAM out of expected ~8.9 MB envelope: {ramMb:.2f} MB"


def test_s07_score_motif_graph_hashes_hubs_factor_oracle_and_symphony_benchmark() -> None:
    # 1. Exact q=4 (transposition + tempo invariant) & Contour q=5 (modal major/minor invariant)
    pMaj = [60, 62, 64, 65, 67, 65]
    pTr5 = [p + 5 for p in pMaj]
    pMin = [60, 62, 63, 65, 67, 65]  # minor 3rd (Eb) instead of major 3rd (E) -> +1/-1 modal shift
    iois1 = [0.25, 0.25, 0.50, 0.25, 0.25]
    iois2 = [0.375, 0.375, 0.75, 0.375, 0.375]  # 1.5x slower tempo
    assert encodeExactQ4Key(pMaj[:5], iois1[:4]) == encodeExactQ4Key(pTr5[:5], iois2[:4])
    assert encodeExactQ4Key(pMaj[:5], iois1[:4]) != encodeExactQ4Key(pMin[:5], iois1[:4])
    assert encodeContourQ5Key(pMaj, iois1) == encodeContourQ5Key(pTr5, iois2)
    assert encodeContourQ5Key(pMaj, iois1) == encodeContourQ5Key(pMin, iois1)

    # 2. Verify SoA arithmetic, rest skipping, IDF hub cap (2<=B<=32), and 0% Factor Oracle FP
    rng = np.random.default_rng(123)
    M, I, N = 1200, 25, 150000
    notesPerStream = N // I
    instIdx = np.repeat(np.arange(I, dtype=np.int32), notesPerStream)
    measIdx = np.tile(np.repeat(np.arange(M, dtype=np.int32), notesPerStream // M), I)
    onset = measIdx.astype(np.float64) * 2.0 + np.tile(np.linspace(0.0, 1.8, notesPerStream // M), M * I)
    pitches = rng.integers(48, 84, size=N, dtype=np.int32)
    # Inject 6 exposition/recapitulation motif occurrences (+5st transposed) per stream (B=6 in [2..32])
    motif = np.array([60, 62, 64, 65, 67, 69, 67, 65, 64, 62], dtype=np.int32)
    for i in range(I):
        base = i * notesPerStream
        for mPos in (10, 40, 200, 600, 950, 1100):
            idx0 = base + mPos * 5
            pitches[idx0 : idx0 + 10] = motif + (i % 12) + (5 if mPos >= 600 else 0)
    # Inject ubiquitous ostinato across 60 bars on stream 0 (B=60 > 32 -> MUST be filtered by IDF cap!)
    ost = np.array([50, 57, 50, 57, 50], dtype=np.int32)
    for mPos in range(300, 360):
        pitches[mPos * 5 : mPos * 5 + 5] = ost
    # Leave a multi-bar rest on stream 0 at measures 5..7 (0-indexed 4..6) to verify O(1) rest skipping
    keepMask = ~((instIdx == 0) & (measIdx >= 4) & (measIdx <= 6))
    weights = np.ones(int(np.sum(keepMask)), dtype=np.float32)
    names = [f"inst_{i:02d}" for i in range(I)]

    t0 = time.perf_counter()
    g = buildScoreMotifGraphFromArrays(
        instIdx[keepMask], measIdx[keepMask], onset[keepMask], pitches[keepMask], weights, M, names,
    )
    buildSec = time.perf_counter() - t0
    ramMb = g.ramBytes() / (1024.0 * 1024.0)

    # Check O(1) lattice arithmetic & multi-bar rest skipping
    uBar4 = g.nodeId(4, 0)
    uBar8 = g.nodeId(8, 0)
    assert g.temporalNext(uBar4) == g.nodeId(5, 0)
    assert int(g.nextActive[uBar4]) == uBar8
    assert int(g.prevActive[uBar8]) == uBar4
    assert (int(g.barActiveInstMask[4]) & 1) == 0 and (int(g.barActiveInstMask[7]) & 1) == 1

    # Check IDF cap 2 <= B <= 32 on ALL hubs (ubiquitous 60-bar ostinato dropped!)
    hubSizes = np.diff(g.hubIndptr)
    assert hubSizes.size > 0 and int(np.min(hubSizes)) >= HUB_MIN_DF and int(np.max(hubSizes)) <= HUB_MAX_DF
    ostKey = encodeExactQ4Key(ost.tolist(), [0.45, 0.45, 0.45, 0.45])
    assert g.lookupExactHub(ostKey) == -1

    # Check 0% Factor Oracle FP (every stored FO match satisfies lrs>=5 and chroma>=0.85)
    assert g.foSrcNode.size > 0
    assert int(np.min(g.foLen)) >= FO_MIN_LRS
    assert float(np.min(g.foChromaCos)) >= FO_MIN_CHROMA_COS - 1e-3

    # Benchmark O(1) lookup (<1 us) & pointer-free CSR hop (<1 us)
    keys = list(g.exactKeyToHub.keys())[:2000]
    tL = time.perf_counter()
    for _ in range(50):
        for k in keys:
            _ = g.exactKeyToHub.get(k, -1)
    lookupUs = (time.perf_counter() - tL) * 1e6 / (50 * len(keys))

    hPtr, hNodes = g.hubIndptr, g.hubNodes
    nH = min(g.nHubs, 5000)
    totalEdges = int(hPtr[nH])
    tH = time.perf_counter()
    acc = 0
    for _ in range(20):
        for h in range(nH):
            acc += int(hNodes[hPtr[h] : hPtr[h + 1]].size)
    hopUs = (time.perf_counter() - tH) * 1e6 / max(1, 20 * totalEdges)

    print(
        f"\n[S07 Symphony Bench M={M}, I={I}, N={int(np.sum(keepMask))}] "
        f"build={buildSec:.3f}s (<0.5s), RAM={ramMb:.2f} MB (<=12MB), "
        f"lookup={lookupUs:.3f} us (<1us), hop={hopUs * 1000.0:.1f} ns (<1000ns), "
        f"hubs={g.nHubs}, foMatches={g.foSrcNode.size}"
    )
    assert buildSec < 0.5, f"Symphony build {buildSec:.3f}s >= 0.5s"
    assert ramMb <= 12.0, f"Symphony RAM {ramMb:.2f} MB > 12.0 MB"
    assert lookupUs < 1.0, f"Lookup {lookupUs:.3f} us >= 1.0 us"
    assert hopUs < 1.0, f"CSR hop {hopUs:.3f} us >= 1.0 us"


def test_s07_populis_o1_b20_cross_inst_and_form_analyzer_r13(tmp_path: Path) -> None:
    # 1. R13: FormAnalyzer persists [M, M] ssm + [M, 16] barFeats16 to StateTensor.motifLedger
    piano = loadPreset("solo_piano")
    beat = 0.5
    bts = [k * beat for k in range(16 * 4)]
    notesR13: list[NoteEvent] = []
    for bar in range(16):
        motif = [60, 64, 67, 72] if (bar % 8) < 4 else [62, 65, 69, 74]
        for b, p in enumerate(motif):
            t0 = (bar * 4 + b) * beat
            notesR13.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.45, velocity=84))
    graphR13 = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=32.0, beatTimesSec=bts, notes=notesR13,
    )
    with StateTensor.openRun("s07_r13", scratchRoot=tmp_path) as z:
        markers, _ = analyzeMusicalForm(graphR13, piano, stateTensor=z)
        assert markers
        assert z.motifLedger is not None and z.motifLedger.ssm is not None and z.motifLedger.barFeats16 is not None
        assert z.motifLedger.ssm.shape == (16, 16)
        assert z.motifLedger.barFeats16.shape == (16, 16)
        assert float(z.motifLedger.ssm[0, 8]) > 0.99  # Bar 1 == Bar 9 motif repeat!
        assert z.slots["motifLedger"] is z.motifLedger

    # 2. B20: Populis _clearChainStaccatoGlitches MUST compute nxtDt strictly within the same instrument!
    # 4 identical legato-dominated bars (>= 24 notes, >= 85% non-staccato):
    # - piano_rh has genuine staccato quarter notes (0.50s apart), while piano_lh plays 0.06s later!
    # - piano_lh has 1 rapid same-instrument staccato glitch (0.08s before next piano_lh note, vel=80 < 112).
    b20Notes: list[NoteEvent] = []
    for bar in range(4):
        base = bar * 2.0
        for b in range(4):
            tRh = base + b * 0.50
            b20Notes.append(NoteEvent(
                instrumentId="piano_rh", midiPitch=72 + (b % 2), onsetSec=tRh, offsetSec=tRh + 0.12,
                velocity=85, articulation="staccato" if (bar == 1 and b == 0) else "legato",
            ))
            # LH plays 0.06s after RH (previously triggered false B20 staccato wipe on RH!)
            tLh = tRh + 0.06
            b20Notes.append(NoteEvent(
                instrumentId="piano_lh", midiPitch=48, onsetSec=tLh, offsetSec=tLh + 0.30,
                velocity=80, articulation="legato",
            ))
        if bar == 2:
            # Genuine rapid same-instrument LH staccato glitch (0.08s before next LH note)
            b20Notes.append(NoteEvent(
                instrumentId="piano_lh", midiPitch=55, onsetSec=base + 0.48, offsetSec=base + 0.53,
                velocity=80, articulation="staccato",
            ))
    workOut, _, _, artCleared = _runPopulisNodeConsensus(
        notes=b20Notes, nBars=4, beatTimesSec=[k * 0.5 for k in range(16)],
        tempoBpm=120.0, beatsPerBar=4, suddenBars=set(),
    )
    rhStacc = [n for n in workOut if n.instrumentId == "piano_rh" and abs(n.onsetSec - 2.0) < 1e-4][0]
    lhGlitch = [n for n in workOut if n.instrumentId == "piano_lh" and abs(n.onsetSec - 4.48) < 1e-4][0]
    assert rhStacc.articulation == "staccato", "B20 regression: cross-inst LH note wiped genuine RH staccato!"
    assert lhGlitch.articulation == "none" and artCleared == 1, f"Same-inst LH glitch should clear (artCleared={artCleared})"

    # 3. O(1) Populis scalability on 400-bar symphony with transposed +5st reprise
    mBig = 400
    bigNotes: list[NoteEvent] = []
    motifP = [64, 63, 64, 60, 62, 59]
    for bar in range(mBig):
        shift = 5 if bar in (350, 351) else (0 if bar in (0, 1, 2) else ((bar * 7) % 11) + 1)
        seq = motifP if bar in (0, 1, 2, 350, 351) else [50 + ((bar + k * 3) % 19) for k in range(6)]
        for b in range(4):
            for k in range(6):
                t0 = (bar * 4 + b + k / 6.0) * 0.5
                bigNotes.append(NoteEvent(
                    instrumentId="piano_rh", midiPitch=seq[k] + shift, onsetSec=t0, offsetSec=t0 + 0.075, velocity=86,
                ))
    tP = time.perf_counter()
    _, prefBig, descsBig, _ = _runPopulisNodeConsensus(
        notes=bigNotes, nBars=mBig, beatTimesSec=[k * 0.5 for k in range(mBig * 4)],
        tempoBpm=120.0, beatsPerBar=4, suddenBars=set(),
    )
    popSec = time.perf_counter() - tP
    print(f"[S07 Populis O(1) M={mBig}] elapsed={popSec:.3f}s, bar351_anchor={descsBig[350].motifAnchorBar}, grid={prefBig.get(351)}")
    assert descsBig[350].motifAnchorBar in (1, 2, 3)
    assert prefBig.get(351) == "1/24"
    assert popSec < 1.5
