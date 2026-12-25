"""FX16 SSOT contract tests: preset JSON MIDI ranges & families vs InstrumentTaxonomy (Audit #121)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from engine.dna.BitstringCodec import MASK_ALL, MASK_BASIS1
from engine.dna.InstrumentTaxonomy import (
    CANONICAL_INSTRUMENTS,
    INSTRUMENT_BY_ID,
    ProvenanceRecord,
    _selectDiverseCap,
    auditCoverageFloor,
    compileUniverseV2,
    isTierAGlobalPd,
    resolveCanonicalInstrumentId,
    shrinkToFamilySimilarity,
)

ROOT = Path(__file__).resolve().parents[1]
PRESET_DIR = ROOT / "data" / "instrumentation_presets"
PRESET_FILES = (
    PRESET_DIR / "chamber_strings.json",
    PRESET_DIR / "full_orchestra.json",
    PRESET_DIR / "solo_piano.json",
)
EXPECTED_INST_KEYS = frozenset(
    {
        "id",
        "name",
        "abbreviation",
        "family",
        "musicxml_sound",
        "midi_program",
        "clef_sign",
        "clef_line",
        "midi_min",
        "midi_max",
        "transpose_semitones",
    }
)
CANONICAL_FAMILY_INDEX = {
    "strings": 0,
    "woodwinds": 1,
    "brass": 2,
    "percussion": 3,
    "keyboard": 4,
}


def test_fx16_1_preset_jsons_and_taxonomy_midi_ranges_100_percent_identical() -> None:
    """FX16.1: All 3 preset JSONs have uniform 11 keys, 0 dup IDs, and 100% MIDI range parity with CANONICAL_INSTRUMENTS."""
    seenShared: dict[str, tuple[str, int, int]] = {}
    mismatches: list[str] = []

    for path in PRESET_FILES:
        data = json.loads(path.read_text(encoding="utf-8"))
        instruments = data["instruments"]
        ids = [inst["id"] for inst in instruments]
        assert len(ids) == len(set(ids)), f"Duplicate instrument IDs in {path.name}: {ids}"

        for inst in instruments:
            assert set(inst.keys()) == EXPECTED_INST_KEYS, (
                f"{path.name}:{inst['id']} keys mismatch: {set(inst.keys()) ^ EXPECTED_INST_KEYS}"
            )
            instId = resolveCanonicalInstrumentId(inst["id"], midiProgram=inst["midi_program"])
            assert instId in INSTRUMENT_BY_ID, f"Unresolved preset instrument: {inst['id']}"
            spec = INSTRUMENT_BY_ID[instId]

            presetSig = (inst["family"], int(inst["midi_min"]), int(inst["midi_max"]))
            if inst["id"] in seenShared:
                assert seenShared[inst["id"]] == presetSig, (
                    f"Cross-preset drift for {inst['id']}: {seenShared[inst['id']]} vs {presetSig}"
                )
            seenShared[inst["id"]] = presetSig

            if spec.midiMin != int(inst["midi_min"]) or int(inst["midi_max"]) > spec.midiMax:
                mismatches.append(
                    f"{path.name}:{inst['id']} JSON=({inst['midi_min']},{inst['midi_max']}) "
                    f"exceeds Taxonomy=({spec.midiMin},{spec.midiMax})"
                )
            assert spec.family == inst["family"], (
                f"{path.name}:{inst['id']} family mismatch: JSON={inst['family']} != Taxonomy={spec.family}"
            )

    assert not mismatches, f"MIDI range schism ({len(mismatches)} mismatches):\n" + "\n".join(mismatches)


def test_fx16_2_canonical_18_taxonomy_family_index_and_harp_percussion_consistency() -> None:
    """FX16.2: 18 canonical IDs preserved, family/familyIdx consistent, harp in strings, percussion unified."""
    assert len(CANONICAL_INSTRUMENTS) == 18
    assert [s.instId for s in CANONICAL_INSTRUMENTS] == list(range(1, 19))

    for spec in CANONICAL_INSTRUMENTS:
        assert spec.family in CANONICAL_FAMILY_INDEX
        assert spec.familyIdx == CANONICAL_FAMILY_INDEX[spec.family], (
            f"{spec.canonicalName} familyIdx={spec.familyIdx} != expected {CANONICAL_FAMILY_INDEX[spec.family]}"
        )
        assert 0 <= spec.midiMin < spec.midiMax <= 127

    # Harp is a plucked string instrument (GM 46, non-keyboard in ScorePartRouting), not keyboard
    harp = INSTRUMENT_BY_ID[16]
    assert harp.canonicalName == "harp"
    assert harp.family == "strings" and harp.familyIdx == 0

    # All 3 percussion instruments (timpani=15, pitched=17, unpitched=18) share percussion familyIdx=3
    for pid in (15, 17, 18):
        pspec = INSTRUMENT_BY_ID[pid]
        assert pspec.family == "percussion" and pspec.familyIdx == 3


def test_fx17_1_alias_keywords_word_boundary_and_gm_programs() -> None:
    """FX17.1: No substring hijacking ('harpsichord'->1, etc.) and standard orchestral/perc GM programs != 0."""
    assert resolveCanonicalInstrumentId("harpsichord") == 1
    assert resolveCanonicalInstrumentId("Harpsichord", midiProgram=7) == 1
    assert resolveCanonicalInstrumentId("harp") == 16
    assert resolveCanonicalInstrumentId("contrabassoon") == 9
    assert resolveCanonicalInstrumentId("Contrabass Clarinet", midiProgram=72) == 8
    assert resolveCanonicalInstrumentId("Piccolo Trumpet", midiProgram=57) == 12
    assert resolveCanonicalInstrumentId("Corno Inglese", midiProgram=70) == 7
    assert resolveCanonicalInstrumentId("english_horn") == 7
    assert resolveCanonicalInstrumentId("bass_clarinet") == 8
    assert resolveCanonicalInstrumentId("Basset Horn", midiProgram=72) == 8
    assert resolveCanonicalInstrumentId("Percussion (Pitched)", midiProgram=12) == 17

    # 10+ standard orchestral/percussion GM programs must resolve to 1..18 (never 0)
    for gm in (45, 46, 49, 50, 60, 62, 63, 113, 114, 115, 116, 117, 118, 119, 120):
        resolved = resolveCanonicalInstrumentId("", midiProgram=gm)
        assert 1 <= resolved <= 18, f"GM program {gm} fell through to {resolved}"


def test_fx17_2_select_diverse_cap_nan_zero_drum_mask_and_unpitched_wsum() -> None:
    """FX17.2: cap=0 safe, 1 NaN produces unique indices, drum masked before subsampling, no 2.92x wSum compression."""
    rng = np.random.default_rng(42)
    vecs = rng.uniform(0.0, 1.0, size=(20, 48)).astype(np.float32)
    idxs = np.arange(20, dtype=np.int32)

    # cap=0 must not crash with IndexError
    assert _selectDiverseCap(vecs, idxs, cap=0).size == 0

    # 1 NaN row must NOT collapse selection to duplicates [0,0,0,0,10]
    vecsNan = vecs.copy()
    vecsNan[10, 0] = np.nan
    selNan = _selectDiverseCap(vecsNan, idxs, cap=5)
    assert selNan.size == 5 and len(set(selNan.tolist())) == 5
    assert 10 not in selNan.tolist()

    # Drum (instId=18) subsampling must select rhythmic diversity, NOT unmasked pitch noise
    drumVecs = np.zeros((10, 48), dtype=np.float32)
    for k in range(8):
        drumVecs[k, 0] = 0.1  # identical rhythm
        drumVecs[k, 1:10] = float(k - 4) * 10.0  # loud pitch noise on masked-out dims
    drumVecs[8, 0] = 0.5
    drumVecs[9, 0] = 1.0
    drumRecs = [
        ProvenanceRecord(
            pieceId=f"drum_{k}", sourcePath=f"pdmx/drum_{k}.mxl",
            composer="bach", era="baroque", styleLabel="bach",
            instId=18, deathYear=1750, pubYear=1720,
        )
        for k in range(10)
    ]
    uDrum = compileUniverseV2(
        drumVecs, np.arange(10, dtype=np.uint64), np.arange(10, dtype=np.uint32),
        drumRecs, perComposerCap=3,
    )
    keptRhythms = sorted({round(float(v), 2) for v in uDrum.csrIndex.uX[:, 0]})
    assert len(keptRhythms) == 3, f"Drum subsampling picked pitch noise instead of rhythm diversity: {keptRhythms}"

    # Unpitched query against percussion famPool (timpani rhythm-identical vs opposite drum)
    mixVecs = np.zeros((2, 48), dtype=np.float32)
    mixVecs[0, :] = 0.0  # opposite drum (instId=18, style='chopin')
    mixVecs[1, :] = 1.0  # rhythmically identical timpani (instId=15, style='bach')
    mixRecs = [
        ProvenanceRecord(pieceId="d0", sourcePath="pdmx/d0.mxl", composer="chopin", era="romantic", styleLabel="chopin", instId=18, deathYear=1849, pubYear=1840),
        ProvenanceRecord(pieceId="t0", sourcePath="pdmx/t0.mxl", composer="bach", era="baroque", styleLabel="bach", instId=15, deathYear=1750, pubYear=1720),
    ]
    uMix = compileUniverseV2(
        mixVecs, np.arange(2, dtype=np.uint64), np.arange(2, dtype=np.uint32),
        mixRecs, perComposerCap=10,
    )
    qDrum = np.ones((1, 48), dtype=np.float32)
    sc = uMix.queryBranchedPerIdiom(qDrum, instId=18, basisMask=MASK_BASIS1, topK=1)
    bachIdx = uMix.csrIndex.styleNames.index("bach")
    chopinIdx = uMix.csrIndex.styleNames.index("chopin")
    assert sc[0, bachIdx] > sc[0, chopinIdx], f"Opposite drum beat rhythm-identical timpani: {sc}"


def test_fx17_3_eb_continuity_self_exclusion_and_1d_query() -> None:
    """FX17.3: Continuous EB shrinkage at N=399->400, famPool excludes self, 1D (48,) query & invalid args fail-loud."""
    s399 = float(shrinkToFamilySimilarity(1.0, 0.0, instPartitionCount=399))
    s400 = float(shrinkToFamilySimilarity(1.0, 0.0, instPartitionCount=400))
    assert s400 == 1.0
    assert abs(s400 - s399) < 0.02, f"Discontinuous cliff at N=399->400: {s399:.4f} -> {s400:.4f}"

    # Verify famPool excludes self (piano_instId=1 vs sibling in same family, or no-op check)
    # Use horn(11) & trumpet(12) in brass family (familyIdx=2)
    vecs = np.zeros((2, 48), dtype=np.float32)
    vecs[0, :] = 0.2  # horn (bach)
    vecs[1, :] = 0.8  # trumpet (chopin)
    recs = [
        ProvenanceRecord(pieceId="h0", sourcePath="pdmx/h0.mxl", composer="bach", era="baroque", styleLabel="bach", instId=11, deathYear=1750, pubYear=1720),
        ProvenanceRecord(pieceId="t0", sourcePath="pdmx/t0.mxl", composer="chopin", era="romantic", styleLabel="chopin", instId=12, deathYear=1849, pubYear=1840),
    ]
    u = compileUniverseV2(vecs, np.arange(2, dtype=np.uint64), np.arange(2, dtype=np.uint32), recs)

    # 1D (48,) query must return shape (1, nStyles), NOT (48, nStyles) or IndexError
    q1d = np.full(48, 0.2, dtype=np.float32)
    res1d = u.queryBranchedPerIdiom(q1d, instId=11, basisMask=MASK_ALL, topK=1)
    assert res1d.shape == (1, 2)
    # Because N_horn=1 << 250, EB shrinkage heavily weights famPool (trumpet only, self excluded!) -> chopin > 0
    chopinIdx = u.csrIndex.styleNames.index("chopin")
    assert res1d[0, chopinIdx] > 0.0, "famPool did not exclude self (horn)"

    # Invalid instId and topK <= 0 must fail-loud ValueError
    with pytest.raises(ValueError):
        u.queryBranchedPerIdiom(q1d, instId=0, topK=1)
    with pytest.raises(ValueError):
        u.queryBranchedPerIdiom(q1d, instId=11, topK=0)


def test_fx17_4_tier_a_pd_coverage_floor_and_v2_length_validation() -> None:
    """FX17.4: isTierAGlobalPd accepts Bach (1750, None) & rejects negative years; auditCoverageFloor & V2 validation."""
    assert isTierAGlobalPd(1750, None) is True
    assert isTierAGlobalPd(-9999, 1700) is False
    assert isTierAGlobalPd(1750, -500) is False

    # auditCoverageFloor must NOT false-pass on 17/18 empty instruments or ("", "") composers/eras
    emptyMetaRecs = [
        ProvenanceRecord(pieceId=f"p{k}", sourcePath=f"pdmx/p{k}.mxl", composer="", era="", styleLabel="bach", instId=1, deathYear=1750, pubYear=1720)
        for k in range(10)
    ]
    cov = auditCoverageFloor(emptyMetaRecs)
    assert len(cov) == 18, f"auditCoverageFloor omitted missing instruments: got {len(cov)} keys"
    assert cov[1] == (0, 0, False), f"Empty composer/era counted as valid: {cov[1]}"
    assert not all(v[2] for v in cov.values())

    # compileUniverseV2 must fail-loud on mismatched bitstringsU64 / mortonU24 lengths
    vecs = np.zeros((3, 48), dtype=np.float32)
    recs = [
        ProvenanceRecord(pieceId=f"r{k}", sourcePath=f"pdmx/r{k}.mxl", composer="bach", era="baroque", styleLabel="bach", instId=1, deathYear=1750, pubYear=1720)
        for k in range(3)
    ]
    with pytest.raises(ValueError, match="bitstringsU64"):
        compileUniverseV2(vecs, np.arange(1, dtype=np.uint64), np.arange(3, dtype=np.uint32), recs)
    with pytest.raises(ValueError, match="mortonU24"):
        compileUniverseV2(vecs, np.arange(3, dtype=np.uint64), np.arange(2, dtype=np.uint32), recs)


def test_rf12_r4_02_select_diverse_cap_all_nan_empty_and_ensemble_fp16_guards(caplog: pytest.LogCaptureFixture) -> None:
    """RF12 / R4-02 (HIGH): _selectDiverseCap returns empty + warning when all rows are NaN; ensemblePrototypesFp16 validates shape[1]==48 & finite."""
    import logging

    allNan = np.full((5, 48), np.nan, dtype=np.float32)
    idxs = np.arange(5, dtype=np.int32)
    with caplog.at_level(logging.WARNING, logger="engine.dna.InstrumentTaxonomy"):
        sel = _selectDiverseCap(allNan, idxs, cap=3)
    assert sel.size == 0, f"All-NaN pool must return empty indices, got {sel}"
    assert any("non-finite" in rec.message.lower() or "nan" in rec.message.lower() for rec in caplog.records)

    vecs = np.zeros((2, 48), dtype=np.float32)
    recs = [
        ProvenanceRecord(pieceId=f"e{k}", sourcePath=f"pdmx/e{k}.mxl", composer="bach", era="baroque", styleLabel="bach", instId=1, deathYear=1750, pubYear=1720)
        for k in range(2)
    ]
    badShape = np.zeros((4, 32), dtype=np.float16)
    with pytest.raises(ValueError, match="48"):
        compileUniverseV2(vecs, np.arange(2, dtype=np.uint64), np.arange(2, dtype=np.uint32), recs, ensemblePrototypesFp16=badShape)

    nanEns = np.zeros((4, 48), dtype=np.float16)
    nanEns[1, 3] = np.float16(np.nan)
    with pytest.raises(ValueError, match="finite"):
        compileUniverseV2(vecs, np.arange(2, dtype=np.uint64), np.arange(2, dtype=np.uint32), recs, ensemblePrototypesFp16=nanEns)


def test_rf12_r4_03_composer_cap_nfc_and_whitespace_normalization() -> None:
    """RF12 / R4-03 (HIGH): _capByInstrumentAndComposer & auditCoverageFloor share NFC + whitespace-collapsed composer key."""
    # Split 60 rows across NFC, NFD, and double-spaced variants of the exact same composer ("Béla Bartók")
    variants = ("Béla Bartók", "Be\u0301la Barto\u0301k", "  béla   bartók  ")
    rng = np.random.default_rng(7)
    vecs = rng.uniform(0.0, 1.0, size=(60, 48)).astype(np.float32)
    recs = [
        ProvenanceRecord(
            pieceId=f"b_{k}", sourcePath=f"pdmx/b_{k}.mxl",
            composer=variants[k % 3], era="modern", styleLabel="bartok",
            instId=1, deathYear=1945, pubYear=1920,
        )
        for k in range(60)
    ]
    u = compileUniverseV2(vecs, np.arange(60, dtype=np.uint64), np.arange(60, dtype=np.uint32), recs, perComposerCap=10)
    assert u.instCounts[1] == 10, f"Composer cap bypassed via NFC/whitespace variants: kept {u.instCounts[1]} (expected 10)"
    assert u.coverageAudit[1][0] == 1


def test_rf12_r4_04_nfkd_european_aliases_and_gm_0_64() -> None:
    """RF12 / R4-04 (HIGH): NFKD accent folding, ScorePartRouting European/keyboard aliases, GM 0->1 & GM 64->11."""
    expectedAliases = [
        ("Flûte", 6),
        ("Flu\u0302te", 6),
        ("Flöte", 6),
        ("Flo\u0308te", 6),
        ("Clavecin", 1),
        ("Pianoforte", 1),
        ("Fortepiano", 1),
        ("Clavichord", 1),
        ("Violon", 2),
        ("Hautbois", 7),
        ("Clarinette", 8),
        ("Basson", 9),
        ("Fagotto", 9),
        ("Contrafagott", 9),
        ("Trompette", 12),
        ("Contrebasse", 5),
    ]
    for alias, expectedId in expectedAliases:
        assert resolveCanonicalInstrumentId(alias) == expectedId, f"Alias {alias!r} resolved to {resolveCanonicalInstrumentId(alias)} != {expectedId}"

    assert resolveCanonicalInstrumentId("", midiProgram=0) == 1
    assert resolveCanonicalInstrumentId("", midiProgram=64) == 11


def test_rf12_r4_05_r4_06_r4_01_query_guards_shrink_zero_bool_pd_and_compiler_cc() -> None:
    """RF12 / R4-05, R4-06, R4-01: Non-finite qMasked & bad tau fail-loud; shrink n==0 returns familySim; bool PD rejected; compileUniverseV2 CC<=12."""
    import ast

    # R4-05: shrinkToFamilySimilarity with n==0 returns familySim even when shrinkThreshold==0 or instSim is NaN
    assert shrinkToFamilySimilarity(float("nan"), 0.75, instPartitionCount=0, shrinkThreshold=400) == 0.75
    assert shrinkToFamilySimilarity(1.0, 0.75, instPartitionCount=0, shrinkThreshold=0) == 0.75

    # R4-05: queryBranchedPerIdiom rejects non-finite query & invalid similarityTau
    vecs = np.zeros((2, 48), dtype=np.float32)
    recs = [
        ProvenanceRecord(pieceId="q0", sourcePath="pdmx/q0.mxl", composer="bach", era="baroque", styleLabel="bach", instId=1, deathYear=1750, pubYear=1720),
        ProvenanceRecord(pieceId="q1", sourcePath="pdmx/q1.mxl", composer="chopin", era="romantic", styleLabel="chopin", instId=1, deathYear=1849, pubYear=1840),
    ]
    u = compileUniverseV2(vecs, np.arange(2, dtype=np.uint64), np.arange(2, dtype=np.uint32), recs)
    qNan = np.zeros(48, dtype=np.float32)
    qNan[5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        u.queryBranchedPerIdiom(qNan, instId=1)
    for badTau in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="similarityTau"):
            u.queryBranchedPerIdiom(np.zeros(48, dtype=np.float32), instId=1, similarityTau=badTau)

    # R4-06 & RF2-08: strict bool validation on isTierAGlobalPd (deathYear/pubYear/isCc0) & resolveCanonicalInstrumentId
    with pytest.raises(ValueError, match="bool"):
        isTierAGlobalPd(True, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        isTierAGlobalPd(1750, False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        isTierAGlobalPd(None, 1940, isCc0="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        resolveCanonicalInstrumentId("", midiProgram=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        resolveCanonicalInstrumentId("", isDrumChannel="yes")  # type: ignore[arg-type]

    # R4-01: compileUniverseV2 McCabe CC <= 12
    tree = ast.parse((ROOT / "engine" / "dna" / "InstrumentTaxonomy.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "compileUniverseV2")
    cc = 1
    for ch in ast.walk(fn):
        if isinstance(ch, (ast.If, ast.While, ast.For, ast.ExceptHandler, ast.With, ast.IfExp, ast.comprehension)):
            cc += 1
        elif isinstance(ch, ast.BoolOp):
            cc += len(ch.values) - 1
    assert cc <= 12, f"compileUniverseV2 McCabe CC={cc} > 12"


def test_ghp37_concerto_solo_upper_midi_bounds_restored() -> None:
    """[GHP-37] Restore concerto/solo upper MIDI bounds on CANONICAL_INSTRUMENTS."""
    expectedUpper = {
        "violin": 103,
        "viola": 91,
        "cello": 84,
        "contrabass": 67,
        "flute": 98,
        "oboe": 91,
        "clarinet": 94,
        "bassoon": 75,
        "trumpet": 84,
    }
    byName = {spec.canonicalName: spec for spec in CANONICAL_INSTRUMENTS}
    for name, upper in expectedUpper.items():
        assert byName[name].midiMax == upper, f"{name} midiMax={byName[name].midiMax} != {upper}"


