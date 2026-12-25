from __future__ import annotations

import sqlite3
import struct
import zlib
from pathlib import Path

import pytest

from engine.dna.BitstringCodec import MASK_ALL, encodeBitstringU64, encodeMortonU24
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)
from engine.dna.VEBUniverse import DNAUniverseStore


def _makeNode(
    style: str,
    *,
    measure: int = 1,
    noteDensity: float = 0.5,
    dynLevel: float = 0.5,
    onsetSharp: float = 0.5,
    meanSigma: float = -2.0,
    famIdx: int = 0,
) -> BarFootprintNode:
    b1 = Basis1MelodicVector(noteDensity=noteDensity, pitchCenterNorm=noteDensity)
    b2 = Basis2OrnamentVector(dynamicLevelNorm=dynLevel, staccatoRatio=dynLevel)
    fam = [1.0 if i == famIdx else 0.0 for i in range(5)]
    b3 = Basis3SoundVector(familyOnehot5=fam, registerNorm=0.5)
    shard = LaplaceComplexShard(
        magnitudes=(1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005),
        dampingSigmas=(meanSigma,) * 8,
        freqModDomega=(0.0,) * 8,
        onsetSharpness=onsetSharp,
        meanDampingSigma=meanSigma,
        meanVibratoCents=0.0,
    )
    return BarFootprintNode(
        pieceId=f"p_{style}_{measure}",
        styleLabel=style,
        measureNumber=measure,
        instrumentId="piano_rh",
        startSec=0.0,
        endSec=2.0,
        noteCount=8,
        basis1=b1,
        basis2=b2,
        basis3=b3,
        laplaceShard=shard,
        bitstringU64=encodeBitstringU64(b1, b2, b3),
        mortonU24=encodeMortonU24(b1, b2, b3),
        relRegisterNorm=0.5,
    )


def _tamperAndCheck(dbPath: Path, sql: str, params: tuple = ()) -> bool:
    conn = sqlite3.connect(str(dbPath))
    try:
        conn.execute(sql, params)
        conn.commit()
    finally:
        conn.close()
    return DNAUniverseStore(dbPath).verifyIntegrity()


def test_fx157_1_full_integrity_tamper_detection_and_filesig_reload(tmp_path: Path) -> None:
    """[FX157.1 / F-01, F-02] verifyIntegrity catches style_catalog/manifest/node-column tampering; reader reloads after external write."""
    catalog = {
        "bach": ("baroque", "Bach counterpoint"),
        "extended_modern": ("modern_extended", "Modern extended"),
    }
    nodes = [
        (_makeNode("bach", measure=1, noteDensity=0.2), "bach_hint"),
        (_makeNode("extended_modern", measure=2, noteDensity=0.8), "mod_hint"),
    ]

    # (a) Tampering style_catalog, universe_manifest, or non-hashed node columns MUST fail verifyIntegrity()
    for caseIdx, (sql, params) in enumerate(
        [
            ("UPDATE style_catalog SET style_label = 'swapped' WHERE style_id = 1;", ()),
            ("UPDATE universe_manifest SET schema_version = '99.CORRUPT' WHERE id = 1;", ()),
            ("UPDATE universe_manifest SET blackbox_mode = 0 WHERE id = 1;", ()),
            ("UPDATE universe_manifest SET preset_name = 'full_orchestra' WHERE id = 1;", ()),
            ("UPDATE universe_manifest SET style_counts_json = ? WHERE id = 1;", ('{"fake": 9999}',)),
            ("UPDATE compiled_bar_nodes SET measure_number = 9999 WHERE node_id = 1;", ()),
            ("UPDATE compiled_bar_nodes SET note_count = 0 WHERE node_id = 1;", ()),
            ("UPDATE compiled_bar_nodes SET exemplar_hint = 'TAMPERED_HINT' WHERE node_id = 1;", ()),
        ]
    ):
        db = tmp_path / f"tamper_{caseIdx}.smmdna"
        st = DNAUniverseStore(db)
        st.writeCompiledUniverse(nodes, catalog, "solo_piano", "clean_v1")
        assert st.verifyIntegrity() is True
        assert _tamperAndCheck(db, sql, params) is False, f"Tamper case {caseIdx} ({sql}) slipped past verifyIntegrity()!"

    # (b) Permanent empty lockout fix: reader queries empty DB, writer fills DB, reader MUST see new nodes!
    dbLive = tmp_path / "live_reload.smmdna"
    reader = DNAUniverseStore(dbLive)
    qNode = _makeNode("bach", measure=1, noteDensity=0.2)
    assert reader.queryMaskedUniverse(qNode, basisMask=MASK_ALL, topK=2) == []

    writer = DNAUniverseStore(dbLive)
    writer.writeCompiledUniverse(nodes, catalog, "solo_piano", "clean_v1")
    hitsAfterFill = reader.queryMaskedUniverse(qNode, basisMask=MASK_ALL, topK=2)
    assert len(hitsAfterFill) == 2, f"Permanent empty lockout: reader saw {len(hitsAfterFill)} hits after writer populated DB"

    # Shrinking DB from 2 nodes -> 1 node must NOT crash KeyError: 2 in reader
    writer.writeCompiledUniverse(nodes[:1], catalog, "solo_piano", "clean_v1")
    hitsAfterShrink = reader.queryMaskedUniverse(qNode, basisMask=MASK_ALL, topK=2)
    assert len(hitsAfterShrink) == 1


def test_fx157_2_sql_in_chunking_fk_blob_validation_and_zlib_error(tmp_path: Path) -> None:
    """[FX157.2 / F-04, F-05] SQL IN chunking > 999 vars, PRAGMA foreign_keys=ON, blob float-len check, and zlib.error handling."""
    db = tmp_path / "chunk_fk.smmdna"
    st = DNAUniverseStore(db)
    catalog = {"bach": ("baroque", "Bach")}
    st.writeCompiledUniverse([(_makeNode("bach", measure=1), "h1")], catalog, "solo_piano", "clean_v1")

    # (a) SQL IN chunking: 1200 IDs (>999) MUST succeed in both _fetchHintsOnly and _fetchHintsAndBlobs
    bigIds = list(range(1, 1205))
    hints = st._fetchHintsOnly(bigIds)
    blobs = st._fetchHintsAndBlobs(bigIds)
    assert hints == {1: "h1"} and 1 in blobs

    # Also verify query chunking does not issue >500 placeholders in a single SQL statement
    origConnectRead = st._connectRead
    maxVarsSeen = 0

    class _TracingConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def execute(self, sql: str, params=()):
            nonlocal maxVarsSeen
            maxVarsSeen = max(maxVarsSeen, len(params))
            return self._inner.execute(sql, params)

    from contextlib import contextmanager

    @contextmanager
    def _tracedRead():
        with origConnectRead() as inner:
            yield _TracingConn(inner)

    st._connectRead = _tracedRead  # type: ignore[method-assign]
    st._fetchHintsOnly(bigIds)
    st._fetchHintsAndBlobs(bigIds)
    st._connectRead = origConnectRead  # type: ignore[method-assign]
    assert maxVarsSeen <= 500, f"Single SQL IN exceeded 500 vars: {maxVarsSeen}"

    # (b) FOREIGN KEY enforcement prevents deleting referenced style_catalog row
    with st._connect() as conn:
        fkOn = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fkOn == 1, "PRAGMA foreign_keys is NOT enabled!"
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM style_catalog WHERE style_id = 1;")

    # (c) Corrupt zlib blob raises clear ValueError (not uncaught zlib.error)
    dbZlib = tmp_path / "corrupt_zlib.smmdna"
    stZ = DNAUniverseStore(dbZlib)
    manifestZ = stZ.writeCompiledUniverse([(_makeNode("bach", measure=1), "h1")], catalog, "solo_piano", "clean_v1")
    conn = sqlite3.connect(str(dbZlib))
    conn.execute("UPDATE compiled_bar_nodes SET packed_blob = ? WHERE node_id = 1;", (b"NOT_ZLIB_BYTES",))
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="zlib|packed_blob"):
        stZ._buildCsrFromSqlite(manifestZ)

    # (d) Wrong float-count blob (70 floats instead of _PACKED_FLOAT_COUNT=75) raises clear ValueError
    dbLen = tmp_path / "corrupt_len.smmdna"
    stL = DNAUniverseStore(dbLen)
    manifestL = stL.writeCompiledUniverse([(_makeNode("bach", measure=1), "h1")], catalog, "solo_piano", "clean_v1")
    badBlob = zlib.compress(struct.pack("<70f", *([0.1] * 70)))
    conn = sqlite3.connect(str(dbLen))
    conn.execute("UPDATE compiled_bar_nodes SET packed_blob = ? WHERE node_id = 1;", (badBlob,))
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="packed_blob|length|float"):
        stL._buildCsrFromSqlite(manifestL)


def test_fx157_3_atomic_write_catalog_sync_and_hybrid_complex_shortlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[FX157.3 / F-03, F-06, F-07] Atomic write rollback on cache error, style_catalog==styleCounts sync, and pure-complex recall."""
    # (a) Atomicity: if saveCsrCache raises OSError, SQLite MUST roll back (keep prior committed universe!)
    dbAtom = tmp_path / "atomic.smmdna"
    stA = DNAUniverseStore(dbAtom)
    cat = {"bach": ("baroque", "Bach"), "chopin": ("romantic_lyric", "Chopin"), "liszt": ("romantic_virtuoso", "Liszt")}
    stA.writeCompiledUniverse([(_makeNode("bach", measure=1), "v1")], cat, "solo_piano", "clean_v1")
    assert stA.readManifest() is not None and stA.readManifest().totalNodes == 1

    import engine.dna.VEBUniverse as vu

    def _failSave(*_args, **_kwargs) -> None:
        raise OSError("Simulated D:/ disk full")

    monkeypatch.setattr(vu, "saveCsrCache", _failSave)
    with pytest.raises(OSError):
        stA.writeCompiledUniverse(
            [(_makeNode("chopin", measure=1), "v2a"), (_makeNode("chopin", measure=2), "v2b")],
            cat,
            "solo_piano",
            "clean_v1",
        )
    monkeypatch.undo()
    # Prior committed state (1 node, bach) MUST still be intact!
    afterFail = DNAUniverseStore(dbAtom).readManifest()
    assert afterFail is not None and afterFail.totalNodes == 1 and afterFail.styleCounts == {"bach": 1}

    # (b) style_catalog synced with manifest.styleCounts (no ghost 0-count styles!)
    dbSync = tmp_path / "sync.smmdna"
    stS = DNAUniverseStore(dbSync)
    manifestS = stS.writeCompiledUniverse([(_makeNode("bach", measure=1), "only_bach")], cat, "solo_piano", "clean_v1")
    stS.loadHotIndex()
    assert set(manifestS.styleCounts.keys()) == {"bach"}
    assert stS._csrIndex is not None and set(stS._csrIndex.styleNames) == {"bach"}

    # (c) Pure-complex query (wSym=0.0, wComplex=1.0) MUST find exact complex match even if symbolic distance is far!
    dbCpx = tmp_path / "complex_shortlist.smmdna"
    stC = DNAUniverseStore(dbCpx)
    cpxNodes = [
        (
            _makeNode("bach", measure=i + 1, noteDensity=0.15, dynLevel=0.15, onsetSharp=0.95, meanSigma=-14.0),
            f"sym_close_{i}",
        )
        for i in range(60)
    ]
    # 1 exact complex match (onsetSharp=0.10, meanSigma=-0.8) but far symbolic (0.95)
    cpxNodes.append(
        (
            _makeNode("chopin", measure=99, noteDensity=0.95, dynLevel=0.95, onsetSharp=0.10, meanSigma=-0.8),
            "complex_exact",
        )
    )
    stC.writeCompiledUniverse(cpxNodes, cat, "solo_piano", "clean_v1")
    qCpx = _makeNode("bach", measure=1, noteDensity=0.15, dynLevel=0.15, onsetSharp=0.10, meanSigma=-0.8)
    hits = stC.queryMaskedUniverse(qCpx, basisMask=MASK_ALL, topK=1, vebKeyRadius=2, wSym=0.0, wComplex=1.0)
    assert len(hits) == 1 and hits[0].exemplarHint == "complex_exact", f"Missed exact complex hit: {hits[0].exemplarHint}"
    assert hits[0].internalNorm < 0.05


def test_rf2b4_28_pure_complex_query_scans_full_db_over_4096_nodes(tmp_path: Path) -> None:
    """[RF2B4-28|HIGH] Pure complex query (wSym=0, wComplex=1) on >4096-node DB must pass full nprobe and hit exact complex match."""
    db = tmp_path / "large_complex.smmdna"
    st = DNAUniverseStore(db)
    cat = {"bach": ("baroque", "Bach"), "chopin": ("romantic_lyric", "Chopin")}
    nodes = [
        (
            _makeNode("bach", measure=(i % 64) + 1, noteDensity=0.05 + 0.85 * ((i % 40) / 40.0), dynLevel=0.10 + 0.80 * (((i // 40) % 20) / 20.0), onsetSharp=0.95, meanSigma=-14.0),
            f"bg_{i}",
        )
        for i in range(4500)
    ]
    nodes.append((_makeNode("chopin", measure=99, noteDensity=0.98, dynLevel=0.98, onsetSharp=0.10, meanSigma=-0.8), "complex_needle"))
    st.writeCompiledUniverse(nodes, cat, "solo_piano", "clean_v1")

    q = _makeNode("bach", measure=1, noteDensity=0.05, dynLevel=0.05, onsetSharp=0.10, meanSigma=-0.8)
    hits = st.queryMaskedUniverse(q, basisMask=MASK_ALL, topK=1, vebKeyRadius=2, wSym=0.0, wComplex=1.0)
    assert len(hits) == 1 and hits[0].exemplarHint == "complex_needle", f"IVF truncated >4096 pure-complex scan: {hits[0].exemplarHint if hits else None}"


def test_ghp34_legacy_v1_schema_recomputes_u64_with_bitstring_v2(tmp_path: Path) -> None:
    """[GHP-34] Legacy 3pp.v1 schema_version recomputes bitstringU64 in RAM from rawVec48 using BitstringCodec v2."""
    db = tmp_path / "legacy_v1.smmdna"
    st = DNAUniverseStore(db)
    cat = {"bach": ("baroque", "Bach"), "chopin": ("romantic_lyric", "Chopin")}
    n0 = _makeNode("bach", measure=1, noteDensity=0.22, dynLevel=0.35, famIdx=0)
    n1 = _makeNode("chopin", measure=2, noteDensity=0.81, dynLevel=0.77, famIdx=4)
    st.writeCompiledUniverse([(n0, "h0"), (n1, "h1")], cat, "solo_piano", "clean_v1")

    conn = sqlite3.connect(str(db))
    try:
        conn.execute("UPDATE universe_manifest SET schema_version = '3pp.v1' WHERE id = 1;")
        conn.execute("UPDATE compiled_bar_nodes SET b1_bits_u24 = 0, b2_bits_u20 = 0, b3_bits_u20 = 0;")
        conn.commit()
    finally:
        conn.close()

    stLegacy = DNAUniverseStore(db)
    manifest = stLegacy.readManifest()
    assert manifest is not None and manifest.schemaVersion == "3pp.v1"
    csrIdx = stLegacy._buildCsrFromSqlite(manifest)
    assert int(csrIdx.bitstringU64[0]) == int(n0.bitstringU64)
    assert int(csrIdx.bitstringU64[1]) == int(n1.bitstringU64)


