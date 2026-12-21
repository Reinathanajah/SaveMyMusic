"""FX27 contract tests for engine/calibration/DeTailStore.py (Audit #34)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig
from engine.Schema import DeTailRecord


def _makeRecord(
    instId: str,
    midiPitch: int = 60,
    dynamic: str = "mf",
    sampleRate: int = 44100,
    nCqtBins: int = 264,
) -> DeTailRecord:
    return DeTailRecord(
        instrumentId=instId,
        midiPitch=midiPitch,
        dynamic=dynamic,
        sampleRate=sampleRate,
        nCqtBins=nCqtBins,
        spectralCentroidHz=440.0,
        attackRms=0.12,
        sustainRms=0.09,
        sustainCqtNorm=1.0,
        tailDecaySec=0.45,
        harmonicRatios=[1.0, 0.5, 0.25],
    )


def test_fx27_1_custom_cqt_config_and_strict_bins_sample_rate(tmp_path: Path) -> None:
    """FX27.1: loadBasisMatrix, loadCodecWeights, and loadMultiDynamicBasis accept custom CQTConfig and validate n_cqt_bins + sample_rate."""
    customCfg = CQTConfig(binsPerOctave=24)  # 176 bins (non-default, not 264!)
    assert customCfg.nBins == 176

    store = DeTailStore(tmp_path / "custom_cqt.sqlite")
    vec176 = np.linspace(0.1, 1.0, customCfg.nBins, dtype=np.float32)
    store.upsertTemplate(
        "solo_piano",
        _makeRecord("piano_rh", midiPitch=60, dynamic="mf", sampleRate=customCfg.sampleRate, nCqtBins=customCfg.nBins),
        vec176,
        vec176 * 0.5,
    )
    w176 = np.linspace(0.5, 1.0, customCfg.nBins, dtype=np.float64)
    store.saveCodecWeights("solo_piano", "social_lossy_mix", w176, ["youtube_opus128", "youtube_aac128"])

    # Custom CQTConfig works end-to-end across all 3 loaders
    wSus, keys, recs, wTail = store.loadBasisMatrix("solo_piano", ["piano_rh"], dynamic="mf", cqtCfg=customCfg)
    assert wSus.shape == (176, 1) and wTail.shape == (176, 1)
    assert keys == [("piano_rh", 60)] and recs[0].nCqtBins == 176

    loadedW = store.loadCodecWeights("solo_piano", "social_lossy_mix", cqtCfg=customCfg)
    assert loadedW is not None
    weights, channels = loadedW
    assert weights.shape == (176,) and len(channels) == 2

    mb = store.loadMultiDynamicBasis("solo_piano", ["piano_rh"], codecProfile="none", cqtCfg=customCfg)
    assert mb.primaryLayer[0].shape == (176, 1)

    # Mismatched sampleRate fails loud
    srMismatchCfg = CQTConfig(sampleRate=48000, binsPerOctave=24)
    with pytest.raises(ValueError, match="sample_rate"):
        store.loadBasisMatrix("solo_piano", ["piano_rh"], dynamic="mf", cqtCfg=srMismatchCfg)

    # Mismatched codec_weights n_cqt_bins fails loud (both default 264 vs stored 176 AND corrupted n_cqt_bins metadata)
    with pytest.raises(ValueError, match="CQT bins"):
        store.loadCodecWeights("solo_piano", "social_lossy_mix")  # expects 264 != 176

    with sqlite3.connect(tmp_path / "custom_cqt.sqlite") as conn:
        conn.execute("UPDATE codec_weights SET n_cqt_bins = 999 WHERE preset_name = 'solo_piano'")
        conn.commit()
    with pytest.raises(ValueError, match="CQT bins"):
        store.loadCodecWeights("solo_piano", "social_lossy_mix", cqtCfg=customCfg)


def test_fx27_2_multi_dynamic_count_per_instrument_and_non_mf_primary(tmp_path: Path) -> None:
    """FX27.2: loadMultiDynamicBasis checks templates per requested instrumentIds and supports single non-'mf' layers."""
    ccfg = CQTConfig()
    vec = np.ones(ccfg.nBins, dtype=np.float32) * 0.25

    # (a) Instrument-scoped count: social_lossy_mix only has piano_rh, while youtube_opus128 has violin_1
    storeA = DeTailStore(tmp_path / "per_inst.sqlite")
    storeA.upsertTemplate("mix_preset", _makeRecord("piano_rh", 60, "mf@social_lossy_mix", ccfg.sampleRate, ccfg.nBins), vec, vec)
    storeA.upsertTemplate("mix_preset", _makeRecord("violin_1", 67, "mf@youtube_opus128", ccfg.sampleRate, ccfg.nBins), vec, vec)

    mbViolin = storeA.loadMultiDynamicBasis("mix_preset", ["violin_1"], codecProfile="social_lossy_mix", cqtCfg=ccfg)
    assert mbViolin.codecProfile == "youtube_opus128"
    assert mbViolin.primaryLayer[1] == [("violin_1", 67)]

    # (b) Single non-'mf' dynamic layer (only 'f' calibrated, e.g. probeDynamic='f') must load cleanly
    storeB = DeTailStore(tmp_path / "non_mf.sqlite")
    storeB.upsertTemplate("forte_only", _makeRecord("piano_rh", 64, "f", ccfg.sampleRate, ccfg.nBins), vec, vec)
    mbForte = storeB.loadMultiDynamicBasis("forte_only", ["piano_rh"], codecProfile="none", cqtCfg=ccfg)
    assert "f" in mbForte.layers
    assert mbForte.primaryLayer[1] == [("piano_rh", 64)]
    assert mbForte.dynAnchors == (("f", 112.0),)


def test_fx27_3_empty_instrument_ids_and_partial_instrument_load(tmp_path: Path) -> None:
    """FX27.3: Distinguish instrumentIds=None vs [] (never load full preset on []) and reject partial instrument loads."""
    ccfg = CQTConfig()
    vec = np.ones(ccfg.nBins, dtype=np.float32) * 0.5
    store = DeTailStore(tmp_path / "inst_filter.sqlite")
    store.upsertTemplate("strings", _makeRecord("violin_1", 60, "mf", ccfg.sampleRate, ccfg.nBins), vec, vec)
    store.upsertTemplate("strings", _makeRecord("viola", 55, "mf", ccfg.sampleRate, ccfg.nBins), vec, vec)

    # None loads all instruments
    _, allKeys, _, _ = store.loadBasisMatrix("strings", instrumentIds=None, dynamic="mf", cqtCfg=ccfg)
    assert sorted(k[0] for k in allKeys) == ["viola", "violin_1"]

    # Empty list [] MUST fail loud (NOT silently load all instruments!)
    with pytest.raises(ValueError, match="instrumentIds"):
        store.loadBasisMatrix("strings", instrumentIds=[], dynamic="mf", cqtCfg=ccfg)
    with pytest.raises(ValueError, match="instrumentIds"):
        store.loadMultiDynamicBasis("strings", instrumentIds=[], codecProfile="none", cqtCfg=ccfg)

    # Partial instrument load (cello missing from DB) MUST fail loud
    with pytest.raises(RuntimeError, match="cello"):
        store.loadBasisMatrix("strings", instrumentIds=["violin_1", "cello"], dynamic="mf", cqtCfg=ccfg)


def test_fx28_1_no_alphabetical_timbre_hijack_and_nan_empty_guards(tmp_path: Path) -> None:
    """FX28.1: Stop alphabetical timbre hijacking in pitchMaps/interpolateNoteTemplate and guard NaN/empty in MultiDynamicBasis."""
    from engine.calibration.DeTailStore import MultiDynamicBasis

    ccfg = CQTConfig()
    store = DeTailStore(tmp_path / "timbre.sqlite")
    bassoonVec = np.zeros(ccfg.nBins, dtype=np.float32)
    bassoonVec[10] = 1.0
    fluteVec = np.zeros(ccfg.nBins, dtype=np.float32)
    fluteVec[100] = 1.0

    store.upsertTemplate("orch", _makeRecord("bassoon", 50, "mf", ccfg.sampleRate, ccfg.nBins), bassoonVec, bassoonVec)
    store.upsertTemplate("orch", _makeRecord("bassoon", 60, "mf", ccfg.sampleRate, ccfg.nBins), bassoonVec, bassoonVec)
    store.upsertTemplate("orch", _makeRecord("flute", 60, "mf", ccfg.sampleRate, ccfg.nBins), fluteVec, fluteVec)
    store.upsertTemplate("orch", _makeRecord("flute", 72, "mf", ccfg.sampleRate, ccfg.nBins), fluteVec, fluteVec)

    mb = store.loadMultiDynamicBasis("orch", ["bassoon", "flute"], codecProfile="none", cqtCfg=ccfg)
    # Pitch 60 is shared by bassoon & flute -> must NOT be alphabetically hijacked in pitchMaps
    assert 60 not in mb.pitchMaps["mf"]
    # Flute at MIDI 50 (only bassoon has MIDI 50) must return None, NEVER hijack bassoon!
    assert mb.interpolateNoteTemplate("flute", 50, velocity=86) is None
    # Flute at MIDI 60 must return flute's exact template (peak at bin 100, NOT bin 10)
    tplFlute = mb.interpolateNoteTemplate("flute", 60, velocity=86)
    assert tplFlute is not None and int(np.argmax(tplFlute[0])) == 100

    # NaN velocity fails loud (does NOT silently become 127/fff)
    with pytest.raises(ValueError, match="velocity"):
        mb.velocityWeights(float("nan"))  # type: ignore[arg-type]

    # Empty MultiDynamicBasis fails loud cleanly (no StopIteration / IndexError)
    emptyMb = MultiDynamicBasis(
        presetName="empty", codecProfile="none", synTuningBins=0.0,
        layers={}, keyMaps={}, pitchMaps={}, dynAnchors=(),
    )
    with pytest.raises(RuntimeError):
        _ = emptyMb.primaryLayer
    with pytest.raises(RuntimeError):
        emptyMb.velocityWeights(80)
    assert emptyMb.interpolateNoteTemplate("flute", 60, velocity=80) is None


def test_fx28_2_sqlite_timeout_readonly_and_nan_upsert_load_guards(tmp_path: Path) -> None:
    """FX28.2: SQLite busy_timeout>=30000, safe read-only DB opening, and NaN/Inf/length guards on upsert & load."""
    import os
    import stat

    ccfg = CQTConfig()
    dbPath = tmp_path / "guards.sqlite"
    store = DeTailStore(dbPath)

    # Check busy_timeout >= 30000
    with store._connect() as conn:
        busyMs = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
    assert busyMs >= 30000, f"Expected PRAGMA busy_timeout >= 30000, got {busyMs}"

    # (a) Reject NaN, Inf, wrong length, and 2D vectors on upsertTemplate & upsertMany
    okVec = np.ones(ccfg.nBins, dtype=np.float32) * 0.5
    nanVec = okVec.copy()
    nanVec[5] = np.nan
    infVec = okVec.copy()
    infVec[5] = np.inf
    rec = _makeRecord("piano_rh", 60, "mf", ccfg.sampleRate, ccfg.nBins)

    with pytest.raises(ValueError):
        store.upsertTemplate("p1", rec, nanVec, okVec)
    with pytest.raises(ValueError):
        store.upsertTemplate("p1", rec, okVec, infVec)
    with pytest.raises(ValueError):
        store.upsertTemplate("p1", rec, np.ones(10, dtype=np.float32), okVec)
    with pytest.raises(ValueError):
        store.upsertMany("p1", [(rec, np.ones((2, ccfg.nBins), dtype=np.float32), okVec)])

    # Save valid template, then test read-only DB opening + querying without OperationalError
    store.upsertTemplate("p1", rec, okVec, okVec)
    os.chmod(dbPath, stat.S_IREAD)
    try:
        roStore = DeTailStore(dbPath)
        wSus, keys, _, _ = roStore.loadBasisMatrix("p1", ["piano_rh"], dynamic="mf", cqtCfg=ccfg)
        assert wSus.shape == (ccfg.nBins, 1) and keys == [("piano_rh", 60)]
    finally:
        os.chmod(dbPath, stat.S_IREAD | stat.S_IWRITE)

    # (b) Corrupt blob with NaN directly in SQLite -> loadBasisMatrix fails loud
    with sqlite3.connect(dbPath) as conn:
        conn.execute(
            "UPDATE calibration_templates SET sustain_cqt_blob = ? WHERE preset_name = 'p1'",
            (sqlite3.Binary(nanVec.tobytes()),),
        )
        conn.commit()
    with pytest.raises(ValueError, match="non-finite"):
        store.loadBasisMatrix("p1", ["piano_rh"], dynamic="mf", cqtCfg=ccfg)


def test_fx28_3_residual_bars_roundtrip_and_tail_cqt_norm_migration(tmp_path: Path) -> None:
    """FX28.3: loadResidualBars(runId) round-trip + safe legacy DB migration preserving sustain_cqt_norm and tail_cqt_norm."""
    ccfg = CQTConfig()
    # Create a legacy DB missing both sustain_cqt_norm and tail_cqt_norm columns
    legacyDb = tmp_path / "legacy.sqlite"
    with sqlite3.connect(legacyDb) as conn:
        conn.execute(
            """
            CREATE TABLE calibration_templates (
                preset_name TEXT NOT NULL,
                instrument_id TEXT NOT NULL,
                midi_pitch INTEGER NOT NULL,
                dynamic TEXT NOT NULL DEFAULT 'mf',
                sample_rate INTEGER NOT NULL,
                n_cqt_bins INTEGER NOT NULL,
                spectral_centroid_hz REAL NOT NULL,
                attack_rms REAL NOT NULL,
                sustain_rms REAL NOT NULL,
                tail_decay_sec REAL NOT NULL,
                harmonic_ratios_json TEXT NOT NULL,
                sustain_cqt_blob BLOB NOT NULL,
                tail_cqt_blob BLOB NOT NULL,
                PRIMARY KEY (preset_name, instrument_id, midi_pitch, dynamic)
            )
            """
        )
        conn.commit()

    store = DeTailStore(legacyDb)
    vec = np.ones(ccfg.nBins, dtype=np.float32) * 0.3
    rec = _makeRecord("piano_rh", 60, "mf", ccfg.sampleRate, ccfg.nBins).model_copy(
        update={"sustainCqtNorm": 2.25, "tailCqtNorm": 0.85}
    )
    store.upsertTemplate("solo_piano", rec, vec, vec)
    _, _, loadedRecs, _ = store.loadBasisMatrix("solo_piano", ["piano_rh"], dynamic="mf", cqtCfg=ccfg)
    assert abs(loadedRecs[0].sustainCqtNorm - 2.25) < 1e-6
    assert abs(loadedRecs[0].tailCqtNorm - 0.85) < 1e-6

    # saveResidualBar + loadResidualBars(runId) exact round-trip with upsert overwrite & run isolation
    store.saveResidualBar("run_a", 2, 2.0, 4.0, 0.35, 0.72)
    store.saveResidualBar("run_a", 1, 0.0, 2.0, 0.15, 0.91)
    store.saveResidualBar("run_a", 2, 2.0, 4.0, 0.12, 0.88)  # overwrite bar 2
    store.saveResidualBar("run_b", 1, 0.0, 1.5, 0.50, 0.50)

    barsA = store.loadResidualBars("run_a")
    assert [b.measureNumber for b in barsA] == [1, 2]
    assert abs(barsA[0].cqtResidual - 0.15) < 1e-6 and abs(barsA[0].confidence - 0.91) < 1e-6
    assert abs(barsA[1].cqtResidual - 0.12) < 1e-6 and abs(barsA[1].confidence - 0.88) < 1e-6
    assert len(store.loadResidualBars("run_b")) == 1
    assert store.loadResidualBars("run_missing") == []


def test_rf7_r6_03_r6_04_count_templates_filter_and_full_codec_fallbacks(tmp_path: Path) -> None:
    """[RF7/R6-03,R6-04] countTemplates supports instrumentIds; fallback orders include youtube_aac128/tiktok_aac96/repost_mp3_128."""
    ccfg = CQTConfig()
    vec = np.ones(ccfg.nBins, dtype=np.float32) * 0.4
    store = DeTailStore(tmp_path / "rf7_fallbacks.sqlite")
    store.upsertTemplate("chamber", _makeRecord("violin", 60, "mf@youtube_aac128", ccfg.sampleRate, ccfg.nBins), vec, vec)
    store.upsertTemplate("chamber", _makeRecord("cello", 48, "mf@youtube_aac128", ccfg.sampleRate, ccfg.nBins), vec, vec)

    # R6-03: countTemplates with instrumentIds filter
    assert store.countTemplates("chamber", "mf@youtube_aac128") == 2
    assert store.countTemplates("chamber", "mf@youtube_aac128", instrumentIds=["violin"]) == 1
    with pytest.raises(ValueError, match="instrumentIds"):
        store.countTemplates("chamber", "mf@youtube_aac128", instrumentIds=[])

    # R6-04: loadMultiDynamicBasis('none') & loadCodecWeights fall back cleanly to youtube_aac128 / tiktok_aac96 / repost_mp3_128
    mb = store.loadMultiDynamicBasis("chamber", ["violin"], codecProfile="none", cqtCfg=ccfg)
    assert mb.codecProfile == "youtube_aac128"

    w = np.linspace(0.5, 1.0, ccfg.nBins, dtype=np.float64)
    store.saveCodecWeights("chamber", "tiktok_aac96", w, ["tiktok_aac96"])
    loaded = store.loadCodecWeights("chamber", "social_lossy_mix", cqtCfg=ccfg)
    assert loaded is not None and loaded[1] == ["tiktok_aac96"]


def test_rf7_r6_05_no_single_instrument_timbre_hijack(tmp_path: Path) -> None:
    """[RF7/R6-05 CRITICAL] Single-instrument layer ('violin') must NEVER serve template to unrelated 'cello'."""
    ccfg = CQTConfig()
    vec = np.ones(ccfg.nBins, dtype=np.float32) * 0.5
    store = DeTailStore(tmp_path / "single_inst.sqlite")
    store.upsertTemplate("solo", _makeRecord("violin", 60, "mf", ccfg.sampleRate, ccfg.nBins), vec, vec)
    mb = store.loadMultiDynamicBasis("solo", ["violin"], codecProfile="none", cqtCfg=ccfg)

    assert mb.interpolateNoteTemplate("violin", 60, velocity=84) is not None
    assert mb.interpolateNoteTemplate("cello", 60, velocity=84) is None


def test_rf7_r6_06_readonly_legacy_db_missing_sustain_cqt_norm(tmp_path: Path) -> None:
    """[RF7/R6-06] Read-only legacy DB lacking both sustain_cqt_norm & tail_cqt_norm loads cleanly without OperationalError."""
    import os
    import stat

    ccfg = CQTConfig()
    legacyRo = tmp_path / "legacy_ro.sqlite"
    vec = np.ones(ccfg.nBins, dtype=np.float32) * 0.25
    with sqlite3.connect(legacyRo) as conn:
        conn.execute(
            """
            CREATE TABLE calibration_templates (
                preset_name TEXT NOT NULL, instrument_id TEXT NOT NULL, midi_pitch INTEGER NOT NULL,
                dynamic TEXT NOT NULL DEFAULT 'mf', sample_rate INTEGER NOT NULL, n_cqt_bins INTEGER NOT NULL,
                spectral_centroid_hz REAL NOT NULL, attack_rms REAL NOT NULL, sustain_rms REAL NOT NULL,
                tail_decay_sec REAL NOT NULL, harmonic_ratios_json TEXT NOT NULL,
                sustain_cqt_blob BLOB NOT NULL, tail_cqt_blob BLOB NOT NULL,
                PRIMARY KEY (preset_name, instrument_id, midi_pitch, dynamic)
            )
            """
        )
        conn.execute(
            "INSERT INTO calibration_templates VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("p_ro", "violin", 60, "mf", ccfg.sampleRate, ccfg.nBins, 440.0, 0.1, 0.08, 0.4, "[1.0]", sqlite3.Binary(vec.tobytes()), sqlite3.Binary(vec.tobytes())),
        )
        conn.commit()

    os.chmod(legacyRo, stat.S_IREAD)
    try:
        roStore = DeTailStore(legacyRo)
        wSus, keys, recs, _ = roStore.loadBasisMatrix("p_ro", ["violin"], dynamic="mf", cqtCfg=ccfg)
        assert wSus.shape == (ccfg.nBins, 1) and keys == [("violin", 60)]
        assert recs[0].sustainCqtNorm == 0.0 and recs[0].tailCqtNorm == 0.0
    finally:
        os.chmod(legacyRo, stat.S_IREAD | stat.S_IWRITE)


def test_rf7_r6_07_r6_08_r6_09_guards_memory_db_no_shadowing_and_basis_split(tmp_path: Path) -> None:
    """[RF7/R6-07,R6-08,R6-09] Validate saveResidualBar, ':memory:', saveCodecWeights/blob%4, no shadowing, DeTailBasis split."""
    import types
    import engine.calibration as cal_pkg
    import engine.calibration.DeTailStore as ds_mod
    import engine.calibration.DeTailBasis as db_mod

    # R6-08 & R6-09: no module shadowing & DeTailBasis split with full re-export
    assert isinstance(ds_mod, types.ModuleType)
    assert "DeTailStore" not in cal_pkg.__all__
    assert ds_mod.MultiDynamicBasis is db_mod.MultiDynamicBasis

    # R6-08: ':memory:' retains tables across operations
    ccfg = CQTConfig()
    memStore = DeTailStore(":memory:")
    vec = np.ones(ccfg.nBins, dtype=np.float32) * 0.5
    memStore.upsertTemplate("mem_p", _makeRecord("violin", 60, "mf", ccfg.sampleRate, ccfg.nBins), vec, vec)
    assert memStore.countTemplates("mem_p", "mf") == 1

    # R6-07: saveResidualBar validates ResidualBar invariants + non-empty runId before INSERT
    for badArgs in (
        ("", 1, 0.0, 2.0, 0.2, 0.8),
        ("   ", 1, 0.0, 2.0, 0.2, 0.8),
        ("run_bad", 0, 0.0, 2.0, 0.2, 0.8),
        ("run_bad", 1, 10.0, 2.0, 0.2, 0.8),
        ("run_bad", 1, 0.0, 2.0, -5.0, 0.8),
        ("run_bad", 1, 0.0, 2.0, 0.2, 9.9),
    ):
        with pytest.raises(ValueError):
            memStore.saveResidualBar(*badArgs)

    # R6-08: saveCodecWeights rejects negative weights & empty channels; loadCodecWeights rejects 5-byte corrupt blob
    with pytest.raises(ValueError, match="non-negative|negative"):
        memStore.saveCodecWeights("mem_p", "youtube_opus128", np.full(ccfg.nBins, -1.0), ["youtube_opus128"])
    with pytest.raises(ValueError, match="channels"):
        memStore.saveCodecWeights("mem_p", "youtube_opus128", np.ones(ccfg.nBins), [])

    diskDb = tmp_path / "corrupt_blob.sqlite"
    diskStore = DeTailStore(diskDb)
    diskStore.saveCodecWeights("p", "youtube_opus128", np.ones(ccfg.nBins), ["youtube_opus128"])
    with sqlite3.connect(diskDb) as conn:
        conn.execute("UPDATE codec_weights SET weights_blob = ? WHERE preset_name = 'p'", (sqlite3.Binary(b"\x01\x02\x03\x04\x05"),))
        conn.commit()
    with pytest.raises(ValueError, match="blob|multiple of 4"):
        diskStore.loadCodecWeights("p", "youtube_opus128", cqtCfg=ccfg)


def test_rf2_04_load_basis_matrix_forwards_custom_cqt_cfg_all_callers(tmp_path: Path) -> None:
    """[RF2-04] All 4 production callers forward custom CQTConfig(48000, bpo=24) into DeTailStore.loadBasisMatrix."""
    from engine.Config import NMFConfig, RopeTreeConfig, SynthesisConfig, loadPreset
    from engine.dna.BarPacker import packGraphToBarFootprints
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior
    from engine.ropetree.RopeCoordinator import refineDirtySlice
    from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, RopeSlice, StructureMap
    from engine.spectral.CQTNMF import transcribeAudioNmf
    from engine.synthesis.DynamicMixerSolver import estimateTimbreDynamics, solveDynamicsAndMixer

    customCfg = CQTConfig(sampleRate=48000, binsPerOctave=24)
    assert customCfg.nBins == 176

    chamber = loadPreset("chamber_strings")
    duetInsts = [i.model_copy() for i in chamber.instruments if i.id in ("violin", "cello")]
    preset = InstrumentationPreset(name="duet_48k_rf2_04", description="48kHz bpo24 duet", instruments=duetInsts)

    store = DeTailStore(tmp_path / "custom_48k.sqlite")
    vec = np.full(customCfg.nBins, 1.0 / np.sqrt(customCfg.nBins), dtype=np.float32)
    items = [
        (_makeRecord("violin", 69, "mf", customCfg.sampleRate, customCfg.nBins), vec, vec.copy()),
        (_makeRecord("cello", 48, "mf", customCfg.sampleRate, customCfg.nBins), vec, vec.copy()),
    ]
    store.upsertMany(preset.name, items)

    vObs = np.ones((customCfg.nBins, 100), dtype=np.float64)
    t = np.arange(48000 * 2, dtype=np.float64) / 48000.0
    audio = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    struct = StructureMap(
        sourcePath=tmp_path / "in.wav", durationSec=2.0, sampleRate=48000, globalTempoBpm=120.0, segments=[]
    )
    notes = [
        NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=1.0, velocity=80),
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=1.0, velocity=80),
    ]
    graph = CandidateNoteGraph(presetName=preset.name, durationSec=2.0, tempoBpm=120.0, notes=notes)

    # 1. CQTNMF.transcribeAudioNmf
    gNmf = transcribeAudioNmf(
        audio, struct, preset, store, cqtCfg=customCfg, nmfCfg=NMFConfig(nIter=5), dynamic="mf", vObsPrecomputed=vObs
    )
    assert gNmf.presetName == preset.name

    # 2. RopeCoordinator.refineDirtySlice (depthLevel=2 exercises loadBasisMatrix)
    sl = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=1, startSec=0.0, endSec=2.0, depthLevel=2, notes=notes)
    refined = refineDirtySlice(
        sl, audio, 48000, preset, store, OrchestrationPrior(presetName=preset.name),
        cqtCfg=customCfg, nmfCfg=NMFConfig(nIter=5), ropeCfg=RopeTreeConfig(), dynamic="mf", vObsPrecomputed=vObs,
    )
    assert isinstance(refined, list)

    # 3. BarPacker.packGraphToBarFootprints
    fps = packGraphToBarFootprints(graph, preset, audio=None, sampleRate=48000, store=store, dynamicKey="mf", cqtCfg=customCfg)
    assert len(fps) >= 2

    # 4. DynamicMixerSolver.estimateTimbreDynamics & solveDynamicsAndMixer (_fitLsqMixerGains)
    dynNotes, instDyns = estimateTimbreDynamics(notes, audio, preset, store, cqtCfg=customCfg, dynamicRef="mf", vObsPrecomputed=vObs)
    assert len(dynNotes) == 2 and "violin" in instDyns
    outG, sol = solveDynamicsAndMixer(
        graph, audio, preset, store, cqtCfg=customCfg, synthCfg=SynthesisConfig(), dynamicRef="mf", vObsPrecomputed=vObs
    )
    assert outG.presetName == preset.name and sol.instrumentGains is not None
