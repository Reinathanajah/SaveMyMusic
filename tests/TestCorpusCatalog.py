"""FX20 holdout firewall contract tests for engine/dna/CorpusCatalog.py (Audit #70)."""
from __future__ import annotations

import pytest

from engine.dna.CorpusCatalog import (
    HOLD_OUT_PATTERNS,
    isHeldOutPath,
    verifyDatasetHoldoutFirewall,
)


HOLDOUT_VARIATIONS: tuple[str, ...] = (
    "BWV 1007.mid",
    "BWV-1007.mxl",
    "Chopin Op. 25 No. 11.musicxml",
    "In the Hall of the Mountain King.mid",
    "Volodos%20Turkish%20March.m4a",
    "Yuja_Wang_Bumblebee.flac",
    "Don Juan Op. 20.mxl",
    "Kodaly Op. 8.mid",
    "Zoltán Kodály - Solo Cello Sonata.mxl",
    "PHENICX-Anechoic.mid",
    "Bach10_01.mid",
    "Etude Op.25 No.11.xml",
    "Grieg Peer Gynt 46-4.mid",
    "Chopin/Winter%20Wind/score.musicxml",
    "File:Chopin - 12 Études, Op. 25 - No. 11 in A minor 'Winter Wind' (Edward Neeman).flac",
    "https://bitmidi.com/uploads/75763.mid",
)

LEGITIMATE_NEGATIVE_CONTROLS: tuple[str, ...] = (
    "Bach_BWV_846_Prelude.musicxml",
    "Mozart_K332_1.musicxml",
    "Chopin_Op10_12.musicxml",
    "Debussy_Reflets.musicxml",
    "Chopin_Op25_No1_Aeolian_Harp.musicxml",
    "Chopin_Op25_No12_Ocean.musicxml",
    "Bach_BWV_1001_Sonata.mxl",
)


def test_fx20_1_all_holdout_naming_variations_blocked() -> None:
    """FX20.1: Every space/hyphen/case/URL-encoded/diacritic holdout variation must return True."""
    leaked = [p for p in HOLDOUT_VARIATIONS if not isHeldOutPath(p)]
    assert not leaked, f"Holdout firewall leaked {len(leaked)}/{len(HOLDOUT_VARIATIONS)} paths:\n" + "\n".join(leaked)

    # All original literal HOLD_OUT_PATTERNS remain present for backward compatibility
    for required in (
        "etudes_op_25/11", "winter_wind", "mountain_king", "peer_gynt",
        "don_juan", "bwv_1007", "bwv_1011", "bwv_1004", "kodaly", "phenicx", "bach10",
    ):
        assert required in HOLD_OUT_PATTERNS


def test_fx20_2_zero_false_positives_on_legitimate_corpus() -> None:
    """Zero false positives on legitimate negative controls, including non-Chopin Op. 23 works."""
    fpControls = [p for p in LEGITIMATE_NEGATIVE_CONTROLS if isHeldOutPath(p)]
    assert not fpControls, f"False positives on negative controls: {fpControls}"
    assert isHeldOutPath("Rachmaninoff_Preludes_Op_23_No_5.mid") is False
    assert isHeldOutPath("Chopin_Ballade_Op_23.mid") is True


def test_rf14_r4_13_camelcase_double_url_encoding_and_flexible_patterns_blocked() -> None:
    """RF14 / R4-13 (CRITICAL): CamelCase, double %2520 URL-encoding, no-'op' Op.25/11, Grieg Op.46/4, and 'Bach 10' must be blocked."""
    bypasses = (
        "ChopinWinterWind.mid",
        "Winter%2520Wind.mxl",
        "Chopin%252520Winter%252520Wind.musicxml",
        "DonJuanOp20.mid",
        "MountainKingSuite.mid",
        "PeerGyntSuite1.mid",
        "YujaWangBumblebee.flac",
        "VolodosTurkishMarch.m4a",
        "Chopin_Etude_25_11.musicxml",
        "Chopin_25_No_11.mid",
        "Grieg_Op_46_4.mid",
        "Grieg_Op46_IV.mxl",
        "Bach_10_Chorales.mid",
        "Op25No11.mid",
    )
    leaked = [p for p in bypasses if not isHeldOutPath(p)]
    assert not leaked, f"RF14 holdout firewall still leaked {len(leaked)}/{len(bypasses)} paths:\n" + "\n".join(leaked)


def test_rf14_r4_14_zero_false_positives_on_digit_and_word_boundary_negatives() -> None:
    """RF14 / R4-14 (HIGH): Removing raw substring check prevents 6/6 false positives on boundary-adjacent legitimate files."""
    legitBoundaryCases = (
        "BWV_10071.mid",
        "Bach100.mid",
        "Op_25_110.mid",
        "Kayuja.mid",
        "DonJuanes.mid",
        "BWV10040.mid",
        "Grieg_Op_46_40.mid",
        "Chopin_Etude_25_110.mid",
    )
    fps = [p for p in legitBoundaryCases if isHeldOutPath(p)]
    assert not fps, f"RF14 false positives on legitimate boundary files: {fps}"


def test_rf2_09_deep_url_encoding_and_boundary_negative_controls() -> None:
    """[RF2-09] Multi-layer URL encoding (up to 5 passes) blocked; near-miss boundary filenames stay allowed."""
    assert isHeldOutPath("Chopin%25252520Winter%25252520Wind.mid") is True
    assert isHeldOutPath("Chopin%2525252520Op%252525252025%252525252011.mxl") is True
    mustAllow = (
        "Bach_BWV_10071_Fantasy.mxl",
        "Bach100_Cantata.mid",
        "Chopin_Op_25_110_Sketch.mid",
        "Kayuja_Folk.mid",
        "DonJuanes_Dance.mxl",
        "Bach_BWV10040_Misc.mid",
        "Chopin_Op28_No4_Prelude.mid",
        "Mozart_K545_Sonata.mxl",
    )
    fps = [p for p in mustAllow if isHeldOutPath(p)]
    assert not fps, f"False positives on RF2-09 legitimate controls: {fps}"


def test_b5b_01d_physical_holdout_firewall_and_sha256_manifest_gate(tmp_path) -> None:
    """[B5B-01d] 0 holdouts under data/training_audio/, strauss_op_20/URMP/MusicNet-test blocked, SHA256 verifier fails loud."""
    import hashlib
    import json
    from pathlib import Path
    from engine.dna.CorpusCatalog import verifyDatasetHoldoutFirewall

    for blocked in ("strauss_op_20.mid", "Richard_Strauss_Op20.mxl", "URMP-test/01.wav", "MusicNet_test/2382.wav", "MAESTRO_v3_test_01.wav"):
        assert isHeldOutPath(blocked), f"B5B-01d holdout pattern leaked: {blocked}"

    repoRoot = Path(__file__).resolve().parents[1]
    trainAudioDir = repoRoot / "data" / "training_audio"
    assert trainAudioDir.is_dir(), f"Missing training_audio directory at {trainAudioDir}"
    for scanDir in (trainAudioDir, repoRoot / "data" / "training_shards"):
        if scanDir.is_dir():
            leakedPhys = [
                str(p) for p in scanDir.rglob("*")
                if p.is_file() and "strict_blind_holdout" not in p.parts and isHeldOutPath(str(p))
            ]
            assert not leakedPhys, f"Physical holdout files found inside {scanDir}: {leakedPhys}"

    secretBytes = b"holdout-concert-recording-bytes"
    secretSha = hashlib.sha256(secretBytes).hexdigest()
    cleanManifest = tmp_path / "clean.json"
    cleanManifest.write_text(
        json.dumps([{"work_key": "bach_bwv_846_prelude", "audio_sha256": "0" * 64}]),
        encoding="utf-8",
    )
    res = verifyDatasetHoldoutFirewall(cleanManifest, holdoutHashes={secretSha})
    assert res["leaks"] == 0 and res["checked"] == 1

    renamedLeak = tmp_path / "renamed_leak.json"
    renamedLeak.write_text(
        json.dumps([{"work_key": "innocent_piece_01", "audio_sha256": secretSha}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="holdout|sha256|firewall"):
        verifyDatasetHoldoutFirewall(renamedLeak, holdoutHashes={secretSha})


def test_cello_firewall_blocks_unnumbered_suites_and_split_leaks_with_zero_fp(tmp_path) -> None:
    """Phase 1 firewall catches non-BWV Bach Cello Suite 1/5, MusicNet/URMP test IDs & cross-column manifest leaks."""
    import json

    mustBlock = (
        "Bach - Cello Suite No. 1 in G Major.wav",
        "J.S. Bach Suite No. 5 for Unaccompanied Cello.mid",
        "Bach Violin Partita No. 2 Chaconne.wav",
        "musicnet/cello/test/2298.wav",
        "musicnet_solo/2298.wav",
        "urmp/cello_stems/test/01_Jupiter.wav",
        "urmp/01_Jupiter_vn_vc/AuSep_2_vc_01_Jupiter.wav",
        "urmp/38_Jerusalem_vn_vn_va_vc_db/AuSep_4_vc_38_Jerusalem.wav",
    )
    for item in mustBlock:
        assert isHeldOutPath(item), f"Cello holdout bypassed firewall: {item}"

    mustAllow = (
        "musicnet_solo_cello/2217.wav",
        "musicnet_solo_cello/2297.wav",
        "Bach - Cello Suite No. 3 in C Major.wav",
        "Bach - Cello Suite No. 4 in Eb Major.wav",
        "Bach - Keyboard Partita No. 2 in C Minor BWV 826.mid",
        "urmp_cello_train/11_Maria_ob_vc/AuSep_2_vc_11_Maria.wav",
        "urmp_cello_train/44_K515_vn_vn_va_va_vc/AuSep_5_vc_44_K515.wav",
        "Vivaldi_Four_Seasons_Op_8.mid",
    )
    for item in mustAllow:
        assert not isHeldOutPath(item), f"False positive blocked clean training track: {item}"

    crossColLeak = tmp_path / "cross_col_leak.json"
    crossColLeak.write_text(
        json.dumps([{"audio_path": "track_01.wav", "composer": "Bach", "composition": "Cello Suite No. 1", "dataset": "custom", "split": "train"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Holdout firewall violation"):
        verifyDatasetHoldoutFirewall(crossColLeak)

    splitColLeak = tmp_path / "split_col_leak.json"
    splitColLeak.write_text(
        json.dumps([{"audio_path": "clip.wav", "dataset": "musicnet", "split": "test", "id": "2298"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Holdout firewall violation"):
        verifyDatasetHoldoutFirewall(splitColLeak)

