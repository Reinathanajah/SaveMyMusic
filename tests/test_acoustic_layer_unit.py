from __future__ import annotations

import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from engine.Config import loadPreset
from engine.export.AcousticLayer import (
    BERLIN_PHILHARMONIE_BASELINE,
    AcousticLayerReport,
    ExternalVST3Spec,
    _attachExternalVst3Plugin,
    _blendBerlinPhilharmonieTarget,
    applyAcousticLayerToMscz,
)
from engine.export.MuseScoreAdapter import MuseScoreAdapterReport
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph


def _makeAudioMscz(dst: Path, audioCfg: dict, extraDate: tuple[int, int, int, int, int, int] = (2020, 1, 1, 0, 0, 0)) -> Path:
    with zipfile.ZipFile(dst, "w") as zout:
        zi = zipfile.ZipInfo("audiosettings.json", date_time=extraDate)
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o100644 << 16
        zout.writestr(zi, json.dumps(audioCfg).encode("utf-8"))
        zi2 = zipfile.ZipInfo("score.mscx", date_time=extraDate)
        zi2.compress_type = zipfile.ZIP_STORED
        zout.writestr(zi2, b"<museScore/>")
    return dst


def test_fx169_1_eq_blending_no_double_blend_and_hall_profile_wiring(tmp_path: Path) -> None:
    """FX169.1: Blend 3-band EQ against Berlin baseline, avoid 15.75% reverb double-blend collapse, & wire graph.hallProfile."""
    # (a) Contaminated Gauss-Newton EQ (-8.5 dB treble) MUST be blended/clamped against Berlin 0.0 dB baseline (NOT passed raw!)
    gContam = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        sphereProfile={
            "acoustic_mix": {
                "hall_rt60_sec": 0.25,
                "wet_dry_ratio": 0.12,
                "hf_damping_ratio": 0.65,
                "reverb_aux_send": 0.14,
                "reverb_aux_return_db": -4.0,
                "master_volume_db": -2.0,
                "low_shelf_db": 6.0,
                "mid_gain_db": -5.0,
                "treble_shelf_db": -8.5,
                "live_spectral_centroid_hz": 2000.0,
                "low_band_ratio": 0.20,
                "mid_band_ratio": 0.50,
                "treble_band_ratio": 0.30,
            }
        },
    )
    blended = _blendBerlinPhilharmonieTarget(gContam, mode="berlin_philharmonie")
    assert abs(blended.trebleShelfDb) <= 3.5, f"Raw contaminated EQ -8.5 dB leaked through: {blended.trebleShelfDb}"
    assert abs(blended.lowShelfDb) <= 3.5, f"Raw EQ +6.0 dB leaked through: {blended.lowShelfDb}"
    assert abs(blended.midGainDb) <= 3.5, f"Raw EQ -5.0 dB leaked through: {blended.midGainDb}"
    # Avoid double-blending collapse: dry studio rt60=0.25 must stay below 1.0s (old 65/35 forced 1.355s!)
    assert blended.hallRt60Sec < 1.05, f"Reverb double-blended too wet for dry studio: {blended.hallRt60Sec}"

    # (b) graph.hallProfile MUST be wired when sphereProfile is None (both berlin_philharmonie and live_matched!)
    dryHall = HallAcousticProfile(rt60Sec=0.35, wetDryRatio=0.10, hfDampingRatio=0.60)
    gHallOnly = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        hallProfile=dryHall.model_dump(by_alias=True),
    )
    liveTarget = _blendBerlinPhilharmonieTarget(gHallOnly, hallProfile=None, mode="live_matched")
    assert abs(liveTarget.hallRt60Sec - 0.35) < 1e-6, f"graph.hallProfile was ignored in live_matched: {liveTarget}"

    # (c) Invalid stageBaseline mode MUST fail loud
    with pytest.raises(ValueError, match="stageBaseline|mode"):
        _blendBerlinPhilharmonieTarget(gHallOnly, mode="invalid_mode")  # type: ignore[arg-type]

    # (d) applyAcousticLayerToMscz forwards graph.hallProfile to adaptMsczVirtualAcoustics
    preset = loadPreset("solo_piano")
    mscz = _makeAudioMscz(tmp_path / "hall.mscz", {"aux": [{"out": {"fxChain": {}}}]})
    fakeRep = MuseScoreAdapterReport(mscz, 1, "MuseSounds", 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, False)
    with patch("engine.export.AcousticLayer.adaptMsczVirtualAcoustics", return_value=fakeRep) as mockAdapt:
        applyAcousticLayerToMscz(mscz, gHallOnly, preset, stageBaseline="live_matched")
        assert mockAdapt.call_count == 1
        assert mockAdapt.call_args.kwargs["hallProfile"] is not None
        assert abs(mockAdapt.call_args.kwargs["hallProfile"].rt60Sec - 0.35) < 1e-6


def test_fx169_2_honest_vst3_attachment_unique_chain_order_and_idempotency(tmp_path: Path) -> None:
    """FX169.2: Honest False when aux is empty, no overwrite of existing slot, unique chainOrder, idempotent, & ZipInfo preserved."""
    vst = tmp_path / "ValhallaRoom.vst3"
    vst.write_bytes(b"vst3")
    spec = ExternalVST3Spec(pluginId="ValhallaRoom", vendor="ValhallaDSP", vst3Path=vst, targetBus="aux0")

    # (a) Empty aux list MUST return False honestly (NEVER return True!) and NOT modify zip
    msczEmptyAux = _makeAudioMscz(tmp_path / "empty_aux.mscz", {"aux": [], "master": {"fxChain": {}}})
    assert _attachExternalVst3Plugin(msczEmptyAux, spec) is False, "_attachExternalVst3Plugin lied and returned True on empty aux!"

    # (b) Sparse existing fxChain {"1": existingPlugin} MUST NOT overwrite key "1" and MUST assign unique chainOrder!
    existing = {"active": True, "chainOrder": 1, "resourceMeta": {"id": "ExistingEQ", "vendor": "Muse"}, "type": "VstPlugin"}
    msczSparse = _makeAudioMscz(tmp_path / "sparse.mscz", {"aux": [{"out": {"fxChain": {"1": existing}}}]})
    assert _attachExternalVst3Plugin(msczSparse, spec) is True
    with zipfile.ZipFile(msczSparse, "r") as zin:
        cfg = json.loads(zin.read("audiosettings.json").decode("utf-8"))
        # Deterministic ZipInfo preserved (including ZIP_STORED on score.mscx!)
        infoByName = {zi.filename: zi for zi in zin.infolist()}
        assert infoByName["audiosettings.json"].date_time == (2020, 1, 1, 0, 0, 0)
        assert infoByName["score.mscx"].compress_type == zipfile.ZIP_STORED

    fxChain = cfg["aux"][0]["out"]["fxChain"]
    assert len(fxChain) == 2, f"Existing plugin at key '1' was overwritten: {fxChain}"
    ids = {v["resourceMeta"]["id"] for v in fxChain.values()}
    orders = [v["chainOrder"] for v in fxChain.values()]
    assert ids == {"ExistingEQ", "ValhallaRoom"}
    assert len(set(orders)) == 2, f"Duplicate chainOrder detected: {orders}"

    # (c) Idempotent when called a second time with the same pluginId
    assert _attachExternalVst3Plugin(msczSparse, spec) is True
    with zipfile.ZipFile(msczSparse, "r") as zin:
        fxChain2 = json.loads(zin.read("audiosettings.json").decode("utf-8"))["aux"][0]["out"]["fxChain"]
    assert len(fxChain2) == 2, f"Duplicate plugin inserted on 2nd call: {fxChain2}"

    # (d) Reject non-.vst3 path
    badFile = tmp_path / "not_a_plugin.txt"
    badFile.write_text("hi", encoding="utf-8")
    with pytest.raises(ValidationError):
        ExternalVST3Spec(pluginId="Bad", vendor="Vendor", vst3Path=badFile)


def test_fx169_3_reject_nan_json_immutable_models_and_configurable_sound_profile(tmp_path: Path) -> None:
    """FX169.3: Reject NaN/Inf in audiosettings.json (allow_nan=False), immutable baseline/models, & configurable soundProfile."""
    # (a) BERLIN_PHILHARMONIE_BASELINE & ExternalVST3Spec & AcousticLayerReport are immutable FrozenCamelModel
    with pytest.raises((ValidationError, TypeError)):
        BERLIN_PHILHARMONIE_BASELINE.reverbAuxSend = 0.99  # type: ignore[misc]

    vst = tmp_path / "Reverb.vst3"
    vst.write_bytes(b"vst3")
    spec = ExternalVST3Spec(pluginId="Reverb", vendor="AudioLab", vst3Path=vst)
    with pytest.raises((ValidationError, TypeError)):
        spec.vendor = "Mutated"  # type: ignore[misc]
    assert hasattr(spec, "model_dump")

    # (b) Reject NaN/Inf when serializing audiosettings.json (allow_nan=False)
    msczNan = tmp_path / "nan_audio.mscz"
    with zipfile.ZipFile(msczNan, "w") as zout:
        # Write raw JSON with NaN-like value injected into audioCfg via python NaN in json
        zout.writestr("audiosettings.json", '{"aux": [{"out": {"gain": NaN, "fxChain": {}}}]}')
    with pytest.raises(ValueError):
        _attachExternalVst3Plugin(msczNan, spec)

    # (c) Configurable soundProfile (not hardcoded to "MuseSounds")
    preset = loadPreset("solo_piano")
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0)
    msczProf = _makeAudioMscz(tmp_path / "profile.mscz", {"aux": [{"out": {"fxChain": {}}}]})
    fakeRep = MuseScoreAdapterReport(msczProf, 1, "MS Basic", 0.46, 0.4, 0.0, 0.0, 0.0, 0.0, False)
    with patch("engine.export.AcousticLayer.adaptMsczVirtualAcoustics", return_value=fakeRep) as mockAdapt:
        rep = applyAcousticLayerToMscz(msczProf, g, preset, soundProfile="MS Basic")
        assert mockAdapt.call_args.kwargs["soundProfile"] == "MS Basic"
        assert isinstance(rep, AcousticLayerReport)
        with pytest.raises((ValidationError, TypeError)):
            rep.externalVst3Attached = True  # type: ignore[misc]


def test_rf2b4_48_hall_profile_clamps_hf_damping_above_one() -> None:
    """[RF2B4-48] _hallProfileToMixTarget clamps hfDampingRatio > 1.0 (e.g. 1.04) without Pydantic ValidationError."""
    from engine.export.AcousticLayer import _hallProfileToMixTarget

    hall = HallAcousticProfile(rt60Sec=1.5, wetDryRatio=0.35, hfDampingRatio=1.04)
    mix = _hallProfileToMixTarget(hall)
    assert mix.hfDampingRatio == pytest.approx(1.0)
    assert 0.0 <= mix.wetDryRatio <= 1.0
    assert 0.0 <= mix.hallRt60Sec <= 15.0
