from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from engine.Config import loadPreset
from engine.export.MuseScoreAdapter import (
    _matchTrackGainAndPan,
    adaptMsczVirtualAcoustics,
    apply3bandEqTiltPcm,
)
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, InstrumentSpec
from engine.spectral.GaussNewtonSolver import _cqt3bandEqCurve
from engine.synthesis.SphereManifold import VirtualAcousticMixTarget


def _inst(iid: str, name: str, sound: str, family: str = "strings", prog: int = 41) -> InstrumentSpec:
    return InstrumentSpec(
        id=iid, name=name, abbreviation=iid[:4], family=family,  # type: ignore[arg-type]
        musicxmlSound=sound, midiProgram=prog, clefSign="G", clefLine=2, midiMin=21, midiMax=108,
    )


def _makeMsczWithExcerptAndAudio(dst: Path, rootMscx: str, audioCfg: dict, excerptMscx: str | None = None) -> Path:
    with zipfile.ZipFile(dst, "w") as zout:
        ziRoot = zipfile.ZipInfo("score.mscx", date_time=(2024, 6, 7, 8, 9, 10))
        ziRoot.compress_type = zipfile.ZIP_DEFLATED
        zout.writestr(ziRoot, rootMscx.encode("utf-8"))
        if excerptMscx is not None:
            ziExc = zipfile.ZipInfo("Excerpts/violin_only.mscx", date_time=(2024, 6, 7, 8, 9, 10))
            ziExc.compress_type = zipfile.ZIP_DEFLATED
            zout.writestr(ziExc, excerptMscx.encode("utf-8"))
        ziAud = zipfile.ZipInfo("audiosettings.json", date_time=(2024, 6, 7, 8, 9, 10))
        ziAud.compress_type = zipfile.ZIP_DEFLATED
        ziAud.external_attr = 0o100644 << 16
        zout.writestr(ziAud, json.dumps(audioCfg).encode("utf-8"))
    return dst


def test_fx170_1_track_matching_violin2_piano_avg_stage_pan_and_nan_gain() -> None:
    """FX170.1: Match name/ID before musicxmlSound (violin_2 & piano avg), numbered stage pan, & reject NaN gain trap."""
    # (a) Violin II MUST NOT be hijacked by Violin I sharing musicxmlSound='strings.violin'
    orchPreset = InstrumentationPreset(
        name="mini_orch",
        description="v1+v2+horn2",
        instruments=[
            _inst("violin_1", "Violin I", "strings.violin"),
            _inst("violin_2", "Violin II", "strings.violin"),
            _inst("horn_2", "Horn 2", "brass.french-horn", family="brass", prog=61),
        ],
    )
    gOrch = CandidateNoteGraph(
        presetName="mini_orch", durationSec=2.0, tempoBpm=120.0, mixerBypassed=False,
        instrumentGains={"violin_1": 1.2, "violin_2": 0.7, "horn_2": 0.9},
    )
    vol1, pan1 = _matchTrackGainAndPan("Violin I", "strings.violin", gOrch, orchPreset)
    vol2, pan2 = _matchTrackGainAndPan("Violin II", "strings.violin", gOrch, orchPreset)
    _, panHorn2 = _matchTrackGainAndPan("Horn 2", "brass.french-horn", gOrch, orchPreset)
    assert pan1 == pytest.approx(-0.45)
    assert pan2 == pytest.approx(-0.22), f"Violin II hijacked by Violin I: pan={pan2}"
    assert vol2 < 0.0 < vol1, f"Violin II gain hijacked by Violin I: vol1={vol1}, vol2={vol2}"
    assert panHorn2 != 0.0, f"Numbered horn_2 collapsed to center pan 0.0: {panHorn2}"

    # (b) Grand-staff piano MUST average piano_rh & piano_lh gains (not hijack piano_rh via musicxmlSound!)
    pianoPreset = loadPreset("solo_piano")
    gPiano = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, mixerBypassed=False,
        instrumentGains={"piano_rh": 1.5, "piano_lh": 0.5},  # avg = 1.0 -> 0.0 dB (piano_rh alone = +3.52 dB!)
    )
    volP, panP = _matchTrackGainAndPan("Piano", "keyboard.piano", gPiano, pianoPreset)
    assert abs(volP) < 0.05 and panP == 0.0, f"Grand-staff piano failed to average RH/LH gains: volP={volP}"

    # (c) NaN gain MUST fail loud (NEVER hit max(0.25, NaN) == 0.25 -> -9.0 dB silent crush!)
    gNan = CandidateNoteGraph.model_construct(
        presetName="mini_orch", durationSec=2.0, tempoBpm=120.0, mixerBypassed=False,
        instrumentGains={"violin_1": float("nan")},
    )
    with pytest.raises(ValueError):
        _matchTrackGainAndPan("Violin I", "strings.violin", gNan, orchPreset)


def test_fx170_2_preserve_musesounds_in_auxsends_root_mscx_nan_and_deterministic_zip(tmp_path: Path) -> None:
    """FX170.2: Preserve tracks[].in & auxSends length, pick root .mscx (not Excerpts/), reject NaN JSON, & atomic deterministic ZIP."""
    orchPreset = InstrumentationPreset(
        name="duet",
        description="v1+v2",
        instruments=[
            _inst("violin_1", "Violin I", "strings.violin"),
            _inst("violin_2", "Violin II", "strings.violin"),
        ],
    )
    rootMscx = (
        "<museScore><Score>"
        "<Part id='1'><trackName>Violin I</trackName><Instrument><instrumentId>strings.violin</instrumentId></Instrument></Part>"
        "<Part id='2'><trackName>Violin II</trackName><Instrument><instrumentId>strings.violin</instrumentId></Instrument></Part>"
        "</Score></museScore>"
    )
    excerptMscx = (
        "<museScore><Score>"
        "<Part id='1'><trackName>Violin I</trackName><Instrument><instrumentId>strings.violin</instrumentId></Instrument></Part>"
        "</Score></museScore>"
    )
    existingAudio = {
        "activeSoundProfile": "MuseSounds",
        "aux": [{"out": {"balance": 0.0, "fxChain": {}, "volumeDb": 0.0}, "soloMuteState": {"mute": False, "solo": False}}],
        "master": {"balance": 0.0, "fxChain": {}, "volumeDb": 0.0},
        "tracks": [
            {
                "partId": "1",
                "instrumentId": "strings.violin",
                "in": {"resourceMeta": {"id": "MuseStrings_Violin1", "type": "muse_sampler"}},
                "out": {"auxSends": [{"active": True, "signalAmount": 0.2}], "balance": 0.0, "fxChain": {}, "volumeDb": 1.5},
                "soloMuteState": {"mute": False, "solo": False},
            },
            {
                "partId": "2",
                "instrumentId": "strings.violin",
                "in": {"resourceMeta": {"id": "MuseStrings_Violin2", "type": "muse_sampler"}},
                "out": {"auxSends": [{"active": True, "signalAmount": 0.2}], "balance": 0.0, "fxChain": {}, "volumeDb": -1.0},
                "soloMuteState": {"mute": False, "solo": False},
            },
        ],
    }
    mscz = _makeMsczWithExcerptAndAudio(tmp_path / "orch.mscz", rootMscx, existingAudio, excerptMscx=excerptMscx)
    g = CandidateNoteGraph(presetName="duet", durationSec=2.0, tempoBpm=120.0, instrumentGains={"violin_1": 1.2, "violin_2": 0.8})
    rep = adaptMsczVirtualAcoustics(mscz, g, orchPreset)

    # Root .mscx MUST be chosen (2 parts, NOT hijacked by 1-part Excerpts/violin_only.mscx!)
    assert rep.partsConfigured == 2, f"Excerpt .mscx hijacked root score: partsConfigured={rep.partsConfigured}"

    with zipfile.ZipFile(mscz, "r") as zin:
        infoByName = {zi.filename: zi for zi in zin.infolist()}
        # Deterministic timestamp on audiosettings.json & all entries
        assert infoByName["audiosettings.json"].date_time == (2020, 1, 1, 0, 0, 0)
        cfg = json.loads(zin.read("audiosettings.json").decode("utf-8"))

    assert len(cfg["tracks"]) == 2
    # tracks[].in (MuseSounds patch) MUST be preserved!
    assert cfg["tracks"][0].get("in", {}).get("resourceMeta", {}).get("id") == "MuseStrings_Violin1", "tracks[0].in wiped!"
    assert cfg["tracks"][1].get("in", {}).get("resourceMeta", {}).get("id") == "MuseStrings_Violin2", "tracks[1].in wiped!"
    # auxSends length MUST match len(aux) (1, NOT mismatched 2!)
    assert len(cfg["tracks"][0]["out"]["auxSends"]) == len(cfg["aux"])
    # Avoid double-application of gain when MusicXML already baked non-zero volumeDb on multipart ensemble
    assert cfg["tracks"][0]["out"]["volumeDb"] == pytest.approx(1.5)

    # NaN in mixTarget MUST fail loud (allow_nan=False!)
    nanMix = VirtualAcousticMixTarget.model_construct(
        hallRt60Sec=1.2, wetDryRatio=0.3, hfDampingRatio=0.7,
        reverbAuxSend=float("nan"), reverbAuxReturnDb=0.0, masterVolumeDb=0.0,
        lowShelfDb=0.0, midGainDb=0.0, trebleShelfDb=0.0,
        liveSpectralCentroidHz=1200.0, lowBandRatio=0.34, midBandRatio=0.54, trebleBandRatio=0.12,
    )
    with pytest.raises(ValueError):
        adaptMsczVirtualAcoustics(mscz, g, orchPreset, mixTarget=nanMix)

    # Atomic temp cleanup on os.replace failure (no orphan .tmp files)
    with patch("engine.export.MuseScoreAdapter.os.replace", side_effect=PermissionError("locked")):
        with pytest.raises(PermissionError):
            adaptMsczVirtualAcoustics(mscz, g, orchPreset)
    assert list(tmp_path.glob("*.tmp")) == [] and list(tmp_path.glob("*.adptmp")) == []


def test_fx170_3_eq_pcm_stereo_curve_parity_and_guards() -> None:
    """FX170.3: Stereo (N,2) & (2,N) without crash, exact GaussNewton EQ curve parity (no +1.35 dB error), & guard sr<=0/NaN."""
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / float(sr)
    sig300 = 0.2 * np.sin(2.0 * np.pi * 300.0 * t)
    sig3000 = 0.2 * np.sin(2.0 * np.pi * 3000.0 * t)

    # (a) Stereo (N, 2) channels-last & (2, N) channels-first MUST succeed and preserve shape
    stLast = np.stack([sig300, sig3000], axis=1)  # (N, 2)
    outLast = apply3bandEqTiltPcm(stLast, sr, lowShelfDb=6.0, midGainDb=0.0, trebleShelfDb=-8.0)
    assert outLast.shape == stLast.shape and outLast.dtype == np.float32 and np.all(np.isfinite(outLast))

    stFirst = np.stack([sig300, sig3000], axis=0)  # (2, N)
    outFirst = apply3bandEqTiltPcm(stFirst, sr, lowShelfDb=6.0, midGainDb=0.0, trebleShelfDb=-8.0)
    assert outFirst.shape == stFirst.shape and outFirst.dtype == np.float32
    assert np.allclose(outFirst.T, outLast, atol=1e-4)

    # (b) Frequency-response parity with GaussNewtonSolver._cqt3bandEqCurve at 300 Hz & 3000 Hz (< 0.25 dB error, not +1.35 dB!)
    for fHz, sig in ((300.0, sig300), (3000.0, sig3000)):
        outMono = apply3bandEqTiltPcm(sig, sr, lowShelfDb=6.0, midGainDb=0.0, trebleShelfDb=-8.0)
        measDb = 20.0 * math.log10(float(np.sqrt(np.mean(outMono ** 2))) / float(np.sqrt(np.mean(sig ** 2))))
        expGain = float(_cqt3bandEqCurve(np.array([fHz]), 6.0, 0.0, -8.0)[0])
        expDb = 20.0 * math.log10(expGain)
        assert abs(measDb - expDb) < 0.25, f"EQ mismatch at {fHz} Hz: measured={measDb:.2f} dB vs GN={expDb:.2f} dB"

    # (c) Guard sampleRate <= 0 and NaN parameters / NaN PCM
    with pytest.raises(ValueError):
        apply3bandEqTiltPcm(sig300, 0, lowShelfDb=2.0)
    with pytest.raises(ValueError):
        apply3bandEqTiltPcm(sig300, sr, lowShelfDb=float("nan"))
    badSig = sig300.copy()
    badSig[100] = np.nan
    with pytest.raises(ValueError):
        apply3bandEqTiltPcm(badSig, sr, lowShelfDb=2.0)


def test_rf2b4_49_50_single_staff_piano_gain_rh_lh_pos_guard_bool_reject_and_hf_clamp() -> None:
    """[RF2B4-49/50] 1-staff piano gain preserved, rhG/lhG<=0 rejected, bool rejected in _requireFiniteFloat, hfDampingRatio clamped."""
    from engine.export.MuseScoreAdapter import _hallValuesToMixTarget, _requireFiniteFloat

    singlePiano = InstrumentationPreset(
        name="single_piano",
        description="1-staff piano",
        instruments=[_inst("piano", "Piano", "keyboard.piano", family="keyboard", prog=1)],
    )
    gSingle = CandidateNoteGraph(
        presetName="single_piano", durationSec=2.0, tempoBpm=120.0, mixerBypassed=False,
        instrumentGains={"piano": 1.8},
    )
    volSingle, _ = _matchTrackGainAndPan("Piano", "keyboard.piano", gSingle, singlePiano)
    assert volSingle == pytest.approx(round(20.0 * math.log10(1.8), 2), abs=0.02), (
        f"1-staff piano gain +5.11 dB was dropped to {volSingle}"
    )

    twoPiano = loadPreset("solo_piano")
    gBadHalf = CandidateNoteGraph.model_construct(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, mixerBypassed=False,
        instrumentGains={"piano_rh": 2.0, "piano_lh": -0.5},
    )
    with pytest.raises(ValueError):
        _matchTrackGainAndPan("Piano", "keyboard.piano", gBadHalf, twoPiano)

    for bVal in (True, False):
        with pytest.raises(ValueError):
            _requireFiniteFloat("gain", bVal)

    mix = _hallValuesToMixTarget(1.5, 0.35, 1.04)
    assert mix.hfDampingRatio == pytest.approx(1.0)
