"""FX29 unit tests for engine/calibration/MuseScoreOracle.py (Audit #35, zero live MS4 calls)."""
from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

import engine.calibration.MuseScoreOracle as oracle
from engine.Schema import InstrumentSpec


def _pianoSpec() -> InstrumentSpec:
    return InstrumentSpec(
        id="piano_rh",
        name="Grand Piano",
        abbreviation="Pno.",
        family="keyboard",
        musicxmlSound="keyboard.piano",
        midiProgram=1,
        clefSign="G",
        clefLine=2,
        midiMin=21,
        midiMax=108,
        transposeSemitones=0,
    )


def test_fx29_1_stale_dst_deleted_and_fail_loud_rc_wav44_corrupt_mscz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FX29.1: Delete stale dst before MS4 run; fail-loud on rc!=0, WAV<=44B, or corrupt .mscz."""
    srcXml = tmp_path / "probe.musicxml"
    srcXml.write_text("<score-partwise/>", encoding="utf-8")
    fakeMscore = tmp_path / "MuseScore4.exe"
    fakeMscore.write_bytes(b"fake")
    monkeypatch.setattr(oracle, "resolveMusescorePath", lambda p=None: fakeMscore)

    class _Proc:
        def __init__(self, rc: int, stderr: str = "boom") -> None:
            self.returncode = rc
            self.stderr = stderr
            self.stdout = ""

    # (a1) Stale WAV must be deleted before MS4 runs, and rc!=0 must fail loud (never return stale file)
    staleWav = tmp_path / "out.wav"
    staleWav.write_bytes(b"RIFF" + b"\x01" * 200)
    existedDuringRun: list[bool] = []

    def failNoWrite(cmd, **kwargs):
        existedDuringRun.append(staleWav.exists())
        return _Proc(1, "ms4 segfault")

    monkeypatch.setattr(oracle.subprocess, "run", failNoWrite)
    with pytest.raises(RuntimeError, match="rc=1"):
        oracle.runMusescoreBatch([(srcXml, staleWav)])
    assert existedDuringRun == [False], "Stale output file was NOT deleted before launching MS4"

    # (a2) rc=0 with 44-byte header-only WAV must fail loud
    def writeTruncatedWav(cmd, **kwargs):
        staleWav.write_bytes(b"RIFF" + b"\x00" * 40)
        return _Proc(0, "")

    monkeypatch.setattr(oracle.subprocess, "run", writeTruncatedWav)
    with pytest.raises(RuntimeError, match="WAV"):
        oracle.runMusescoreBatch([(srcXml, staleWav)])

    # (a3) convertMusicxmlToMscz deletes stale .mscz & fails loud on rc!=0
    dstMscz = tmp_path / "score.mscz"
    with zipfile.ZipFile(dstMscz, "w") as zf:
        zf.writestr("old.mscx", "<museScore/>")
    msczExistedDuringRun: list[bool] = []

    def failMscz(cmd, **kwargs):
        msczExistedDuringRun.append(dstMscz.exists())
        return _Proc(2, "convert crash")

    monkeypatch.setattr(oracle.subprocess, "run", failMscz)
    with pytest.raises(RuntimeError, match="rc=2"):
        oracle.convertMusicxmlToMscz(srcXml, dstMscz)
    assert msczExistedDuringRun == [False], "Stale .mscz was NOT deleted before launching MS4"

    # (a4) convertMusicxmlToMscz fails loud on corrupt non-ZIP or ZIP without .mscx
    def writeCorruptZip(cmd, **kwargs):
        dstMscz.write_bytes(b"not-a-zip-at-all")
        return _Proc(0, "")

    monkeypatch.setattr(oracle.subprocess, "run", writeCorruptZip)
    with pytest.raises(RuntimeError, match="mscz"):
        oracle.convertMusicxmlToMscz(srcXml, dstMscz)

    def writeZipWithoutMscx(cmd, **kwargs):
        with zipfile.ZipFile(dstMscz, "w") as zf:
            zf.writestr("META-INF/container.xml", "<container/>")
        return _Proc(0, "")

    monkeypatch.setattr(oracle.subprocess, "run", writeZipWithoutMscx)
    with pytest.raises(RuntimeError, match="mscx"):
        oracle.convertMusicxmlToMscz(srcXml, dstMscz)

    # (a5) Valid .mscz succeeds and uses consistent CLI order [mscore, "-o", dst, src]
    seenCmd: list[str] = []

    def writeValidMscz(cmd, **kwargs):
        seenCmd.extend(cmd)
        with zipfile.ZipFile(dstMscz, "w") as zf:
            zf.writestr("score.mscx", "<museScore/>")
        return _Proc(0, "")

    monkeypatch.setattr(oracle.subprocess, "run", writeValidMscz)
    outPath = oracle.convertMusicxmlToMscz(srcXml, dstMscz, timeoutSec=90)
    assert outPath == dstMscz.resolve()
    assert seenCmd[1] == "-o" and seenCmd[2] == str(dstMscz.resolve()) and seenCmd[3] == str(srcXml.resolve())


def test_fx29_2a_probe_musicxml_beats_and_sound_dynamics_pct() -> None:
    """FX29.2a (R6-16 split): Valid <type>/<dot/> for beats 1..4 & MusicXML 4.0 <sound dynamics>%."""
    piano = _pianoSpec()
    expectedTypes = {1: ("quarter", False), 2: ("half", False), 3: ("half", True), 4: ("whole", False)}
    for nb in (1, 2, 3, 4):
        for rb in (1, 2, 3, 4):
            xmlStr = oracle.buildCalibrationProbeMusicxml(piano, [60], bpm=60.0, noteBeats=nb, tailRestBeats=rb, dynamic="mf")
            notes = ET.fromstring(xmlStr).findall(".//measure[@number='1']/note")
            assert len(notes) == 2
            noteType, noteDot = expectedTypes[nb]
            restType, restDot = expectedTypes[rb]
            assert notes[0].findtext("type") == noteType and (notes[0].find("dot") is not None) is noteDot
            assert notes[0].findtext("duration") == str(nb * 4)
            assert notes[1].findtext("type") == restType and (notes[1].find("dot") is not None) is restDot
            assert notes[1].findtext("duration") == str(rb * 4)

    for dyn, expectedVel in (("p", 54), ("mf", 86), ("f", 112)):
        soundDyn = ET.fromstring(oracle.buildCalibrationProbeMusicxml(piano, [60], dynamic=dyn)).find(".//direction/sound[@dynamics]")
        assert soundDyn is not None
        assert abs(float(soundDyn.attrib["dynamics"]) - (expectedVel / 90.0) * 100.0) < 0.2


def test_fx29_2b_probe_musicxml_invalid_input_guards() -> None:
    """FX29.2b (R6-16 split): Anti-XML-injection dynamic whitelist, beat/bpm/pitch bounds."""
    piano = _pianoSpec()
    for badDyn in ("<bad>", "mf@social_lossy_mix", "", "f forte", "unknown"):
        with pytest.raises(ValueError):
            oracle.buildCalibrationProbeMusicxml(piano, [60], dynamic=badDyn)
    for badBeats in (0, -1, 5):
        with pytest.raises(ValueError):
            oracle.buildCalibrationProbeMusicxml(piano, [60], noteBeats=badBeats)
        with pytest.raises(ValueError):
            oracle.buildCalibrationProbeMusicxml(piano, [60], tailRestBeats=badBeats)
    for badBpm in (0.0, float("nan")):
        with pytest.raises(ValueError):
            oracle.buildCalibrationProbeMusicxml(piano, [60], bpm=badBpm)
    for badPitches in ([], [128], [-1]):
        with pytest.raises(ValueError):
            oracle.buildCalibrationProbeMusicxml(piano, badPitches)


def test_fx29_3_transpose_semitones_and_measure1_channel() -> None:
    """FX29.3: Compensate transposeSemitones with <transpose> + written pitch, explicit concert <transpose>, and percussion channel 10."""
    # Contrabass (-12 semitones): sounding E2 (MIDI 40) -> written E3 (octave 3) + <octave-change>-1</octave-change>
    contrabass = InstrumentSpec(
        id="contrabass", name="Contrabass", abbreviation="Cb.", family="strings",
        musicxmlSound="strings.contrabass", midiProgram=44, clefSign="F", clefLine=4,
        midiMin=28, midiMax=60, transposeSemitones=-12,
    )
    rootCb = ET.fromstring(oracle.buildCalibrationProbeMusicxml(contrabass, [40]))
    trCb = rootCb.find(".//measure[@number='1']/attributes/transpose")
    pitchCb = rootCb.find(".//measure[@number='1']/note/pitch")
    assert trCb is not None and (trCb.findtext("chromatic"), trCb.findtext("octave-change")) == ("0", "-1")
    assert pitchCb is not None and (pitchCb.findtext("step"), pitchCb.findtext("octave")) == ("E", "3")

    # Bb Clarinet (-2 semitones): sounding C4 (MIDI 60) -> written D4 + <chromatic>-2</chromatic>
    clarinet = InstrumentSpec(
        id="clarinet", name="Clarinet in Bb", abbreviation="Cl.", family="woodwinds",
        musicxmlSound="wind.reed.clarinet.bflat", midiProgram=72, clefSign="G", clefLine=2,
        midiMin=50, midiMax=88, transposeSemitones=-2,
    )
    rootCl = ET.fromstring(oracle.buildCalibrationProbeMusicxml(clarinet, [60]))
    trCl = rootCl.find(".//measure[@number='1']/attributes/transpose")
    pitchCl = rootCl.find(".//measure[@number='1']/note/pitch")
    assert trCl is not None and trCl.findtext("chromatic") == "-2"
    assert pitchCl is not None and (pitchCl.findtext("step"), pitchCl.findtext("octave")) == ("D", "4")

    # Concert piano (transposeSemitones=0): explicit <transpose><chromatic>0</chromatic></transpose>
    rootP = ET.fromstring(oracle.buildCalibrationProbeMusicxml(_pianoSpec(), [60]))
    trP = rootP.find(".//measure[@number='1']/attributes/transpose")
    assert trP is not None and trP.findtext("chromatic") == "0"

    # R6-10 CRITICAL: Pitched percussion (Timpani GM 48, clef F) MUST stay on MIDI channel 1; ONLY unpitched percussion (clefSign='percussion') uses channel 10!
    timpani = InstrumentSpec(
        id="timpani", name="Timpani", abbreviation="Timp.", family="percussion",
        musicxmlSound="drum.timpani", midiProgram=48, clefSign="F", clefLine=4,
        midiMin=40, midiMax=60, transposeSemitones=0,
    )
    rootT = ET.fromstring(oracle.buildCalibrationProbeMusicxml(timpani, [48]))
    assert rootT.findtext(".//midi-instrument/midi-channel") == "1"

    snare = InstrumentSpec(
        id="snare", name="Snare Drum", abbreviation="S.D.", family="percussion",
        musicxmlSound="drum.snare-drum", midiProgram=118, clefSign="percussion", clefLine=3,
        midiMin=38, midiMax=40, transposeSemitones=0,
    )
    rootS = ET.fromstring(oracle.buildCalibrationProbeMusicxml(snare, [38]))
    assert rootS.findtext(".//midi-instrument/midi-channel") == "10"


def _makeDetailRec(instId: str, pitch: int, dyn: str, nBins: int, norm: float = 1.0, centroid: float = 440.0):
    from engine.Schema import DeTailRecord

    return DeTailRecord(
        instrumentId=instId, midiPitch=pitch, dynamic=dyn, sampleRate=44100, nCqtBins=nBins,
        spectralCentroidHz=centroid, attackRms=0.1, sustainRms=0.08, sustainCqtNorm=norm,
        tailCqtNorm=0.5, tailDecaySec=0.4, harmonicRatios=[1.0, 0.5],
    )


def test_fx30_1_no_fake_opus128_weights_and_support_youtube_aac128(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FX30.1: Stop faking youtube_opus128 codec_weights from social_lossy_mix, and save youtube_aac128 weights."""
    import sqlite3
    import numpy as np
    from engine.calibration.DeTailStore import DeTailStore
    from engine.Config import CQTConfig, CalibrationConfig
    from engine.Schema import InstrumentationPreset

    ccfg = CQTConfig()
    store = DeTailStore(tmp_path / "fx30_1.sqlite")
    preset = InstrumentationPreset(
        name="solo_test", description="test", instruments=[_pianoSpec().model_copy(update={"midiMin": 60, "midiMax": 60})]
    )
    fakeMscore = tmp_path / "MuseScore4.exe"
    fakeMscore.write_bytes(b"fake")
    monkeypatch.setattr(oracle, "resolveMusescorePath", lambda p=None: fakeMscore)
    monkeypatch.setattr(oracle, "_renderProbeJobs", lambda jobs, maxP, ms, **kw: None)
    monkeypatch.setattr(oracle, "_measureAndStoreTuning", lambda *a, **kw: 0.0)

    def fakeSlice(inst, probePitches, wavPath, cqtCfg, calCfg, ffmpegPath=None, probeTuningBins=0.0):
        vec = np.ones(cqtCfg.nBins, dtype=np.float32) * 0.5
        measured = {p: (_makeDetailRec(inst.id, p, calCfg.probeDynamic, cqtCfg.nBins), vec, vec) for p in probePitches}
        if calCfg.youtubeCodec == "social_lossy_mix":
            stack = np.ones((4, cqtCfg.nBins, len(probePitches)), dtype=np.float64) * 0.5
            return measured, stack, ["youtube_opus128", "youtube_aac128", "tiktok_aac96", "repost_mp3_128"]
        return measured, None, []

    monkeypatch.setattr(oracle, "_sliceProbeWavIntoTemplates", fakeSlice)

    counts = oracle.calibratePresetMultiDynamic(
        preset, store, dynamics=("mf",), codecProfiles=("social_lossy_mix", "youtube_aac128"),
        cqtCfg=ccfg, calCfg=CalibrationConfig(pitchStepSemitones=1),
    )
    assert counts["social_lossy_mix"] == 1 and counts["youtube_aac128"] == 1

    with sqlite3.connect(tmp_path / "fx30_1.sqlite") as conn:
        savedProfiles = {r[0] for r in conn.execute("SELECT codec_profile FROM codec_weights WHERE preset_name='solo_test'").fetchall()}
    assert "social_lossy_mix" in savedProfiles
    assert "youtube_aac128" in savedProfiles, f"Missing youtube_aac128 weights in {savedProfiles}"
    assert "youtube_opus128" not in savedProfiles, f"Fake youtube_opus128 weights were copied from social_lossy_mix: {savedProfiles}"


def test_fx30_2_unify_calibrate_preset_and_dedup_key_and_filename_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FX30.2: Dedup key includes name/clef/transpose, filename sanitizes inst.id, and calibratePreset unifies tuning + _renderProbeJobs."""
    import numpy as np
    from engine.calibration.DeTailStore import DeTailStore
    from engine.Config import CQTConfig, CalibrationConfig
    from engine.Schema import InstrumentationPreset

    # (c) Dedup key distinguishes instruments with same musicxmlSound/midiProgram/pitches but different name/clef/transpose
    soloVln = InstrumentSpec(
        id="bad/vln:1", name="Solo Violin", abbreviation="Vln.", family="strings",
        musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2,
        midiMin=60, midiMax=62, transposeSemitones=0,
    )
    secVln = soloVln.model_copy(update={"id": "vln_sec", "name": "Violins Section"})
    transVln = soloVln.model_copy(update={"id": "vln_tr", "transposeSemitones": -12})
    presetDedup = InstrumentationPreset(name="dedup_test", description="test", instruments=[soloVln, secVln, transVln])

    jobs, meta = oracle._prepareMultiDynamicJobs(
        presetDedup, ("mf",), step=2, baseKcfg=CalibrationConfig(), pitchesByInstrument=None, tmp=tmp_path
    )
    assert len(jobs) == 3, f"Different name/transpose patches were wrongly deduplicated into {len(jobs)} jobs"
    assert len(meta) == 3
    for xmlP, wavP in jobs:
        assert xmlP.parent == tmp_path and wavP.parent == tmp_path
        assert ":" not in xmlP.name and "/" not in xmlP.name

    # (e) calibratePreset uses _renderProbeJobs + _measureAndStoreTuning and passes synTuningBins to _sliceProbeWavIntoTemplates
    ccfg = CQTConfig()
    store = DeTailStore(tmp_path / "fx30_2.sqlite")
    fakeMscore = tmp_path / "MuseScore4.exe"
    fakeMscore.write_bytes(b"fake")
    monkeypatch.setattr(oracle, "resolveMusescorePath", lambda p=None: fakeMscore)

    renderCalled = {"n": 0}
    seenTuningBins: list[float] = []

    def spyRender(jobList, maxPitches, mscore, **kw):
        renderCalled["n"] += 1

    def fakeMeasure(jobList, cqtCfg, ffmpegPath, st, presetName, dynamics):
        st.saveMeta(presetName, "syn_tuning_bins", "0.250000")
        return 0.25

    def spySlice(inst, probePitches, wavPath, cqtCfg, calCfg, ffmpegPath=None, probeTuningBins=0.0):
        seenTuningBins.append(float(probeTuningBins))
        vec = np.ones(cqtCfg.nBins, dtype=np.float32) * 0.5
        return {p: (_makeDetailRec(inst.id, p, calCfg.probeDynamic, cqtCfg.nBins), vec, vec) for p in probePitches}, None, []

    monkeypatch.setattr(oracle, "_renderProbeJobs", spyRender)
    monkeypatch.setattr(oracle, "_measureAndStoreTuning", fakeMeasure)
    monkeypatch.setattr(oracle, "_sliceProbeWavIntoTemplates", spySlice)

    presetOne = InstrumentationPreset(name="cal_unify", description="test", instruments=[soloVln])
    nUpserted = oracle.calibratePreset(
        presetOne, store, cqtCfg=ccfg, calCfg=CalibrationConfig(pitchStepSemitones=2, youtubeCodec="none")
    )
    assert nUpserted == 3
    assert renderCalled["n"] == 1, "calibratePreset did not delegate to _renderProbeJobs OOM guard"
    assert seenTuningBins == [0.25], f"calibratePreset failed to forward synTuningBins=0.25: {seenTuningBins}"
    assert abs(store.loadSynTuningBins("cal_unify") - 0.25) < 1e-6


def test_fx30_3_expand_semitone_no_keyerror_unbiased_tiebreak_and_resolve_pitches_1semitone() -> None:
    """FX30.3: _expandSemitoneTemplates avoids KeyError & downward bias on even-step midpoint; _resolveProbePitches handles 1-semitone & invalid ranges."""
    import numpy as np

    # (b) 1-semitone range + invalid/empty range guards
    oneKey = _pianoSpec().model_copy(update={"midiMin": 60, "midiMax": 60})
    assert oracle._resolveProbePitches(oneKey, step=3, pitchesByInstrument=None) == ([60], [60])

    inverted = _pianoSpec().model_copy(update={"midiMin": 70, "midiMax": 60})
    with pytest.raises(ValueError):
        oracle._resolveProbePitches(inverted, step=3, pitchesByInstrument=None)
    with pytest.raises(ValueError):
        oracle._resolveProbePitches(oneKey, step=3, pitchesByInstrument={oneKey.id: []})

    # (a1) Missing probe pitch (63 failed slicing) must NOT crash KeyError; empty measured fails loud
    nBins = 264
    v60 = np.zeros(nBins, dtype=np.float32)
    v60[117] = 1.0
    v66 = np.zeros(nBins, dtype=np.float32)
    v66[135] = 1.0
    measuredPartial = {
        60: (_makeDetailRec("piano_rh", 60, "mf", nBins, norm=1.0, centroid=261.63), v60, v60),
        66: (_makeDetailRec("piano_rh", 66, "mf", nBins, norm=1.0, centroid=369.99), v66, v66),
    }
    expanded = oracle._expandSemitoneTemplates(measuredPartial, [60, 63, 66], [60, 61, 62, 63, 64, 65, 66], binsPerOctave=36)
    assert len(expanded) == 7
    with pytest.raises(ValueError):
        oracle._expandSemitoneTemplates({}, [60], [60], binsPerOctave=36)

    # (a2) Even-step midpoint (61 between 60 and 62) must NOT blindly copy lower pitch 60 (symmetric blend!)
    v62 = np.zeros(nBins, dtype=np.float32)
    v62[123] = 1.0
    measuredTie = {
        60: (_makeDetailRec("piano_rh", 60, "mf", nBins, norm=1.0, centroid=261.63), v60, v60),
        62: (_makeDetailRec("piano_rh", 62, "mf", nBins, norm=3.0, centroid=293.66), v62, v62),
    }
    resTie = oracle._expandSemitoneTemplates(measuredTie, [60, 62], [60, 61, 62], binsPerOctave=36)
    midRec = resTie[1][0]
    lowerOnlyNorm = round(1.0 / (2.0 ** (1.0 / 12.0) ** 0.5), 6)
    assert abs(midRec.sustainCqtNorm - lowerOnlyNorm) > 0.25, (
        f"Midpoint pitch 61 is biased purely to lower neighbor 60: norm={midRec.sustainCqtNorm:.4f}"
    )
    assert 1.5 < midRec.sustainCqtNorm < 2.5, f"Expected symmetric blend norm ~2.0, got {midRec.sustainCqtNorm:.4f}"


def test_rf8_r6_11_batch_non_destructive_timeout_nan_and_dir_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[RF8/R6-11] runMusescoreBatch validates all src before unlinking dst0; timeoutSec=NaN rejected; dir dst handled cleanly."""
    fakeMscore = tmp_path / "MuseScore4.exe"
    fakeMscore.write_bytes(b"fake")
    monkeypatch.setattr(oracle, "resolveMusescorePath", lambda p=None: fakeMscore)

    src0 = tmp_path / "ok.musicxml"
    src0.write_text("<score-partwise/>", encoding="utf-8")
    dst0 = tmp_path / "keep_me.wav"
    dst0.write_bytes(b"RIFF" + b"\x01" * 100)

    # Missing src1 in job 2 must raise FileNotFoundError WITHOUT deleting dst0 from job 1!
    with pytest.raises(FileNotFoundError):
        oracle.runMusescoreBatch([(src0, dst0), (tmp_path / "missing.musicxml", tmp_path / "out1.wav")])
    assert dst0.is_file(), "runMusescoreBatch destructively unlinked dst0 before validating src1!"

    for badTimeout in (float("nan"), float("inf"), 0, -5):
        with pytest.raises(ValueError, match="timeoutSec"):
            oracle.runMusescoreBatch([(src0, dst0)], timeoutSec=badTimeout)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="timeoutSec"):
            oracle.convertMusicxmlToMscz(src0, tmp_path / "x.mscz", timeoutSec=badTimeout)  # type: ignore[arg-type]

    fakeWavDir = tmp_path / "fake.wav"
    fakeWavDir.mkdir()
    err = oracle._validateRenderedOutput(fakeWavDir)
    assert err is not None and "missing" in err


def test_rf8_r6_12_r6_13_fatal_no_analytical_squared_and_ppp_fff_tiktok_mp3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[RF8/R6-12 FATAL & R6-13 CRITICAL] Single-channel codec_weights saves np.ones (no analytical^2); ppp/fff & tiktok/mp3 work."""
    import numpy as np
    from engine.calibration.DeTailStore import DeTailStore
    from engine.Config import CQTConfig, CalibrationConfig
    from engine.ingress.CodecProfile import computeCodecCqtWeights
    from engine.Schema import InstrumentationPreset

    ccfg = CQTConfig()
    store = DeTailStore(tmp_path / "rf8_fatal.sqlite")
    preset = InstrumentationPreset(
        name="rf8_test", description="test", instruments=[_pianoSpec().model_copy(update={"midiMin": 60, "midiMax": 60})]
    )
    fakeMscore = tmp_path / "MuseScore4.exe"
    fakeMscore.write_bytes(b"fake")
    monkeypatch.setattr(oracle, "resolveMusescorePath", lambda p=None: fakeMscore)
    monkeypatch.setattr(oracle, "_renderProbeJobs", lambda jobs, maxP, ms, **kw: None)
    monkeypatch.setattr(oracle, "_measureAndStoreTuning", lambda *a, **kw: 0.0)

    def fakeSlice(inst, probePitches, wavPath, cqtCfg, calCfg, ffmpegPath=None, probeTuningBins=0.0):
        vec = np.ones(cqtCfg.nBins, dtype=np.float32) * 0.5
        measured = {p: (_makeDetailRec(inst.id, p, calCfg.probeDynamic, cqtCfg.nBins), vec, vec) for p in probePitches}
        return measured, None, []

    monkeypatch.setattr(oracle, "_sliceProbeWavIntoTemplates", fakeSlice)

    # R6-13: dynamics=('ppp','fff') and codecProfiles=('youtube_opus128','tiktok_aac96','repost_mp3_128') must succeed!
    codecs = ("youtube_opus128", "tiktok_aac96", "repost_mp3_128")
    counts = oracle.calibratePresetMultiDynamic(
        preset, store, dynamics=("ppp", "fff"), codecProfiles=codecs,
        cqtCfg=ccfg, calCfg=CalibrationConfig(pitchStepSemitones=1),
    )
    for c in codecs:
        assert counts[c] == 2
        loaded = store.loadCodecWeights("rf8_test", c, cqtCfg=ccfg)
        assert loaded is not None
        empW, chs = loaded
        assert chs == [c]
        # R6-12 FATAL: stored weights MUST be pure empirical np.ones (NOT wAnal!) so downstream never squares wAnal
        assert np.allclose(empW, np.ones(ccfg.nBins)), f"{c} stored non-ones weights -> causes analytical^2!"
        downstream = computeCodecCqtWeights(ccfg, c, empiricalWeights=empW)
        wAnal = computeCodecCqtWeights(ccfg, c)
        assert np.allclose(downstream, wAnal, atol=1e-6)


def test_rf8_r6_14_r6_15_r6_16_dedup_family_channel_intersect_meta_union_and_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[RF8/R6-14,R6-15,R6-16] Dedup includes family; uneven social stacks intersect cleanly; meta unions dynamics & filters NaN; OracleProbeXml exists."""
    import numpy as np
    import engine.calibration.OracleProbeXml as opx
    from engine.calibration.DeTailStore import DeTailStore
    from engine.Config import CQTConfig, CalibrationConfig
    from engine.Schema import InstrumentationPreset

    # R6-16: OracleProbeXml split & re-export
    assert oracle.buildCalibrationProbeMusicxml is opx.buildCalibrationProbeMusicxml

    # R6-14(1): Different inst.family must NOT collapse in dedup
    instA = _pianoSpec().model_copy(update={"id": "a", "family": "strings", "midiMin": 60, "midiMax": 60})
    instB = instA.model_copy(update={"id": "b", "family": "percussion"})
    jobs, _ = oracle._prepareMultiDynamicJobs(
        InstrumentationPreset(name="fam", description="t", instruments=[instA, instB]),
        ("mf",), step=1, baseKcfg=CalibrationConfig(), pitchesByInstrument=None, tmp=tmp_path,
    )
    assert len(jobs) == 2

    # R6-14(2): Social stacks with 4 channels vs 3 channels intersect cleanly instead of crashing ValueError
    ccfg = CQTConfig()
    store = DeTailStore(tmp_path / "rf8_meta.sqlite")
    s4 = np.ones((4, ccfg.nBins, 2), dtype=np.float64) * 0.5
    s3 = np.ones((3, ccfg.nBins, 1), dtype=np.float64) * 0.5
    ch4 = ["youtube_opus128", "youtube_aac128", "tiktok_aac96", "repost_mp3_128"]
    ch3 = ["youtube_opus128", "youtube_aac128", "repost_mp3_128"]
    oracle._saveCalibratedCodecWeights(store, "p_soc", ("social_lossy_mix",), [(s4, ch4), (s3, ch3)], ccfg)
    loaded = store.loadCodecWeights("p_soc", "social_lossy_mix", cqtCfg=ccfg)
    assert loaded is not None and loaded[1] == ch3

    # R6-15: Empty jobList preserves existing meta; dynamics union; NaN probe tuning filtered out
    store.saveMeta("p_soc", "syn_tuning_bins", "0.330000")
    store.saveMeta("p_soc", "calibrated_dynamics", "p,mf,f")
    retEmpty = oracle._measureAndStoreTuning([], ccfg, None, store, "p_soc", ("mf",))
    assert abs(retEmpty - 0.33) < 1e-6
    assert store.loadMeta("p_soc", "calibrated_dynamics") == "p,mf,f"

    dummyW1, dummyW2 = tmp_path / "w1.wav", tmp_path / "w2.wav"
    dummyW1.write_bytes(b"RIFF" + b"\x00" * 64)
    dummyW2.write_bytes(b"RIFF" + b"\x00" * 64)
    monkeypatch.setattr(oracle, "applyForwardCodecFile", lambda p, **kw: (np.zeros(1024, dtype=np.float32), ccfg.sampleRate))
    tuningsIter = iter([float("nan"), 0.20])
    monkeypatch.setattr(oracle, "estimateAudioTuningBins", lambda pcm, cfg: next(tuningsIter))
    val = oracle._measureAndStoreTuning([(dummyW1, dummyW1), (dummyW2, dummyW2)], ccfg, None, store, "p_soc", ("ff",))
    assert abs(val - 0.20) < 1e-6
    assert store.loadMeta("p_soc", "calibrated_dynamics") == "p,mf,f,ff"
