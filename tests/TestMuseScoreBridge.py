"""Unit tests for `engine.export.MuseScoreBridge` (zero live MS4 calls)."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

import engine.export.MuseScoreBridge as bridge


def test_stale_dst_deleted_and_fail_loud_rc_wav44_corrupt_mscz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delete stale dst before MS4 run; fail loud on rc!=0, WAV<=44B, or corrupt .mscz."""
    srcXml = tmp_path / "probe.musicxml"
    srcXml.write_text("<score-partwise/>", encoding="utf-8")
    fakeMscore = tmp_path / "MuseScore4.exe"
    fakeMscore.write_bytes(b"fake")
    monkeypatch.setattr(bridge, "resolveMusescorePath", lambda p=None: fakeMscore)

    class _Proc:
        def __init__(self, rc: int, stderr: str = "boom") -> None:
            self.returncode = rc
            self.stderr = stderr
            self.stdout = ""

    staleWav = tmp_path / "out.wav"
    staleWav.write_bytes(b"RIFF" + b"\x01" * 200)
    existedDuringRun: list[bool] = []

    def failNoWrite(cmd, **kwargs):
        existedDuringRun.append(staleWav.exists())
        return _Proc(1, "ms4 segfault")

    monkeypatch.setattr(bridge.subprocess, "run", failNoWrite)
    with pytest.raises(RuntimeError, match="rc=1"):
        bridge.runMusescoreBatch([(srcXml, staleWav)])
    assert existedDuringRun == [False]

    def writeTruncatedWav(cmd, **kwargs):
        staleWav.write_bytes(b"RIFF" + b"\x00" * 40)
        return _Proc(0, "")

    monkeypatch.setattr(bridge.subprocess, "run", writeTruncatedWav)
    with pytest.raises(RuntimeError, match="WAV"):
        bridge.runMusescoreBatch([(srcXml, staleWav)])

    dstMscz = tmp_path / "score.mscz"
    with zipfile.ZipFile(dstMscz, "w") as zf:
        zf.writestr("old.mscx", "<museScore/>")
    msczExistedDuringRun: list[bool] = []

    def failMscz(cmd, **kwargs):
        msczExistedDuringRun.append(dstMscz.exists())
        return _Proc(2, "convert crash")

    monkeypatch.setattr(bridge.subprocess, "run", failMscz)
    with pytest.raises(RuntimeError, match="rc=2"):
        bridge.convertMusicxmlToMscz(srcXml, dstMscz)
    assert msczExistedDuringRun == [False]

    def writeCorruptZip(cmd, **kwargs):
        dstMscz.write_bytes(b"not-a-zip-at-all")
        return _Proc(0, "")

    monkeypatch.setattr(bridge.subprocess, "run", writeCorruptZip)
    with pytest.raises(RuntimeError, match="mscz"):
        bridge.convertMusicxmlToMscz(srcXml, dstMscz)

    def writeZipWithoutMscx(cmd, **kwargs):
        with zipfile.ZipFile(dstMscz, "w") as zf:
            zf.writestr("META-INF/container.xml", "<container/>")
        return _Proc(0, "")

    monkeypatch.setattr(bridge.subprocess, "run", writeZipWithoutMscx)
    with pytest.raises(RuntimeError, match="mscx"):
        bridge.convertMusicxmlToMscz(srcXml, dstMscz)

    seenCmd: list[str] = []

    def writeValidMscz(cmd, **kwargs):
        seenCmd.extend(cmd)
        with zipfile.ZipFile(dstMscz, "w") as zf:
            zf.writestr("score.mscx", "<museScore/>")
        return _Proc(0, "")

    monkeypatch.setattr(bridge.subprocess, "run", writeValidMscz)
    outPath = bridge.convertMusicxmlToMscz(srcXml, dstMscz, timeoutSec=90)
    assert outPath == dstMscz.resolve()
    assert seenCmd[1] == "-f" and seenCmd[2] == "-o"
    assert seenCmd[3] == str(dstMscz.resolve()) and seenCmd[4] == str(srcXml.resolve())


def test_batch_non_destructive_timeout_nan_and_dir_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """runMusescoreBatch validates all src before unlinking dst0; timeoutSec=NaN rejected; dir dst caught."""
    fakeMscore = tmp_path / "MuseScore4.exe"
    fakeMscore.write_bytes(b"fake")
    monkeypatch.setattr(bridge, "resolveMusescorePath", lambda p=None: fakeMscore)

    src0 = tmp_path / "ok.musicxml"
    src0.write_text("<score-partwise/>", encoding="utf-8")
    dst0 = tmp_path / "keep_me.wav"
    dst0.write_bytes(b"RIFF" + b"\x01" * 100)

    with pytest.raises(FileNotFoundError):
        bridge.runMusescoreBatch([(src0, dst0), (tmp_path / "missing.musicxml", tmp_path / "out1.wav")])
    assert dst0.is_file()

    for badTimeout in (float("nan"), float("inf"), 0, -5):
        with pytest.raises(ValueError, match="timeoutSec"):
            bridge.runMusescoreBatch([(src0, dst0)], timeoutSec=badTimeout)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="timeoutSec"):
            bridge.convertMusicxmlToMscz(src0, tmp_path / "x.mscz", timeoutSec=badTimeout)  # type: ignore[arg-type]

    fakeWavDir = tmp_path / "fake.wav"
    fakeWavDir.mkdir()
    err = bridge._validateRenderedOutput(fakeWavDir)
    assert err is not None and "missing" in err
