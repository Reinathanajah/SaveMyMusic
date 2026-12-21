from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import engine.Pipeline as pipe_mod
from engine.Config import CalibrationConfig, DNAUniverseConfig, EngineConfig
from engine.ingress.CodecProfile import dynamicStorageKey
from engine.Schema import CandidateNoteGraph, NoteEvent, StructureMap


def _makeStructure(src: Path) -> StructureMap:
    return StructureMap(
        sourcePath=src,
        durationSec=4.0,
        sampleRate=44100,
        globalTempoBpm=120.0,
        globalKeyTonic="C",
        globalKeyMode="major",
        globalTimeSigNum=4,
        globalTimeSigDen=4,
        segments=[],
    )


def _makeGraph() -> CandidateNoteGraph:
    return CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=4.0,
        notes=[
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=60,
                onsetSec=0.0,
                offsetSec=1.0,
                velocity=80,
                dynamic="mf",
            )
        ],
    )


def test_fx6_1_stage1_uses_dynamic_storage_key_sets_youtube_codec_and_closes_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX6.1] runRecoveryStage1 must query/pass dynamicStorageKey(probeDynamic, youtubeCodec), populate youtubeCodec, and close store."""
    srcAudio = tmp_path / "etude_test.m4a"
    srcAudio.write_bytes(b"stub-m4a")
    outDir = tmp_path / "stage1_out"
    seen: dict[str, Any] = {"closed": False}

    class _StubDeTailStore:
        def __init__(self, dbPath: Path) -> None:
            self.dbPath = dbPath

        def countTemplates(self, presetName: str, dynamic: str) -> int:
            seen["countDynamic"] = dynamic
            return 88  # Already calibrated -> skip calibratePreset

        def close(self) -> None:
            seen["closed"] = True

    def _fakeDecodeAudio(src: Path, sampleRate: int, ffmpegPath: Path | None = None) -> tuple[np.ndarray, int]:
        return np.zeros(sampleRate * 2, dtype=np.float32), sampleRate

    def _fakeAnalyzeStructure(audio: np.ndarray, sr: int, sourcePath: Path, cfg: Any) -> StructureMap:
        return _makeStructure(sourcePath)

    def _fakeTranscribeNmf(**kwargs: Any) -> CandidateNoteGraph:
        seen["nmfDynamic"] = kwargs["dynamic"]
        return _makeGraph()

    def _fakeExport(graph: CandidateNoteGraph, preset: Any, outMusicxml: Path, outMscz: Path | None, **kwargs: Any) -> tuple[Path, Path | None]:
        outMusicxml.write_text("<score-partwise/>", encoding="utf-8")
        return outMusicxml, None

    monkeypatch.setattr(pipe_mod, "DeTailStore", _StubDeTailStore)
    monkeypatch.setattr(pipe_mod, "decodeAudio", _fakeDecodeAudio)
    monkeypatch.setattr(pipe_mod, "analyzeStructure", _fakeAnalyzeStructure)
    monkeypatch.setattr(pipe_mod, "transcribeAudioNmf", _fakeTranscribeNmf)
    monkeypatch.setattr(pipe_mod, "exportCandidateGraph", _fakeExport)

    cfg = EngineConfig(
        preset="solo_piano",
        calibration=CalibrationConfig(
            calibrationDbPath=tmp_path / "cal.sqlite",
            probeDynamic="mf",
            youtubeCodec="social_lossy_mix",
        ),
    )
    res = pipe_mod.runRecoveryStage1(
        inputAudio=srcAudio,
        outDir=outDir,
        cfg=cfg,
        exportMscz=False,
        autoCalibrate=True,
    )

    expectedKey = dynamicStorageKey("mf", "social_lossy_mix")
    assert seen["countDynamic"] == expectedKey
    assert seen["nmfDynamic"] == expectedKey
    assert res.youtubeCodec == "social_lossy_mix"
    assert seen["closed"] is True


def test_fx6_2_analyze_song_dna_fail_loud_missing_db_and_samplerate_guard(tmp_path: Path) -> None:
    """[FX6.2] runAnalyzeSongDna must fail loud when universeDbPath is missing and reject mismatched audio sampleRate."""
    missingDb = tmp_path / "does_not_exist.smmdna"
    cfgMissing = EngineConfig(
        preset="solo_piano",
        dna=DNAUniverseConfig(universeDbPath=missingDb),
    )
    with pytest.raises(FileNotFoundError):
        pipe_mod.runAnalyzeSongDna(graph=_makeGraph(), cfg=cfgMissing)
    # Must NOT have silently created an empty .smmdna file on disk!
    assert not missingDb.exists()

    # Create a non-empty placeholder file so we reach the sampleRate check.
    existingDb = tmp_path / "existing.smmdna"
    existingDb.write_bytes(b"SQLite format 3\x00" + b"\x00" * 64)
    cfgBadSr = EngineConfig(
        preset="solo_piano",
        dna=DNAUniverseConfig(universeDbPath=existingDb),
    )
    with pytest.raises(ValueError, match="sampleRate"):
        pipe_mod.runAnalyzeSongDna(
            graph=_makeGraph(),
            cfg=cfgBadSr,
            audio=np.zeros(16000, dtype=np.float32),
            sampleRate=16000,  # Mismatches cfg.cqt.sampleRate (44100)
        )


def test_fx6_3_train_prior_refuses_empty_dir_without_overwriting_existing_sqlite(tmp_path: Path) -> None:
    """[FX6.3] runTrainPrior must refuse 0-score directories and leave existing SQLite prior untouched."""
    dbPath = tmp_path / "prior.sqlite"
    with sqlite3.connect(str(dbPath)) as conn:
        conn.execute("CREATE TABLE orchestration_prior (id INTEGER PRIMARY KEY, sentinel TEXT)")
        conn.execute("INSERT INTO orchestration_prior (id, sentinel) VALUES (1, 'keep_me')")
        conn.commit()

    emptyDir = tmp_path / "empty_scores"
    emptyDir.mkdir()
    cfg = EngineConfig(
        preset="solo_piano",
        calibration=CalibrationConfig(calibrationDbPath=dbPath),
    )

    with pytest.raises(ValueError):
        pipe_mod.runTrainPrior(cfg, scoresDir=emptyDir)

    with pytest.raises(FileNotFoundError):
        pipe_mod.runTrainPrior(cfg, scoresDir=tmp_path / "no_such_dir")

    # Sentinel table must remain completely untouched.
    with sqlite3.connect(str(dbPath)) as conn:
        row = conn.execute("SELECT sentinel FROM orchestration_prior WHERE id = 1").fetchone()
    assert row == ("keep_me",)


def test_fx6_3_stage1_validates_input_before_mkdir_and_guards_empty_stem(tmp_path: Path) -> None:
    """[FX6.3] runRecoveryStage1 must validate inputAudio before creating outDir; toPascalStem('') must never be empty."""
    outDir = tmp_path / "should_not_be_created"
    cfg = EngineConfig(preset="solo_piano")

    with pytest.raises(FileNotFoundError):
        pipe_mod.runRecoveryStage1(
            inputAudio=tmp_path / "missing_input.wav",
            outDir=outDir,
            cfg=cfg,
            exportMscz=False,
            autoCalibrate=False,
        )
    assert not outDir.exists()

    # Empty or punctuation-only stems must yield a safe non-empty PascalCase stem.
    emptyStem = pipe_mod.toPascalStem("")
    punctStem = pipe_mod.toPascalStem("___---")
    assert emptyStem and not emptyStem.startswith(".")
    assert punctStem and not punctStem.startswith(".")

    # runRecoveryStage2 must fail loud on unsupported stateless=False.
    with pytest.raises(ValueError, match="stateless"):
        pipe_mod.runRecoveryStage2(
            inputAudio=tmp_path / "missing.wav",
            outDir=outDir,
            cfg=cfg,
            stateless=False,
        )


def test_rf15_r2_01_r2_03_stage1_resolves_codec_and_checks_complete_instruments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[RF15 / R2-01 & R2-03] Stage 1 resolves effective codecProfile (.wav->none, .m4a->social_lossy_mix) and triggers calibration on partial instruments."""
    wavFile = tmp_path / "clean_studio.wav"
    wavFile.write_bytes(b"stub-wav")
    m4aFile = tmp_path / "youtube_rip.m4a"
    m4aFile.write_bytes(b"stub-m4a")
    calls: list[dict[str, Any]] = []

    class _PartialStore:
        def __init__(self, dbPath: Path) -> None:
            self.dbPath = dbPath

        def countTemplates(self, presetName: str, dynamic: str) -> int:
            return 88  # Non-zero, but only piano_rh present (missing piano_lh!)

        def listInstruments(self, presetName: str, dynamic: str) -> list[str]:
            return ["piano_rh"]

        def close(self) -> None:
            pass

    def _fakeCalibrate(preset: Any, store: Any, cqtCfg: Any, calCfg: Any, **_kw: Any) -> int:
        calls.append({"calibratedCodec": calCfg.youtubeCodec})
        return 176

    def _fakeDecodeAudio(src: Path, sampleRate: int, ffmpegPath: Path | None = None) -> tuple[np.ndarray, int]:
        return np.zeros(sampleRate * 2, dtype=np.float32), sampleRate

    def _fakeAnalyzeStructure(audio: np.ndarray, sr: int, sourcePath: Path, cfg: Any) -> StructureMap:
        return _makeStructure(sourcePath)

    def _fakeTranscribeNmf(**kwargs: Any) -> CandidateNoteGraph:
        calls.append({"nmfDynamic": kwargs["dynamic"]})
        return _makeGraph()

    def _fakeExport(graph: CandidateNoteGraph, preset: Any, outMusicxml: Path, outMscz: Path | None, **kwargs: Any) -> tuple[Path, Path | None]:
        outMusicxml.write_text("<score-partwise/>", encoding="utf-8")
        return outMusicxml, None

    monkeypatch.setattr(pipe_mod, "DeTailStore", _PartialStore)
    monkeypatch.setattr(pipe_mod, "calibratePreset", _fakeCalibrate)
    monkeypatch.setattr(pipe_mod, "decodeAudio", _fakeDecodeAudio)
    monkeypatch.setattr(pipe_mod, "analyzeStructure", _fakeAnalyzeStructure)
    monkeypatch.setattr(pipe_mod, "transcribeAudioNmf", _fakeTranscribeNmf)
    monkeypatch.setattr(pipe_mod, "exportCandidateGraph", _fakeExport)

    cfg = EngineConfig(
        preset="solo_piano",
        calibration=CalibrationConfig(
            calibrationDbPath=tmp_path / "cal.sqlite",
            probeDynamic="mf",
            youtubeCodec="youtube_opus128",
        ),
    )
    resWav = pipe_mod.runRecoveryStage1(wavFile, tmp_path / "out_wav", cfg, exportMscz=False, autoCalibrate=True)
    assert resWav.youtubeCodec == "none"
    assert calls[0] == {"calibratedCodec": "none"}
    assert calls[1] == {"nmfDynamic": "mf"}

    calls.clear()
    resM4a = pipe_mod.runRecoveryStage1(m4aFile, tmp_path / "out_m4a", cfg, exportMscz=False, autoCalibrate=True)
    assert resM4a.youtubeCodec == "social_lossy_mix"
    assert calls[0] == {"calibratedCodec": "social_lossy_mix"}
    assert calls[1] == {"nmfDynamic": dynamicStorageKey("mf", "social_lossy_mix")}


def test_rf15_r2_02_r2_04_analyze_dna_unconditional_sr_and_build_universe_missing_dir(tmp_path: Path) -> None:
    """[RF15 / R2-02 & R2-04] runAnalyzeSongDna validates sampleRate>0 even when audio=None; runBuildDnaUniverse fails FileNotFoundError on missing explicit scoresDir."""
    existingDb = tmp_path / "existing.smmdna"
    existingDb.write_bytes(b"SQLite format 3\x00" + b"\x00" * 64)
    cfg = EngineConfig(
        preset="solo_piano",
        dna=DNAUniverseConfig(universeDbPath=existingDb, autoFetchExternal=False),
    )
    for badSr in (0, -44100, True):
        with pytest.raises(ValueError, match="sampleRate"):
            pipe_mod.runAnalyzeSongDna(graph=_makeGraph(), cfg=cfg, audio=None, sampleRate=badSr)  # type: ignore[arg-type]

    with pytest.raises(FileNotFoundError, match="Scores directory"):
        pipe_mod.runBuildDnaUniverse(cfg, scoresDir=tmp_path / "missing_scores_dir")
