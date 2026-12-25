from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

import engine.CLI as cli_mod
from engine.Schema import CandidateNoteGraph, NoteEvent


def _makeDummyGraph(durationSec: float = 16.0) -> CandidateNoteGraph:
    return CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=durationSec,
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


def test_fx5_1_codec_sync_and_clean_config_construction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """[FX5.1] recover & build-dna-universe must sync calibration.youtubeCodec == dna.codecProfile and build configs cleanly."""
    # Public buildParser must exist alongside backward-compatible _buildParser, with zero --byok* flags.
    assert hasattr(cli_mod, "buildParser")
    parser = cli_mod.buildParser()
    helpText = parser.format_help()
    assert "--byok" not in helpText

    capturedRecover: dict[str, object] = {}

    def _fakeStage2(**kwargs: object) -> SimpleNamespace:
        capturedRecover["cfg"] = kwargs["cfg"]
        return SimpleNamespace(model_dump_json=lambda indent=2: json.dumps({"ok": True}))

    monkeypatch.setattr(cli_mod, "runRecoveryStage2", _fakeStage2)
    rc = cli_mod.main(
        [
            "recover",
            str(tmp_path / "in.wav"),
            "-o",
            str(tmp_path / "out"),
            "--youtube-codec",
            "social_lossy_mix",
        ]
    )
    assert rc == 0
    cfgRec = capturedRecover["cfg"]
    assert cfgRec.calibration.youtubeCodec == "social_lossy_mix"
    assert cfgRec.dna.codecProfile == "social_lossy_mix"

    # build-dna-universe must also sync both sides and fail loud on invalid numeric flags (no silent max() clamp).
    capturedDna: dict[str, object] = {}

    def _fakeBuildDna(cfg: object, scoresDir: Path) -> tuple[SimpleNamespace, dict[str, int]]:
        capturedDna["cfg"] = cfg
        return SimpleNamespace(model_dump=lambda: {"pieces": 1}), {"bars": 8}

    monkeypatch.setattr(cli_mod, "runBuildDnaUniverse", _fakeBuildDna)
    rcDna = cli_mod.main(
        [
            "build-dna-universe",
            "--youtube-codec",
            "none",
            "--pieces-per-style",
            "2",
            "--bars-per-piece",
            "8",
        ]
    )
    assert rcDna == 0
    cfgDna = capturedDna["cfg"]
    assert cfgDna.calibration.youtubeCodec == "none"
    assert cfgDna.dna.codecProfile == "none"

    with pytest.raises(ValidationError):
        cli_mod.main(["build-dna-universe", "--pieces-per-style", "0"])

    _ = capsys.readouterr()


def test_fx5_2_analyze_dna_mxl_unlimited_max_bars_and_audio_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """[FX5.2] analyze-dna must support .mxl, default --max-bars=0 (unlimited, not 128), and trim audio when truncated."""
    seenCalls: list[dict[str, object]] = []

    def _fakeParseXml(scorePath: Path, presetObj: object, maxBars: int = 32) -> CandidateNoteGraph:
        seenCalls.append({"path": scorePath, "maxBars": maxBars})
        return _makeDummyGraph(durationSec=10.0)

    def _fakeDecodeAudio(audioPath: Path, sampleRate: int, ffmpegPath: Path | None = None) -> tuple[np.ndarray, int]:
        # Return 30 seconds of audio at sampleRate=44100 (longer than truncated 10s score).
        return np.zeros(sampleRate * 30, dtype=np.float32), sampleRate

    def _fakeAnalyze(**kwargs: object) -> SimpleNamespace:
        seenCalls.append({"audioLen": None if kwargs["audio"] is None else len(kwargs["audio"]), "sr": kwargs["sampleRate"]})
        return SimpleNamespace(model_dump_json=lambda indent=2: json.dumps({"piece": kwargs["pieceId"]}))

    monkeypatch.setattr(cli_mod, "parseExternalMusicxmlToGraph", _fakeParseXml)
    monkeypatch.setattr(cli_mod, "decodeAudio", _fakeDecodeAudio)
    monkeypatch.setattr(cli_mod, "runAnalyzeSongDna", _fakeAnalyze)

    mxlScore = tmp_path / "chopin_ballade.mxl"
    mxlScore.write_bytes(b"stub-mxl")
    audioFile = tmp_path / "live.wav"
    audioFile.write_bytes(b"stub-wav")

    # 1. Default --max-bars (0 = unlimited) must accept .mxl and NOT pass hardcoded 128.
    rc1 = cli_mod.main(["analyze-dna", str(mxlScore), "--preset", "solo_piano"])
    assert rc1 == 0
    assert seenCalls[0]["maxBars"] != 128
    assert int(seenCalls[0]["maxBars"]) > 128
    out1 = json.loads(capsys.readouterr().out)
    assert out1["piece"] == "chopin_ballade"

    # 2. Explicit --max-bars 8 with --audio must trim decoded PCM to graph.durationSec (10s) to avoid desync.
    seenCalls.clear()
    rc2 = cli_mod.main(
        [
            "analyze-dna",
            str(mxlScore),
            "--audio",
            str(audioFile),
            "--preset",
            "solo_piano",
            "--max-bars",
            "8",
        ]
    )
    assert rc2 == 0
    assert seenCalls[0]["maxBars"] == 8
    assert seenCalls[1]["audioLen"] == 44100 * 10
    _ = capsys.readouterr()


def test_fx5_3_verify_rejects_none_directory_and_missing_binaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """[FX5.3] verify must return rc != 0 and never report status='ok' if a binary is None, missing, or a directory."""
    fakeDir = tmp_path / "dir_not_file"
    fakeDir.mkdir()
    fakeFile = tmp_path / "tool.exe"
    fakeFile.write_bytes(b"stub")

    # Case 1: resolver returns None
    monkeypatch.setattr(cli_mod, "resolveMusescorePath", lambda explicit=None: None)
    monkeypatch.setattr(cli_mod, "resolveFfmpegPath", lambda explicit=None: fakeFile)
    rcNone = cli_mod.main(["verify"])
    payloadNone = json.loads(capsys.readouterr().out)
    assert rcNone != 0
    assert payloadNone["status"] != "ok"

    # Case 2: resolver returns a directory
    monkeypatch.setattr(cli_mod, "resolveMusescorePath", lambda explicit=None: fakeDir)
    monkeypatch.setattr(cli_mod, "resolveFfmpegPath", lambda explicit=None: fakeFile)
    rcDir = cli_mod.main(["verify"])
    payloadDir = json.loads(capsys.readouterr().out)
    assert rcDir != 0
    assert payloadDir["status"] != "ok"

    # Case 3: resolver raises FileNotFoundError
    def _raiseMissing(explicit: object = None) -> Path:
        raise FileNotFoundError("missing binary")

    monkeypatch.setattr(cli_mod, "resolveMusescorePath", _raiseMissing)
    monkeypatch.setattr(cli_mod, "resolveFfmpegPath", lambda explicit=None: fakeFile)
    rcMiss = cli_mod.main(["verify"])
    payloadMiss = json.loads(capsys.readouterr().out)
    assert rcMiss != 0
    assert payloadMiss["status"] != "ok"

    # Case 4: both resolve to real files -> status='ok', rc=0
    monkeypatch.setattr(cli_mod, "resolveMusescorePath", lambda explicit=None: fakeFile)
    monkeypatch.setattr(cli_mod, "resolveFfmpegPath", lambda explicit=None: fakeFile)
    rcOk = cli_mod.main(["verify"])
    payloadOk = json.loads(capsys.readouterr().out)
    assert rcOk == 0
    assert payloadOk["status"] == "ok"


def test_fx5_3_stage1_only_warns_to_stderr_and_stdout_stays_pure_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """[FX5.3] --stage1-only with Stage 2/3 flags warns on stderr; stray prints from runners route to stderr leaving stdout pure JSON."""

    def _noisyStage1(**kwargs: object) -> SimpleNamespace:
        print("NOISY ENGINE LOG THAT MUST NOT POLLUTE STDOUT")
        return SimpleNamespace(model_dump_json=lambda indent=2: json.dumps({"stage": 1, "clean": True}))

    monkeypatch.setattr(cli_mod, "runRecoveryStage1", _noisyStage1)
    rc = cli_mod.main(
        [
            "recover",
            str(tmp_path / "audio.wav"),
            "--stage1-only",
            "--max-loop-iters",
            "5",
            "--no-urtext",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    # stdout must be 100% pure JSON.
    parsed = json.loads(captured.out)
    assert parsed == {"stage": 1, "clean": True}
    # stderr must carry both the --stage1-only ignored-flags warning AND redirected engine logs.
    assert "--max-loop-iters" in captured.err
    assert "--no-urtext" in captured.err
    assert "NOISY ENGINE LOG" in captured.err


def test_fx5_3_help_exits_zero_and_main_complexity_under_limit() -> None:
    """[FX5.3] --help must raise SystemExit(0) and main() McCabe CC must be <= 12."""
    with pytest.raises(SystemExit) as exc:
        cli_mod.main(["--help"])
    assert exc.value.code == 0

    src = Path(cli_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    mainNodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main"]
    assert len(mainNodes) == 1
    mainCc = 1 + sum(
        isinstance(c, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.Assert, ast.IfExp))
        or (isinstance(c, ast.BoolOp) and len(c.values) - 1 > 0)
        for c in ast.walk(mainNodes[0])
    )
    assert mainCc <= 12, f"main() McCabe CC too high: {mainCc} > 12"


def test_rf3_r1_16_lazy_import_no_heavy_modules_on_cli_import() -> None:
    """[RF3/R1-16] Importing engine.CLI & building parser must NOT pull Pipeline/dna/FFmpegLoader/torch/librosa/httpx."""
    probe = (
        "import sys, json, engine.CLI; "
        "engine.CLI.buildParser(); "
        "heavy = ['engine.Pipeline', 'engine.dna', 'engine.ingress.FFmpegLoader', 'torch', 'librosa', 'httpx']; "
        "print(json.dumps([m for m in heavy if m in sys.modules]))"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    loadedHeavy = json.loads(proc.stdout.strip())
    assert loadedHeavy == [], f"Heavy modules eagerly imported by engine.CLI: {loadedHeavy}"


def test_rf3_r1_17_allow_abbrev_false_and_6_codec_choices() -> None:
    """[RF3/R1-17] Subparsers reject abbreviated flags (--no-urt, --max-loop) & accept all 6 SSOT codec profiles."""
    parser = cli_mod.buildParser()
    for badArgv in (
        ["recover", "a.wav", "--stage1-only", "--no-urt"],
        ["recover", "a.wav", "--stage1-only", "--max-loop=5"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(badArgv)
        assert exc.value.code == 2

    expectedCodecs = ("none", "youtube_opus128", "youtube_aac128", "tiktok_aac96", "repost_mp3_128", "social_lossy_mix")
    for codec in expectedCodecs:
        assert parser.parse_args(["recover", "a.wav", "--youtube-codec", codec]).youtube_codec == codec
        assert parser.parse_args(["calibrate", "--youtube-codec", codec]).youtube_codec == codec
        assert parser.parse_args(["build-dna-universe", "--youtube-codec", codec]).youtube_codec == codec
        assert parser.parse_args(["analyze-dna", "a.mxl", "--youtube-codec", codec]).youtube_codec == codec


def test_rf3_r1_18_analyze_dna_is_file_and_non_negative_max_bars(tmp_path: Path) -> None:
    """[RF3/R1-18] analyze-dna checks score_path/audio is_file() and rejects negative --max-bars with argparse rc=2."""
    with pytest.raises(SystemExit) as exc:
        cli_mod.main(["analyze-dna", str(tmp_path / "score.mxl"), "--max-bars", "-1"])
    assert exc.value.code == 2

    with pytest.raises(FileNotFoundError, match="Score file"):
        cli_mod.main(["analyze-dna", str(tmp_path / "does_not_exist.mxl")])

    realScore = tmp_path / "exists.mxl"
    realScore.write_bytes(b"stub")
    with pytest.raises(FileNotFoundError, match="Audio file"):
        cli_mod.main(["analyze-dna", str(realScore), "--audio", str(tmp_path / "missing.wav")])


def test_rf3_r1_19_verify_catches_oserror_and_permission_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """[RF3/R1-19] verify catches PermissionError/OSError and emits clean JSON status='error' with rc=1."""
    fakeFile = tmp_path / "ffmpeg.exe"
    fakeFile.write_bytes(b"stub")

    def _raisePerm(explicit: object = None) -> Path:
        raise PermissionError("access denied")

    monkeypatch.setattr(cli_mod, "resolveMusescorePath", _raisePerm)
    monkeypatch.setattr(cli_mod, "resolveFfmpegPath", lambda explicit=None: fakeFile)
    rc = cli_mod.main(["verify"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["status"] == "error"
    assert any("access denied" in err for err in payload["errors"])


def test_b5_02_cli_yourmt3_adapter_and_config_wiring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """[B5-02] EngineConfig.yourmt3AdapterPath & CLI --yourmt3-adapter wire cleanly and NeuralOrchestra fails loud."""
    from engine.Config import EngineConfig
    from engine.spectral.NeuralOrchestra import transcribeOrchestraRawYourmt3

    adapterFile = tmp_path / "yourmt3_lora.pt"
    adapterFile.write_bytes(b"mock-yourmt3-adapter")
    assert EngineConfig().yourmt3AdapterPath is None
    assert EngineConfig(yourmt3AdapterPath=adapterFile).yourmt3AdapterPath == adapterFile

    captured: dict[str, object] = {}

    def _fakeStage2(**kwargs: object) -> SimpleNamespace:
        captured["cfg"] = kwargs["cfg"]
        return SimpleNamespace(model_dump_json=lambda indent=2: json.dumps({"ok": True}))

    monkeypatch.setattr(cli_mod, "runRecoveryStage2", _fakeStage2)
    rc = cli_mod.main(
        [
            "recover",
            str(tmp_path / "in.wav"),
            "-o",
            str(tmp_path / "out"),
            "--yourmt3-adapter",
            str(adapterFile),
        ]
    )
    assert rc == 0
    assert captured["cfg"].yourmt3AdapterPath == adapterFile
    _ = capsys.readouterr()

    missingAdapter = tmp_path / "nonexistent_yourmt3_lora.pt"
    with pytest.raises(FileNotFoundError):
        transcribeOrchestraRawYourmt3(
            audio=np.sin(np.linspace(0, 100, 44100)).astype(np.float32),
            sampleRate=44100,
            adapterPath=missingAdapter,
        )


def test_urtext_and_red_notes_deactivated_in_cli_and_export_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Recovered-only contract: ExportConfig defaults and CLI recover always keep Urtext & Red-Note OFF."""
    from engine.Config import ExportConfig

    defaultExp = ExportConfig()
    assert defaultExp.enableDualUrtextOutput is False
    assert defaultExp.enableRedNoteImputation is False
    assert defaultExp.redNotePlayback == "off"

    captured: dict[str, object] = {}

    def _fakeStage2(**kwargs: object) -> SimpleNamespace:
        captured["cfg"] = kwargs["cfg"]
        return SimpleNamespace(model_dump_json=lambda indent=2: json.dumps({"ok": True}))

    monkeypatch.setattr(cli_mod, "runRecoveryStage2", _fakeStage2)
    rc = cli_mod.main(["recover", str(tmp_path / "in.wav"), "--red-note-playback", "on"])
    assert rc == 0
    exp = captured["cfg"].export
    assert exp.enableDualUrtextOutput is False
    assert exp.enableRedNoteImputation is False
    assert exp.redNotePlayback == "off"
    _ = capsys.readouterr()
