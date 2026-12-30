"""Contract tests for lean `engine.CLI` (`recover`, `calibrate`, `train-prior`, `verify`)."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import engine.CLI as cli_mod


def test_cli_recover_codec_and_adapter_wiring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    parser = cli_mod.buildParser()
    assert "--byok" not in parser.format_help()

    adapterFile = tmp_path / "yourmt3_lora.pt"
    adapterFile.write_bytes(b"mock-adapter")
    captured: dict[str, object] = {}

    def _fakeStage2(**kwargs: object) -> SimpleNamespace:
        print("NOISY ENGINE LOG")
        captured["cfg"] = kwargs["cfg"]
        return SimpleNamespace(model_dump_json=lambda indent=2: json.dumps({"ok": True}))

    monkeypatch.setattr(cli_mod, "runRecoveryStage2", _fakeStage2)
    rc = cli_mod.main([
        "recover", str(tmp_path / "in.wav"), "-o", str(tmp_path / "out"),
        "--youtube-codec", "social_lossy_mix", "--yourmt3-adapter", str(adapterFile),
    ])
    cap = capsys.readouterr()
    assert rc == 0 and json.loads(cap.out) == {"ok": True}
    assert "NOISY ENGINE LOG" in cap.err
    assert captured["cfg"].calibration.youtubeCodec == "social_lossy_mix"
    assert captured["cfg"].yourmt3AdapterPath == adapterFile


def test_cli_verify_and_error_handling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    fakeDir = tmp_path / "dir_not_file"
    fakeDir.mkdir()
    fakeFile = tmp_path / "tool.exe"
    fakeFile.write_bytes(b"stub")

    monkeypatch.setattr(cli_mod, "resolveMusescorePath", lambda explicit=None: fakeDir)
    monkeypatch.setattr(cli_mod, "resolveFfmpegPath", lambda explicit=None: fakeFile)
    rcDir = cli_mod.main(["verify"])
    assert rcDir != 0 and json.loads(capsys.readouterr().out)["status"] != "ok"

    def _raisePerm(explicit: object = None) -> Path:
        raise PermissionError("access denied")

    monkeypatch.setattr(cli_mod, "resolveMusescorePath", _raisePerm)
    rcPerm = cli_mod.main(["verify"])
    payloadPerm = json.loads(capsys.readouterr().out)
    assert rcPerm == 1 and payloadPerm["status"] == "error" and any("access denied" in e for e in payloadPerm["errors"])

    monkeypatch.setattr(cli_mod, "resolveMusescorePath", lambda explicit=None: fakeFile)
    rcOk = cli_mod.main(["verify"])
    assert rcOk == 0 and json.loads(capsys.readouterr().out)["status"] == "ok"


def test_cli_help_lazy_import_codecs_and_complexity() -> None:
    with pytest.raises(SystemExit) as exc:
        cli_mod.main(["--help"])
    assert exc.value.code == 0

    src = Path(cli_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    mainNode = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    mainCc = 1 + sum(
        isinstance(c, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.Assert, ast.IfExp))
        or (isinstance(c, ast.BoolOp) and len(c.values) - 1 > 0)
        for c in ast.walk(mainNode)
    )
    assert mainCc <= 12

    probe = (
        "import sys, json, engine.CLI; engine.CLI.buildParser(); "
        "heavy = ['engine.Pipeline', 'engine.dna', 'engine.ingress.FFmpegLoader', 'torch', 'librosa']; "
        "print(json.dumps([m for m in heavy if m in sys.modules]))"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout.strip()) == []

    parser = cli_mod.buildParser()
    for codec in ("none", "youtube_opus128", "youtube_aac128", "tiktok_aac96", "repost_mp3_128", "social_lossy_mix"):
        assert parser.parse_args(["recover", "a.wav", "--youtube-codec", codec]).youtube_codec == codec


@pytest.mark.live_ms4
@pytest.mark.live_ffmpeg
def test_cli_verify_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify CLI --help and live binary check `savemymusic verify`."""
    with pytest.raises(SystemExit) as helpExit:
        cli_mod.main(["--help"])
    assert helpExit.value.code == 0
    helpOut = capsys.readouterr().out
    assert "usage:" in helpOut.lower() and "verify" in helpOut

    rc = cli_mod.main(["verify"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert Path(payload["musescore4"]).exists()
    assert Path(payload["ffmpeg"]).exists()
