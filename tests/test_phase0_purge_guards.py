"""Phase-0 purge anti-regression guards (`PR10`): fast pure-AST invariants (<0.2s)."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELF_PATH = Path(__file__).resolve()

_BANNED_IMPORT_MODULES = ("engine.refiner",)
_BANNED_IMPORT_SYMBOLS = frozenset({"LLMClient", "PatchApplier", "RefinerConfig"})


def _iterPythonFiles(*dirs: Path) -> list[Path]:
    out: list[Path] = []
    for d in dirs:
        if d.exists():
            out.extend(sorted(p for p in d.rglob("*.py") if p.resolve() != SELF_PATH))
    return out


def test_phase0_guard_zero_byok_refiner_artifacts() -> None:
    """Guard (a): 0 files in engine/refiner/ and 0 BYOK refiner imports in engine/ or tests/."""
    refinerDir = ROOT / "engine" / "refiner"
    assert not refinerDir.exists(), f"Purged BYOK directory still exists: {refinerDir}"

    hits: list[str] = []
    for fp in _iterPythonFiles(ROOT / "engine", ROOT / "tests"):
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        rel = fp.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == m or alias.name.startswith(f"{m}.") for m in _BANNED_IMPORT_MODULES):
                        hits.append(f"{rel}:{node.lineno}:import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == m or mod.startswith(f"{m}.") for m in _BANNED_IMPORT_MODULES):
                    hits.append(f"{rel}:{node.lineno}:from {mod} import ...")
                for alias in node.names:
                    if alias.name in _BANNED_IMPORT_SYMBOLS:
                        hits.append(f"{rel}:{node.lineno}:from {mod} import {alias.name}")
    assert not hits, f"Banned BYOK refiner imports detected: {hits}"


def test_phase0_guard_zero_sparse_veb_tree() -> None:
    """Guard (b): 0 occurrences of purged SparseVEBTree across engine/ and tests/."""
    hits: list[str] = []
    for fp in _iterPythonFiles(ROOT / "engine", ROOT / "tests"):
        txt = fp.read_text(encoding="utf-8")
        if "SparseVEBTree" in txt:
            hits.append(fp.relative_to(ROOT).as_posix())
    assert not hits, f"Purged SparseVEBTree reference detected in: {hits}"


def test_phase0_guard_every_test_file_has_test_function() -> None:
    """Guard (c): every tests/test_*.py file defines >= 1 top-level `def test_*` via AST."""
    empty: list[str] = []
    for fp in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        hasTest = any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
            for node in tree.body
        )
        if not hasTest:
            empty.append(fp.name)
    assert not empty, f"Uncollected 0-test_* files found in tests/: {empty}"
