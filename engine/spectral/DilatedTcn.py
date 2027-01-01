"""Shared pure-NumPy zero-alloc folded-BN Dilated-TCN loader & forward engine for `E-H1..E-H9`."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
from pathlib import Path
import zipfile

import numpy as np
from safetensors import safe_open

_ACTIVE_STYLE_FILM: ContextVar[dict[str, tuple[np.ndarray, np.ndarray]] | None] = ContextVar(
    "_ACTIVE_STYLE_FILM",
    default=None,
)


@contextmanager
def styleFilmScope(filmByHead: dict[str, tuple[np.ndarray, np.ndarray]] | None) -> Iterator[None]:
    """Thread/async-safe scope applying StylePrior FiLM `(gamma, beta)` to matching Dilated-TCN heads."""
    token = _ACTIVE_STYLE_FILM.set(filmByHead)
    try:
        yield
    finally:
        _ACTIVE_STYLE_FILM.reset(token)


@dataclass(frozen=True, slots=True)
class TcnBlockWeights:
    dilation: int
    dwW0: np.ndarray
    dwW1: np.ndarray
    dwW2: np.ndarray
    dwBias: np.ndarray
    pwWeightT: np.ndarray
    pwBias: np.ndarray


def forwardTcnHidden(
    feats: np.ndarray,
    stemWeightT: np.ndarray,
    stemBias: np.ndarray,
    blocks: tuple[TcnBlockWeights, ...],
    *,
    headName: str | None = None,
    filmGamma: np.ndarray | None = None,
    filmBeta: np.ndarray | None = None,
) -> np.ndarray:
    """Run folded-BN residual Dilated-TCN backbone `[T, F] -> [T, C]` in-place float32 with optional FiLM."""
    n = int(feats.shape[0])
    zero = np.float32(0.0)
    h = feats @ stemWeightT
    h += stemBias
    np.maximum(h, zero, out=h)
    z = np.empty_like(h)
    tmp = np.empty_like(h)
    for blk in blocks:
        np.multiply(h, blk.dwW1, out=z)
        z += blk.dwBias
        d = blk.dilation
        if d < n:
            np.multiply(h[:-d], blk.dwW0, out=tmp[:-d])
            z[d:] += tmp[:-d]
            np.multiply(h[d:], blk.dwW2, out=tmp[:-d])
            z[:-d] += tmp[:-d]
        np.maximum(z, zero, out=z)
        np.matmul(z, blk.pwWeightT, out=tmp)
        tmp += blk.pwBias
        h += tmp
    if filmGamma is None and filmBeta is None and headName is not None:
        active = _ACTIVE_STYLE_FILM.get()
        if active is not None and headName in active:
            filmGamma, filmBeta = active[headName]
    if filmGamma is not None or filmBeta is not None:
        c = int(h.shape[1])
        if filmGamma is not None:
            g = np.asarray(filmGamma, dtype=np.float32)
            if g.shape != (c,) or not bool(np.all(np.isfinite(g))):
                raise ValueError(f"Invalid FiLM gamma for head '{headName}': shape={g.shape}, expected=({c},)")
            h *= g[None, :]
        if filmBeta is not None:
            b = np.asarray(filmBeta, dtype=np.float32)
            if b.shape != (c,) or not bool(np.all(np.isfinite(b))):
                raise ValueError(f"Invalid FiLM beta for head '{headName}': shape={b.shape}, expected=({c},)")
            h += b[None, :]
    return h


def readTcnArtifact(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Read raw tensors and string metadata from `.npz` or `.safetensors`; fail loud on corruption."""
    if path.suffix.lower() == ".npz":
        try:
            with np.load(str(path), allow_pickle=False) as archive:
                tensors: dict[str, np.ndarray] = {}
                meta: dict[str, str] = {}
                for k in archive.files:
                    arr = np.asarray(archive[k])
                    if k == "meta_dilations":
                        meta["dilations"] = ",".join(str(int(v)) for v in arr.reshape(-1))
                    elif k.startswith("meta_"):
                        flat = arr.reshape(-1)
                        meta[k[5:]] = (
                            ",".join(str(float(v)) for v in flat)
                            if flat.size > 1
                            else str(float(flat[0]))
                        )
                    else:
                        tensors[k] = arr
                return tensors, meta
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            raise ValueError(f"Corrupt TCN .npz artifact '{path}': {exc}") from exc
    with safe_open(str(path), framework="numpy") as reader:
        meta = dict(reader.metadata() or {})
        tensors = {k: np.asarray(reader.get_tensor(k)) for k in reader.keys()}
        return tensors, meta


def requireTcnTensor(tensors: dict[str, np.ndarray], key: str, expectedNdim: int) -> np.ndarray:
    if key not in tensors:
        raise ValueError(f"Missing TCN tensor '{key}'")
    arr = np.asarray(tensors[key], dtype=np.float32)
    if arr.ndim != expectedNdim or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Invalid TCN tensor '{key}': shape={arr.shape}, expected ndim={expectedNdim}")
    return arr


def parsePositiveMeta(meta: dict[str, str], key: str, defaultVal: str, minVal: float) -> float:
    val = float(meta.get(key, defaultVal))
    if not (math.isfinite(val) and val >= minVal):
        raise ValueError(f"Invalid TCN metadata '{key}': {val!r}")
    return val


def parseDilationsMeta(meta: dict[str, str], defaultDilations: tuple[int, ...]) -> tuple[int, ...]:
    raw = meta.get("dilations", ",".join(str(d) for d in defaultDilations))
    return tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())


def loadTcnBlocks(tensors: dict[str, np.ndarray], dilations: tuple[int, ...]) -> tuple[TcnBlockWeights, ...]:
    out: list[TcnBlockWeights] = []
    for idx, dil in enumerate(dilations):
        dwW = requireTcnTensor(tensors, f"blocks.{idx}.dw.weight", 3)[:, 0, :]
        dwB = requireTcnTensor(tensors, f"blocks.{idx}.dw.bias", 1)
        pwW = requireTcnTensor(tensors, f"blocks.{idx}.pw.weight", 3)[:, :, 0]
        pwB = requireTcnTensor(tensors, f"blocks.{idx}.pw.bias", 1)
        out.append(TcnBlockWeights(
            dilation=dil,
            dwW0=np.ascontiguousarray(dwW[:, 0]),
            dwW1=np.ascontiguousarray(dwW[:, 1]),
            dwW2=np.ascontiguousarray(dwW[:, 2]),
            dwBias=np.ascontiguousarray(dwB),
            pwWeightT=np.ascontiguousarray(pwW.T),
            pwBias=np.ascontiguousarray(pwB),
        ))
    return tuple(out)


def cacheKeyForPath(path: Path) -> tuple[str, int, int]:
    st = path.stat()
    return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
