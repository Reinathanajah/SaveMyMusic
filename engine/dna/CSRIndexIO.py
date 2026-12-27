from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import uuid

import numpy as np

CSR_CACHE_MAGIC = b"SMMCSR02"
CSR_CACHE_VERSION = 4
DIM_FULL = 48
DIM_IVF = 32
FULL_ACTIVE_MASK: int = (1 << DIM_FULL) - 1
HEADER_STRUCT = struct.Struct("<8sI64s16s32sIIII")
_ACTIVE_VARIANCE_MIN_NODES: int = 64
_ACTIVE_STD_THRESHOLD: float = 1e-4
_BASIS_SLICES: tuple[tuple[int, int], ...] = ((0, 20), (20, 32), (32, 48))


def computeActiveMaskInt(rawVec48: np.ndarray) -> int:
    if rawVec48.shape[0] < _ACTIVE_VARIANCE_MIN_NODES:
        return FULL_ACTIVE_MASK
    stds = np.std(rawVec48.astype(np.float64, copy=False), axis=0)
    mask = stds > _ACTIVE_STD_THRESHOLD
    for start, end in _BASIS_SLICES:
        if not bool(np.any(mask[start:end])):
            mask[start:end] = True
    out = 0
    for j in range(DIM_FULL):
        if bool(mask[j]):
            out |= 1 << j
    return out


def weightsFromActiveMask(
    activeMaskInt: int,
    baseWeights48: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    bitMask = np.array([(activeMaskInt >> j) & 1 for j in range(DIM_FULL)], dtype=bool)
    for start, end in _BASIS_SLICES:
        if not bool(np.any(bitMask[start:end])):
            bitMask[start:end] = True
    activeW = np.where(bitMask, baseWeights48, np.float32(0.0)).astype(np.float32)
    sqrtW = np.sqrt(activeW).astype(np.float32)
    wSums = (
        max(1e-12, float(np.sum(baseWeights48[0:20]))),
        max(1e-12, float(np.sum(baseWeights48[20:32]))),
        max(1e-12, float(np.sum(baseWeights48[32:48]))),
    )
    return activeW, sqrtW, wSums

_ARRAY_SPECS: tuple[tuple[str, np.dtype, int], ...] = (
    ("uX", np.dtype(np.float16), DIM_FULL),
    ("nodeIds", np.dtype(np.int32), 1),
    ("styleIdx", np.dtype(np.uint16), 1),
    ("mortonU24", np.dtype(np.uint32), 1),
    ("bitstringU64", np.dtype(np.uint64), 1),
    ("instFamily", np.dtype(np.uint8), 1),
    ("measureNumber", np.dtype(np.uint16), 1),
    ("noteCount", np.dtype(np.uint16), 1),
    ("normSqB1", np.dtype(np.float32), 1),
    ("normSqB2", np.dtype(np.float32), 1),
    ("normSqB3", np.dtype(np.float32), 1),
)


def resolveCsrCacheDir() -> Path:
    """Resolve persistent CSR-IVF binary cache directory on D:\\ when available."""
    envDir = os.environ.get("SMM_CSR_CACHE_DIR")
    if envDir:
        out = Path(envDir)
    elif Path("D:/").exists():
        out = Path("D:/SaveMyMusicCache/dna_csr")
    else:
        out = Path(tempfile.gettempdir()) / "savemymusic_dna_csr"
    out.mkdir(parents=True, exist_ok=True)
    return out


def csrCachePathForDigest(digest: str) -> Path:
    clean = "".join(ch for ch in digest.lower() if ch in "0123456789abcdef")[:32] or "empty"
    return resolveCsrCacheDir() / f"{clean}_v{CSR_CACHE_VERSION}.smmcsr"


def _sliceBuffer(raw: bytes, pos: int, dtype: np.dtype, shape: tuple[int, ...]) -> tuple[np.ndarray, int] | None:
    count = int(np.prod(shape))
    nBytes = count * dtype.itemsize
    if pos + nBytes > len(raw):
        return None
    arr = np.frombuffer(raw, dtype=dtype, count=count, offset=pos).reshape(shape).copy()
    return arr, pos + nBytes


def _parseCsrMetaJson(metaBytes: bytes, nStyles: int) -> tuple[tuple[str, ...], tuple[str, ...], int] | None:
    try:
        meta = json.loads(metaBytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict):
        return None
    styles = meta.get("styles")
    eras = meta.get("eras")
    if not isinstance(styles, list) or not isinstance(eras, list) or len(styles) != nStyles or len(eras) != nStyles:
        return None
    if not all(isinstance(s, str) for s in styles) or not all(isinstance(e, str) for e in eras):
        return None
    rawMask = meta.get("activeMask", FULL_ACTIVE_MASK)
    if isinstance(rawMask, bool) or not isinstance(rawMask, int) or not (1 <= rawMask <= FULL_ACTIVE_MASK):
        return None
    return tuple(styles), tuple(eras), int(rawMask)


def _unpackCsrArrays(
    raw: bytes,
    pos: int,
    nNodes: int,
    nStyles: int,
    kc: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray] | None:
    loaded: dict[str, np.ndarray] = {}
    for name, dtype, width in _ARRAY_SPECS:
        sliced = _sliceBuffer(raw, pos, dtype, (nNodes, width) if width > 1 else (nNodes,))
        if sliced is None:
            return None
        loaded[name], pos = sliced
    cSlice = _sliceBuffer(raw, pos, np.dtype(np.float32), (kc, DIM_IVF))
    if cSlice is None:
        return None
    centroids, pos = cSlice
    iSlice = _sliceBuffer(raw, pos, np.dtype(np.int32), (kc + 1,))
    if iSlice is None:
        return None
    indptr, pos = iSlice
    if pos != len(raw) or indptr.size == 0 or int(indptr[0]) != 0 or int(indptr[-1]) != nNodes or bool(np.any(np.diff(indptr) < 0)):
        return None
    if nNodes > 0 and (nStyles == 0 or int(np.max(loaded["styleIdx"])) >= nStyles):
        return None
    return loaded, centroids, indptr


def writeCsrBinaryPayload(
    cachePath: Path,
    digest: str,
    weightHashBytes: bytes,
    styleNames: tuple[str, ...],
    eraNames: tuple[str, ...],
    activeMaskInt: int,
    arrays: tuple[np.ndarray, ...],
    nNodes: int,
    kc: int,
) -> None:
    """Write checksummed binary CSR-IVF cache atomically via sibling temp file."""
    if len(styleNames) != len(eraNames):
        raise ValueError("Cannot save CSRHotIndex with mismatched styleNames/eraNames lengths")
    cachePath.parent.mkdir(parents=True, exist_ok=True)
    metaObj = {
        "styles": list(styleNames),
        "eras": list(eraNames),
        "activeMask": int(activeMaskInt),
    }
    metaBytes = json.dumps(metaObj, separators=(",", ":")).encode("utf-8")
    hasher = hashlib.sha256(metaBytes)
    chunks = [np.ascontiguousarray(arr).tobytes() for arr in arrays]
    for ch in chunks:
        hasher.update(ch)
    digestBytes = digest.encode("ascii", errors="ignore")[:64].ljust(64, b"\x00")
    header = HEADER_STRUCT.pack(
        CSR_CACHE_MAGIC,
        CSR_CACHE_VERSION,
        digestBytes,
        weightHashBytes,
        hasher.digest(),
        nNodes,
        len(styleNames),
        kc,
        len(metaBytes),
    )
    tmpPath = cachePath.with_name(f".{cachePath.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    with tmpPath.open("wb") as fh:
        fh.write(header)
        fh.write(metaBytes)
        for ch in chunks:
            fh.write(ch)
    tmpPath.replace(cachePath)


def readCsrBinaryPayload(
    cachePath: Path,
    expectedDigest: str,
    expectedWeightHashBytes: bytes,
    expectedTotalNodes: int,
) -> tuple[str, tuple[str, ...], tuple[str, ...], int, dict[str, np.ndarray], np.ndarray, np.ndarray] | None:
    """Read and verify checksummed CSR-IVF cache; return None on corruption or mismatch."""
    if not cachePath.exists():
        return None
    try:
        raw = cachePath.read_bytes()
    except OSError:
        return None
    if len(raw) < HEADER_STRUCT.size:
        return None
    magic, ver, digBytes, wHash, payloadSha, nNodes, nStyles, kc, metaLen = HEADER_STRUCT.unpack_from(raw, 0)
    digest = digBytes.rstrip(b"\x00").decode("ascii", errors="ignore")
    expectedHeader = (CSR_CACHE_MAGIC, CSR_CACHE_VERSION, expectedDigest, expectedWeightHashBytes, expectedTotalNodes)
    if (magic, ver, digest, wHash, nNodes) != expectedHeader:
        return None
    pos = HEADER_STRUCT.size
    if pos + metaLen > len(raw) or hashlib.sha256(raw[pos:]).digest() != payloadSha:
        return None
    parsedMeta = _parseCsrMetaJson(raw[pos : pos + metaLen], nStyles)
    if parsedMeta is None:
        return None
    unpacked = _unpackCsrArrays(raw, pos + metaLen, nNodes, nStyles, kc)
    if unpacked is None:
        return None
    loaded, centroids, indptr = unpacked
    styleNames, eraNames, activeMaskInt = parsedMeta
    return digest, styleNames, eraNames, activeMaskInt, loaded, centroids, indptr
