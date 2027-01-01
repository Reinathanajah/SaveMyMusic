"""Zero-compile symbolic style prior: windowed phrase mixture, OOD neutral guard, E-H6/E-H7/E-H4 priors, and FiLM."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from engine.Config import DATA_DIR
from engine.Schema import NoteEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat

DEFAULT_STYLE_PRIOR_PATH: Path = DATA_DIR / "models" / "style_prior" / "style_prior_v1.safetensors"
STYLE_SCHEMA_VERSION: int = 1
STYLE_FEATURE_VERSION: int = 1
STYLE_FEATURE_DIM: int = 16
STYLE_TPC_OFFSET: int = 17
STYLE_TPC_SIZE: int = 35
STYLE_METERS: tuple[tuple[int, int], ...] = (
    (4, 4), (3, 4), (6, 8), (2, 4), (2, 2), (12, 8), (9, 8), (3, 8), (5, 4), (6, 4),
)
FILM_HEAD_DIMS: dict[str, int] = {
    "hand": 64,
    "grid": 48,
    "key": 64,
    "ornament": 52,
    "voice": 52,
    "articulation": 56,
    "dynamics": 48,
}
_DIATONIC_PCS: frozenset[int] = frozenset({0, 2, 4, 5, 7, 9, 11})
_LOG12: float = math.log(12.0)


@dataclass(frozen=True, slots=True)
class StylePriorBundle:
    prototypes: tuple[str, ...]
    protoMu: np.ndarray
    protoVar: np.ndarray
    protoPrior: np.ndarray
    globalMu: np.ndarray
    globalVar: np.ndarray
    oodThreshold: float
    tpcProb: np.ndarray
    tpcNull: np.ndarray
    meterProb: np.ndarray
    meterNull: np.ndarray
    cadenzaProb: np.ndarray
    cadenzaNull: float
    filmGamma: dict[str, np.ndarray]
    filmBeta: dict[str, np.ndarray]
    tensorsSha256: str


@dataclass(frozen=True, slots=True)
class StyleContext:
    oodWeight: float
    prototypeWeights: dict[str, float]
    spellingTpcBiasByBar: dict[int, dict[int, float]]
    meterLogPriors: dict[tuple[int, int], float]
    cadenzaBias: float
    filmByHead: dict[str, tuple[np.ndarray, np.ndarray]]


_BUNDLE_CACHE: dict[tuple[str, int, int, int, int], StylePriorBundle] = {}


def manifestPathForBundle(bundlePath: Path) -> Path:
    return bundlePath.with_suffix(".manifest.json")


def _fileSha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().lower()


def _requireTensor(tensors: dict[str, np.ndarray], key: str, expectedShape: tuple[int, ...]) -> np.ndarray:
    if key not in tensors:
        raise ValueError(f"StylePrior bundle missing tensor '{key}'")
    arr = np.asarray(tensors[key], dtype=np.float32)
    if tuple(arr.shape) != expectedShape or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Invalid StylePrior tensor '{key}': shape={arr.shape}, expected={expectedShape}")
    return arr


def saveStylePriorBundle(
    bundlePath: Path | str,
    tensors: dict[str, np.ndarray],
    manifest: dict[str, Any],
) -> tuple[Path, Path]:
    """Atomically write immutable `.safetensors` + SHA-256 verified `.manifest.json` bundle."""
    outPath = Path(bundlePath).resolve()
    outPath.parent.mkdir(parents=True, exist_ok=True)
    cleanTensors = {k: np.ascontiguousarray(np.asarray(v, dtype=np.float32)) for k, v in tensors.items()}
    for k, arr in cleanTensors.items():
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Refusing to save non-finite StylePrior tensor '{k}'")
    tmpPath = outPath.with_suffix(".safetensors.tmp")
    save_file(cleanTensors, str(tmpPath))
    tmpPath.replace(outPath)
    sha = _fileSha256(outPath)
    fullManifest = dict(manifest)
    fullManifest["schemaVersion"] = STYLE_SCHEMA_VERSION
    fullManifest["featureVersion"] = STYLE_FEATURE_VERSION
    fullManifest["tensorsSha256"] = sha
    mPath = manifestPathForBundle(outPath)
    tmpMan = mPath.with_suffix(".json.tmp")
    tmpMan.write_text(json.dumps(fullManifest, indent=2), encoding="utf-8")
    tmpMan.replace(mPath)
    return outPath, mPath


def loadStylePriorBundle(bundlePath: Path | str | None = None) -> StylePriorBundle:
    """Load and cryptographically validate a zero-compile StylePrior bundle; fail loud on any error."""
    path = Path(bundlePath).resolve() if bundlePath is not None else DEFAULT_STYLE_PRIOR_PATH.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"StylePrior weights not found: {path}")
    mPath = manifestPathForBundle(path)
    if not mPath.is_file():
        raise FileNotFoundError(f"StylePrior manifest not found: {mPath}")
    st = path.stat()
    mst = mPath.stat()
    cacheKey = (str(path), int(st.st_mtime_ns), int(st.st_size), int(mst.st_mtime_ns), int(mst.st_size))
    if cacheKey in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[cacheKey]

    manifest = json.loads(mPath.read_text(encoding="utf-8"))
    if int(manifest.get("schemaVersion", -1)) != STYLE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported StylePrior schemaVersion: {manifest.get('schemaVersion')!r}")
    if int(manifest.get("featureVersion", -1)) != STYLE_FEATURE_VERSION:
        raise ValueError(f"Unsupported StylePrior featureVersion: {manifest.get('featureVersion')!r}")
    audit = manifest.get("holdoutAudit")
    if not isinstance(audit, dict) or int(audit.get("leaks", -1)) != 0:
        raise ValueError(f"StylePrior failed holdoutAudit gate: {audit!r}")
    expectedSha = str(manifest.get("tensorsSha256") or "").strip().lower()
    actualSha = _fileSha256(path)
    if not expectedSha or expectedSha != actualSha:
        raise ValueError(f"StylePrior SHA-256 mismatch: expected={expectedSha[:12]}, actual={actualSha[:12]}")

    protos = tuple(str(p) for p in manifest.get("prototypes", ()))
    k = len(protos)
    if k < 1:
        raise ValueError("StylePrior manifest must declare at least 1 prototype")
    oodThr = float(manifest.get("oodThreshold", 3.2))
    if not math.isfinite(oodThr) or oodThr <= 0.0:
        raise ValueError(f"Invalid StylePrior oodThreshold: {oodThr!r}")

    with safe_open(str(path), framework="numpy") as reader:
        raw = {key: np.asarray(reader.get_tensor(key)) for key in reader.keys()}

    nMeters = len(STYLE_METERS)
    filmG: dict[str, np.ndarray] = {}
    filmB: dict[str, np.ndarray] = {}
    for head, dim in FILM_HEAD_DIMS.items():
        filmG[head] = _requireTensor(raw, f"film_{head}_gamma", (k, dim))
        filmB[head] = _requireTensor(raw, f"film_{head}_beta", (k, dim))

    cadNull = float(_requireTensor(raw, "cadenza_null", (1,))[0])
    bundle = StylePriorBundle(
        prototypes=protos,
        protoMu=_requireTensor(raw, "proto_mu", (k, STYLE_FEATURE_DIM)),
        protoVar=np.maximum(1e-3, _requireTensor(raw, "proto_var", (k, STYLE_FEATURE_DIM))),
        protoPrior=_requireTensor(raw, "proto_prior", (k,)),
        globalMu=_requireTensor(raw, "global_mu", (STYLE_FEATURE_DIM,)),
        globalVar=np.maximum(1e-3, _requireTensor(raw, "global_var", (STYLE_FEATURE_DIM,))),
        oodThreshold=oodThr,
        tpcProb=_requireTensor(raw, "tpc_prob", (k, 12, STYLE_TPC_SIZE)),
        tpcNull=_requireTensor(raw, "tpc_null", (12, STYLE_TPC_SIZE)),
        meterProb=_requireTensor(raw, "meter_prob", (k, nMeters)),
        meterNull=_requireTensor(raw, "meter_null", (nMeters,)),
        cadenzaProb=_requireTensor(raw, "cadenza_prob", (k,)),
        cadenzaNull=max(1e-4, cadNull),
        filmGamma=filmG,
        filmBeta=filmB,
        tensorsSha256=actualSha,
    )
    _BUNDLE_CACHE[cacheKey] = bundle
    return bundle


def _computeSingleWindowVector(
    winEvents: list[tuple[int, float, float, int]],
    wStart: float,
    wSpan: float,
) -> np.ndarray:
    vec = np.zeros(STYLE_FEATURE_DIM, dtype=np.float32)
    if len(winEvents) < 4:
        return vec
    pitches = np.array([e[0] for e in winEvents], dtype=np.float64)
    onsets = np.array([e[1] for e in winEvents], dtype=np.float64)
    tups = np.array([e[3] for e in winEvents], dtype=np.float64)

    # Pitch-class distribution (transposition-invariant via dominant-PC rotation)
    pcs = (pitches.astype(np.int64) % 12)
    pcHist = np.bincount(pcs, minlength=12).astype(np.float64)
    pcProb = pcHist / max(1.0, float(pcHist.sum()))
    nz = pcProb[pcProb > 1e-12]
    vec[0] = float(-np.sum(nz * np.log(nz)) / _LOG12)
    topPc = int(np.argmax(pcHist))
    relPcs = (pcs - topPc) % 12
    vec[1] = float(np.mean([0.0 if int(p) in _DIATONIC_PCS else 1.0 for p in relPcs]))

    # Group onset clusters within 0.08 beat for skyline / chord / parallel stats
    clusters: list[tuple[float, list[int]]] = []
    for p, t in zip(pitches, onsets):
        if clusters and (t - clusters[-1][0]) <= 0.08:
            clusters[-1][1].append(int(p))
        else:
            clusters.append((float(t), [int(p)]))
    cTimes = np.array([c[0] for c in clusters], dtype=np.float64)
    sky = np.array([max(c[1]) for c in clusters], dtype=np.float64)
    bass = np.array([min(c[1]) for c in clusters], dtype=np.float64)
    cSizes = np.array([len(c[1]) for c in clusters], dtype=np.float64)

    if sky.size >= 2:
        dSky = np.abs(np.diff(sky))
        vec[2] = float(np.mean((dSky >= 1.0) & (dSky <= 2.0)))
        vec[3] = float(np.mean(dSky >= 5.0))
    vec[4] = float(min(1.0, (np.mean(cSizes) - 1.0) / 4.0))
    vec[5] = float(np.mean(cSizes >= 2.0))
    vec[6] = float(np.clip((np.median(pitches) - 60.0) / 24.0, -2.0, 2.0))
    p05, p10, p90, p95 = np.percentile(pitches, [5.0, 10.0, 90.0, 95.0])
    vec[7] = float(min(2.0, (p95 - p05) / 48.0))
    vec[8] = float(min(2.0, (p90 - p10) / 48.0))

    if cTimes.size >= 3:
        iois = np.diff(cTimes)
        posIois = iois[iois > 0.02]
        if posIois.size >= 2:
            vec[9] = float(min(2.0, np.std(np.log(posIois))))
    effSpan = max(4.0, wSpan)
    vec[10] = float(min(2.0, (len(clusters) / effSpan) / 6.0))
    vec[11] = float(np.mean(tups > 0.0))

    # Parallel 5ths / octaves between skyline and bass
    if sky.size >= 2:
        iv = (sky - bass).astype(np.int64) % 12
        moved = (np.diff(sky) != 0) & (np.diff(bass) != 0)
        par = moved & ((iv[:-1] == 7) & (iv[1:] == 7) | (iv[:-1] == 0) & (iv[1:] == 0))
        vec[12] = float(np.mean(par))

    # Syncopation / backbeat (beats 2 & 4 off-grid energy) + 4-bar loop autocorrelation (OOD pop/loop cue)
    relBeat = (cTimes - wStart) % 4.0
    backbeat = ((np.abs(relBeat - 1.0) <= 0.12) | (np.abs(relBeat - 3.0) <= 0.12)) & (cSizes >= 2.0)
    offbeat = (np.abs((cTimes % 1.0) - 0.5) <= 0.10)
    vec[13] = float(0.5 * np.mean(backbeat) + 0.5 * np.mean(offbeat))

    nBars = max(1, int(round(effSpan / 4.0)))
    if nBars >= 8:
        barChroma = np.zeros((nBars, 12), dtype=np.float64)
        for p, t in zip(pcs, onsets):
            bIdx = min(nBars - 1, max(0, int((t - wStart) // 4.0)))
            barChroma[bIdx, int(p)] += 1.0
        norms = np.linalg.norm(barChroma, axis=1, keepdims=True)
        barUnit = np.divide(barChroma, np.maximum(norms, 1e-6))
        sims = [float(np.dot(barUnit[i], barUnit[i + 4])) for i in range(nBars - 4) if norms[i, 0] > 0 and norms[i + 4, 0] > 0]
        vec[14] = float(np.mean(sims)) if sims else 0.0
    activeBeats = len({int(math.floor(t - wStart)) for t in cTimes})
    vec[15] = float(min(1.0, activeBeats / effSpan))
    return vec


def extractWindowFeatures(
    events: Sequence[tuple[int, float, float, int]],
    totalBeats: float,
    windowBeats: float = 32.0,
    stepBeats: float = 16.0,
) -> np.ndarray:
    """Extract `[W, 16]` transposition- & tempo-invariant phrase vectors over sliding 8-bar windows."""
    if not events:
        return np.zeros((0, STYLE_FEATURE_DIM), dtype=np.float32)
    ordered = sorted(events, key=lambda e: (e[1], e[0]))
    span = max(float(totalBeats), ordered[-1][1] + max(0.25, ordered[-1][2]), 4.0)
    if span <= windowBeats:
        return _computeSingleWindowVector(ordered, ordered[0][1], span)[None, :]
    rows: list[np.ndarray] = []
    start = ordered[0][1]
    endLimit = ordered[0][1] + span
    pos = start
    while pos < endLimit - 4.0:
        wEnd = pos + windowBeats
        sub = [e for e in ordered if pos <= e[1] < wEnd]
        if len(sub) >= 6:
            rows.append(_computeSingleWindowVector(sub, pos, windowBeats))
        pos += stepBeats
    if not rows:
        rows.append(_computeSingleWindowVector(ordered, start, span))
    return np.vstack(rows).astype(np.float32)


def inferStyleMixture(
    winFeats: np.ndarray,
    bundle: StylePriorBundle,
    *,
    temperature: float = 1.6,
    maxEffectiveWeight: float = 4.0,
) -> tuple[float, np.ndarray]:
    """Compute anti-collapse soft-simplex `(oodWeight, protoWeights[K])` with Mahalanobis + loop OOD protection."""
    k = len(bundle.prototypes)
    if winFeats.size == 0 or k == 0:
        return 1.0, np.zeros(k, dtype=np.float64)
    x = np.asarray(winFeats, dtype=np.float64)
    gMu = bundle.globalMu.astype(np.float64)
    gVar = bundle.globalVar.astype(np.float64)
    pMu = bundle.protoMu.astype(np.float64)
    pVar = bundle.protoVar.astype(np.float64)
    logPriors = np.log(np.maximum(bundle.protoPrior.astype(np.float64), 1e-6))

    # Diagonal Mahalanobis distance per window to global classical distribution & each prototype
    dGlobal = np.mean(((x - gMu[None, :]) ** 2) / gVar[None, :], axis=1)
    # Explicit pop/loop OOD separator (high 4-bar loop autocorr + high backbeat/syncopation + low rubato)
    loopPopScore = np.maximum(0.0, x[:, 14] - 0.84) * 14.0 + np.maximum(0.0, x[:, 13] - 0.58) * 8.0
    effGlobalD = float(np.median(dGlobal + loopPopScore))

    diff = x[:, None, :] - pMu[None, :, :]
    dProto = np.mean((diff * diff) / pVar[None, :, :], axis=2)  # [W, K]
    meanDProto = np.mean(dProto, axis=0)
    minProtoD = float(np.min(meanDProto))

    # Smooth OOD neutral probability w0 in [0, 1]
    oodDist = 0.60 * effGlobalD + 0.40 * minProtoD
    oodLogit = 2.4 * (oodDist - float(bundle.oodThreshold))
    w0 = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, oodLogit)))))
    if w0 >= 0.995:
        return 1.0, np.zeros(k, dtype=np.float64)

    # Anti-collapse mean log-likelihood capped at W_eff <= maxEffectiveWeight
    effW = min(float(maxEffectiveWeight), float(x.shape[0]))
    logits = logPriors - (effW / max(0.25, float(temperature))) * 0.5 * meanDProto
    logits -= float(np.max(logits))
    rawProbs = np.exp(logits)
    rawProbs /= max(1e-12, float(np.sum(rawProbs)))
    protoWeights = (1.0 - w0) * rawProbs
    return w0, protoWeights


def _notesToBeatEvents(
    notes: Sequence[Any],
    beatTimesSec: Sequence[float] | None,
    tempoBpm: float,
) -> tuple[list[tuple[int, float, float, int]], float]:
    spb = 60.0 / max(20.0, float(tempoBpm))
    bts = list(beatTimesSec) if (beatTimesSec and len(beatTimesSec) >= 2) else []
    events: list[tuple[int, float, float, int]] = []
    maxB = 4.0
    for n in notes:
        if bts:
            b0 = mapTimeToFractionalBeat(float(n.onsetSec), bts, float(tempoBpm))
            b1 = mapTimeToFractionalBeat(float(n.offsetSec), bts, float(tempoBpm))
        else:
            b0 = float(n.onsetSec) / spb
            b1 = float(n.offsetSec) / spb
        durB = max(0.05, b1 - b0)
        frac = b0 - math.floor(b0)
        isTup = 1 if (abs(frac - 1.0 / 3.0) <= 0.04 or abs(frac - 2.0 / 3.0) <= 0.04 or abs(frac - 1.0 / 6.0) <= 0.03) else 0
        events.append((int(n.midiPitch), b0, durB, isTup))
        if b1 > maxB:
            maxB = b1
    return events, maxB


def _computeLinearBayesBias(w0: float, protoW: np.ndarray, pProto: np.ndarray, pNull: np.ndarray, clipLim: float) -> np.ndarray:
    ratio = np.divide(pProto, np.maximum(pNull, 1e-6))
    mix = float(w0) + np.tensordot(protoW, ratio, axes=([0], [0]))
    return np.clip(np.log(np.maximum(mix, 1e-6)), -clipLim, clipLim)


def inferStyleContext(
    notes: Sequence[Any],
    bundle: StylePriorBundle,
    *,
    beatTimesSec: Sequence[float] | None = None,
    tempoBpm: float = 120.0,
    barLocalKeys: dict[int, tuple[int, str]] | None = None,
    keyFifths: int = 0,
    totalMeasures: int = 1,
) -> StyleContext:
    """Single-pass pure-NumPy style inference producing E-H6 spelling, E-H7 meter, E-H4 cadenza, and E-H1..E-H5 FiLM."""
    events, totalBeats = _notesToBeatEvents(notes, beatTimesSec, tempoBpm)
    winFeats = extractWindowFeatures(events, totalBeats)
    w0, protoW = inferStyleMixture(winFeats, bundle)

    protoMap = {name: round(float(w), 4) for name, w in zip(bundle.prototypes, protoW)}

    # E-H6: Key-relative TPC Bayes factor bias [12, 35] -> bar-specific dict[tpc, bias]
    relTpcBias = _computeLinearBayesBias(w0, protoW, bundle.tpcProb, bundle.tpcNull, clipLim=0.65)
    tpcByFifths: dict[int, dict[int, float]] = {}
    spellingByBar: dict[int, dict[int, float]] = {}
    if w0 < 0.99:
        for barNum in range(1, max(1, int(totalMeasures)) + 1):
            bf = int(barLocalKeys[barNum][0]) if (barLocalKeys and barNum in barLocalKeys) else int(keyFifths)
            if bf not in tpcByFifths:
                barMap: dict[int, float] = {}
                for relIdx in range(STYLE_TPC_SIZE):
                    val = float(np.max(relTpcBias[:, relIdx]))
                    if abs(val) >= 0.04:
                        absTpc = (relIdx - STYLE_TPC_OFFSET) + bf
                        barMap[absTpc] = round(val, 4)
                tpcByFifths[bf] = barMap
            if tpcByFifths[bf]:
                spellingByBar[barNum] = tpcByFifths[bf]

    # E-H7: Meter prior log-Bayes factor
    meterBiasArr = _computeLinearBayesBias(w0, protoW, bundle.meterProb, bundle.meterNull, clipLim=1.20)
    meterPriors = {m: round(float(v), 4) for m, v in zip(STYLE_METERS, meterBiasArr) if abs(float(v)) >= 0.02}

    # E-H4: Cadenza sweep propensity bias
    cadMix = w0 + float(np.dot(protoW, bundle.cadenzaProb / max(1e-4, bundle.cadenzaNull)))
    cadBias = float(np.clip(0.18 * math.log(max(cadMix, 1e-6)), -0.20, 0.20))

    # Fase 3: Style-conditioned FiLM (gamma, beta) per TCN head; exact identity (1.0, 0.0) when w0 -> 1.0
    filmByHead: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for head in FILM_HEAD_DIMS:
        gamma = (w0 + np.dot(protoW, bundle.filmGamma[head].astype(np.float64))).astype(np.float32)
        beta = np.dot(protoW, bundle.filmBeta[head].astype(np.float64)).astype(np.float32)
        filmByHead[head] = (gamma, beta)

    return StyleContext(
        oodWeight=round(w0, 4),
        prototypeWeights=protoMap,
        spellingTpcBiasByBar=spellingByBar,
        meterLogPriors=meterPriors,
        cadenzaBias=round(cadBias, 4),
        filmByHead=filmByHead,
    )


__all__ = [
    "DEFAULT_STYLE_PRIOR_PATH",
    "FILM_HEAD_DIMS",
    "STYLE_FEATURE_DIM",
    "STYLE_METERS",
    "STYLE_TPC_OFFSET",
    "STYLE_TPC_SIZE",
    "StyleContext",
    "StylePriorBundle",
    "extractWindowFeatures",
    "inferStyleContext",
    "inferStyleMixture",
    "loadStylePriorBundle",
    "manifestPathForBundle",
    "saveStylePriorBundle",
]
