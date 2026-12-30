"""Train, fold BatchNorm, and Bayes-prior calibrate CPU Beat-Subdivision Grid Edge TCN v3 (W4A-01 ChordClusterSSOT)."""
from __future__ import annotations

import bisect
from dataclasses import dataclass
import hashlib
import math
import sys
import time
from typing import Any, cast
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from engine.conductor.ChordClusterSSOT import resolveCanonicalChordClusters
from engine.conductor.NeuralGridPrior import (
    DEFAULT_GRID_PRIOR_MODEL_PATH,
    GRID_PRIOR_DILATIONS,
    GRID_PRIOR_FEATURE_DIM,
    extractBeatGridFeatures,
)
from engine.structure.BeatTracker import mapTimeToFractionalBeat
from scripts._TcnTrainCommon import (
    CORPUS_ROOTS,
    DilatedTcnBlock,
    calibrateMulticlassTempAndBias,
    foldBnConvNumpy,
    foldBnLinearNumpy,
    formatPerClassF1,
    normWorkKey,
    parseXmlPitch,
)
from scripts.TrainTranskunAdapter import isTranskunHoldoutPath


@dataclass(slots=True)
class _FastNote:
    onsetSec: float
    offsetSec: float
    midiPitch: int


def _classifyBeatGridLabel(fracs: list[float], tupletActuals: set[int]) -> int:
    """Map beat attacks + MusicXML actual-notes tuplet tags to `{0:1/16, 1:1/12, 2:1/24, 3:1/32}`."""
    if not fracs:
        return 0
    if any(a in (6, 12) for a in tupletActuals):
        return 2
    if 3 in tupletActuals:
        if len(fracs) >= 5:
            return 2
        return 1
    e16 = max(abs(f - round(f * 4.0) / 4.0) for f in fracs)
    e32 = max(abs(f - round(f * 8.0) / 8.0) for f in fracs)
    if len(fracs) >= 6 and e32 < 0.02 and e16 > 0.05:
        return 3
    if len(fracs) >= 5 and e16 > 0.04:
        e24 = max(abs(f - round(f * 6.0) / 6.0) for f in fracs)
        return 2 if e24 <= e32 else 3
    return 0


def parseMusicxmlChordAtomicStreams(
    xmlPath: Path,
) -> list[tuple[list[list[float]], list[tuple[float, float, int]], list[int], float]] | None:
    """Parse MusicXML per staff into `(beatAttacks, dominantVoiceNotes[(absQ,durQ,pitch)], beatLabels, baseBpm)`."""
    try:
        root = ET.parse(xmlPath).getroot()
    except (ET.ParseError, OSError):
        return None
    parts = root.findall("part")
    if not parts:
        return None
    outStreams: list[tuple[list[list[float]], list[tuple[float, float, int]], list[int], float]] = []
    for part in parts[:2]:
        curDiv = 24
        curBpm = 120.0
        curQPerBar = 4.0
        barStartQ = 0.0
        byStaffBeat: dict[tuple[str, int], dict[str, tuple[set[float], set[int], list[tuple[float, float, int]]]]] = {}
        for meas in part.findall("measure"):
            attr = meas.find("attributes")
            if attr is not None:
                if attr.findtext("divisions"):
                    curDiv = max(1, int(attr.findtext("divisions") or "24"))
                tEl = attr.find("time")
                if tEl is not None and tEl.findtext("beats") and tEl.findtext("beat-type"):
                    tNum = max(1, int(tEl.findtext("beats") or "4"))
                    tDen = max(1, int(tEl.findtext("beat-type") or "4"))
                    curQPerBar = float(tNum) * (4.0 / float(tDen))
            snd = meas.find(".//sound[@tempo]")
            if snd is not None and snd.get("tempo"):
                val = float(snd.get("tempo") or "120")
                if math.isfinite(val) and 25.0 <= val <= 320.0:
                    curBpm = val
            pos = 0
            maxPos = 0
            for ch in meas:
                if ch.tag == "backup":
                    pos = max(0, pos - int(ch.findtext("duration") or "0"))
                elif ch.tag == "forward":
                    pos += int(ch.findtext("duration") or "0")
                elif ch.tag == "note":
                    isChord = ch.find("chord") is not None
                    isGrace = ch.find("grace") is not None
                    dur = int(ch.findtext("duration") or "0")
                    if not isGrace and ch.find("rest") is None:
                        midi = parseXmlPitch(ch)
                        tieStop = any(t.get("type") == "stop" for t in ch.findall("tie"))
                        if midi is not None and not tieStop:
                            st = ch.findtext("staff") or "1"
                            vStr = ch.findtext("voice") or "1"
                            atkPos = max(0, pos - dur) if isChord else pos
                            absQ = barStartQ + (float(atkPos) / float(curDiv))
                            durQ = max(0.0625, float(max(1, dur)) / float(curDiv))
                            bIdx = int(math.floor(absQ + 1e-6))
                            frac = max(0.0, min(0.9999, absQ - float(bIdx)))
                            beatMap = byStaffBeat.setdefault((st, bIdx), {})
                            slot = beatMap.setdefault(vStr, (set(), set(), []))
                            slot[0].add(round(frac, 5))
                            slot[2].append((absQ, durQ, midi))
                            tm = ch.find("time-modification/actual-notes")
                            if tm is not None and tm.text and tm.text.isdigit():
                                slot[1].add(int(tm.text))
                    if not isChord and not isGrace:
                        pos += dur
                        maxPos = max(maxPos, pos)
            barQ = (float(maxPos) / float(curDiv)) if maxPos > 0 else curQPerBar
            barStartQ += max(0.25, barQ)
        totalBeats = int(math.floor(barStartQ + 1e-6))
        if totalBeats < 24:
            continue
        staves = sorted({st for st, _ in byStaffBeat})
        for st in staves:
            attList: list[list[float]] = []
            labList: list[int] = []
            domNotes: list[tuple[float, float, int]] = []
            nonEmpty = 0
            for b in range(totalBeats):
                beatMap = byStaffBeat.get((st, b))
                if not beatMap:
                    attList.append([])
                    labList.append(0)
                    continue
                _, (fracSet, tupSet, bNotes) = max(
                    beatMap.items(), key=lambda kv: (len(kv[1][0]), -(int(kv[0]) if kv[0].isdigit() else 99)),
                )
                sFracs = sorted(fracSet)
                attList.append(sFracs)
                labList.append(_classifyBeatGridLabel(sFracs, tupSet))
                domNotes.extend(bNotes)
                nonEmpty += 1
            if nonEmpty >= 20:
                domNotes.sort(key=lambda x: (x[0], -x[2]))
                outStreams.append((attList, domNotes, labList, curBpm))
    return outStreams if outStreams else None


def _contentFingerprint(streams: list[tuple[list[list[float]], list[tuple[float, float, int]], list[int], float]]) -> str:
    sig = bytes(min(15, len(a)) for a in streams[0][0][:48])
    return hashlib.sha1(sig + str(len(streams[0][0]) // 8).encode("ascii")).hexdigest()[:16]


def collectGridDataset() -> tuple[
    list[tuple[str, list[list[float]], list[tuple[float, float, int]], list[int], float]],
    list[str],
]:
    holdoutFps: set[str] = set()
    holdoutNames: list[str] = []
    cands: list[tuple[Path, list[tuple[list[list[float]], list[tuple[float, float, int]], list[int], float]]]] = []
    for xr in CORPUS_ROOTS:
        if not xr.exists():
            continue
        for fp in sorted(list(xr.rglob("*.musicxml")) + list(xr.rglob("*.xml"))):
            parsed = parseMusicxmlChordAtomicStreams(fp)
            if parsed is None:
                continue
            sLow = str(fp).lower().replace("\\", "/")
            isHo = isTranskunHoldoutPath(str(fp)) or ("blind_benchmarks" in sLow)
            fprint = _contentFingerprint(parsed)
            if isHo:
                if fprint not in holdoutFps:
                    holdoutFps.add(fprint)
                    holdoutNames.append(fp.stem)
            else:
                cands.append((fp, parsed))
    byKey: dict[str, tuple[int, str, list[tuple[list[list[float]], list[tuple[float, float, int]], list[int], float]]]] = {}
    seen: set[str] = set()
    for fp, parsed in cands:
        fprint = _contentFingerprint(parsed)
        if fprint in holdoutFps or fprint in seen:
            continue
        k = normWorkKey(fp)
        n = len(parsed[0][0])
        if k not in byKey or n > byKey[k][0]:
            byKey[k] = (n, f"{fp.parent.name}/{fp.stem}", parsed)
            seen.add(fprint)
    streamsOut: list[tuple[str, list[list[float]], list[tuple[float, float, int]], list[int], float]] = []
    for _, name, parsed in sorted(byKey.values(), key=lambda x: x[1]):
        for sIdx, (att, notes, lab, bpm) in enumerate(parsed):
            streamsOut.append((f"{name}#s{sIdx}", att, notes, lab, bpm))
    return streamsOut, holdoutNames


def _injectBinarySpuriousAttacks(
    cur: list[float], spb: float, hopSec: float, hopQuant: bool, phi0: float, rng: np.random.Generator,
) -> None:
    """Inject realistic rolled-chord / grace / boundary-spill / fast-tempo bleed attacks into binary `1/16` beats."""
    nExtra = 2 if (rng.random() < 0.28 and len(cur) <= 4) else 1
    for _ in range(nExtra):
        mode = rng.random()
        if mode < 0.45:
            anchor = cur[int(rng.integers(0, len(cur)))]
            delta = float(rng.uniform(0.032, 0.095)) * (1.0 if rng.random() < 0.5 else -1.0)
            fExtra = float(np.clip(anchor + delta, 0.0, 0.992))
        elif mode < 0.78:
            fExtra = float(rng.uniform(0.90, 0.985))
        else:
            fExtra = float(rng.uniform(0.04, 0.94))
        tEx = fExtra * spb
        if hopQuant:
            tEx = round((tEx + phi0) / hopSec) * hopSec - phi0
        cur.append(float(np.clip(tEx / spb, 0.0, 0.995)))


def _augmentBeatNoteEvents(
    noteTuples: list[tuple[float, float, int]],
    labSlice: list[int],
    baseBpm: float,
    rng: np.random.Generator,
    augment: bool,
    startBeat: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate real chord rolls, rubato, and hop quantization, then cluster via W2 `ChordClusterSSOT`."""
    nB = len(labSlice)
    bpm = float(rng.uniform(45.0, 245.0)) if augment else float(baseBpm)
    baseSpb = 60.0 / bpm
    beatDurs = [baseSpb * (float(rng.uniform(0.85, 1.17)) if augment else 1.0) for _ in range(nB)]
    beatTimes = [0.0]
    for d in beatDurs:
        beatTimes.append(beatTimes[-1] + d)
    medSpb = float(np.median(beatDurs)) if beatDurs else baseSpb
    hopQuant = augment and (rng.random() < 0.72)
    hopSec = 1024.0 / 44100.0
    phi0 = float(rng.uniform(0.0, hopSec)) if augment else 0.0
    jitterSec = float(rng.uniform(0.004, 0.018)) if augment else 0.0
    dropRate = float(rng.uniform(0.0, 0.40)) if (augment and rng.random() < 0.50) else 0.0
    maxRoll = min(0.009, 0.020 * baseSpb)
    rollScale = float(rng.uniform(0.002, maxRoll)) if (augment and rng.random() < 0.70 and maxRoll > 0.002) else 0.0
    barDrift = float(rng.normal(0.0, 0.032)) if (augment and rng.random() < 0.55) else 0.0

    byScoreTime: dict[int, list[tuple[float, float, int]]] = {}
    beatAtkCount: dict[int, int] = {}
    for absQ, durQ, pitch in noteTuples:
        relQ = absQ - float(startBeat)
        if relQ < -0.02 or relQ >= float(nB) + 0.02:
            continue
        key = int(round(relQ * 96.0))
        if key not in byScoreTime:
            bTmp = max(0, min(nB - 1, int(math.floor(relQ + 1e-6))))
            beatAtkCount[bTmp] = beatAtkCount.get(bTmp, 0) + 1
        byScoreTime.setdefault(key, []).append((relQ, durQ, pitch))

    events: list[_FastNote] = []
    noteSpbs: list[float] = []
    lastDriftBar = -1
    for kIdx in sorted(byScoreTime):
        grp = sorted(byScoreTime[kIdx], key=lambda x: x[2])
        relQ0 = grp[0][0]
        bIdx = max(0, min(nB - 1, int(math.floor(relQ0 + 1e-6))))
        curBar = bIdx // 4
        if augment and curBar != lastDriftBar:
            lastDriftBar = curBar
            if curBar > 0 and rng.random() < 0.35:
                barDrift = float(rng.normal(0.0, 0.032))
        if dropRate > 0.0 and beatAtkCount.get(bIdx, 0) >= 3 and rng.random() < dropRate:
            continue
        spb = beatDurs[bIdx]
        frac0 = max(0.0, min(0.999, relQ0 - float(bIdx)))
        tBase = beatTimes[bIdx] + (frac0 + (barDrift if augment else 0.0)) * spb
        if jitterSec > 0.0:
            tBase += float(rng.normal(0.0, jitterSec))
        if hopQuant:
            tBase = round((tBase + phi0) / hopSec) * hopSec - phi0
        for j, (_, durQ, pitch) in enumerate(grp):
            tOn = tBase + (j * rollScale * float(rng.uniform(0.5, 1.15)) if (rollScale > 0.0 and len(grp) > 1) else 0.0)
            tOn = max(0.0, tOn)
            durSec = max(0.03, durQ * spb * (float(rng.uniform(0.75, 1.15)) if augment else 1.0))
            events.append(_FastNote(onsetSec=float(tOn), offsetSec=float(tOn + durSec), midiPitch=int(pitch)))
            noteSpbs.append(spb)

    augAtt: list[list[float]] = [[] for _ in range(nB)]
    if events:
        order = sorted(range(len(events)), key=lambda i: (events[i].onsetSec, -events[i].midiPitch))
        sortedEv = [events[i] for i in order]
        sortedSpbs = [noteSpbs[i] for i in order]
        clusters = resolveCanonicalChordClusters(cast(Any, sortedEv), localSpb=medSpb, localSpbs=sortedSpbs)
        for cl in clusters:
            tRep = float(cl[0].onsetSec)
            bp = mapTimeToFractionalBeat(tRep, beatTimes, bpm)
            rawIdx = int(math.floor(bp + 0.045))
            if 0 <= rawIdx < nB:
                augAtt[rawIdx].append(max(0.0, min(0.955, bp - rawIdx)))

    binSpillProb = (0.48 if baseSpb < 0.36 else 0.28) if augment else 0.0
    valid = np.zeros(nB, dtype=np.float32)
    for b in range(nB):
        cur = augAtt[b]
        if not cur:
            continue
        if binSpillProb > 0.0 and labSlice[b] == 0 and len(cur) >= 2 and rng.random() < binSpillProb:
            _injectBinarySpuriousAttacks(cur, beatDurs[b], hopSec, hopQuant, phi0, rng)
        cur.sort()
        valid[b] = 1.0
    feats = extractBeatGridFeatures(augAtt, beatDurs, medSpb)
    return feats, np.array(labSlice, dtype=np.int64), valid


class GridSubdivTcnModel(nn.Module):
    def __init__(self, inCh: int = GRID_PRIOR_FEATURE_DIM, hid: int = 48, dilations: tuple[int, ...] = GRID_PRIOR_DILATIONS) -> None:
        super().__init__()
        self.stem = nn.Linear(inCh, hid)
        self.stemBn = nn.BatchNorm1d(hid)
        self.blocks = nn.ModuleList([DilatedTcnBlock(hid, d, dropout=0.08) for d in dilations])
        self.head = nn.Linear(hid, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.stemBn(self.stem(x).transpose(1, 2)))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h.transpose(1, 2))


def exportFoldedGridTcn(model: GridSubdivTcnModel) -> dict[str, np.ndarray]:
    model.eval()
    out: dict[str, np.ndarray] = {}
    out["stem.weight"], out["stem.bias"] = foldBnLinearNumpy(model.stem, model.stemBn)
    for idx, blk in enumerate(model.blocks):
        assert isinstance(blk, DilatedTcnBlock)
        out[f"blocks.{idx}.dw.weight"], out[f"blocks.{idx}.dw.bias"] = foldBnConvNumpy(blk.dw, blk.bn1)
        out[f"blocks.{idx}.pw.weight"], out[f"blocks.{idx}.pw.bias"] = foldBnConvNumpy(blk.pw, blk.bn2)
    out["head.weight"] = np.ascontiguousarray(model.head.weight.detach().cpu().numpy().astype(np.float32))
    out["head.bias"] = np.ascontiguousarray(model.head.bias.detach().cpu().numpy().astype(np.float32))
    return out


@torch.no_grad()
def _evalGridChunks(
    model: GridSubdivTcnModel,
    valChunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logList: list[np.ndarray] = []
    tgtList: list[np.ndarray] = []
    for f, y, v in valChunks:
        logits = model(torch.from_numpy(f[None, :, :]))[0].numpy()
        mask = v > 0.5
        if bool(np.any(mask)):
            logList.append(logits[mask])
            tgtList.append(y[mask])
    return np.vstack(logList), np.concatenate(tgtList)


_GRID_CLASS_NAMES: tuple[str, ...] = ("1/16", "1/12", "1/24", "1/32")


def _sliceNoteIndexBounds(
    notes: list[tuple[float, float, int]], noteQs: list[float], s0: int, s1: int,
) -> list[tuple[float, float, int]]:
    lo = bisect.bisect_left(noteQs, float(s0) - 0.02)
    hi = bisect.bisect_right(noteQs, float(s1) + 0.02)
    return notes[lo:hi]


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    streams, holdouts = collectGridDataset()
    pieces = sorted({s[0].split("#s")[0] for s in streams})
    print(
        f"[GridSubdiv TCN v3] Non-holdout pieces={len(pieces)}, streams={len(streams)} "
        f"({sum(len(s[1]) for s in streams):,} beats) | Holdouts excluded={len(holdouts)}",
        flush=True,
    )
    if len(pieces) < 30:
        raise RuntimeError(f"Insufficient pieces for GridSubdiv TCN v3: {len(pieces)}")

    perm = rng.permutation(len(pieces))
    nValPieces = max(20, int(round(0.12 * len(pieces))))
    valPieces = {pieces[int(i)] for i in perm[:nValPieces]}
    trainStreams = [s for s in streams if s[0].split("#s")[0] not in valPieces]
    valStreams = [s for s in streams if s[0].split("#s")[0] in valPieces]
    assert not ({s[0].split("#s")[0] for s in trainStreams} & {s[0].split("#s")[0] for s in valStreams}), "Work-level split leakage!"

    counts = np.zeros(4, dtype=np.float64)
    streamWeights = np.zeros(len(trainStreams), dtype=np.float64)
    for idx, (_, _, _, lab, _) in enumerate(trainStreams):
        arr = np.array(lab, dtype=np.int64)
        for c in range(4):
            counts[c] += float(np.sum(arr == c))
        streamWeights[idx] = math.sqrt(float(len(arr))) * (2.0 if bool(np.any(arr > 0)) else 1.0)
    streamWeights /= streamWeights.sum()
    clsW = np.clip((counts.sum() / np.maximum(1.0, 4.0 * counts)) ** 0.26, 0.80, 2.0)
    print(
        f"[GridSubdiv TCN v3] Split: train={len(trainStreams)} streams, val={len(valStreams)} streams (0% leak) | "
        f"counts={counts.astype(int).tolist()} | clsW={np.round(clsW, 2).tolist()}",
        flush=True,
    )

    rngVal = np.random.default_rng(777)
    valChunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for _, _, notes, lab, bpm in valStreams:
        for aug in (False, True):
            valChunks.append(_augmentBeatNoteEvents(notes, lab, bpm, rngVal, augment=aug, startBeat=0))

    model = GridSubdivTcnModel(inCh=GRID_PRIOR_FEATURE_DIM, hid=48, dilations=GRID_PRIOR_DILATIONS)
    nParams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    nEpochs = 22
    stepsPerEpoch = 65
    batchSize = 24
    chunkLen = 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=nEpochs, eta_min=1e-4)
    ceRaw = nn.CrossEntropyLoss(weight=torch.tensor(clsW, dtype=torch.float32), reduction="none")
    logClsW = np.log(clsW).astype(np.float32)

    trainNoteQs = [[nt[0] for nt in s[2]] for s in trainStreams]
    bestLoss = float("inf")
    bestState: dict[str, torch.Tensor] | None = None
    for ep in range(1, nEpochs + 1):
        model.train()
        for _ in range(stepsPerEpoch):
            xs = np.zeros((batchSize, chunkLen, GRID_PRIOR_FEATURE_DIM), dtype=np.float32)
            ys = np.zeros((batchSize, chunkLen), dtype=np.int64)
            vm = np.zeros((batchSize, chunkLen), dtype=np.float32)
            idxs = rng.choice(len(trainStreams), size=batchSize, p=streamWeights)
            for bi, sIdx in enumerate(idxs):
                _, att, notes, lab, bpm = trainStreams[int(sIdx)]
                s0 = int(rng.integers(0, max(1, len(att) - chunkLen + 1)))
                s1 = min(len(att), s0 + chunkLen)
                subNotes = _sliceNoteIndexBounds(notes, trainNoteQs[int(sIdx)], s0, s1)
                f, y, v = _augmentBeatNoteEvents(subNotes, lab[s0:s1], bpm, rng, augment=True, startBeat=s0)
                k = min(chunkLen, len(f))
                xs[bi, :k] = f[:k]
                ys[bi, :k] = y[:k]
                vm[bi, :k] = v[:k]
            opt.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(xs))
            vmT = torch.from_numpy(vm).reshape(-1)
            loss = (ceRaw(logits.reshape(-1, 4), torch.from_numpy(ys).reshape(-1)) * vmT).sum() / vmT.sum().clamp_min(1.0)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite GridSubdiv TCN v3 training loss at epoch {ep}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        vLog, vTgt = _evalGridChunks(model, valChunks)
        vBayes = vLog - logClsW[None, :]
        valCe = float(nn.CrossEntropyLoss()(torch.from_numpy(vBayes), torch.from_numpy(vTgt)).item())
        valAcc = float(np.mean(np.argmax(vBayes, axis=1) == vTgt))
        if valCe < bestLoss:
            bestLoss = valCe
            bestState = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 8, 15, nEpochs):
            print(
                f"  ep {ep:2d}/{nEpochs} | val_ce={valCe:.4f} | val_acc={valAcc*100:.2f}% | "
                f"{formatPerClassF1(np.argmax(vBayes, axis=1), vTgt, _GRID_CLASS_NAMES)} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    assert bestState is not None
    model.load_state_dict(bestState)
    vLog, vTgt = _evalGridChunks(model, valChunks)
    temp, priorBias = calibrateMulticlassTempAndBias(vLog, vTgt, numClasses=4)
    with torch.no_grad():
        model.head.bias.add_(torch.from_numpy(priorBias).to(model.head.bias.dtype))
    vCal = (vLog + priorBias[None, :]) / temp
    valCeCal = float(nn.CrossEntropyLoss()(torch.from_numpy(vCal), torch.from_numpy(vTgt)).item())
    valAccCal = float(np.mean(np.argmax(vCal, axis=1) == vTgt))
    print(
        f"[GridSubdiv TCN v3 Calib] T={temp} priorBias={np.round(priorBias, 3).tolist()} | "
        f"val_ce={bestLoss:.4f}->{valCeCal:.4f} | val_acc={valAccCal*100:.2f}% | "
        f"{formatPerClassF1(np.argmax(vCal, axis=1), vTgt, _GRID_CLASS_NAMES)}",
        flush=True,
    )

    outPath = DEFAULT_GRID_PRIOR_MODEL_PATH
    outPath.parent.mkdir(parents=True, exist_ok=True)
    payload = exportFoldedGridTcn(model)
    valCounts = np.bincount(vTgt, minlength=4).astype(np.float64)
    logPriors = np.log(np.clip(valCounts / max(1.0, float(valCounts.sum())), 1e-4, 1.0)).astype(np.float32)
    payload["meta_dilations"] = np.asarray(GRID_PRIOR_DILATIONS, dtype=np.int32)
    payload["meta_temperature"] = np.asarray([temp], dtype=np.float32)
    payload["meta_default_lambda"] = np.asarray([0.0240], dtype=np.float32)
    payload["meta_log_class_priors"] = logPriors
    payload["meta_val_acc"] = np.asarray([valAccCal], dtype=np.float32)
    payload["meta_params"] = np.asarray([nParams], dtype=np.int32)
    payload["meta_version"] = np.asarray([3], dtype=np.int32)
    np.savez(str(outPath), **payload)
    if outPath.stat().st_size >= 65 * 1024:
        np.savez_compressed(str(outPath), **payload)
    print(
        f"[GridSubdiv TCN v3 Saved] {outPath} ({outPath.stat().st_size/1024:.1f} KB) | "
        f"params={nParams:,} | {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
