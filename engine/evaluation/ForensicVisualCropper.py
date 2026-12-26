"""Zero-bleed inter-system midpoint barline mapper & `E8` high-res visual cropper (`R-00`)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

from engine.evaluation.EngravingForensicGate import ForensicGateReport

Image.MAX_IMAGE_PIXELS = None


@dataclass(frozen=True)
class BarBox:
    barNumber: int
    pageIndex: int
    systemIndex: int
    x0: int
    y0: int
    x1: int
    y1: int


def _inferXmlStavesPerSystem(xmlPath: Path | None) -> int:
    if xmlPath is None or not xmlPath.exists():
        return 2
    root = ET.parse(xmlPath).getroot()
    total = 0
    for part in root.findall("part"):
        stEl = part.find("./measure/attributes/staves")
        total += max(1, int(stEl.text)) if (stEl is not None and stEl.text) else 1
    return max(1, total)


def _clusterStaffLineCenters(staffRows: np.ndarray, lineMergePx: int) -> list[int]:
    if len(staffRows) == 0:
        return []
    centers: list[int] = []
    c0 = prev = int(staffRows[0])
    for rVal in staffRows[1:]:
        rInt = int(rVal)
        if rInt - prev > lineMergePx:
            centers.append((c0 + prev) // 2)
            c0 = rInt
        prev = rInt
    centers.append((c0 + prev) // 2)
    return centers


def _detectStavesAndSpacePx(inkMask: np.ndarray) -> tuple[list[tuple[int, int]], float]:
    rowFrac = inkMask.mean(axis=1)
    staffRows = np.where(rowFrac > 0.35)[0]
    centers = _clusterStaffLineCenters(staffRows, lineMergePx=max(4, min(14, inkMask.shape[0] // 900)))
    if len(centers) < 5:
        return [], 40.0
    diffs = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
    smallDiffs = sorted(d for d in diffs if d > 0)
    sp = float(np.median(smallDiffs[: max(4, (len(smallDiffs) * 2) // 3)])) if smallDiffs else 40.0
    sp = max(6.0, sp)
    gapCut = max(int(round(1.9 * sp)), 10)
    minH = max(int(round(3.2 * sp)), 24)
    staves: list[tuple[int, int]] = []
    s0 = prev = centers[0]
    for c in centers[1:]:
        if c - prev > gapCut:
            if prev - s0 >= minH:
                staves.append((s0, prev))
            s0 = c
        prev = c
    if prev - s0 >= minH:
        staves.append((s0, prev))
    if staves:
        sp = max(6.0, float(np.median([(b - t) / 4.0 for t, b in staves])))
    return staves, sp


def _groupStavesIntoSystems(
    staves: list[tuple[int, int]], stavesPerSystem: int,
) -> list[tuple[int, int, list[tuple[int, int]]]]:
    step = max(1, int(stavesPerSystem))
    systems: list[tuple[int, int, list[tuple[int, int]]]] = []
    for i in range(0, len(staves) - step + 1, step):
        grp = staves[i : i + step]
        systems.append((grp[0][0], grp[-1][1], grp))
    return systems


def _detectBarlineCols(
    inkMask: np.ndarray, sysTop: int, sysBot: int, sysStaves: list[tuple[int, int]], staffSpacePx: float,
) -> list[int]:
    colMask = inkMask[sysTop:sysBot, :].mean(axis=0) > 0.85
    if len(sysStaves) >= 2:
        pad = max(4, int(round(0.6 * staffSpacePx)))
        for idx in range(len(sysStaves) - 1):
            g0 = sysStaves[idx][1] + pad
            g1 = max(g0 + 1, sysStaves[idx + 1][0] - pad)
            colMask = colMask & (inkMask[g0:g1, :].mean(axis=0) > 0.88)
    barCols = np.where(colMask)[0]
    mergePx = max(16, int(round(2.5 * staffSpacePx)))
    xs: list[int] = []
    if len(barCols) > 0:
        c0 = prev = int(barCols[0])
        for cVal in barCols[1:]:
            cInt = int(cVal)
            if cInt - prev > mergePx:
                xs.append((c0 + prev) // 2)
                c0 = cInt
            prev = cInt
        xs.append((c0 + prev) // 2)
    return xs


def _findSystemGapSplitY(inkMask: np.ndarray, upperBot: int, lowerTop: int, staffSpacePx: float = 40.0) -> int:
    pad = max(4, int(round(0.5 * staffSpacePx)))
    lo = upperBot + pad
    hi = lowerTop - pad
    if hi <= lo:
        return (upperBot + lowerTop) // 2
    rowEmpty = inkMask[lo:hi, :].mean(axis=1) < 0.0005
    bestStart = bestLen = curStart = curLen = 0
    for idx, isEmpty in enumerate(rowEmpty):
        if isEmpty:
            if curLen == 0:
                curStart = idx
            curLen += 1
            if curLen > bestLen:
                bestStart, bestLen = curStart, curLen
        else:
            curLen = 0
    if bestLen >= max(4, int(round(0.25 * staffSpacePx))):
        return lo + bestStart + bestLen // 2
    return (upperBot + lowerTop) // 2


def mapScorePagesMidpoint(
    pngPaths: list[Path],
    stavesPerSystem: int | None = None,
    xmlPath: Path | None = None,
) -> dict[int, BarBox]:
    if not pngPaths:
        raise ValueError("pngPaths must be non-empty")
    nStaves = int(stavesPerSystem) if stavesPerSystem is not None else _inferXmlStavesPerSystem(xmlPath)
    barBoxes: dict[int, BarBox] = {}
    curBar = 1
    for pIdx, pngPath in enumerate(pngPaths):
        if not pngPath.exists():
            raise FileNotFoundError(f"Rendered score PNG not found: {pngPath}")
        arr = np.asarray(Image.open(pngPath).convert("L")) < 150
        h, w = arr.shape
        staves, sp = _detectStavesAndSpacePx(arr)
        systems = _groupStavesIntoSystems(staves, nStaves)
        splits = [
            _findSystemGapSplitY(arr, systems[i][1], systems[i + 1][0], sp)
            for i in range(len(systems) - 1)
        ]
        yPad = max(20, int(round(10.5 * sp)))
        xPad = max(8, int(round(1.0 * sp)))
        minBarW = max(40, int(round(7.5 * sp)))
        for sIdx, (sysT, sysB, sysStaves) in enumerate(systems):
            y0 = max(0, sysT - yPad) if sIdx == 0 else splits[sIdx - 1]
            y1 = min(h, sysB + yPad) if sIdx == len(systems) - 1 else splits[sIdx]
            xs = _detectBarlineCols(arr, sysT, sysB, sysStaves, sp)
            for k in range(len(xs) - 1):
                x0 = max(0, xs[k] - xPad)
                x1 = min(w, xs[k + 1] + xPad)
                if x1 - x0 < minBarW:
                    continue
                barBoxes[curBar] = BarBox(curBar, pIdx, sIdx, x0, y0, x1, y1)
                curBar += 1
    return barBoxes


def _groupContiguousBars(barBoxes: dict[int, BarBox], bars: list[int]) -> list[list[BarBox]]:
    groups: list[list[BarBox]] = []
    for b in bars:
        box = barBoxes.get(b)
        if box is None:
            continue
        if groups and groups[-1][0].pageIndex == box.pageIndex and groups[-1][0].systemIndex == box.systemIndex:
            groups[-1].append(box)
        else:
            groups.append([box])
    return groups


def renderBarsStrip(
    pngPaths: list[Path],
    barBoxes: dict[int, BarBox],
    bars: list[int],
    maxWidth: int = 1550,
) -> Image.Image:
    """Stitch contiguous same-system bars horizontally and different systems vertically without bleed."""
    groups = _groupContiguousBars(barBoxes, bars)
    if not groups:
        raise ValueError(f"None of requested bars {bars} found in barBoxes (mapped={len(barBoxes)})")
    pageCache: dict[int, Image.Image] = {}
    strips: list[Image.Image] = []
    for grp in groups:
        pIdx = grp[0].pageIndex
        pageImg = pageCache.setdefault(pIdx, Image.open(pngPaths[pIdx]).convert("RGB"))
        boxCoords = (
            min(g.x0 for g in grp), min(g.y0 for g in grp),
            max(g.x1 for g in grp), max(g.y1 for g in grp),
        )
        sub = pageImg.crop(boxCoords)
        if sub.width > maxWidth:
            sub = sub.resize((maxWidth, max(1, int(sub.height * maxWidth / float(sub.width)))), Image.Resampling.LANCZOS)
        strips.append(sub)
    outW = max(s.width for s in strips)
    gap = 12
    canvas = Image.new("RGB", (outW, sum(s.height for s in strips) + gap * (len(strips) - 1)), (242, 242, 242))
    y = 0
    for s in strips:
        canvas.paste(s, (0, y))
        y += s.height + gap
    return canvas


def stackGtVsRecImage(
    gtImg: Image.Image,
    recImg: Image.Image,
    gtLabel: str,
    recLabel: str,
) -> Image.Image:
    """Create a labeled top-vs-bottom `GT (green) vs REC (blue)` comparison image separated by a red bar."""
    w = max(gtImg.width, recImg.width)
    hdr, sep = 34, 20
    out = Image.new("RGB", (w, hdr + gtImg.height + sep + hdr + recImg.height), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, w, hdr], fill=(24, 90, 52))
    draw.text((16, 10), gtLabel, fill=(255, 255, 255))
    out.paste(gtImg, (0, hdr))
    ySep = hdr + gtImg.height
    draw.rectangle([0, ySep, w, ySep + sep], fill=(185, 28, 28))
    yRec = ySep + sep
    draw.rectangle([0, yRec, w, yRec + hdr], fill=(30, 58, 138))
    draw.text((16, yRec + 10), recLabel, fill=(255, 255, 255))
    out.paste(recImg, (0, yRec + hdr))
    return out


def generateE8AuditCrops(
    recPngPaths: list[Path],
    report: ForensicGateReport,
    outDir: Path,
    gtPngPaths: list[Path] | None = None,
    maxWidth: int = 1550,
    stavesPerSystem: int | None = None,
    xmlPath: Path | None = None,
) -> list[Path]:
    outDir.mkdir(parents=True, exist_ok=True)
    recBoxes = mapScorePagesMidpoint(recPngPaths, stavesPerSystem=stavesPerSystem, xmlPath=xmlPath)
    gtBoxes = mapScorePagesMidpoint(gtPngPaths, stavesPerSystem=stavesPerSystem, xmlPath=xmlPath) if gtPngPaths else None
    targets: list[tuple[str, list[int]]] = []
    for idx, b in enumerate(report.topWorstBars[:5]):
        lo = max(1, b)
        hi = min(report.totalBars, b + 1)
        targets.append((f"worst{idx + 1:02d}_B{lo:02d}_B{hi:02d}", list(dict.fromkeys([lo, hi]))))
    for idx, b in enumerate(report.anchorBars[:5]):
        lo = max(1, b)
        hi = min(report.totalBars, b + 1) if b < report.totalBars else b
        targets.append((f"anchor{idx + 1:02d}_B{lo:02d}_B{hi:02d}", list(dict.fromkeys([lo, hi]))))

    saved: list[Path] = []
    for stem, bars in targets:
        validRec = [b for b in bars if b in recBoxes]
        if not validRec:
            continue
        recStrip = renderBarsStrip(recPngPaths, recBoxes, validRec, maxWidth=maxWidth)
        if gtBoxes is not None and gtPngPaths is not None and all(b in gtBoxes for b in validRec):
            gtStrip = renderBarsStrip(gtPngPaths, gtBoxes, validRec, maxWidth=maxWidth)
            img = stackGtVsRecImage(
                gtStrip,
                recStrip,
                f"GROUND TRUTH - Bars {validRec[0]}..{validRec[-1]}",
                f"RECOVERED - Bars {validRec[0]}..{validRec[-1]}",
            )
        else:
            img = recStrip
        outPath = outDir / f"{stem}.png"
        img.save(outPath)
        saved.append(outPath)
    return saved
