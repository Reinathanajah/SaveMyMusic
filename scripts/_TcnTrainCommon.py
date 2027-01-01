"""Shared Dilated-TCN building blocks, BatchNorm folding, and calibration utilities for edge-head trainers."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from engine.dna.CorpusCatalog import isHeldOutPath

ROOT = Path(__file__).resolve().parent.parent
STEP_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
CORPUS_ROOTS: tuple[Path, ...] = (
    ROOT / "data/external_corpus",
    ROOT / "data/external_corpus_scaled",
    ROOT / "data/reference_scores",
)


def readMusicxmlRoot(path: Path) -> ET.Element | None:
    """Parse `.musicxml`, `.xml`, or compressed `.mxl` into an ElementTree root."""
    suf = path.suffix.lower()
    try:
        if suf == ".mxl":
            with zipfile.ZipFile(path, "r") as zf:
                rootFile: str | None = None
                if "META-INF/container.xml" in zf.namelist():
                    cRoot = ET.fromstring(zf.read("META-INF/container.xml"))
                    for rf in cRoot.iter():
                        if rf.tag.endswith("rootfile") and rf.attrib.get("full-path"):
                            rootFile = rf.attrib["full-path"]
                            break
                if rootFile is None or rootFile not in zf.namelist():
                    xmlNames = [
                        n for n in zf.namelist()
                        if n.lower().endswith((".xml", ".musicxml")) and not n.startswith("META-INF/")
                    ]
                    if not xmlNames:
                        return None
                    rootFile = xmlNames[0]
                return ET.fromstring(zf.read(rootFile))
        return ET.parse(path).getroot()
    except (ET.ParseError, OSError, KeyError, zipfile.BadZipFile):
        return None


def discoverCleanCorpusScores(roots: tuple[Path, ...] = CORPUS_ROOTS) -> list[tuple[str, Path]]:
    """Collect holdout-blocked, work-deduplicated `.musicxml`/`.mxl` files across clean local corpora."""
    from scripts.TrainTranskunAdapter import isTranskunHoldoutPath

    seenWork: set[str] = set()
    out: list[tuple[str, Path]] = []
    for root in roots:
        if not root.is_dir():
            continue
        for fp in sorted(root.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in (".musicxml", ".mxl"):
                continue
            if isHeldOutPath(str(fp)) or isTranskunHoldoutPath(str(fp)):
                continue
            wk = normWorkKey(fp)
            if wk in seenWork:
                continue
            seenWork.add(wk)
            out.append((wk, fp))
    return out

_COMPOSER_PREFIX_RE = re.compile(
    r"^(bach|chopin|liszt|mozart|mahler|extended_modern|beethoven|debussy|"
    r"schubert|schumann|brahms|haydn|ravel|scriabin|prokofiev)_[0-9]+_"
)


def parseXmlPitch(noteEl: ET.Element) -> int | None:
    pEl = noteEl.find("pitch")
    if pEl is None:
        return None
    step = pEl.findtext("step") or ""
    if step not in STEP_PC:
        return None
    octave = int(pEl.findtext("octave") or "4")
    alter = int(float(pEl.findtext("alter") or "0"))
    midi = (octave + 1) * 12 + STEP_PC[step] + alter
    return midi if 21 <= midi <= 108 else None


def normWorkKey(fp: Path) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", fp.stem.lower()).strip("_")
    return _COMPOSER_PREFIX_RE.sub("", cleaned)


class DilatedTcnBlock(nn.Module):
    def __init__(self, hid: int, dilation: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.dw = nn.Conv1d(hid, hid, kernel_size=3, padding=dilation, dilation=dilation, groups=hid)
        self.bn1 = nn.BatchNorm1d(hid)
        self.pw = nn.Conv1d(hid, hid, kernel_size=1)
        self.bn2 = nn.BatchNorm1d(hid)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.relu(self.bn1(self.dw(x)))
        z = self.drop(self.bn2(self.pw(z)))
        return x + z


def foldBnLinearTorch(lin: nn.Linear, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = (lin.weight * scale[:, None]).detach().cpu().float().contiguous()
    b = ((lin.bias - bn.running_mean) * scale + bn.bias).detach().cpu().float().contiguous()
    return w, b


def foldBnConvTorch(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = (conv.weight * scale[:, None, None]).detach().cpu().float().contiguous()
    b = ((conv.bias - bn.running_mean) * scale + bn.bias).detach().cpu().float().contiguous()
    return w, b


def foldBnLinearNumpy(lin: nn.Linear, bn: nn.BatchNorm1d) -> tuple[np.ndarray, np.ndarray]:
    w, b = foldBnLinearTorch(lin, bn)
    return np.ascontiguousarray(w.numpy().astype(np.float32)), np.ascontiguousarray(b.numpy().astype(np.float32))


def foldBnConvNumpy(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[np.ndarray, np.ndarray]:
    w, b = foldBnConvTorch(conv, bn)
    return np.ascontiguousarray(w.numpy().astype(np.float32)), np.ascontiguousarray(b.numpy().astype(np.float32))


def calibrateMulticlassTempAndBias(logits: np.ndarray, targets: np.ndarray, numClasses: int = 4) -> tuple[float, np.ndarray]:
    logT = torch.zeros(1, requires_grad=True, dtype=torch.float64)
    bias = torch.zeros(numClasses, requires_grad=True, dtype=torch.float64)
    lT = torch.from_numpy(logits.astype(np.float64))
    yT = torch.from_numpy(targets.astype(np.int64))
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.LBFGS([logT, bias], lr=0.25, max_iter=60)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        loss = ce((lT + bias) / torch.exp(logT).clamp(0.25, 4.0), yT)
        loss.backward()
        return loss

    opt.step(_closure)
    bCen = bias.detach().numpy()
    bCen = bCen - float(np.mean(bCen))
    return round(float(torch.exp(logT).clamp(0.25, 4.0).item()), 4), bCen.astype(np.float32)


def calibrateBinaryTempAndBias(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    logT = torch.zeros(1, requires_grad=True, dtype=torch.float64)
    bias = torch.zeros(1, requires_grad=True, dtype=torch.float64)
    lT = torch.from_numpy(logits.astype(np.float64))
    yT = torch.from_numpy(targets.astype(np.float64))
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS([logT, bias], lr=0.25, max_iter=50)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        loss = bce((lT + bias) / torch.exp(logT).clamp(0.25, 4.0), yT)
        loss.backward()
        return loss

    opt.step(_closure)
    return round(float(torch.exp(logT).clamp(0.25, 4.0).item()), 4), float(bias.detach().item())


def formatPerClassF1(preds: np.ndarray, tgts: np.ndarray, classNames: tuple[str, ...]) -> str:
    parts: list[str] = []
    for cIdx, name in enumerate(classNames):
        tp = int(np.sum((preds == cIdx) & (tgts == cIdx)))
        fp = int(np.sum((preds == cIdx) & (tgts != cIdx)))
        fn = int(np.sum((preds != cIdx) & (tgts == cIdx)))
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        parts.append(f"{name}={f1:.3f}")
    return " ".join(parts)
