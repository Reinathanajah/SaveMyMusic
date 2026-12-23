from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, TypeVar

from engine.Schema import InstrumentationPreset, NoteEvent

_T = TypeVar("_T")


@dataclass(frozen=True)
class Rect2D:
    """Axis-aligned 2D bounding box in (timeSec, instRank) score space."""

    tMin: float
    tMax: float
    yMin: float
    yMax: float

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.tMin)
            and math.isfinite(self.tMax)
            and math.isfinite(self.yMin)
            and math.isfinite(self.yMax)
        ):
            raise ValueError(
                f"Rect2D bounds must be finite, got ({self.tMin}, {self.tMax}, {self.yMin}, {self.yMax})"
            )
        if self.tMin > self.tMax or self.yMin > self.yMax:
            raise ValueError(
                f"Rect2D requires tMin<=tMax and yMin<=yMax, got t=[{self.tMin},{self.tMax}], y=[{self.yMin},{self.yMax}]"
            )

    def intersects(self, other: "Rect2D") -> bool:
        return (
            self.tMin <= other.tMax
            and self.tMax >= other.tMin
            and self.yMin <= other.yMax
            and self.yMax >= other.yMin
        )

    @staticmethod
    def union(rects: list["Rect2D"]) -> "Rect2D":
        if not rects:
            raise ValueError("Rect2D.union requires at least one rectangle")
        return Rect2D(
            tMin=min(r.tMin for r in rects),
            tMax=max(r.tMax for r in rects),
            yMin=min(r.yMin for r in rects),
            yMax=max(r.yMax for r in rects),
        )


@dataclass
class SpatialNoteItem:
    noteIndex: int
    note: NoteEvent
    instRank: int
    family: str
    bbox: Rect2D


@dataclass
class _RTreeNode:
    bbox: Rect2D
    children: list["_RTreeNode"] = field(default_factory=list)
    items: list[SpatialNoteItem] = field(default_factory=list)

    @property
    def isLeaf(self) -> bool:
        return len(self.children) == 0


def buildInstrumentRankMap(
    preset: InstrumentationPreset,
) -> tuple[dict[str, int], dict[str, tuple[int, int]]]:
    """
    Assign contiguous vertical 2D Y-ranks grouped by orchestral family
    (woodwinds -> brass -> percussion -> keyboard -> strings) so vertical
    R-Tree sweeps query exact family spans cleanly.
    """
    familyOrder = ("woodwinds", "brass", "percussion", "keyboard", "strings")
    grouped: dict[str, list[str]] = {}
    seenIds: set[str] = set()
    for inst in preset.instruments:
        instId = str(inst.id).strip()
        fam = str(inst.family).strip().lower()
        if not instId or not fam:
            raise ValueError(f"Instrument id and family must be non-empty, got id={inst.id!r}, family={inst.family!r}")
        if instId in seenIds:
            raise ValueError(f"Duplicate instrument id {instId!r} in preset")
        seenIds.add(instId)
        grouped.setdefault(fam, []).append(instId)

    rankMap: dict[str, int] = {}
    familySpans: dict[str, tuple[int, int]] = {}
    cursor = 0
    orderedFams = [f for f in familyOrder if f in grouped] + [
        f for f in grouped if f not in familyOrder
    ]
    for fam in orderedFams:
        startR = cursor
        for instId in grouped[fam]:
            rankMap[instId] = cursor
            cursor += 1
        familySpans[fam] = (startR, cursor - 1)
    return rankMap, familySpans


def _packStrLevel(
    entries: list[_T],
    getBbox: Callable[[_T], Rect2D],
    makeNode: Callable[[list[_T]], _RTreeNode],
    maxEntries: int,
) -> list[_RTreeNode]:
    """Apply full 2D Sort-Tile-Recursive (STR) strip tiling preserving both T and Y locality."""
    n = len(entries)
    if n <= maxEntries:
        return [makeNode(entries)]
    numNodes = int(math.ceil(n / float(maxEntries)))
    slicesPerDim = max(1, int(math.ceil(math.sqrt(numNodes))))
    byTime = sorted(entries, key=lambda e: 0.5 * (getBbox(e).tMin + getBbox(e).tMax))
    stripSize = slicesPerDim * maxEntries

    packed: list[_RTreeNode] = []
    for i in range(0, n, stripSize):
        strip = byTime[i : i + stripSize]
        strip.sort(key=lambda e: (0.5 * (getBbox(e).yMin + getBbox(e).yMax), getBbox(e).tMin))
        for j in range(0, len(strip), maxEntries):
            packed.append(makeNode(strip[j : j + maxEntries]))
    return packed


class RTree2D:
    """
    Sort-Tile-Recursive (STR) 2D R-Tree over (timeSec, instRank) note geometry.
    Powers the dual-circle Conductor pass:
      - Circle 1 (horizontal temporal sweep): hairpins & tempo curves
      - Circle 2 (vertical ensemble sweep): same-family dynamic promotion
    """

    def __init__(
        self,
        notes: list[NoteEvent],
        preset: InstrumentationPreset,
        maxEntries: int = 8,
    ) -> None:
        if isinstance(maxEntries, bool) or not math.isfinite(float(maxEntries)):
            raise ValueError(f"maxEntries must be a finite integer, got {maxEntries!r}")
        self.maxEntries = max(4, min(64, int(maxEntries)))
        self.rankMap, self.familySpans = buildInstrumentRankMap(preset)
        self.famByInst: dict[str, str] = {
            str(i.id).strip(): str(i.family).strip().lower() for i in preset.instruments
        }

        items: list[SpatialNoteItem] = []
        self.unmappedIndices: list[int] = []
        for idx, n in enumerate(notes):
            tMin = float(n.onsetSec)
            tMax = float(n.offsetSec)
            if not math.isfinite(tMin) or not math.isfinite(tMax) or tMin > tMax:
                raise ValueError(f"Invalid note bounds at index {idx}: onset={tMin}, offset={tMax}")
            instId = str(n.instrumentId).strip()
            r = self.rankMap.get(instId)
            if r is None:
                # Never inject unregistered instruments into Rank-0 / first family
                self.unmappedIndices.append(idx)
                continue
            fam = self.famByInst[instId]
            bbox = Rect2D(tMin=tMin, tMax=tMax, yMin=float(r), yMax=float(r))
            items.append(
                SpatialNoteItem(noteIndex=idx, note=n, instRank=r, family=fam, bbox=bbox)
            )

        self._count = len(items)
        self.root: _RTreeNode | None = self._bulkLoadStr(items) if items else None

    def __len__(self) -> int:
        return self._count

    @property
    def height(self) -> int:
        def _h(node: _RTreeNode | None) -> int:
            if node is None:
                return 0
            if node.isLeaf:
                return 1
            return 1 + max(_h(c) for c in node.children)

        return _h(self.root)

    def _bulkLoadStr(self, items: list[SpatialNoteItem]) -> _RTreeNode:
        m = self.maxEntries
        nodes = _packStrLevel(
            items,
            getBbox=lambda it: it.bbox,
            makeNode=lambda chunk: _RTreeNode(bbox=Rect2D.union([it.bbox for it in chunk]), items=chunk),
            maxEntries=m,
        )
        while len(nodes) > 1:
            nodes = _packStrLevel(
                nodes,
                getBbox=lambda nd: nd.bbox,
                makeNode=lambda grp: _RTreeNode(bbox=Rect2D.union([c.bbox for c in grp]), children=grp),
                maxEntries=m,
            )
        return nodes[0]

    def queryRect(self, tMin: float, tMax: float, yMin: float, yMax: float) -> list[SpatialNoteItem]:
        """Return all SpatialNoteItems intersecting the validated 2D query box, sorted deterministically."""
        q = Rect2D(tMin=float(tMin), tMax=float(tMax), yMin=float(yMin), yMax=float(yMax))
        if self.root is None:
            return []
        hits: list[SpatialNoteItem] = []

        def _search(node: _RTreeNode) -> None:
            if not node.bbox.intersects(q):
                return
            if node.isLeaf:
                for it in node.items:
                    if it.bbox.intersects(q):
                        hits.append(it)
            else:
                for child in node.children:
                    _search(child)

        _search(self.root)
        hits.sort(
            key=lambda it: (
                it.bbox.tMin,
                it.instRank,
                -it.note.midiPitch,
                getattr(it.note, "voice", 1),
                it.noteIndex,
            )
        )
        return hits

    def queryInstrumentRange(self, tStart: float, tEnd: float, instrumentId: str) -> list[SpatialNoteItem]:
        """Exact [tStart, tEnd] range query along a single instrument staff (no center/radius drift)."""
        t0, t1 = float(tStart), float(tEnd)
        if not math.isfinite(t0) or not math.isfinite(t1) or t0 > t1:
            raise ValueError(f"Invalid query time range [{t0}, {t1}]")
        r = self.rankMap.get(instrumentId)
        if r is None:
            return []
        return [
            it
            for it in self.queryRect(t0, t1, float(r), float(r))
            if it.note.instrumentId == instrumentId
        ]

    def queryFamilyRange(self, tStart: float, tEnd: float, family: str) -> list[SpatialNoteItem]:
        """Exact [tStart, tEnd] range query across all instruments in a normalized orchestral family."""
        t0, t1 = float(tStart), float(tEnd)
        if not math.isfinite(t0) or not math.isfinite(t1) or t0 > t1:
            raise ValueError(f"Invalid query time range [{t0}, {t1}]")
        famKey = str(family).strip().lower()
        span = self.familySpans.get(famKey)
        if span is None:
            return []
        return [
            it
            for it in self.queryRect(t0, t1, float(span[0]), float(span[1]))
            if it.family == famKey
        ]

    def queryTimeCircle(
        self,
        tCenter: float,
        radiusSec: float,
        instrumentId: str,
    ) -> list[SpatialNoteItem]:
        """Horizontal temporal sweep along a single instrument staff."""
        tc, rad = float(tCenter), float(radiusSec)
        if not math.isfinite(tc) or not math.isfinite(rad) or rad < 0.0:
            raise ValueError(f"Invalid queryTimeCircle args: tCenter={tc}, radiusSec={rad}")
        return self.queryInstrumentRange(tc - rad, tc + rad, instrumentId)

    def queryEnsembleCircle(
        self,
        tCenter: float,
        radiusSec: float,
        family: str,
    ) -> list[SpatialNoteItem]:
        """Vertical ensemble sweep across all instruments in a given orchestral family."""
        tc, rad = float(tCenter), float(radiusSec)
        if not math.isfinite(tc) or not math.isfinite(rad) or rad < 0.0:
            raise ValueError(f"Invalid queryEnsembleCircle args: tCenter={tc}, radiusSec={rad}")
        return self.queryFamilyRange(tc - rad, tc + rad, family)

    def queryDualCircle(
        self,
        tCenter: float,
        timeRadiusSec: float,
        verticalRadiusSec: float,
        instrumentId: str,
        family: str,
    ) -> tuple[list[SpatialNoteItem], list[SpatialNoteItem]]:
        """Execute orthogonal temporal (Circle 1) and vertical-family (Circle 2) R-Tree queries."""
        horiz = self.queryTimeCircle(tCenter, timeRadiusSec, instrumentId)
        vert = self.queryEnsembleCircle(tCenter, verticalRadiusSec, family)
        return horiz, vert
