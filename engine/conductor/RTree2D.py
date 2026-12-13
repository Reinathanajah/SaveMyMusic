from __future__ import annotations

import math
from dataclasses import dataclass, field

from engine.Schema import InstrumentationPreset, NoteEvent


@dataclass(frozen=True)
class Rect2D:
    """Axis-aligned 2D bounding box in (time_sec, instrument_rank) score space."""

    tMin: float
    tMax: float
    yMin: float
    yMax: float

    def intersects(self, other: "Rect2D") -> bool:
        return (
            self.tMin <= other.tMax
            and self.tMax >= other.tMin
            and self.yMin <= other.yMax
            and self.yMax >= other.yMin
        )

    @staticmethod
    def union(rects: list["Rect2D"]) -> "Rect2D":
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
    for inst in preset.instruments:
        grouped.setdefault(inst.family, []).append(inst.id)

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


class RTree2D:
    """
    Sort-Tile-Recursive (STR) 2D R-Tree over (time_sec, instrument_rank) note geometry.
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
        self.maxEntries = max(4, int(maxEntries))
        self.rankMap, self.familySpans = buildInstrumentRankMap(preset)
        famByInst = {i.id: i.family for i in preset.instruments}

        items: list[SpatialNoteItem] = []
        for idx, n in enumerate(notes):
            r = self.rankMap.get(n.instrumentId, 0)
            fam = famByInst.get(n.instrumentId, "strings")
            bbox = Rect2D(
                tMin=float(n.onsetSec),
                tMax=float(n.offsetSec),
                yMin=float(r),
                yMax=float(r),
            )
            items.append(
                SpatialNoteItem(
                    noteIndex=idx,
                    note=n,
                    instRank=r,
                    family=fam,
                    bbox=bbox,
                )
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
        n = len(items)
        if n <= m:
            return _RTreeNode(bbox=Rect2D.union([it.bbox for it in items]), items=items)

        # STR leaf packing: sort by time center, slice into sqrt(leaves) vertical strips,
        # then sort each strip by instrument rank
        numLeaves = int(math.ceil(n / float(m)))
        slicesPerDim = max(1, int(math.ceil(math.sqrt(numLeaves))))
        itemsByT = sorted(items, key=lambda it: 0.5 * (it.bbox.tMin + it.bbox.tMax))
        stripSize = slicesPerDim * m

        leaves: list[_RTreeNode] = []
        for i in range(0, n, stripSize):
            strip = itemsByT[i : i + stripSize]
            strip.sort(key=lambda it: (it.instRank, it.bbox.tMin))
            for j in range(0, len(strip), m):
                chunk = strip[j : j + m]
                leaves.append(_RTreeNode(bbox=Rect2D.union([it.bbox for it in chunk]), items=chunk))

        # Build internal levels bottom-up
        nodes = leaves
        while len(nodes) > 1:
            nodes.sort(key=lambda nd: (0.5 * (nd.bbox.tMin + nd.bbox.tMax), nd.bbox.yMin))
            parents: list[_RTreeNode] = []
            for i in range(0, len(nodes), m):
                group = nodes[i : i + m]
                parents.append(
                    _RTreeNode(
                        bbox=Rect2D.union([c.bbox for c in group]),
                        children=group,
                    )
                )
            nodes = parents
        return nodes[0]

    def queryRect(self, tMin: float, tMax: float, yMin: float, yMax: float) -> list[SpatialNoteItem]:
        """Return all SpatialNoteItems intersecting the 2D query box in O(log N + k)."""
        if self.root is None:
            return []
        q = Rect2D(tMin=tMin, tMax=tMax, yMin=yMin, yMax=yMax)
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
        hits.sort(key=lambda it: (it.note.onsetSec, it.instRank, -it.note.midiPitch))
        return hits

    def queryTimeCircle(
        self,
        tCenter: float,
        radiusSec: float,
        instrumentId: str,
    ) -> list[SpatialNoteItem]:
        """Horizontal temporal circle query along a single instrument staff."""
        r = self.rankMap.get(instrumentId)
        if r is None:
            return []
        return self.queryRect(tCenter - radiusSec, tCenter + radiusSec, float(r), float(r))

    def queryEnsembleCircle(
        self,
        tCenter: float,
        radiusSec: float,
        family: str,
    ) -> list[SpatialNoteItem]:
        """Vertical ensemble circle query across all instruments in a given orchestral family."""
        span = self.familySpans.get(family)
        if span is None:
            return []
        return self.queryRect(
            tCenter - radiusSec,
            tCenter + radiusSec,
            float(span[0]),
            float(span[1]),
        )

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
