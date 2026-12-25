from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from engine.Schema import InstrumentationPreset, NoteEvent, RopeSlice

_NMF_SOURCES: frozenset[str] = frozenset({"nmf"})
_VALID_DEPTHS: tuple[int, ...] = (1, 2, 3)


def buildFamilyHierarchy(preset: InstrumentationPreset) -> dict[str, list[str]]:
    """Group unique instrument IDs by orchestral family (depth axis of the Adaptive Rope-Tree)."""
    families: dict[str, list[str]] = {}
    seen: set[str] = set()
    for inst in preset.instruments:
        if inst.id not in seen:
            seen.add(inst.id)
            families.setdefault(inst.family, []).append(inst.id)
    return families


def _cloneSlice(s: RopeSlice) -> RopeSlice:
    return s.model_copy(
        update={
            "notes": [n.model_copy() for n in s.notes],
            "activeFamilies": list(s.activeFamilies),
        }
    )


def _requireFiniteNonNeg(name: str, val: float) -> float:
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")
    return f


def _requireValidDepth(name: str, val: int) -> Literal[1, 2, 3]:
    if isinstance(val, bool) or val not in _VALID_DEPTHS:
        raise ValueError(f"{name} must be one of (1, 2, 3), got {val!r}")
    return val  # type: ignore[return-value]


def _validateSliceIndexArg(sliceIndex: int) -> int:
    if isinstance(sliceIndex, bool) or not isinstance(sliceIndex, int):
        raise TypeError(f"sliceIndex must be an int (not bool), got {type(sliceIndex).__name__}")
    return sliceIndex


@dataclass
class RopeNode:
    """Internal or leaf node of a balanced O(log N) Adaptive Rope-Tree over bar slices."""

    startSec: float
    endSec: float
    startMeasure: int
    endMeasure: int
    minSliceIndex: int = 0
    maxSliceIndex: int = 0
    leafCount: int = 1
    dirtyCount: int = 0
    maxResidual: float = 0.0
    sliceData: RopeSlice | None = None
    left: "RopeNode | None" = None
    right: "RopeNode | None" = None

    @property
    def isLeaf(self) -> bool:
        return self.sliceData is not None

    def _recomputeInternalAggregates(self, children: list["RopeNode"]) -> None:
        first = children[0]
        minS, maxE = first.startSec, first.endSec
        minM, maxM = first.startMeasure, first.endMeasure
        minIdx, maxIdx = first.minSliceIndex, first.maxSliceIndex
        leafCnt = dirtyCnt = 0
        maxRes = 0.0
        for c in children:
            minS = min(minS, c.startSec)
            maxE = max(maxE, c.endSec)
            minM = min(minM, c.startMeasure)
            maxM = max(maxM, c.endMeasure)
            minIdx = min(minIdx, c.minSliceIndex)
            maxIdx = max(maxIdx, c.maxSliceIndex)
            leafCnt += c.leafCount
            dirtyCnt += c.dirtyCount
            maxRes = max(maxRes, _requireFiniteNonNeg("maxResidual", c.maxResidual))
        self.startSec, self.endSec = minS, maxE
        self.startMeasure, self.endMeasure = minM, maxM
        self.minSliceIndex, self.maxSliceIndex = minIdx, maxIdx
        self.leafCount, self.dirtyCount, self.maxResidual = leafCnt, dirtyCnt, maxRes

    def recomputeAggregates(self) -> None:
        if self.isLeaf and self.sliceData is not None:
            s = self.sliceData
            res = _requireFiniteNonNeg("cqtResidual", s.cqtResidual)
            if not (math.isfinite(s.startSec) and math.isfinite(s.endSec)):
                raise ValueError(f"Non-finite slice time bounds: [{s.startSec}, {s.endSec}]")
            self.startSec, self.endSec = float(s.startSec), float(s.endSec)
            self.startMeasure, self.endMeasure = int(s.startMeasure), int(s.endMeasure)
            self.minSliceIndex = self.maxSliceIndex = int(s.sliceIndex)
            self.leafCount = 1
            self.dirtyCount = 1 if s.dirty else 0
            self.maxResidual = res if s.dirty else 0.0
            return

        children = [c for c in (self.left, self.right) if c is not None]
        if not children:
            self.leafCount = self.dirtyCount = 0
            self.maxResidual = 0.0
            return
        self._recomputeInternalAggregates(children)


def _mergeNoteMetadata(prevNote: NoteEvent, incoming: NoteEvent) -> NoteEvent:
    newOffset = max(prevNote.offsetSec, incoming.offsetSec)
    newVel = max(prevNote.velocity, incoming.velocity)
    newConf = max(prevNote.confidence, incoming.confidence)
    newRawVel = max(prevNote.rawVelocity or prevNote.velocity, incoming.rawVelocity or incoming.velocity)
    newRawDur = max(1e-6, round(newOffset - prevNote.onsetSec, 6))
    newArt = "none" if (prevNote.articulation == "staccato" and newRawDur >= 0.50) else prevNote.articulation
    return prevNote.model_copy(
        update={
            "offsetSec": newOffset,
            "velocity": newVel,
            "confidence": newConf,
            "rawVelocity": newRawVel,
            "rawDurationSec": newRawDur,
            "articulation": newArt,
        }
    )


class RopeTree:
    """
    Balanced O(log N) Rope-Tree spanning 2-4 bar time slices (breadth) and
    orchestral family/instrument expansion depth (depth).
    """

    def __init__(
        self,
        root: RopeNode | None,
        familyHierarchy: dict[str, list[str]],
        maxDepth: Literal[1, 2, 3] = 3,
    ) -> None:
        self.root = root
        self.familyHierarchy = familyHierarchy
        self.maxDepth: Literal[1, 2, 3] = _requireValidDepth("maxDepth", maxDepth)

    @classmethod
    def fromSlices(
        cls,
        slices: list[RopeSlice],
        preset: InstrumentationPreset,
        maxDepth: Literal[1, 2, 3] = 3,
    ) -> "RopeTree":
        effMaxDepth = _requireValidDepth("maxDepth", maxDepth)
        hierarchy = buildFamilyHierarchy(preset)
        if not slices:
            return cls(root=None, familyHierarchy=hierarchy, maxDepth=effMaxDepth)
        seenIds: set[int] = set()
        copied: list[RopeSlice] = []
        for s in slices:
            if s.sliceIndex < 0 or s.sliceIndex in seenIds:
                raise ValueError(f"Duplicate or negative sliceIndex in RopeTree.fromSlices: {s.sliceIndex}")
            seenIds.add(s.sliceIndex)
            copied.append(_cloneSlice(s))
        ordered = sorted(copied, key=lambda s: s.sliceIndex)
        root = cls._buildRecursive(ordered)
        return cls(root=root, familyHierarchy=hierarchy, maxDepth=effMaxDepth)

    @classmethod
    def _buildRecursive(cls, slices: list[RopeSlice]) -> RopeNode:
        if len(slices) == 1:
            s = slices[0]
            node = RopeNode(
                startSec=s.startSec,
                endSec=s.endSec,
                startMeasure=s.startMeasure,
                endMeasure=s.endMeasure,
                minSliceIndex=s.sliceIndex,
                maxSliceIndex=s.sliceIndex,
                sliceData=s,
            )
            node.recomputeAggregates()
            return node

        mid = len(slices) // 2
        left = cls._buildRecursive(slices[:mid])
        right = cls._buildRecursive(slices[mid:])
        parent = RopeNode(
            startSec=min(left.startSec, right.startSec),
            endSec=max(left.endSec, right.endSec),
            startMeasure=min(left.startMeasure, right.startMeasure),
            endMeasure=max(left.endMeasure, right.endMeasure),
            minSliceIndex=min(left.minSliceIndex, right.minSliceIndex),
            maxSliceIndex=max(left.maxSliceIndex, right.maxSliceIndex),
            left=left,
            right=right,
        )
        parent.recomputeAggregates()
        return parent

    def __len__(self) -> int:
        return self.root.leafCount if self.root is not None else 0

    @property
    def dirtyCount(self) -> int:
        return self.root.dirtyCount if self.root is not None else 0

    @property
    def height(self) -> int:
        def _h(node: RopeNode | None) -> int:
            if node is None:
                return 0
            if node.isLeaf:
                return 1
            return 1 + max(_h(node.left), _h(node.right))

        return _h(self.root)

    def findSliceAtTime(self, tSec: float) -> tuple[RopeSlice | None, int]:
        """O(log N) time lookup returning `(matching RopeSlice copy | None, treeHopsVisited)`."""
        t = float(tSec)
        if self.root is None or not math.isfinite(t):
            return None, 0
        if t < self.root.startSec or t >= self.root.endSec:
            return None, 1

        node: RopeNode | None = self.root
        hops = 0
        while node is not None:
            hops += 1
            if node.isLeaf and node.sliceData is not None:
                s = node.sliceData
                if s.startSec <= t < s.endSec:
                    return _cloneSlice(s), hops
                return None, hops
            left, right = node.left, node.right
            if left is not None and left.startSec <= t < left.endSec:
                node = left
            elif right is not None and right.startSec <= t < right.endSec:
                node = right
            else:
                return None, hops
        return None, hops

    def getSlice(self, sliceIndex: int) -> tuple[RopeSlice, int]:
        """O(log N) exact `sliceIndex` lookup returning a defensive copy of `RopeSlice`."""
        target = _validateSliceIndexArg(sliceIndex)
        if self.root is None or target < self.root.minSliceIndex or target > self.root.maxSliceIndex:
            raise IndexError(f"sliceIndex {target} not found in RopeTree (size={len(self)})")
        node: RopeNode | None = self.root
        hops = 0
        while node is not None:
            hops += 1
            if node.isLeaf and node.sliceData is not None:
                if node.sliceData.sliceIndex != target:
                    raise IndexError(f"sliceIndex {target} not found in RopeTree (size={len(self)})")
                return _cloneSlice(node.sliceData), hops
            if node.left is not None and target <= node.left.maxSliceIndex:
                node = node.left
            elif node.right is not None:
                node = node.right
            else:
                break
        raise IndexError(f"sliceIndex {target} not found in RopeTree (size={len(self)})")

    @staticmethod
    def _validateSlicePatch(
        notes: list[NoteEvent] | None,
        cqtResidual: float | None,
        depthLevel: Literal[1, 2, 3] | None,
        tuttiDensity: float | None,
    ) -> tuple[list[NoteEvent] | None, float | None, Literal[1, 2, 3] | None, float | None]:
        cleanNotes = [n.model_copy() for n in notes] if notes is not None else None
        cleanRes = _requireFiniteNonNeg("cqtResidual", cqtResidual) if cqtResidual is not None else None
        cleanDepth = _requireValidDepth("depthLevel", depthLevel) if depthLevel is not None else None
        cleanTutti: float | None = None
        if tuttiDensity is not None:
            td = float(tuttiDensity)
            if not math.isfinite(td):
                raise ValueError(f"tuttiDensity must be finite, got {tuttiDensity!r}")
            cleanTutti = max(0.0, min(1.0, td))
        return cleanNotes, cleanRes, cleanDepth, cleanTutti

    @classmethod
    def _applySlicePatch(
        cls,
        s: RopeSlice,
        notes: list[NoteEvent] | None,
        cqtResidual: float | None,
        dirty: bool | None,
        depthLevel: Literal[1, 2, 3] | None,
        tuttiDensity: float | None,
        activeFamilies: list[str] | None,
        incrementIter: bool,
    ) -> RopeSlice:
        # Validate all fields before mutating s (transactional)
        cleanNotes, cleanRes, cleanDepth, cleanTutti = cls._validateSlicePatch(
            notes, cqtResidual, depthLevel, tuttiDensity
        )
        cleanFamilies = list(activeFamilies) if activeFamilies is not None else None
        if cleanNotes is not None:
            s.notes = cleanNotes
        if cleanRes is not None:
            s.cqtResidual = cleanRes
        if dirty is not None:
            s.dirty = bool(dirty)
        if cleanDepth is not None:
            s.depthLevel = cleanDepth
        if cleanTutti is not None:
            s.tuttiDensity = cleanTutti
        if cleanFamilies is not None:
            s.activeFamilies = cleanFamilies
        if incrementIter:
            s.iterations += 1
        return s

    def updateSlice(
        self,
        sliceIndex: int,
        *,
        notes: list[NoteEvent] | None = None,
        cqtResidual: float | None = None,
        dirty: bool | None = None,
        depthLevel: Literal[1, 2, 3] | None = None,
        tuttiDensity: float | None = None,
        activeFamilies: list[str] | None = None,
        incrementIter: bool = False,
    ) -> RopeSlice:
        """O(log N) exact `sliceIndex` update with transactional validation & bottom-up propagation."""
        target = _validateSliceIndexArg(sliceIndex)
        if self.root is None or target < self.root.minSliceIndex or target > self.root.maxSliceIndex:
            raise IndexError(f"sliceIndex {target} not found in RopeTree (size={len(self)})")

        def _walk(node: RopeNode) -> RopeSlice:
            if node.isLeaf and node.sliceData is not None:
                if node.sliceData.sliceIndex != target:
                    raise IndexError(f"sliceIndex {target} not found in RopeTree (size={len(self)})")
                s = self._applySlicePatch(
                    node.sliceData, notes, cqtResidual, dirty, depthLevel, tuttiDensity, activeFamilies, incrementIter
                )
                node.recomputeAggregates()
                return _cloneSlice(s)
            if node.left is not None and target <= node.left.maxSliceIndex:
                updated = _walk(node.left)
            elif node.right is not None:
                updated = _walk(node.right)
            else:
                raise IndexError(f"sliceIndex {target} not found in RopeTree (size={len(self)})")
            node.recomputeAggregates()
            return updated

        return _walk(self.root)

    def getDirtySlicesPrioritized(self, limit: int | None = None) -> list[RopeSlice]:
        """Traverse only dirty subtrees and return defensive copies sorted descending by `cqtResidual`."""
        if limit is not None:
            if isinstance(limit, bool) or int(limit) < 0:
                raise ValueError(f"limit must be >= 0, got {limit!r}")
        dirtyLeaves: list[RopeSlice] = []

        def _collect(node: RopeNode | None) -> None:
            if node is None or node.dirtyCount == 0:
                return
            if node.isLeaf and node.sliceData is not None:
                if node.sliceData.dirty:
                    dirtyLeaves.append(_cloneSlice(node.sliceData))
                return
            _collect(node.left)
            _collect(node.right)

        _collect(self.root)
        dirtyLeaves.sort(key=lambda s: (-s.cqtResidual, s.sliceIndex))
        return dirtyLeaves[:limit] if limit is not None else dirtyLeaves

    def allSlices(self) -> list[RopeSlice]:
        out: list[RopeSlice] = []

        def _inorder(node: RopeNode | None) -> None:
            if node is None:
                return
            if node.isLeaf and node.sliceData is not None:
                out.append(_cloneSlice(node.sliceData))
                return
            _inorder(node.left)
            _inorder(node.right)

        _inorder(self.root)
        return out

    def expandDepth(
        self, sliceIndex: int, maxDepth: Literal[1, 2, 3] | None = None,
    ) -> Literal[1, 2, 3]:
        effMax = self.maxDepth if maxDepth is None else _requireValidDepth("maxDepth", maxDepth)
        s, _ = self.getSlice(sliceIndex)
        newDepth: Literal[1, 2, 3] = min(effMax, max(1, s.depthLevel + 1))  # type: ignore[assignment]
        self.updateSlice(sliceIndex, depthLevel=newDepth)
        return newDepth

    def contractDepth(self, sliceIndex: int) -> Literal[1, 2, 3]:
        s, _ = self.getSlice(sliceIndex)
        newDepth: Literal[1, 2, 3] = 1 if s.depthLevel <= 2 else 2
        self.updateSlice(sliceIndex, depthLevel=newDepth)
        return newDepth

    @staticmethod
    def _classifyFlattenMerge(
        prevSIdx: int,
        prevSEnd: float,
        origOffset: float,
        prevNote: NoteEvent,
        sIdx: int,
        sStart: float,
        note: NoteEvent,
        tol: float,
    ) -> tuple[bool, bool]:
        if prevSIdx == sIdx:
            return False, False
        bothNmf = (prevNote.source in _NMF_SOURCES) and (note.source in _NMF_SOURCES)
        isCrossBoundary = (
            bothNmf
            and abs(sStart - prevSEnd) <= tol
            and abs(note.onsetSec - sStart) <= tol
            and prevNote.offsetSec >= (prevSEnd - tol)
            and (prevNote.offsetSec - prevNote.onsetSec) >= 0.08
        )
        isNearDuplicate = (
            abs(note.onsetSec - prevNote.onsetSec) <= 0.025
            and abs(note.offsetSec - origOffset) <= 0.06
        )
        return isCrossBoundary, isNearDuplicate

    def flattenNotes(self, boundaryStitchTolSec: float = 0.035) -> list[NoteEvent]:
        """
        Merge all slice notes into a chronologically ordered list:
          - Stitches ONLY genuine adjacent NMF slice-boundary splits (no gap, non-grace note >= 80ms)
          - Deduplicates cross-slice overlaps using `(instrumentId, midiPitch, voice, isAdvisoryRedNote)`
            with frozen anchor offsets (no cascading drift, never drops black notes or cross-voice unisons)
        """
        tol = _requireFiniteNonNeg("boundaryStitchTolSec", boundaryStitchTolSec)
        tagged: list[tuple[int, float, float, NoteEvent]] = []
        for s in self.allSlices():
            for n in s.notes:
                if not (math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec)):
                    raise ValueError(f"Non-finite note timing in slice {s.sliceIndex}: {n}")
                tagged.append((s.sliceIndex, s.startSec, s.endSec, n.model_copy()))

        tagged.sort(key=lambda x: (x[3].instrumentId, x[3].midiPitch, x[3].voice, bool(x[3].isAdvisoryRedNote), x[3].onsetSec, x[0]))

        stitched: list[NoteEvent] = []
        lastByKey: dict[tuple[str, int, int, bool], tuple[int, float, float, int]] = {}
        for sIdx, sStart, sEnd, note in tagged:
            key = (note.instrumentId, note.midiPitch, note.voice, bool(note.isAdvisoryRedNote))
            prev = lastByKey.get(key)
            if prev is not None:
                prevSIdx, prevSEnd, origOffset, pos = prev
                isCross, isDup = self._classifyFlattenMerge(prevSIdx, prevSEnd, origOffset, stitched[pos], sIdx, sStart, note, tol)
                if isCross or isDup:
                    stitched[pos] = _mergeNoteMetadata(stitched[pos], note)
                    if isCross:
                        lastByKey[key] = (sIdx, sEnd, stitched[pos].offsetSec, pos)
                    continue
            pos = len(stitched)
            stitched.append(note)
            lastByKey[key] = (sIdx, sEnd, note.offsetSec, pos)

        stitched.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))
        return stitched
