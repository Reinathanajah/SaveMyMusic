from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from engine.Schema import InstrumentationPreset, NoteEvent, RopeSlice


def buildFamilyHierarchy(preset: InstrumentationPreset) -> dict[str, list[str]]:
    """Group instrument IDs by orchestral family (depth axis of the Adaptive Rope-Tree)."""
    families: dict[str, list[str]] = {}
    for inst in preset.instruments:
        families.setdefault(inst.family, []).append(inst.id)
    return families


@dataclass
class RopeNode:
    """Internal or leaf node of a balanced O(log N) Adaptive Rope-Tree over bar slices."""

    startSec: float
    endSec: float
    startMeasure: int
    endMeasure: int
    leafCount: int = 1
    dirtyCount: int = 0
    maxResidual: float = 0.0
    sliceData: RopeSlice | None = None
    left: "RopeNode | None" = None
    right: "RopeNode | None" = None

    @property
    def isLeaf(self) -> bool:
        return self.sliceData is not None

    def recomputeAggregates(self) -> None:
        if self.isLeaf and self.sliceData is not None:
            self.startSec = self.sliceData.startSec
            self.endSec = self.sliceData.endSec
            self.startMeasure = self.sliceData.startMeasure
            self.endMeasure = self.sliceData.endMeasure
            self.leafCount = 1
            self.dirtyCount = 1 if self.sliceData.dirty else 0
            self.maxResidual = self.sliceData.cqtResidual if self.sliceData.dirty else 0.0
            return

        children = [c for c in (self.left, self.right) if c is not None]
        if not children:
            return
        self.startSec = children[0].startSec
        self.endSec = children[-1].endSec
        self.startMeasure = children[0].startMeasure
        self.endMeasure = children[-1].endMeasure
        self.leafCount = sum(c.leafCount for c in children)
        self.dirtyCount = sum(c.dirtyCount for c in children)
        self.maxResidual = max((c.maxResidual for c in children), default=0.0)


class RopeTree:
    """
    Balanced O(log N) Rope-Tree spanning 2-4 bar time slices (breadth) and
    orchestral family/instrument expansion depth (depth).
    """

    def __init__(self, root: RopeNode | None, familyHierarchy: dict[str, list[str]]) -> None:
        self.root = root
        self.familyHierarchy = familyHierarchy

    @classmethod
    def fromSlices(
        cls,
        slices: list[RopeSlice],
        preset: InstrumentationPreset,
    ) -> "RopeTree":
        hierarchy = buildFamilyHierarchy(preset)
        if not slices:
            return cls(root=None, familyHierarchy=hierarchy)
        ordered = sorted(slices, key=lambda s: s.sliceIndex)
        root = cls._buildRecursive(ordered)
        return cls(root=root, familyHierarchy=hierarchy)

    @classmethod
    def _buildRecursive(cls, slices: list[RopeSlice]) -> RopeNode:
        if len(slices) == 1:
            s = slices[0]
            node = RopeNode(
                startSec=s.startSec,
                endSec=s.endSec,
                startMeasure=s.startMeasure,
                endMeasure=s.endMeasure,
                sliceData=s,
            )
            node.recomputeAggregates()
            return node

        mid = len(slices) // 2
        left = cls._buildRecursive(slices[:mid])
        right = cls._buildRecursive(slices[mid:])
        parent = RopeNode(
            startSec=left.startSec,
            endSec=right.endSec,
            startMeasure=left.startMeasure,
            endMeasure=right.endMeasure,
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
        """O(log N) time lookup returning (matching RopeSlice, tree_hops_visited)."""
        node = self.root
        hops = 0
        while node is not None:
            hops += 1
            if node.isLeaf:
                return node.sliceData, hops
            if node.left is not None and tSec < node.left.endSec:
                node = node.left
            elif node.right is not None:
                node = node.right
            else:
                node = node.left
        return None, hops

    def getSlice(self, sliceIndex: int) -> tuple[RopeSlice, int]:
        """O(log N) indexed slice retrieval via subtree leaf counts."""
        if self.root is None or sliceIndex < 0 or sliceIndex >= self.root.leafCount:
            raise IndexError(f"slice_index {sliceIndex} out of range (size={len(self)})")
        node = self.root
        remaining = sliceIndex
        hops = 0
        while node is not None:
            hops += 1
            if node.isLeaf and node.sliceData is not None:
                return node.sliceData, hops
            leftCount = node.left.leafCount if node.left is not None else 0
            if remaining < leftCount and node.left is not None:
                node = node.left
            else:
                remaining -= leftCount
                node = node.right
        raise IndexError(f"Failed locating slice_index {sliceIndex}")

    @staticmethod
    def _applySlicePatch(
        s: RopeSlice,
        notes: list[NoteEvent] | None,
        cqtResidual: float | None,
        dirty: bool | None,
        depthLevel: Literal[1, 2, 3] | None,
        tuttiDensity: float | None,
        activeFamilies: list[str] | None,
        incrementIter: bool,
    ) -> RopeSlice:
        if notes is not None:
            s.notes = notes
        if cqtResidual is not None:
            s.cqtResidual = max(0.0, float(cqtResidual))
        if dirty is not None:
            s.dirty = bool(dirty)
        if depthLevel is not None:
            s.depthLevel = depthLevel
        if tuttiDensity is not None:
            s.tuttiDensity = max(0.0, min(1.0, float(tuttiDensity)))
        if activeFamilies is not None:
            s.activeFamilies = list(activeFamilies)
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
        """O(log N) slice update with bottom-up aggregate propagation to the root."""
        if self.root is None or sliceIndex < 0 or sliceIndex >= self.root.leafCount:
            raise IndexError(f"slice_index {sliceIndex} out of range (size={len(self)})")

        def _walk(node: RopeNode, rem: int) -> RopeSlice:
            if node.isLeaf and node.sliceData is not None:
                s = self._applySlicePatch(
                    node.sliceData, notes, cqtResidual, dirty, depthLevel, tuttiDensity, activeFamilies, incrementIter
                )
                node.recomputeAggregates()
                return s
            leftCount = node.left.leafCount if node.left is not None else 0
            if rem < leftCount and node.left is not None:
                updated = _walk(node.left, rem)
            elif node.right is not None:
                updated = _walk(node.right, rem - leftCount)
            else:
                raise IndexError("Corrupt RopeTree branch")
            node.recomputeAggregates()
            return updated

        return _walk(self.root, sliceIndex)

    def getDirtySlicesPrioritized(self, limit: int | None = None) -> list[RopeSlice]:
        """
        Traverse only dirty subtrees (pruning clean branches where dirty_count == 0)
        and return dirty slices sorted descending by cqt_residual.
        """
        dirtyLeaves: list[RopeSlice] = []

        def _collect(node: RopeNode | None) -> None:
            if node is None or node.dirtyCount == 0:
                return
            if node.isLeaf and node.sliceData is not None:
                if node.sliceData.dirty:
                    dirtyLeaves.append(node.sliceData)
                return
            # Visit higher-residual subtree first
            left, right = node.left, node.right
            if left is not None and right is not None and right.maxResidual > left.maxResidual:
                _collect(right)
                _collect(left)
            else:
                _collect(left)
                _collect(right)

        _collect(self.root)
        dirtyLeaves.sort(key=lambda s: (-s.cqtResidual, s.sliceIndex))
        return dirtyLeaves[:limit] if limit is not None else dirtyLeaves

    def allSlices(self) -> list[RopeSlice]:
        out: list[RopeSlice] = []

        def _inorder(node: RopeNode | None) -> None:
            if node is None:
                return
            if node.isLeaf and node.sliceData is not None:
                out.append(node.sliceData)
                return
            _inorder(node.left)
            _inorder(node.right)

        _inorder(self.root)
        return out

    def expandDepth(self, sliceIndex: int) -> Literal[1, 2, 3]:
        s, _ = self.getSlice(sliceIndex)
        newDepth: Literal[1, 2, 3] = 3 if s.depthLevel >= 2 else 2
        self.updateSlice(sliceIndex, depthLevel=newDepth)
        return newDepth

    def contractDepth(self, sliceIndex: int) -> Literal[1, 2, 3]:
        s, _ = self.getSlice(sliceIndex)
        newDepth: Literal[1, 2, 3] = 1 if s.depthLevel <= 2 else 2
        self.updateSlice(sliceIndex, depthLevel=newDepth)
        return newDepth

    def flattenNotes(self, boundaryStitchTolSec: float = 0.035) -> list[NoteEvent]:
        """
        Merge all slice notes into a chronologically ordered list, stitching ONLY genuine
        artificial slice-boundary splits (where NMF slice re-transcription truncated a
        sustained note at `s_start` and re-attacked it immediately at `s_start`).
        NEVER merges distinct re-articulated neural/hybrid notes across barline slice
        boundaries (fixing the silent 16-note boundary deletion bug!).
        """
        slices = self.allSlices()
        # Tag each note with its originating slice index and slice start time
        tagged: list[tuple[int, float, NoteEvent]] = []
        for s in slices:
            for n in s.notes:
                tagged.append((s.sliceIndex, s.startSec, n.model_copy()))

        tagged.sort(key=lambda x: (x[2].instrumentId, x[2].midiPitch, x[2].onsetSec, x[0]))

        _NMF_SOURCES = {"nmf", "peel"}
        stitched: list[NoteEvent] = []
        lastByKey: dict[tuple[str, int], tuple[int, NoteEvent]] = {}
        for sIdx, sStart, note in tagged:
            key = (note.instrumentId, note.midiPitch)
            prev = lastByKey.get(key)
            if prev is not None:
                prevSIdx, prevNote = prev
                bothNmf = (prevNote.source in _NMF_SOURCES) and (note.source in _NMF_SOURCES)
                isCrossBoundary = (
                    bothNmf
                    and prevSIdx != sIdx
                    and abs(note.onsetSec - sStart) <= boundaryStitchTolSec
                    and abs(prevNote.offsetSec - sStart) <= boundaryStitchTolSec
                )
                isNearDuplicate = (
                    abs(note.onsetSec - prevNote.onsetSec) <= 0.025
                    and abs(note.offsetSec - prevNote.offsetSec) <= 0.06
                )
                if isCrossBoundary or isNearDuplicate:
                    prevNote.offsetSec = max(prevNote.offsetSec, note.offsetSec)
                    prevNote.confidence = max(prevNote.confidence, note.confidence)
                    prevNote.velocity = max(prevNote.velocity, note.velocity)
                    continue
            stitched.append(note)
            lastByKey[key] = (sIdx, note)

        stitched.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))
        return stitched
