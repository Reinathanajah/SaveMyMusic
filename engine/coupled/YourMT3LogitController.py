"""Per-(b, c) YourMT3+ Token Grammar FSM, preset constraints, and safe `gm_plus` channel selection."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import torch

from engine.Schema import InstrumentationPreset
from engine.SchemaBase import CodecMetadataVersion

_FALLBACK_TRAINED_MT3_PROGRAMS: tuple[int, ...] = (
    0, 2, 8, 16, 24, 26, 29, 32, 33, 40, 41, 42, 43, 46, 47, 48, 50,
    52, 55, 56, 57, 58, 60, 61, 64, 66, 67, 68, 69, 70, 71, 73, 80, 88, 100,
)


def _loadTrainedMt3Programs() -> frozenset[int]:
    """Lazily load `MT3_FULL_PLUS` canonical programs so lightweight environments without `vocabulary.py` stay importable."""
    try:
        from engine.neural.yourmt3.config.vocabulary import MT3_FULL_PLUS
        return frozenset(int(progs[0]) for name, progs in MT3_FULL_PLUS.items() if name != "Singing Voice (chorus)")
    except ImportError:
        return frozenset(_FALLBACK_TRAINED_MT3_PROGRAMS)


TRAINED_MT3_FULL_PLUS_PROGRAMS: frozenset[int] = _loadTrainedMt3Programs()

_SOLO_CHANNELS_BY_FAMILY: dict[str, tuple[int, ...]] = {
    "strings": (0, 4, 5, 7, 8, 11, 12),
    "woodwinds": (0, 5, 7, 8, 11),
    "brass": (0, 2, 5, 6, 9, 11),
    "keyboard": (0, 1, 2, 5),
}

_ENSEMBLE_CHANNELS_BY_FAMILY: dict[str, tuple[int, ...]] = {
    "keyboard": (0,),
    "strings": (5,),
    "brass": (6,),
    "woodwinds": (7, 8),
    "percussion": (5,),  # Timpani (0-based GM 47 / 1-based Schema midiProgram=48) lives in ch 5 in gm_plus
}

_FAMILY_GM_RANGES: dict[str, frozenset[int]] = {
    "keyboard": frozenset({0, 2, 8, 16}),
    "strings": frozenset({40, 41, 42, 43, 48, 50}),
    "brass": frozenset({56, 57, 58, 60, 61}),
    "woodwinds": frozenset({64, 66, 67, 68, 69, 70, 71, 73}),
    "percussion": frozenset({47}),
}


def _dtypeSafeNegInf(dtype: torch.dtype) -> float:
    """Return dtype-safe negative mask value (never overflows float16 at +-65504)."""
    if dtype.is_floating_point:
        return max(-1.0e9, float(torch.finfo(dtype).min) * 0.5)
    return -1.0e9


@dataclass(frozen=True)
class CodecTokenLayout:
    """Resolved `FastCodec` token ID spans read dynamically from `TaskManager`."""

    vocabSize: int
    padId: int
    eosId: int
    unkId: int
    shiftStart: int
    shiftEnd: int
    pitchStart: int
    pitchEnd: int
    velOffId: int
    velOnId: int
    tieId: int
    progStart: int
    progEnd: int
    drumStart: int
    drumEnd: int

    @classmethod
    def fromTaskManager(cls, taskManager: Any) -> CodecTokenLayout:
        codec = taskManager.tokenizer.codec
        padId, _ = codec.event_type_range("PAD")
        eosId, _ = codec.event_type_range("EOS")
        unkId, _ = codec.event_type_range("UNK")
        shiftStart, shiftEnd = codec.event_type_range("shift")
        pitchStart, pitchEnd = codec.event_type_range("pitch")
        velStart, velEnd = codec.event_type_range("velocity")
        tieId, _ = codec.event_type_range("tie")
        progStart, progEnd = codec.event_type_range("program")
        drumStart, drumEnd = codec.event_type_range("drum")
        vocabSize = int(codec.num_classes)
        if velEnd - velStart != 1:
            raise ValueError(f"Expected binary velocity range [0, 1], got {(velStart, velEnd)}")
        if (pitchEnd - pitchStart) != 127 or (progEnd - progStart) != 127 or (drumEnd - drumStart) != 127:
            raise ValueError(
                f"Expected 128-class pitch/program/drum spans, got pitch={(pitchStart, pitchEnd)}, "
                f"prog={(progStart, progEnd)}, drum={(drumStart, drumEnd)}"
            )
        if shiftEnd < shiftStart or max(padId, eosId, unkId, tieId, velEnd, shiftEnd, pitchEnd, progEnd, drumEnd) >= vocabSize:
            raise ValueError(f"Codec token spans exceed vocabSize={vocabSize}")
        return cls(
            vocabSize=vocabSize, padId=int(padId), eosId=int(eosId), unkId=int(unkId),
            shiftStart=int(shiftStart), shiftEnd=int(shiftEnd), pitchStart=int(pitchStart), pitchEnd=int(pitchEnd),
            velOffId=int(velStart), velOnId=int(velEnd), tieId=int(tieId),
            progStart=int(progStart), progEnd=int(progEnd), drumStart=int(drumStart), drumEnd=int(drumEnd),
        )


def _programVocabDigest(taskManager: Any) -> tuple[str, int]:
    p2c = getattr(taskManager, "program2channel_vocab", None)
    if isinstance(p2c, dict) and p2c:
        items = sorted((int(p), int(info["channel"])) for p, info in p2c.items())
        payload = "|".join(f"{p}:{c}" for p, c in items)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], len(items)
    items2 = sorted(TRAINED_MT3_FULL_PLUS_PROGRAMS)
    payload2 = "|".join(str(p) for p in items2)
    return hashlib.sha256(payload2.encode("utf-8")).hexdigest()[:16], len(items2)


def buildCodecMetadataVersion(
    taskManager: Any,
    *,
    taskName: str | None = None,
    logitTemp: float = 1.0,
    metadataVersion: int = 1,
) -> CodecMetadataVersion:
    """Build deterministic `CodecMetadataVersion` from a loaded YourMT3+ `TaskManager`."""
    lay = CodecTokenLayout.fromTaskManager(taskManager)
    digest, progCount = _programVocabDigest(taskManager)
    resolvedTask = str(taskName or getattr(taskManager, "task_name", "") or "mc13_full_plus_256")
    return CodecMetadataVersion(
        metadataVersion=int(metadataVersion),
        taskName=resolvedTask,
        vocabSize=int(lay.vocabSize),
        programVocabHash=digest,
        trainedProgramsCount=max(1, int(progCount)),
        maxShiftTicks=max(1, int(lay.shiftEnd - lay.shiftStart)),
        logitTemp=float(logitTemp),
    )


def validateCodecMetadataVersion(
    actual: CodecMetadataVersion,
    expected: CodecMetadataVersion | dict[str, Any] | None,
) -> CodecMetadataVersion:
    """Fail-loud version & program-vocab hash check against expected checkpoint/adapter metadata."""
    if expected is None:
        return actual
    exp = expected if isinstance(expected, CodecMetadataVersion) else CodecMetadataVersion.model_validate(expected)
    for fieldName in ("metadataVersion", "taskName", "vocabSize", "programVocabHash", "trainedProgramsCount"):
        if getattr(actual, fieldName) != getattr(exp, fieldName):
            raise ValueError(
                f"YourMT3 CodecMetadataVersion mismatch on {fieldName}: "
                f"actual={getattr(actual, fieldName)!r} vs expected={getattr(exp, fieldName)!r}"
            )
    return actual


@dataclass(frozen=True)
class SlotConstraint:
    """Hard decoding constraints for one active Multi-T5 channel slot (supports `ch 5` fan-out)."""

    channelId: int
    allowedPrograms: frozenset[int]
    pitchMin: int
    pitchMax: int
    allowDrum: bool = False

    def __post_init__(self) -> None:
        if int(self.channelId) < 0:
            raise ValueError(f"SlotConstraint.channelId must be >= 0, got {self.channelId}")
        if not (0 <= int(self.pitchMin) <= int(self.pitchMax) <= 127):
            raise ValueError(f"Invalid SlotConstraint pitch bounds [{self.pitchMin}, {self.pitchMax}] (must be within [0, 127])")
        for prog in self.allowedPrograms:
            if not (0 <= int(prog) <= 127):
                raise ValueError(f"Invalid SlotConstraint program {prog} (must be within [0, 127])")


@dataclass
class _SeqFsmState:
    inTie: bool = True
    shiftTick: int = 0
    prog: int | None = None
    vel: int | None = None
    activePairs: set[tuple[int, int]] = field(default_factory=set)
    usedProgsAtTick: set[int] = field(default_factory=set)
    usedVelsAtTick: set[int] = field(default_factory=set)
    finished: bool = False


def _isSoloPreset(preset: InstrumentationPreset) -> bool:
    if len(preset.instruments) == 1 or preset.name.strip().lower() == "solo_piano":
        return True
    ids = {inst.id for inst in preset.instruments}
    if len(preset.instruments) == 2 and ids == {"piano_rh", "piano_lh"}:
        return True
    return len(preset.instruments) <= 2 and all(i.family == "keyboard" for i in preset.instruments) and len({i.midiProgram for i in preset.instruments}) == 1


def _soloChannelsForPreset(preset: InstrumentationPreset) -> set[int]:
    fam = preset.instruments[0].family
    if fam == "percussion":
        hasNonTimpani = any(i.midiProgram != 48 for i in preset.instruments)
        return {1, 5, 12} if hasNonTimpani else {5}
    return set(_SOLO_CHANNELS_BY_FAMILY.get(fam, (0, 5)))


def _ensembleChannelsForPreset(preset: InstrumentationPreset) -> set[int]:
    families = {inst.family for inst in preset.instruments}
    chs: set[int] = set()
    for fam in families:
        chs.update(_ENSEMBLE_CHANNELS_BY_FAMILY.get(fam, ()))
    if "strings" in families and any(inst.midiMin < 36 for inst in preset.instruments):
        chs.add(4)
    if any(inst.family == "percussion" and inst.midiProgram != 48 for inst in preset.instruments):
        chs.update({1, 12})
    if families == {"strings"}:
        chs.update({0, 4, 11})
    elif len(families) >= 3:
        chs.update({0, 2, 9})  # Tutti climax spillover (Blueprint 01 §4.2)
    return chs


def selectActiveChannelsForPreset(preset: InstrumentationPreset | None, numChannels: int = 13) -> list[int]:
    """Select safe `gm_plus` channel indices for `preset` without allocating dead `ch 12` slots."""
    if int(numChannels) <= 0:
        raise ValueError(f"numChannels must be > 0, got {numChannels}")
    if preset is None or not preset.instruments:
        return list(range(int(numChannels)))
    chs = _soloChannelsForPreset(preset) if _isSoloPreset(preset) else _ensembleChannelsForPreset(preset)
    filtered = sorted(c for c in chs if 0 <= c < int(numChannels))
    return filtered if filtered else list(range(int(numChannels)))


def _programsInChannel(channelId: int, program2channelVocab: dict[int, dict[str, Any]]) -> frozenset[int]:
    return frozenset(
        int(prog)
        for prog, info in program2channelVocab.items()
        if int(info["channel"]) == int(channelId) and int(prog) in TRAINED_MT3_FULL_PLUS_PROGRAMS
    )


def _presetAllowedPrograms(preset: InstrumentationPreset) -> frozenset[int]:
    allowed: set[int] = set()
    for inst in preset.instruments:
        gm0 = max(0, min(127, int(inst.midiProgram) - 1))
        if gm0 in TRAINED_MT3_FULL_PLUS_PROGRAMS:
            allowed.add(gm0)
        if inst.family == "keyboard" and gm0 <= 7:
            allowed.update({0, 2})
        else:
            allowed.update(_FAMILY_GM_RANGES.get(inst.family, frozenset()))
    return frozenset(allowed)


def _presetRangeAndDrumFlag(preset: InstrumentationPreset | None) -> tuple[int, int, bool]:
    if preset is None or not preset.instruments:
        return 21, 108, True
    rawMin = min(int(i.midiMin) for i in preset.instruments)
    rawMax = max(int(i.midiMax) for i in preset.instruments)
    pMin = max(0, min(127, max(21, rawMin) if rawMax >= 21 else rawMin))
    pMax = max(pMin, min(127, min(108, rawMax) if rawMin <= 108 else rawMax))
    hasNonTimpaniPerc = any(i.family == "percussion" and i.midiProgram != 48 for i in preset.instruments)
    isSoloStrings = len(preset.instruments) == 1 and preset.instruments[0].family == "strings"
    return pMin, pMax, bool(hasNonTimpaniPerc or isSoloStrings)


def buildPresetSlotConstraints(
    preset: InstrumentationPreset | None,
    taskManager: Any,
    activeChannels: list[int],
    customSlots: list[SlotConstraint] | None = None,
) -> list[SlotConstraint]:
    """Build per-slot `(channelId, allowedPrograms, [pitchMin, pitchMax], allowDrum)` constraints."""
    if customSlots is not None:
        return list(customSlots)
    p2c = getattr(taskManager, "program2channel_vocab", {})
    pMin, pMax, hasDrumSlot = _presetRangeAndDrumFlag(preset)
    presetProgs = _presetAllowedPrograms(preset) if (preset is not None and preset.instruments) else None
    slots: list[SlotConstraint] = []
    for ch in activeChannels:
        isDrumCh = int(ch) == 12
        if isDrumCh:
            progs = frozenset()
        else:
            chProgs = _programsInChannel(int(ch), p2c)
            matched = (chProgs & presetProgs) if presetProgs is not None else chProgs
            progs = matched if matched else chProgs
        slots.append(
            SlotConstraint(
                channelId=int(ch), allowedPrograms=progs, pitchMin=pMin, pitchMax=pMax,
                allowDrum=bool(isDrumCh and hasDrumSlot),
            )
        )
    return slots


def _allowedTieTokenIds(st: _SeqFsmState, slot: SlotConstraint, lay: CodecTokenLayout) -> list[int]:
    allowed: list[int] = [lay.tieId]
    allowed.extend(lay.progStart + prog for prog in slot.allowedPrograms if prog != st.prog and prog not in st.usedProgsAtTick)
    if st.prog is not None:
        allowed.extend(
            lay.pitchStart + p
            for p in range(slot.pitchMin, slot.pitchMax + 1)
            if (st.prog, p) not in st.activePairs
        )
    return allowed


def _allowedMelodicPitchIds(st: _SeqFsmState, slot: SlotConstraint, lay: CodecTokenLayout) -> list[int]:
    if st.prog is None:
        return []
    if st.vel == 1:
        return [
            lay.pitchStart + p
            for p in range(slot.pitchMin, slot.pitchMax + 1)
            if (st.prog, p) not in st.activePairs
        ]
    if st.vel == 0:
        return [lay.pitchStart + pitch for prog, pitch in st.activePairs if prog == st.prog]
    return []


def _allowedMelodicBodyIds(st: _SeqFsmState, slot: SlotConstraint, lay: CodecTokenLayout) -> list[int]:
    if not slot.allowedPrograms:
        return []
    ids: list[int] = []
    if st.vel != 1 and 1 not in st.usedVelsAtTick:
        ids.append(lay.velOnId)
    progHasActive = st.prog is not None and any(prog == st.prog for prog, _ in st.activePairs)
    if progHasActive and st.vel != 0 and 0 not in st.usedVelsAtTick:
        ids.append(lay.velOffId)
    ids.extend(lay.progStart + p for p in slot.allowedPrograms if p != st.prog and p not in st.usedProgsAtTick)
    ids.extend(_allowedMelodicPitchIds(st, slot, lay))
    return ids


def _allowedBodyTokenIds(st: _SeqFsmState, slot: SlotConstraint, lay: CodecTokenLayout) -> list[int]:
    allowed: list[int] = [lay.eosId]
    minShift = max(1, st.shiftTick + 1)
    maxShift = lay.shiftEnd - lay.shiftStart
    if minShift <= maxShift:
        allowed.extend(range(lay.shiftStart + minShift, lay.shiftStart + maxShift + 1))
    if slot.allowDrum:
        allowed.extend(range(lay.drumStart, lay.drumEnd + 1))
    allowed.extend(_allowedMelodicBodyIds(st, slot, lay))
    return allowed


def _resetTickProgress(st: _SeqFsmState) -> None:
    st.usedProgsAtTick.clear()
    st.usedVelsAtTick.clear()


def _applyPitchToken(st: _SeqFsmState, pitch: int) -> None:
    if st.prog is None:
        return
    if st.inTie or st.vel == 1:
        st.activePairs.add((st.prog, pitch))
    elif st.vel == 0:
        st.activePairs.discard((st.prog, pitch))
    _resetTickProgress(st)


def _advanceSingleState(st: _SeqFsmState, tok: int, lay: CodecTokenLayout) -> None:
    if st.finished:
        return
    if tok == lay.eosId:
        st.finished = True
    elif tok == lay.tieId:
        st.inTie = False
        _resetTickProgress(st)
    elif lay.shiftStart < tok <= lay.shiftEnd:
        st.shiftTick = tok - lay.shiftStart
        _resetTickProgress(st)
    elif lay.progStart <= tok <= lay.progEnd:
        if st.prog is not None:
            st.usedProgsAtTick.add(st.prog)
        st.prog = tok - lay.progStart
        st.usedProgsAtTick.add(st.prog)
    elif tok in (lay.velOffId, lay.velOnId):
        if st.vel is not None:
            st.usedVelsAtTick.add(st.vel)
        st.vel = 0 if tok == lay.velOffId else 1
        st.usedVelsAtTick.add(st.vel)
    elif lay.pitchStart <= tok <= lay.pitchEnd:
        _applyPitchToken(st, tok - lay.pitchStart)
    elif lay.drumStart <= tok <= lay.drumEnd:
        _resetTickProgress(st)


def _applyAcousticBiasRow(
    biasTensor: torch.Tensor, b: int, s: int, st: _SeqFsmState, slot: SlotConstraint,
    lay: CodecTokenLayout, acousticBias: dict[tuple[int, int, int], float], stepIdx: int, maxLength: int,
) -> None:
    if st.finished or stepIdx >= maxLength - 1 or st.inTie or st.vel != 1 or st.prog is None:
        return
    for p in range(slot.pitchMin, slot.pitchMax + 1):
        if (st.prog, p) in st.activePairs:
            continue
        val = acousticBias.get((slot.channelId, st.shiftTick, p))
        if val is not None and math.isfinite(float(val)):
            biasTensor[b, s, 0, lay.pitchStart + p] = float(val)


class YourMT3GrammarFsmController:
    """
    Stateful per-`(b, slot)` Token Grammar & Preset Constraint Controller hooked at BOTH
    Step 0 (`t5mod_helper:L113`) and Step `t > 0` (`t5mod_helper:L144`).
    """

    def __init__(
        self,
        layout: CodecTokenLayout,
        slotConstraints: list[SlotConstraint],
        batchSize: int,
        maxLength: int = 256,
        acousticBias: dict[tuple[int, int, int], float] | None = None,
        logitTemp: float = 1.0,
    ) -> None:
        if int(batchSize) < 1:
            raise ValueError(f"batchSize must be >= 1, got {batchSize}")
        if not slotConstraints:
            raise ValueError("slotConstraints must be non-empty")
        if int(maxLength) < 2:
            raise ValueError(f"maxLength must be >= 2 to guarantee tieId before EOS, got {maxLength}")
        if not math.isfinite(float(logitTemp)) or float(logitTemp) <= 0.0:
            raise ValueError(f"logitTemp must be finite and > 0, got {logitTemp}")
        self.layout = layout
        self.slotConstraints = list(slotConstraints)
        self.batchSize = int(batchSize)
        self.numSlots = len(slotConstraints)
        self.maxLength = int(maxLength)
        self.acousticBias = acousticBias or {}
        self.logitTemp = float(logitTemp)
        self.states: list[list[_SeqFsmState]] = []
        self.reset()

    def reset(self) -> None:
        """Reset all per-`(b, slot)` FSM states for safe reuse across decoding calls."""
        self.states = [[_SeqFsmState() for _ in range(self.numSlots)] for _ in range(self.batchSize)]

    def _allowedTokenIdsForState(self, st: _SeqFsmState, slot: SlotConstraint, stepIdx: int) -> list[int]:
        if st.finished:
            return [self.layout.padId]
        if stepIdx >= self.maxLength - 1:
            return [self.layout.eosId]
        if st.inTie and stepIdx >= self.maxLength - 2:
            return [self.layout.tieId]
        if st.inTie:
            return _allowedTieTokenIds(st, slot, self.layout)
        return _allowedBodyTokenIds(st, slot, self.layout)

    def processLogits(self, logits: torch.FloatTensor, stepIdx: int) -> torch.FloatTensor:
        """Apply strict per-`(b, slot)` grammar + preset range mask (supports `prefix_ids` with `tStep >= 1`)."""
        squeezeBack = logits.dim() == 3
        logits4 = logits.unsqueeze(1) if squeezeBack else logits
        bsz, nSlots, tStep, vocab = logits4.shape
        if bsz != self.batchSize or nSlots != self.numSlots or tStep < 1:
            raise ValueError(
                f"FSM shape mismatch: expected ({self.batchSize}, {self.numSlots}, >=1, {vocab}), got {tuple(logits4.shape)}"
            )

        negInf = _dtypeSafeNegInf(logits4.dtype)
        allowedMask = torch.zeros((bsz, nSlots, 1, vocab), dtype=torch.bool, device=logits4.device)
        biasTensor = torch.zeros((bsz, nSlots, 1, vocab), dtype=logits4.dtype, device=logits4.device) if self.acousticBias else None
        for b in range(bsz):
            for s in range(nSlots):
                st, slot = self.states[b][s], self.slotConstraints[s]
                allowedMask[b, s, 0, self._allowedTokenIdsForState(st, slot, stepIdx)] = True
                if biasTensor is not None:
                    _applyAcousticBiasRow(biasTensor, b, s, st, slot, self.layout, self.acousticBias, stepIdx, self.maxLength)

        negInfTensor = torch.full((bsz, nSlots, 1, vocab), negInf, dtype=logits4.dtype, device=logits4.device)
        activeLogits = logits4[:, :, -1:, :] / self.logitTemp if abs(self.logitTemp - 1.0) > 1e-6 else logits4[:, :, -1:, :]
        lastSlice = torch.where(allowedMask, activeLogits, negInfTensor)
        if biasTensor is not None:
            lastSlice = lastSlice + biasTensor
        out = torch.cat([logits4[:, :, :-1, :], lastSlice], dim=2) if tStep > 1 else lastSlice
        return out.squeeze(1) if squeezeBack else out

    def updateState(self, selectedIds: torch.LongTensor, _logits: torch.FloatTensor, _stepIdx: int) -> None:
        """Advance per-`(b, slot)` FSM state after token selection at Step 0 or Step `t > 0`."""
        ids = selectedIds.unsqueeze(1) if selectedIds.dim() == 2 else selectedIds
        if ids.dim() != 3 or ids.shape[0] != self.batchSize or ids.shape[1] != self.numSlots or ids.shape[2] < 1:
            raise ValueError(
                f"updateState shape mismatch: expected ({self.batchSize}, {self.numSlots}, >=1), got {tuple(ids.shape)}"
            )
        idsCpu = ids.detach().cpu().tolist()
        for b in range(self.batchSize):
            for s in range(self.numSlots):
                st = self.states[b][s]
                for tok in idsCpu[b][s]:
                    _advanceSingleState(st, int(tok), self.layout)
