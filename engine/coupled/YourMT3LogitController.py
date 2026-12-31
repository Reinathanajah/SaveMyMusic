"""Per-(b, c) YourMT3+ Token Grammar FSM, preset constraints, and safe `gm_plus` channel selection."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from engine.neural.yourmt3.config.vocabulary import MT3_FULL_PLUS
from engine.Schema import InstrumentationPreset

TRAINED_MT3_FULL_PLUS_PROGRAMS: frozenset[int] = frozenset(
    int(progs[0]) for name, progs in MT3_FULL_PLUS.items() if name != "Singing Voice (chorus)"
)

_SOLO_CHANNELS_BY_FAMILY: dict[str, tuple[int, ...]] = {
    "strings": (0, 4, 5, 7, 8, 11),
    "woodwinds": (0, 5, 7, 8, 11),
    "brass": (0, 2, 5, 6, 9, 11),
    "keyboard": (0, 1, 2, 5),
}
_FAMILY_GM_RANGES: dict[str, frozenset[int]] = {
    "keyboard": frozenset({0, 2, 8, 16}),
    "strings": frozenset({40, 41, 42, 43, 48, 50}),
    "brass": frozenset({56, 57, 58, 60, 61}),
    "woodwinds": frozenset({64, 66, 67, 68, 69, 70, 71, 73}),
    "percussion": frozenset({47}),
}


def _dtypeSafeNegInf(dtype: torch.dtype) -> float:
    return max(-1.0e9, float(torch.finfo(dtype).min) * 0.5) if dtype.is_floating_point else -1.0e9


@dataclass(frozen=True)
class CodecTokenLayout:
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
        if velEnd - velStart != 1 or (pitchEnd - pitchStart) != 127 or (progEnd - progStart) != 127 or (drumEnd - drumStart) != 127:
            raise ValueError(f"Invalid FastCodec token layout for vocabSize={vocabSize}")
        return cls(
            vocabSize=vocabSize, padId=int(padId), eosId=int(eosId), unkId=int(unkId),
            shiftStart=int(shiftStart), shiftEnd=int(shiftEnd), pitchStart=int(pitchStart), pitchEnd=int(pitchEnd),
            velOffId=int(velStart), velOnId=int(velEnd), tieId=int(tieId),
            progStart=int(progStart), progEnd=int(progEnd), drumStart=int(drumStart), drumEnd=int(drumEnd),
        )


@dataclass(frozen=True)
class SlotConstraint:
    channelId: int
    allowedPrograms: frozenset[int]
    pitchMin: int
    pitchMax: int
    allowDrum: bool = False

    def __post_init__(self) -> None:
        if int(self.channelId) < 0 or not (0 <= int(self.pitchMin) <= int(self.pitchMax) <= 127):
            raise ValueError(f"Invalid SlotConstraint: ch={self.channelId}, pitch=[{self.pitchMin},{self.pitchMax}]")
        if any(not (0 <= int(p) <= 127) for p in self.allowedPrograms):
            raise ValueError(f"Invalid allowedPrograms in SlotConstraint: {sorted(self.allowedPrograms)}")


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
    if len(preset.instruments) == 2 and {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}:
        return True
    return len(preset.instruments) <= 2 and all(i.family == "keyboard" for i in preset.instruments) and len({i.midiProgram for i in preset.instruments}) == 1


def _selectEnsembleChannels(preset: InstrumentationPreset) -> set[int]:
    families = {inst.family for inst in preset.instruments}
    chs: set[int] = set()
    if "keyboard" in families:
        chs.add(0)
        if any(i.family == "keyboard" and 16 <= (int(i.midiProgram) - 1) <= 23 for i in preset.instruments):
            chs.add(2)
    if "strings" in families:
        chs.add(5)
    if "brass" in families:
        chs.add(6)
    if "woodwinds" in families:
        wwProgs = {max(0, min(127, int(i.midiProgram) - 1)) for i in preset.instruments if i.family == "woodwinds"}
        if any(72 <= p <= 79 for p in wwProgs):
            chs.add(8)
        if any(not (72 <= p <= 79) for p in wwProgs) or not wwProgs:
            chs.add(7)
    if "percussion" in families:
        for inst in preset.instruments:
            if inst.family != "percussion":
                continue
            if inst.clefSign == "percussion" or int(inst.midiProgram) == 128:
                chs.add(12)
            elif int(inst.midiProgram) == 48:
                chs.add(5)
            else:
                chs.add(1)
    if families == {"strings"}:
        chs.update({0, 4, 11})
    return chs


def selectActiveChannelsForPreset(preset: InstrumentationPreset | None, numChannels: int = 13) -> list[int]:
    if int(numChannels) <= 0:
        raise ValueError(f"numChannels must be > 0, got {numChannels}")
    if preset is None or not preset.instruments:
        return list(range(int(numChannels)))
    if _isSoloPreset(preset):
        fam = preset.instruments[0].family
        if fam == "percussion":
            hasUnpitched = any(i.clefSign == "percussion" or int(i.midiProgram) == 128 for i in preset.instruments)
            hasMallet = any(
                i.clefSign != "percussion" and int(i.midiProgram) not in (48, 128) for i in preset.instruments
            )
            hasTimpani = any(i.clefSign != "percussion" and int(i.midiProgram) == 48 for i in preset.instruments)
            chs: set[int] = set()
            if hasUnpitched:
                chs.add(12)
            if hasMallet:
                chs.update({1, 5})
            if hasTimpani or not chs:
                chs.add(5)
        else:
            chs = set(_SOLO_CHANNELS_BY_FAMILY.get(fam, (0, 5)))
    else:
        chs = _selectEnsembleChannels(preset)
    filtered = sorted(c for c in chs if 0 <= c < int(numChannels))
    return filtered if filtered else list(range(int(numChannels)))


def _presetAllowedPrograms(preset: InstrumentationPreset) -> frozenset[int]:
    allowed: set[int] = set()
    for inst in preset.instruments:
        if inst.family == "percussion" and (inst.clefSign == "percussion" or int(inst.midiProgram) == 128):
            continue
        gm0 = max(0, min(127, int(inst.midiProgram) - 1))
        if gm0 in TRAINED_MT3_FULL_PLUS_PROGRAMS:
            allowed.add(gm0)
        if inst.family == "keyboard" and gm0 <= 7:
            allowed.update({0, 2})
        elif inst.family == "percussion":
            if int(inst.midiProgram) == 48:
                allowed.add(47)
            else:
                allowed.update({p for p in range(8, 16) if p in TRAINED_MT3_FULL_PLUS_PROGRAMS})
        else:
            allowed.update(_FAMILY_GM_RANGES.get(inst.family, frozenset()))
    return frozenset(allowed)


def _clampSlotPitchRange(rawMin: int, rawMax: int) -> tuple[int, int]:
    pMin = max(0, min(127, max(21, rawMin) if rawMax >= 21 else rawMin))
    pMax = max(pMin, min(127, min(108, rawMax) if rawMin <= 108 else rawMax))
    return pMin, pMax


def _channelPitchRangeForPreset(
    preset: InstrumentationPreset,
    ch: int,
    chProgs: frozenset[int],
    fallbackMin: int,
    fallbackMax: int,
) -> tuple[int, int]:
    chInsts = []
    for inst in preset.instruments:
        if ch == 12:
            if inst.family == "percussion" and (inst.clefSign == "percussion" or int(inst.midiProgram) == 128):
                chInsts.append(inst)
            continue
        if inst.family == "percussion" and (inst.clefSign == "percussion" or int(inst.midiProgram) == 128):
            continue
        gm0 = max(0, min(127, int(inst.midiProgram) - 1))
        if gm0 in chProgs:
            chInsts.append(inst)
        elif ch == 5 and inst.family == "strings":
            chInsts.append(inst)
        elif ch == 6 and inst.family == "brass":
            chInsts.append(inst)
        elif ch == 7 and inst.family == "woodwinds" and not (72 <= gm0 <= 79):
            chInsts.append(inst)
        elif ch == 8 and inst.family == "woodwinds" and (72 <= gm0 <= 79):
            chInsts.append(inst)
        elif ch == 0 and inst.family == "keyboard":
            chInsts.append(inst)
        elif ch == 1 and inst.family == "percussion" and int(inst.midiProgram) != 48:
            chInsts.append(inst)
    if not chInsts:
        return fallbackMin, fallbackMax
    return _clampSlotPitchRange(min(int(i.midiMin) for i in chInsts), max(int(i.midiMax) for i in chInsts))


def buildPresetSlotConstraints(
    preset: InstrumentationPreset | None,
    taskManager: Any,
    activeChannels: list[int],
    customSlots: list[SlotConstraint] | None = None,
) -> list[SlotConstraint]:
    if customSlots is not None:
        return list(customSlots)
    p2c = getattr(taskManager, "program2channel_vocab", {})
    if preset is None or not preset.instruments:
        pMin = 21
        pMax = 108
        hasDrumSlot = True
        presetProgs = None
    else:
        pMin, pMax = _clampSlotPitchRange(
            min(int(i.midiMin) for i in preset.instruments),
            max(int(i.midiMax) for i in preset.instruments),
        )
        hasDrumSlot = any(
            i.family == "percussion" and (i.clefSign == "percussion" or int(i.midiProgram) == 128)
            for i in preset.instruments
        )
        presetProgs = _presetAllowedPrograms(preset)

    slots: list[SlotConstraint] = []
    for ch in activeChannels:
        isDrumCh = int(ch) == 12
        if isDrumCh:
            progs: frozenset[int] = frozenset()
            chPMin, chPMax = (
                _channelPitchRangeForPreset(preset, 12, frozenset(), pMin, pMax)
                if (preset is not None and preset.instruments)
                else (pMin, pMax)
            )
        else:
            chProgs = frozenset(
                int(p) for p, info in p2c.items()
                if int(info["channel"]) == int(ch) and int(p) in TRAINED_MT3_FULL_PLUS_PROGRAMS
            )
            matched = (chProgs & presetProgs) if presetProgs is not None else chProgs
            progs = matched if matched else chProgs
            chPMin, chPMax = (
                _channelPitchRangeForPreset(preset, int(ch), chProgs, pMin, pMax)
                if (preset is not None and preset.instruments)
                else (pMin, pMax)
            )
        slots.append(
            SlotConstraint(
                channelId=int(ch),
                allowedPrograms=progs,
                pitchMin=chPMin,
                pitchMax=chPMax,
                allowDrum=bool(isDrumCh and hasDrumSlot),
            )
        )
    return slots


def _allowedTieTokenIds(st: _SeqFsmState, slot: SlotConstraint, lay: CodecTokenLayout) -> list[int]:
    allowed = [lay.tieId]
    allowed.extend(lay.progStart + prog for prog in slot.allowedPrograms if prog != st.prog and prog not in st.usedProgsAtTick)
    if st.prog is not None:
        allowed.extend(lay.pitchStart + p for p in range(slot.pitchMin, slot.pitchMax + 1) if (st.prog, p) not in st.activePairs)
    return allowed


def _allowedBodyTokenIds(st: _SeqFsmState, slot: SlotConstraint, lay: CodecTokenLayout) -> list[int]:
    allowed = [lay.eosId]
    minShift = max(1, st.shiftTick + 1)
    maxShift = lay.shiftEnd - lay.shiftStart
    if minShift <= maxShift:
        allowed.extend(range(lay.shiftStart + minShift, lay.shiftStart + maxShift + 1))
    if slot.allowDrum:
        allowed.extend(range(lay.drumStart, lay.drumEnd + 1))
    if slot.allowedPrograms:
        if st.vel != 1 and 1 not in st.usedVelsAtTick:
            allowed.append(lay.velOnId)
        if st.prog is not None and any(p == st.prog for p, _ in st.activePairs) and st.vel != 0 and 0 not in st.usedVelsAtTick:
            allowed.append(lay.velOffId)
        allowed.extend(lay.progStart + p for p in slot.allowedPrograms if p != st.prog and p not in st.usedProgsAtTick)
        if st.prog is not None:
            if st.vel == 1:
                allowed.extend(lay.pitchStart + p for p in range(slot.pitchMin, slot.pitchMax + 1) if (st.prog, p) not in st.activePairs)
            elif st.vel == 0:
                allowed.extend(lay.pitchStart + pitch for prog, pitch in st.activePairs if prog == st.prog)
    return allowed


def _advanceSingleState(st: _SeqFsmState, tok: int, lay: CodecTokenLayout) -> None:
    if st.finished:
        return
    if tok == lay.eosId:
        st.finished = True
    elif tok == lay.tieId:
        st.inTie = False
        st.usedProgsAtTick.clear()
        st.usedVelsAtTick.clear()
    elif lay.shiftStart < tok <= lay.shiftEnd:
        st.shiftTick = tok - lay.shiftStart
        st.usedProgsAtTick.clear()
        st.usedVelsAtTick.clear()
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
        if st.prog is not None:
            p = tok - lay.pitchStart
            if st.inTie or st.vel == 1:
                st.activePairs.add((st.prog, p))
            elif st.vel == 0:
                st.activePairs.discard((st.prog, p))
            st.usedProgsAtTick.clear()
            st.usedVelsAtTick.clear()
    elif lay.drumStart <= tok <= lay.drumEnd:
        st.usedProgsAtTick.clear()
        st.usedVelsAtTick.clear()


class YourMT3GrammarFsmController:
    """Stateful per-`(b, slot)` Token Grammar & Preset Constraint Controller."""

    def __init__(
        self, layout: CodecTokenLayout, slotConstraints: list[SlotConstraint],
        batchSize: int, maxLength: int = 256, logitTemp: float = 1.0,
    ) -> None:
        if int(batchSize) < 1 or not slotConstraints or int(maxLength) < 2 or not math.isfinite(float(logitTemp)) or float(logitTemp) <= 0.0:
            raise ValueError("Invalid YourMT3GrammarFsmController parameters")
        self.layout = layout
        self.slotConstraints = list(slotConstraints)
        self.batchSize = int(batchSize)
        self.numSlots = len(slotConstraints)
        self.maxLength = int(maxLength)
        self.logitTemp = float(logitTemp)
        self.states: list[list[_SeqFsmState]] = []
        self.reset()

    def reset(self) -> None:
        self.states = [[_SeqFsmState() for _ in range(self.numSlots)] for _ in range(self.batchSize)]

    def _allowedTokenIdsForState(self, st: _SeqFsmState, slot: SlotConstraint, stepIdx: int) -> list[int]:
        if st.finished:
            return [self.layout.padId]
        if stepIdx >= self.maxLength - 1:
            return [self.layout.eosId]
        if st.inTie and stepIdx >= self.maxLength - 2:
            return [self.layout.tieId]
        return _allowedTieTokenIds(st, slot, self.layout) if st.inTie else _allowedBodyTokenIds(st, slot, self.layout)

    def processLogits(self, logits: torch.FloatTensor, stepIdx: int) -> torch.FloatTensor:
        squeezeBack = logits.dim() == 3
        logits4 = logits.unsqueeze(1) if squeezeBack else logits
        bsz, nSlots, tStep, vocab = logits4.shape
        if bsz != self.batchSize or nSlots != self.numSlots or tStep < 1:
            raise ValueError(f"FSM shape mismatch: got {tuple(logits4.shape)}")
        negInf = _dtypeSafeNegInf(logits4.dtype)
        allowedMask = torch.zeros((bsz, nSlots, 1, vocab), dtype=torch.bool, device=logits4.device)
        for b in range(bsz):
            for s in range(nSlots):
                allowedMask[b, s, 0, self._allowedTokenIdsForState(self.states[b][s], self.slotConstraints[s], stepIdx)] = True
        negInfTensor = torch.full((bsz, nSlots, 1, vocab), negInf, dtype=logits4.dtype, device=logits4.device)
        activeLogits = logits4[:, :, -1:, :] / self.logitTemp if abs(self.logitTemp - 1.0) > 1e-6 else logits4[:, :, -1:, :]
        lastSlice = torch.where(allowedMask, activeLogits, negInfTensor)
        out = torch.cat([logits4[:, :, :-1, :], lastSlice], dim=2) if tStep > 1 else lastSlice
        return out.squeeze(1) if squeezeBack else out

    def updateState(self, selectedIds: torch.LongTensor, _logits: torch.FloatTensor, _stepIdx: int) -> None:
        ids = selectedIds.unsqueeze(1) if selectedIds.dim() == 2 else selectedIds
        if ids.dim() != 3 or ids.shape[0] != self.batchSize or ids.shape[1] != self.numSlots or ids.shape[2] < 1:
            raise ValueError(f"updateState shape mismatch: got {tuple(ids.shape)}")
        for b, row in enumerate(ids.detach().cpu().tolist()):
            for s, toks in enumerate(row):
                st = self.states[b][s]
                for tok in toks:
                    _advanceSingleState(st, int(tok), self.layout)
