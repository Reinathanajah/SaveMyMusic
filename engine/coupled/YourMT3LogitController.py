"""Per-(b, c) YourMT3+ Token Grammar FSM, preset constraints, and safe `gm_plus` channel selection."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from engine.neural.yourmt3.config.vocabulary import MT3_FULL_PLUS
from engine.Schema import InstrumentationPreset

# 35 trained MT3_FULL_PLUS canonical GM programs (excludes untrained GM 101 chorus; Blueprint 05 B-F4).
TRAINED_MT3_FULL_PLUS_PROGRAMS: frozenset[int] = frozenset(
    int(progs[0])
    for name, progs in MT3_FULL_PLUS.items()
    if name != "Singing Voice (chorus)"
)

_NEG_INF = -1.0e9

_SOLO_CHANNELS_BY_FAMILY: dict[str, tuple[int, ...]] = {
    "strings": (0, 4, 5, 7, 8, 11, 12),
    "woodwinds": (0, 5, 7, 8, 11, 12),
    "brass": (0, 2, 5, 6, 9, 11, 12),
    "keyboard": (0, 1, 2, 5),
}

_ENSEMBLE_CHANNELS_BY_FAMILY: dict[str, tuple[int, ...]] = {
    "keyboard": (0,),
    "strings": (5,),
    "brass": (6,),
    "woodwinds": (7, 8),
    "percussion": (5,),  # Timpani (GM 47) lives in ch 5 in gm_plus!
}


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
        if velEnd - velStart != 1:
            raise ValueError(f"Expected binary velocity range [0, 1], got {(velStart, velEnd)}")
        return cls(
            vocabSize=int(codec.num_classes),
            padId=int(padId),
            eosId=int(eosId),
            unkId=int(unkId),
            shiftStart=int(shiftStart),
            shiftEnd=int(shiftEnd),
            pitchStart=int(pitchStart),
            pitchEnd=int(pitchEnd),
            velOffId=int(velStart),
            velOnId=int(velEnd),
            tieId=int(tieId),
            progStart=int(progStart),
            progEnd=int(progEnd),
            drumStart=int(drumStart),
            drumEnd=int(drumEnd),
        )


@dataclass(frozen=True)
class SlotConstraint:
    """Hard decoding constraints for one active Multi-T5 channel slot (supports `ch 5` fan-out)."""

    channelId: int
    allowedPrograms: frozenset[int]
    pitchMin: int
    pitchMax: int
    allowDrum: bool = False


@dataclass
class _SeqFsmState:
    inTie: bool = True
    shiftTick: int = 0
    prog: int | None = None
    vel: int | None = None
    activePairs: set[tuple[int, int]] = field(default_factory=set)
    finished: bool = False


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


def selectActiveChannelsForPreset(
    preset: InstrumentationPreset | None,
    numChannels: int = 13,
) -> list[int]:
    """
    Select safe `gm_plus` 13-channel indices for `preset`:
      - Solo bowed (`len==1`, strings): `{0, 4, 5, 7, 8, 11, 12}` (`ch 11` vibrato + `ch 12` snap!).
      - Strings-only chamber: `{0, 4, 5, 11}` (`~3x` faster, zero non-string bleed).
      - Multi-family orchestra (`>=3` families): `{0, 2, 4, 5, 6, 7, 8, 9}` (Timpani in `ch 5` & tutti `0/2/9`).
      - `preset is None`: all 13 channels.
    """
    if preset is None or not preset.instruments:
        return list(range(numChannels))
    if len(preset.instruments) == 1:
        fam = preset.instruments[0].family
        chs = set(_SOLO_CHANNELS_BY_FAMILY.get(fam, (0, 1, 5, 12)))
    else:
        chs = _ensembleChannelsForPreset(preset)
    filtered = sorted(c for c in chs if 0 <= c < numChannels)
    return filtered if filtered else list(range(numChannels))


def _programsInChannel(channelId: int, program2channelVocab: dict[int, dict[str, Any]]) -> frozenset[int]:
    return frozenset(
        int(prog)
        for prog, info in program2channelVocab.items()
        if int(info["channel"]) == int(channelId) and int(prog) in TRAINED_MT3_FULL_PLUS_PROGRAMS
    )


def _presetRangeAndDrumFlag(preset: InstrumentationPreset | None) -> tuple[int, int, bool]:
    if preset is None or not preset.instruments:
        return 21, 108, True
    pMin = max(21, min(int(i.midiMin) for i in preset.instruments))
    pMax = min(108, max(int(i.midiMax) for i in preset.instruments))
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
    slots: list[SlotConstraint] = []
    for ch in activeChannels:
        isDrumCh = int(ch) == 12
        progs = frozenset() if isDrumCh else _programsInChannel(int(ch), p2c)
        slots.append(
            SlotConstraint(
                channelId=int(ch),
                allowedPrograms=progs,
                pitchMin=pMin,
                pitchMax=pMax,
                allowDrum=bool(isDrumCh and hasDrumSlot),
            )
        )
    return slots


def _allowedTieTokenIds(st: _SeqFsmState, slot: SlotConstraint, lay: CodecTokenLayout) -> list[int]:
    allowed: list[int] = [lay.tieId]
    allowed.extend(lay.progStart + prog for prog in slot.allowedPrograms)
    if st.prog is not None:
        allowed.extend(
            lay.pitchStart + p
            for p in range(slot.pitchMin, slot.pitchMax + 1)
            if (st.prog, p) not in st.activePairs
        )
    return allowed


def _allowedMelodicBodyIds(st: _SeqFsmState, slot: SlotConstraint, lay: CodecTokenLayout) -> list[int]:
    if not slot.allowedPrograms:
        return []
    ids: list[int] = [lay.velOnId]
    if st.activePairs:
        ids.append(lay.velOffId)
    # In YourMT3+ token order, `program` precedes `velocity` (`note2event.py:711-719`), so all allowed
    # programs must remain selectable even when `st.vel == 0` from the prior note-off.
    ids.extend(lay.progStart + p for p in slot.allowedPrograms)
    if st.prog is not None and st.vel == 1:
        ids.extend(range(lay.pitchStart + slot.pitchMin, lay.pitchStart + slot.pitchMax + 1))
    elif st.prog is not None and st.vel == 0:
        ids.extend(lay.pitchStart + pitch for prog, pitch in st.activePairs if prog == st.prog)
    return ids


def _allowedBodyTokenIds(st: _SeqFsmState, slot: SlotConstraint, lay: CodecTokenLayout) -> list[int]:
    allowed: list[int] = [lay.eosId]
    minShift = max(1, st.shiftTick + 1)
    if minShift <= lay.shiftEnd - lay.shiftStart:
        allowed.extend(range(lay.shiftStart + minShift, lay.shiftEnd + 1))
    if slot.allowDrum:
        allowed.append(lay.velOnId)
        allowed.extend(range(lay.drumStart, lay.drumEnd + 1))
    allowed.extend(_allowedMelodicBodyIds(st, slot, lay))
    return allowed


def _advanceSingleState(st: _SeqFsmState, tok: int, lay: CodecTokenLayout) -> None:
    if st.finished:
        return
    if tok == lay.eosId:
        st.finished = True
    elif tok == lay.tieId:
        st.inTie = False
    elif lay.shiftStart < tok <= lay.shiftEnd:
        st.shiftTick = tok - lay.shiftStart
    elif lay.progStart <= tok <= lay.progEnd:
        st.prog = tok - lay.progStart
    elif tok == lay.velOffId:
        st.vel = 0
    elif tok == lay.velOnId:
        st.vel = 1
    elif lay.pitchStart <= tok <= lay.pitchEnd and st.prog is not None:
        pitch = tok - lay.pitchStart
        if st.inTie or st.vel == 1:
            st.activePairs.add((st.prog, pitch))
        elif st.vel == 0:
            st.activePairs.discard((st.prog, pitch))


def _applyAcousticBiasRow(
    biasTensor: torch.Tensor,
    b: int,
    s: int,
    st: _SeqFsmState,
    slot: SlotConstraint,
    lay: CodecTokenLayout,
    acousticBias: dict[tuple[int, int, int], float],
) -> None:
    if st.inTie or st.vel != 1 or st.prog is None:
        return
    for p in range(slot.pitchMin, slot.pitchMax + 1):
        val = acousticBias.get((slot.channelId, st.shiftTick, p))
        if val is not None:
            biasTensor[b, s, 0, lay.pitchStart + p] = float(val)


class YourMT3GrammarFsmController:
    """
    Stateful per-`(b, slot)` Token Grammar & Preset Constraint Controller hooked at BOTH
    Step 0 (`t5mod_helper:L86`) and Step `t > 0` (`t5mod_helper:L109`).
    """

    def __init__(
        self,
        layout: CodecTokenLayout,
        slotConstraints: list[SlotConstraint],
        batchSize: int,
        maxLength: int = 256,
        acousticBias: dict[tuple[int, int, int], float] | None = None,
    ) -> None:
        self.layout = layout
        self.slotConstraints = list(slotConstraints)
        self.batchSize = int(batchSize)
        self.numSlots = len(slotConstraints)
        self.maxLength = int(maxLength)
        self.acousticBias = acousticBias or {}
        self.states: list[list[_SeqFsmState]] = [
            [_SeqFsmState() for _ in range(self.numSlots)] for _ in range(self.batchSize)
        ]

    def _allowedTokenIdsForState(self, st: _SeqFsmState, slot: SlotConstraint, stepIdx: int) -> list[int]:
        if st.finished:
            return [self.layout.padId]
        if stepIdx >= self.maxLength - 1:
            return [self.layout.eosId]
        if st.inTie:
            return _allowedTieTokenIds(st, slot, self.layout)
        return _allowedBodyTokenIds(st, slot, self.layout)

    def processLogits(self, logits: torch.FloatTensor, stepIdx: int) -> torch.FloatTensor:
        """Apply strict per-`(b, slot)` grammar + preset range mask (and optional ON-only acoustic bias)."""
        squeezeBack = logits.dim() == 3
        logits4 = logits.unsqueeze(1) if squeezeBack else logits
        bsz, nSlots, tStep, vocab = logits4.shape
        if bsz != self.batchSize or nSlots != self.numSlots or tStep != 1:
            raise ValueError(
                f"FSM shape mismatch: expected ({self.batchSize}, {self.numSlots}, 1, {vocab}), got {tuple(logits4.shape)}"
            )

        negInf = max(_NEG_INF, float(torch.finfo(logits4.dtype).min) * 0.5) if logits4.is_floating_point() else _NEG_INF
        mask = torch.full((bsz, nSlots, 1, vocab), negInf, dtype=logits4.dtype, device=logits4.device)
        biasTensor = torch.zeros_like(mask) if self.acousticBias else None
        for b in range(bsz):
            for s in range(nSlots):
                st = self.states[b][s]
                slot = self.slotConstraints[s]
                mask[b, s, 0, self._allowedTokenIdsForState(st, slot, stepIdx)] = 0.0
                if biasTensor is not None:
                    _applyAcousticBiasRow(biasTensor, b, s, st, slot, self.layout, self.acousticBias)

        out = logits4 + mask
        if biasTensor is not None:
            out = out + biasTensor
        return out.squeeze(1) if squeezeBack else out

    def updateState(self, selectedIds: torch.LongTensor, _logits: torch.FloatTensor, _stepIdx: int) -> None:
        """Advance per-`(b, slot)` FSM state after token selection at Step 0 or Step `t > 0`."""
        ids = selectedIds.unsqueeze(1) if selectedIds.dim() == 2 else selectedIds
        idsCpu = ids.detach().cpu().tolist()
        for b in range(self.batchSize):
            for s in range(self.numSlots):
                _advanceSingleState(self.states[b][s], int(idsCpu[b][s][0]), self.layout)
