from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from engine.Config import loadPreset
from engine.coupled.YourMT3LogitController import (
    CodecTokenLayout,
    SlotConstraint,
    TRAINED_MT3_FULL_PLUS_PROGRAMS,
    YourMT3GrammarFsmController,
    buildPresetSlotConstraints,
    selectActiveChannelsForPreset,
)
from engine.Schema import InstrumentSpec, InstrumentationPreset


def _stdLayout() -> CodecTokenLayout:
    return CodecTokenLayout(
        vocabSize=596,
        padId=0,
        eosId=1,
        unkId=2,
        shiftStart=3,
        shiftEnd=208,
        pitchStart=209,
        pitchEnd=336,
        velOffId=337,
        velOnId=338,
        tieId=339,
        progStart=340,
        progEnd=467,
        drumStart=468,
        drumEnd=595,
    )


def _stubTaskManager() -> SimpleNamespace:
    p2c = {
        0: {"channel": 0},
        2: {"channel": 0},
        8: {"channel": 0},
        16: {"channel": 1},
        32: {"channel": 4},
        40: {"channel": 5},
        41: {"channel": 5},
        42: {"channel": 5},
        43: {"channel": 5},
        46: {"channel": 5},
        47: {"channel": 5},
        48: {"channel": 5},
        56: {"channel": 6},
        60: {"channel": 6},
        73: {"channel": 8},
        100: {"channel": 11},
    }
    return SimpleNamespace(program2channel_vocab=p2c)


def test_fx151_1_fp16_safe_mask_no_bias_leak_and_prefix_tstep() -> None:
    """[FX151.1|FATAL] fp16 dtype-safe mask, forced-EOS/finished mask, and prefix tStep>1 support."""
    lay = _stdLayout()
    slot = SlotConstraint(channelId=5, allowedPrograms=frozenset({42}), pitchMin=36, pitchMax=72, allowDrum=False)
    fsm = YourMT3GrammarFsmController(layout=lay, slotConstraints=[slot], batchSize=1, maxLength=6)

    # 1. Float16 must NOT crash or produce NaN/Inf
    fp16Logits = torch.zeros((1, 1, 1, lay.vocabSize), dtype=torch.float16)
    out16 = fsm.processLogits(fp16Logits, stepIdx=0)
    assert out16.dtype == torch.float16 and bool(torch.all(torch.isfinite(out16)))

    # Advance to body with prog=42, vel=1, then test forced-EOS (stepIdx=maxLength-1) & finished state
    fsm.updateState(torch.tensor([[[lay.tieId]]]), out16, 0)
    fsm.updateState(torch.tensor([[[lay.progStart + 42]]]), out16, 1)
    fsm.updateState(torch.tensor([[[lay.velOnId]]]), out16, 2)

    # 2. At stepIdx == maxLength - 1 (forced EOS), acousticBias MUST NOT leak onto masked pitch token (check fp16!)
    forcedLogits = torch.zeros((1, 1, 1, lay.vocabSize), dtype=torch.float16)
    outForced = fsm.processLogits(forcedLogits, stepIdx=5)
    assert float(outForced[0, 0, 0, lay.pitchStart + 60].item()) == float(outForced[0, 0, 0, lay.pitchStart + 61].item()), (
        "acousticBias leaked onto masked pitch token during forced EOS step!"
    )

    # 3. After EOS (st.finished == True), acousticBias MUST NOT leak onto masked pitch token
    fsm.updateState(torch.tensor([[[lay.eosId]]]), outForced, 5)
    outFin = fsm.processLogits(forcedLogits, stepIdx=6)
    assert float(outFin[0, 0, 0, lay.pitchStart + 60].item()) == float(outFin[0, 0, 0, lay.pitchStart + 61].item()), (
        "acousticBias leaked onto masked pitch token when st.finished=True!"
    )

    # 4. prefix_ids (tStep > 1) must be accepted cleanly (masking last step only) & reset() must exist
    fsm.reset()
    prefixLogits = torch.zeros((1, 1, 3, lay.vocabSize), dtype=torch.float32)
    outPref = fsm.processLogits(prefixLogits, stepIdx=0)
    assert tuple(outPref.shape) == (1, 1, 3, lay.vocabSize)
    assert float(outPref[0, 0, 0, 0].item()) == 0.0  # prefix step untouched
    assert float(outPref[0, 0, 2, lay.tieId].item()) == 0.0  # last step masked by FSM

    # 5. maxLength < 2 must fail loud
    with pytest.raises(ValueError):
        YourMT3GrammarFsmController(layout=lay, slotConstraints=[slot], batchSize=1, maxLength=1)


def test_fx151_2_fsm_tie_before_eos_no_zero_progress_and_active_pairs_sync() -> None:
    """[FX151.2|FATAL] Force tieId at maxLength-2 if still inTie, break prog/velOn loops, and block dup Note-ON & dead velOff."""
    lay = _stdLayout()
    slot = SlotConstraint(channelId=5, allowedPrograms=frozenset({40, 42}), pitchMin=36, pitchMax=72, allowDrum=False)
    fsm = YourMT3GrammarFsmController(layout=lay, slotConstraints=[slot], batchSize=1, maxLength=4)
    zeros = torch.zeros((1, 1, 1, lay.vocabSize), dtype=torch.float32)

    # 1. At stepIdx == maxLength - 2 while still inTie, ONLY tieId must be allowed (guarantees tie before forced EOS!)
    outPenult = fsm.processLogits(zeros, stepIdx=2)
    allowedPenult = (outPenult[0, 0, 0] > -1000.0).nonzero(as_tuple=False).flatten().tolist()
    assert allowedPenult == [lay.tieId], f"Expected forced tieId at maxLength-2, got {allowedPenult}"

    # 2. Break zero-progress loops: once prog=40 is selected, prog=40 must NOT remain selectable; same for velOn
    fsm2 = YourMT3GrammarFsmController(layout=lay, slotConstraints=[slot], batchSize=1, maxLength=16)
    fsm2.updateState(torch.tensor([[[lay.tieId]]]), zeros, 0)
    fsm2.updateState(torch.tensor([[[lay.progStart + 40]]]), zeros, 1)
    outAfterProg = fsm2.processLogits(zeros, stepIdx=2)
    assert float(outAfterProg[0, 0, 0, lay.progStart + 40].item()) < -1000.0, "Zero-progress prog=40 self-loop allowed!"

    fsm2.updateState(torch.tensor([[[lay.velOnId]]]), zeros, 2)
    outAfterVel = fsm2.processLogits(zeros, stepIdx=3)
    assert float(outAfterVel[0, 0, 0, lay.velOnId].item()) < -1000.0, "Zero-progress velOn self-loop allowed!"

    # 3. Sync activePairs vs event2note: once (40, 60) is Note-ON, duplicate Note-ON for pitch 60 must be blocked!
    fsm2.updateState(torch.tensor([[[lay.pitchStart + 60]]]), zeros, 3)
    outAfterOn = fsm2.processLogits(zeros, stepIdx=4)
    assert float(outAfterOn[0, 0, 0, lay.pitchStart + 60].item()) < -1000.0, (
        "Duplicate Note-ON on already-active (prog=40, pitch=60) allowed!"
    )

    # 4. Dead velOffId across programs: switching to prog=42 (which has 0 active pairs) must NOT allow velOffId!
    fsm2.updateState(torch.tensor([[[lay.progStart + 42]]]), zeros, 4)
    outAfterSwitch = fsm2.processLogits(zeros, stepIdx=5)
    assert float(outAfterSwitch[0, 0, 0, lay.velOffId].item()) < -1000.0, (
        "Dead velOffId allowed for prog=42 which has 0 active pairs!"
    )

    # 5. Pure drum slot must NOT allow velOnId in body
    drumSlot = SlotConstraint(channelId=12, allowedPrograms=frozenset(), pitchMin=21, pitchMax=108, allowDrum=True)
    fsmDrum = YourMT3GrammarFsmController(layout=lay, slotConstraints=[drumSlot], batchSize=1, maxLength=16)
    fsmDrum.updateState(torch.tensor([[[lay.tieId]]]), zeros, 0)
    outDrum = fsmDrum.processLogits(zeros, stepIdx=1)
    assert float(outDrum[0, 0, 0, lay.velOnId].item()) < -1000.0, "Pure drum slot allowed redundant velOnId!"


def test_fx151_3_solo_piano_no_dead_ch12_slot_validation_and_program_filter() -> None:
    """[FX151.3|FATAL] solo_piano solo channels, no dead ch 12 for winds/brass/timpani, SlotConstraint validation & filter."""
    # 1. solo_piano (2 staves: piano_rh + piano_lh) MUST map to keyboard solo channels [0, 1, 2, 5]
    soloPiano = loadPreset("solo_piano")
    pianoChs = selectActiveChannelsForPreset(soloPiano, numChannels=13)
    assert pianoChs == [0, 1, 2, 5], f"solo_piano missed keyboard solo channels: got {pianoChs}"

    # 2. Solo woodwind, solo brass, and solo timpani must NOT allocate dead ch 12
    soloFlute = InstrumentationPreset(
        name="solo_flute", description="Solo flute",
        instruments=[InstrumentSpec(
            id="flute", name="Flute", abbreviation="Fl.", family="woodwinds",
            musicxmlSound="wind.flutes.flute", midiProgram=74, clefSign="G", clefLine=2, midiMin=60, midiMax=96,
        )],
    )
    soloTrumpet = InstrumentationPreset(
        name="solo_trumpet", description="Solo trumpet",
        instruments=[InstrumentSpec(
            id="trumpet", name="Trumpet", abbreviation="Tpt.", family="brass",
            musicxmlSound="brass.trumpet", midiProgram=57, clefSign="G", clefLine=2, midiMin=55, midiMax=82,
        )],
    )
    soloTimpani = InstrumentationPreset(
        name="solo_timpani", description="Solo timpani",
        instruments=[InstrumentSpec(
            id="timpani", name="Timpani", abbreviation="Timp.", family="percussion",
            musicxmlSound="drum.timpani", midiProgram=48, clefSign="F", clefLine=4, midiMin=36, midiMax=57,
        )],
    )
    assert 12 not in selectActiveChannelsForPreset(soloFlute, numChannels=13), "Dead ch 12 allocated for solo woodwind!"
    assert 12 not in selectActiveChannelsForPreset(soloTrumpet, numChannels=13), "Dead ch 12 allocated for solo brass!"
    assert 12 not in selectActiveChannelsForPreset(soloTimpani, numChannels=13), "Dead ch 12 allocated for solo timpani!"

    # 3. numChannels <= 0 must raise ValueError
    with pytest.raises(ValueError):
        selectActiveChannelsForPreset(soloPiano, numChannels=0)

    # 4. SlotConstraint validation blocks silent token aliasing (pitchMax=130 -> velOff/velOn/tie!)
    with pytest.raises(ValueError):
        SlotConstraint(channelId=5, allowedPrograms=frozenset({42}), pitchMin=36, pitchMax=130)
    with pytest.raises(ValueError):
        SlotConstraint(channelId=5, allowedPrograms=frozenset({42}), pitchMin=72, pitchMax=36)
    with pytest.raises(ValueError):
        SlotConstraint(channelId=5, allowedPrograms=frozenset({200}), pitchMin=36, pitchMax=72)

    # 5. buildPresetSlotConstraints filters out Timpani (47) & Harp (46) on ch 5 for chamber_strings
    chamber = loadPreset("chamber_strings")
    tm = _stubTaskManager()
    slots = buildPresetSlotConstraints(chamber, tm, activeChannels=[0, 4, 5, 11])
    ch5Slot = [s for s in slots if s.channelId == 5][0]
    assert 47 not in ch5Slot.allowedPrograms and 46 not in ch5Slot.allowedPrograms, (
        f"chamber_strings ch 5 leaked Timpani/Harp: {sorted(ch5Slot.allowedPrograms)}"
    )
    assert 40 in ch5Slot.allowedPrograms and 42 in ch5Slot.allowedPrograms

    # 6. Exact 35 trained programs exported
    assert len(TRAINED_MT3_FULL_PLUS_PROGRAMS) == 35 and 101 not in TRAINED_MT3_FULL_PLUS_PROGRAMS

    # 7. solo_cello must never allocate dead channel 12 or enable allowDrum
    soloCello = loadPreset("solo_cello")
    celloChs = selectActiveChannelsForPreset(soloCello, numChannels=13)
    assert 12 not in celloChs and 5 in celloChs
    celloSlots = buildPresetSlotConstraints(soloCello, tm, activeChannels=celloChs)
    assert all(not s.allowDrum for s in celloSlots)


def test_rf2b4_20_21_where_mask_blocks_inf_nan_fp16_and_breaks_prog_vel_2cycles() -> None:
    """[RF2B4-20|21] torch.where blocks +inf/NaN/fp16 +40000 bypass; updateState processes full prefix & breaks 2-cycles."""
    lay = _stdLayout()
    slot = SlotConstraint(channelId=5, allowedPrograms=frozenset({40, 42}), pitchMin=36, pitchMax=72, allowDrum=False)
    fsm = YourMT3GrammarFsmController(layout=lay, slotConstraints=[slot], batchSize=1, maxLength=32)

    # RF2B4-20a: +inf and NaN on forbidden tokens MUST be replaced with finite negInf (not +inf/NaN!)
    badFp32 = torch.zeros((1, 1, 1, lay.vocabSize), dtype=torch.float32)
    badFp32[0, 0, 0, lay.eosId] = float("inf")
    badFp32[0, 0, 0, lay.unkId] = float("nan")
    out32 = fsm.processLogits(badFp32, stepIdx=0)
    assert bool(torch.isfinite(out32[0, 0, 0, lay.eosId])) and float(out32[0, 0, 0, lay.eosId].item()) < -1e6
    assert bool(torch.isfinite(out32[0, 0, 0, lay.unkId])) and float(out32[0, 0, 0, lay.unkId].item()) < -1e6

    # RF2B4-20b: fp16 +40000 on forbidden token must NOT survive as +7248 > allowed 0.0
    badFp16 = torch.zeros((1, 1, 1, lay.vocabSize), dtype=torch.float16)
    badFp16[0, 0, 0, lay.eosId] = torch.tensor(40000.0, dtype=torch.float16)
    out16 = fsm.processLogits(badFp16, stepIdx=0)
    assert float(out16[0, 0, 0, lay.eosId].item()) < -10000.0

    # RF2B4-21a: updateState with multi-token prefix (T=3) must advance EVERY token (tie -> prog 40 -> velOn)
    fsmPref = YourMT3GrammarFsmController(layout=lay, slotConstraints=[slot], batchSize=1, maxLength=32)
    prefixIds = torch.tensor([[[lay.tieId, lay.progStart + 40, lay.velOnId]]], dtype=torch.long)
    fsmPref.updateState(prefixIds, out32, 0)
    stPref = fsmPref.states[0][0]
    assert stPref.inTie is False and stPref.prog == 40 and stPref.vel == 1

    # RF2B4-21b: break 2-cycle zero-progress prog_40 -> prog_42 -> prog_40 on same shiftTick, reset on pitch/shift
    zeros = torch.zeros((1, 1, 1, lay.vocabSize), dtype=torch.float32)
    fsmCyc = YourMT3GrammarFsmController(layout=lay, slotConstraints=[slot], batchSize=1, maxLength=32)
    fsmCyc.updateState(torch.tensor([[[lay.tieId]]]), zeros, 0)
    fsmCyc.updateState(torch.tensor([[[lay.progStart + 40]]]), zeros, 1)
    fsmCyc.updateState(torch.tensor([[[lay.progStart + 42]]]), zeros, 2)
    outCyc = fsmCyc.processLogits(zeros, stepIdx=3)
    assert float(outCyc[0, 0, 0, lay.progStart + 40].item()) < -1000.0, "2-cycle prog_40 -> prog_42 -> prog_40 allowed!"

    # After emitting a pitch (real progress), prog_40 is allowed again on the same tick
    fsmCyc.updateState(torch.tensor([[[lay.velOnId, lay.pitchStart + 60]]]), zeros, 3)
    outAfterPitch = fsmCyc.processLogits(zeros, stepIdx=5)
    assert float(outAfterPitch[0, 0, 0, lay.progStart + 40].item()) == 0.0

    # Break velOn -> velOff -> velOn 2-cycle on same tick without emitting a pitch
    fsmCyc.updateState(torch.tensor([[[lay.shiftStart + 5]]]), zeros, 6)
    fsmCyc.updateState(torch.tensor([[[lay.velOffId]]]), zeros, 7)
    outVelCyc = fsmCyc.processLogits(zeros, stepIdx=8)
    assert float(outVelCyc[0, 0, 0, lay.velOnId].item()) < -1000.0, "2-cycle velOn -> velOff -> velOn allowed!"


def test_fix02_orchestra_channel_isolation_per_channel_pitch_bounds_and_drums() -> None:
    """full_orchestra drops junk ch 0/2/9 and enforces per-channel pitch bounds; drums isolate strictly to ch 12."""
    p2cFull = {
        0: {"channel": 0}, 2: {"channel": 0}, 8: {"channel": 1}, 16: {"channel": 2},
        40: {"channel": 5}, 41: {"channel": 5}, 42: {"channel": 5}, 43: {"channel": 5}, 47: {"channel": 5}, 48: {"channel": 5},
        56: {"channel": 6}, 57: {"channel": 6}, 58: {"channel": 6}, 60: {"channel": 6},
        68: {"channel": 7}, 70: {"channel": 7}, 71: {"channel": 7},
        73: {"channel": 8},
        80: {"channel": 9},
    }
    tm = SimpleNamespace(program2channel_vocab=p2cFull)

    orch = loadPreset("full_orchestra")
    orchChs = selectActiveChannelsForPreset(orch, numChannels=13)
    assert orchChs == [5, 6, 7, 8], f"full_orchestra leaked non-orchestral channels: {orchChs}"
    orchSlots = {s.channelId: s for s in buildPresetSlotConstraints(orch, tm, activeChannels=orchChs)}
    assert (orchSlots[8].pitchMin, orchSlots[8].pitchMax) == (60, 96)
    assert (orchSlots[6].pitchMin, orchSlots[6].pitchMax) == (28, 82)
    assert (orchSlots[7].pitchMin, orchSlots[7].pitchMax) == (34, 88)
    assert (orchSlots[5].pitchMin, orchSlots[5].pitchMax) == (28, 93)
    assert all(not s.allowDrum for s in orchSlots.values())

    sym = loadPreset("symphonic_orchestra_percussion")
    symChs = selectActiveChannelsForPreset(sym, numChannels=13)
    assert symChs == [5, 6, 7, 8, 12]
    symSlots = {s.channelId: s for s in buildPresetSlotConstraints(sym, tm, activeChannels=symChs)}
    assert symSlots[12].allowDrum is True and symSlots[12].allowedPrograms == frozenset()
    assert (symSlots[12].pitchMin, symSlots[12].pitchMax) == (35, 81)
    assert all(not symSlots[c].allowDrum for c in (5, 6, 7, 8))

    soloDrums = loadPreset("solo_drums")
    assert selectActiveChannelsForPreset(soloDrums, numChannels=13) == [12]
    drumSlots = buildPresetSlotConstraints(soloDrums, tm, activeChannels=[12])
    assert len(drumSlots) == 1 and drumSlots[0].allowDrum is True

    soloTimp = loadPreset("solo_timpani")
    assert selectActiveChannelsForPreset(soloTimp, numChannels=13) == [5]
    timpSlots = buildPresetSlotConstraints(soloTimp, tm, activeChannels=[5])
    assert len(timpSlots) == 1 and timpSlots[0].allowedPrograms == frozenset({47}) and timpSlots[0].allowDrum is False


