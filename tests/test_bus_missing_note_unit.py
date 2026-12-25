from __future__ import annotations

import math

import numpy as np

from engine.calibration.DeTailBasis import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import DeTailRecord, InstrumentationPreset, InstrumentSpec, NoteEvent
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.synthesis.BusDiscreteRefiner import _RefineContext
from engine.synthesis.BusMissingNoteRecovery import (
    _buildMissingNoteCandidate,
    _buildPitchToTplMap,
    _computePitchHarmonicComb,
    _estimateMissingNoteDurationFrames,
    _findMissingOnsetFrames,
    _framePassesOnsetGate,
    _isBlockedByExistingOrReverb,
    _prepareAddSearchArrays,
    _resolveCandidateInstrument,
    _stage3MissingNoteRecovery,
    _tryAcceptMissingNote,
    _tryAddAtFrame,
)
from engine.synthesis.BusModels import DualClockBusConfig
from engine.synthesis.BusPhysics import _hallDecayPerBin, _makeEqGainCurve, _midiToCqtBin


def _mkTpl(p: int, cqtCfg: CQTConfig) -> np.ndarray:
    v = np.zeros(cqtCfg.nBins, dtype=np.float64)
    b0 = _midiToCqtBin(p, cqtCfg)
    for mult, amp in ((1, 1.0), (2, 0.45), (3, 0.22)):
        hb = int(round(b0 + cqtCfg.binsPerOctave * math.log2(mult)))
        if 0 <= hb < cqtCfg.nBins:
            v[hb] = amp
    return v / (float(np.linalg.norm(v)) + 1e-9)


def _mkBasis(specs: list[tuple[str, int, float]], cqtCfg: CQTConfig) -> MultiDynamicBasis:
    wSCols, wTCols, keys, recs = [], [], [], []
    for inst, p, snorm in specs:
        u = _mkTpl(p, cqtCfg)
        wSCols.append(u)
        wTCols.append(u * 0.5)
        keys.append((inst, p))
        recs.append(
            DeTailRecord(
                instrumentId=inst, midiPitch=p, dynamic="mf",
                spectralCentroidHz=440.0, attackRms=0.1, sustainRms=0.1,
                sustainCqtNorm=snorm, tailDecaySec=0.45, harmonicRatios=[1.0, 0.5],
            )
        )
    wS = np.column_stack(wSCols).astype(np.float64)
    wT = np.column_stack(wTCols).astype(np.float64)
    keyMap = {k: i for i, k in enumerate(keys)}
    pitchMap: dict[int, int] = {}
    for i, (_, p) in enumerate(keys):
        pitchMap.setdefault(p, i)
    return MultiDynamicBasis(
        presetName="orch_test", codecProfile="none", synTuningBins=0.0,
        layers={"mf": (wS, keys, recs, wT)},
        keyMaps={"mf": keyMap}, pitchMaps={"mf": pitchMap},
        dynAnchors=(("mf", 86.0),),
    )


def _mkHotDb(
    vCqt: np.ndarray, cqtCfg: CQTConfig,
    flux: np.ndarray | None = None, snrDb: np.ndarray | None = None,
) -> HotSpectralDB:
    F, nT = vCqt.shape
    nMicro = max(2, nT * 2)
    snr = snrDb if snrDb is not None else np.full((88, nMicro), 20.0, dtype=np.float32)
    fl = flux if flux is not None else np.ones(max(1, nT), dtype=np.float32)
    return HotSpectralDB(
        sampleRate=cqtCfg.sampleRate, hopLength=cqtCfg.hopLength,
        frameDurationSec=cqtCfg.frameDurationSec,
        microHopLength=256, microFrameDurationSec=256.0 / float(cqtCfg.sampleRate),
        tuningBins=0.0, vCqt=vCqt.astype(np.float32),
        cqtFreqsHz=np.zeros(F, dtype=np.float32),
        pitchMagH1=np.zeros((88, nMicro), dtype=np.float32),
        pitchMagH2=np.zeros((88, nMicro), dtype=np.float32),
        pitchSnrDb=snr.astype(np.float32),
        pitchD2PhiS4=np.zeros((88, nMicro), dtype=np.float32),
        pitchAttackFlux=np.zeros((88, nMicro), dtype=np.float32),
        transientFlux=fl.astype(np.float32),
    )


def _mkOrchPreset() -> InstrumentationPreset:
    return InstrumentationPreset(
        name="chamber_orch",
        instruments=[
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln.", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=103,
            ),
            InstrumentSpec(
                id="cello", name="Cello", abbreviation="Vc.", family="strings",
                musicxmlSound="strings.cello", midiProgram=43, midiMin=36, midiMax=76,
            ),
            InstrumentSpec(
                id="flute", name="Flute", abbreviation="Fl.", family="woodwinds",
                musicxmlSound="wind.flutes.flute", midiProgram=74, midiMin=60, midiMax=96,
            ),
        ],
    )


def _mkCtx(
    vObs: np.ndarray, hotDb: HotSpectralDB, mb: MultiDynamicBasis,
    cqtCfg: CQTConfig, cfg: DualClockBusConfig | None = None,
    preset: InstrumentationPreset | None = None, barF0Global: int = 0,
) -> _RefineContext:
    F, tBar = vObs.shape
    hall = HallAcousticProfile(rt60Sec=0.6, hfDampingRatio=0.75, tuningCents=0.0)
    gF, _ = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hall.rt60Sec, hall.hfDampingRatio)
    w = np.ones(F, dtype=np.float64)
    vCarry = np.zeros((F, tBar), dtype=np.float64)
    return _RefineContext(
        barStartSec=0.0, barEndSec=max(0.1, tBar * cqtCfg.frameDurationSec), barF0Global=barF0Global,
        vObsBar=vObs.astype(np.float64), hotDb=hotDb, carryVecIn=np.zeros(F),
        weights=w, calGainCurve=w, multiBasis=mb, cqtCfg=cqtCfg, hallProfile=hall,
        config=cfg or DualClockBusConfig(), eqTilt=0.0, gammaF=gF, gainCurve=_makeEqGainCurve(F, 0.0),
        yW=w[:, None] * vObs.astype(np.float64), vCarryRaw=vCarry, vCarryW=vCarry,
        tplCache={}, preset=preset,
    )


def test_orchestra_playable_instrument_routing_no_hijack() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 60
    preset = _mkOrchPreset()
    # Notice violin appears BEFORE flute in keysMf for MIDI 72!
    mb = _mkBasis([("violin", 72, 1.0), ("flute", 72, 1.0), ("cello", 48, 1.0), ("violin", 48, 1.0)], cqtCfg)
    vObs = np.zeros((F, tBar), dtype=np.float64)
    vObs[:, 5:45] += _mkTpl(72, cqtCfg)[:, None] * 2.0
    vObs[:, 5:45] += _mkTpl(48, cqtCfg)[:, None] * 2.0
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg), mb, cqtCfg, preset=preset)
    _, _, _, _, _, _, _, pitchToTpl, _, _ = _prepareAddSearchArrays(ctx)

    # Winning candidate is ("flute", 72) -> MUST stay "flute" (not hijacked to "violin"!)
    builtFlute = _buildMissingNoteCandidate(
        ctx, [], [], 0.8, vObs, 2.0, 1.8, "flute", 72, pitchToTpl, 5, 5 * cqtCfg.frameDurationSec, 2.5, 0.8
    )
    assert builtFlute is not None
    assert builtFlute[0].instrumentId == "flute"

    # Out-of-range ("violin", 48 < midiMin=55) MUST be rejected, while ("cello", 48) succeeds!
    builtBadVln = _buildMissingNoteCandidate(
        ctx, [], [], 0.8, vObs, 2.0, 1.8, "violin", 48, pitchToTpl, 5, 5 * cqtCfg.frameDurationSec, 2.5, 0.8
    )
    assert builtBadVln is None
    builtCello = _buildMissingNoteCandidate(
        ctx, [], [], 0.8, vObs, 2.0, 1.8, "cello", 48, pitchToTpl, 5, 5 * cqtCfg.frameDurationSec, 2.5, 0.8
    )
    assert builtCello is not None
    assert builtCello[0].instrumentId == "cello"


def test_find_missing_onset_frames_detects_downbeat_t0_and_bar_end() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 40
    vObs = np.ones((F, tBar), dtype=np.float64)
    mb = _mkBasis([("piano_rh", 60, 1.0)], cqtCfg)
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg), mb, cqtCfg)

    barFlux = np.full(tBar, 0.05, dtype=np.float64)
    barFlux[0] = 0.90          # Downbeat t = 0!
    barFlux[tBar - 2] = 0.85   # Bar-end pickup t = tBar - 2!
    obsNorm = np.full(tBar, 2.0, dtype=np.float64)
    obsExt = np.concatenate([np.full(6, 0.5), obsNorm])
    resNorm = np.full(tBar, 1.5, dtype=np.float64)

    frames = _findMissingOnsetFrames(ctx, barFlux, obsNorm, obsExt, prePad=6, obsEnergyFloor=0.5, resFrameNorm=resNorm)
    detectedTs = [t for _, t in frames]
    assert 0 in detectedTs
    assert (tBar - 2) in detectedTs


def test_prepare_add_search_arrays_detects_pp_passage_despite_global_fff() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 60
    # Full piece has loud fff climax (amp=100, flux=100) in first half, quiet pp bar (amp=2.0, flux=2.0) in second half
    vFull = np.zeros((F, 240), dtype=np.float64)
    vFull[:, 0:120] = 100.0
    vFull[:, 120:180] = 2.0  # pp bar (-34 dB below fff!)
    fluxFull = np.full(240, 0.1, dtype=np.float64)
    fluxFull[10:110:4] = 100.0
    fluxFull[130] = 2.0  # clear pp onset in bar!

    mb = _mkBasis([("piano_rh", 60, 1.0)], cqtCfg)
    hot = _mkHotDb(vFull, cqtCfg, flux=fluxFull)
    ctx = _mkCtx(vFull[:, 120:180], hot, mb, cqtCfg, barF0Global=120)
    barFlux, _, obsBarNorm, _, _, obsFloor, _, _, _, _ = _prepareAddSearchArrays(ctx)

    # pp bar onset MUST exceed addFluxMin and obsBarNorm MUST exceed obsFloor!
    assert float(barFlux[10]) >= float(ctx.config.addFluxMin)
    assert float(obsBarNorm[10]) >= obsFloor


def test_nan_coherence_rejected_treble_comb_nyquist_and_chord_gate() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 50
    mb = _mkBasis([("piano_rh", 60, 1.0), ("piano_rh", 96, 1.0)], cqtCfg)
    vObs = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, tBar))
    hot = _mkHotDb(vObs, cqtCfg)
    ctx = _mkCtx(vObs, hot, mb, cqtCfg)

    # (a) NaN coherence MUST be rejected (NOT pass with confidence=0.95!)
    hot.pitchPhaseCoherence = lambda *a, **kw: float("nan")  # type: ignore[method-assign]
    builtNan = _buildMissingNoteCandidate(
        ctx, [], [], 0.8, vObs, 2.0, 1.8, "piano_rh", 60, {}, 5, 0.05, 2.5, 0.8
    )
    assert builtNan is None

    # (b) Treble MIDI 96 (amp=0.3) over loud bass MIDI 36 (amp=3.0, 10x louder) must NOT be suppressed < 0.25!
    vMix = _mkTpl(36, cqtCfg)[:, None] * np.full((1, 20), 3.0) + _mkTpl(96, cqtCfg)[:, None] * np.full((1, 20), 0.3)
    assert _computePitchHarmonicComb(vMix, 96, cqtCfg) >= 0.50

    # Extreme treble MIDI 104 (only H1 < F / <= Nyquist) normalized strictly over available harmonics <= Nyquist
    vHi = _mkTpl(104, cqtCfg)[:, None] * np.full((1, 20), 0.5)
    assert _computePitchHarmonicComb(vHi, 104, cqtCfg) >= 0.80

    # (c) Polyphonic chord onset (postPk = 1.04 * preMin) and 4-note missing chord (colScore = 0.45 * rProfNorm) MUST pass!
    barFlux = np.full(tBar, 0.1, dtype=np.float64)
    barFlux[15] = 0.60
    obsNorm = np.full(tBar, 2.0, dtype=np.float64)
    obsExt = np.full(tBar + 6, 2.0, dtype=np.float64)
    obsExt[6 + 15 : 6 + 19] = 2.08  # +4% total 88-key norm jump on top of sustained chord
    assert _framePassesOnsetGate(ctx, 15, barFlux, obsNorm, obsExt, prePad=6, obsEnergyFloor=0.5) is True

    existingBass = [NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.1, offsetSec=0.6, velocity=80)]
    assert _isBlockedByExistingOrReverb(
        existingBass, [], 0.8, rProfNorm=1.0, colScore=0.45, pCand=60, onsetSec=0.12, obsJump=2.0, fluxVal=0.6
    ) is False


def test_stage3_respects_max_adds_per_bar_and_deterministic_sort() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 120
    fsec = cqtCfg.frameDurationSec
    pitches = [60, 64, 67, 72]
    onFrames = [10, 35, 60, 85]
    vObs = np.zeros((F, tBar), dtype=np.float64)
    flux = np.full(tBar, 0.05, dtype=np.float64)
    for p, tf in zip(pitches, onFrames):
        vObs[:, tf : tf + 18] += _mkTpl(p, cqtCfg)[:, None] * 2.0
        flux[tf] = 1.0

    mb = _mkBasis([("piano_rh", p, 1.0) for p in pitches], cqtCfg)
    cfg = DualClockBusConfig(maxAddsPerBar=5, dirtyBarThreshold=0.10)
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg, flux=flux), mb, cqtCfg, cfg=cfg)
    cur0 = ctx.evalCandidate([])
    outNotes, _, nAdded = _stage3MissingNoteRecovery(ctx, [], cur0, prevBarNotes=[])
    assert nAdded == 4 and len(outNotes) == 4

    # Deterministic sort: (onsetSec, midiPitch, instrumentId, voice)
    nA = NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.5, offsetSec=0.9, velocity=80, voice=1)
    nB = NoteEvent(instrumentId="flute", midiPitch=72, onsetSec=0.5, offsetSec=0.9, velocity=80, voice=1)
    nC = NoteEvent(instrumentId="flute", midiPitch=72, onsetSec=0.5, offsetSec=0.9, velocity=80, voice=2)
    curBase = ctx.evalCandidate([nA, nC])
    curBase.finalResidual, curBase.nominalResidual = 0.8, 0.8
    curBetter = ctx.evalCandidate([nA, nC, nB])
    curBetter.finalResidual, curBetter.nominalResidual = 0.2, 0.2
    ctx.solveCandidateFn = lambda cand: curBetter
    accepted = _tryAcceptMissingNote(ctx, [nA, nC], curBase, nB, 0, 20)
    assert accepted is not None
    assert [(n.instrumentId, n.voice) for n in accepted[0]] == [("flute", 1), ("flute", 2), ("violin", 1)]


def test_gradual_attack_duration_and_short_hotdb_index_guard() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 60
    mb = _mkBasis([("violin", 69, 1.0)], cqtCfg)
    vObs = np.zeros((F, tBar), dtype=np.float64)
    b69 = _midiToCqtBin(69, cqtCfg)
    # Gradual string attack: frame 0 is 0.10 (< 0.28 * peak!), peaks at frame 2 = 2.0, sustains 25 frames!
    env = np.zeros(tBar, dtype=np.float64)
    env[10] = 0.10
    env[11] = 0.80
    env[12:35] = 2.0
    vObs[b69, :] = env
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg), mb, cqtCfg)
    dur = _estimateMissingNoteDurationFrames(ctx, vObs, 69, tPk=10)
    assert dur >= 20

    # Short hotDb.vCqt (shorter than barF0Global + tBar) must NOT raise IndexError!
    shortHot = _mkHotDb(vObs[:, :15], cqtCfg)
    ctxShort = _mkCtx(vObs, shortHot, mb, cqtCfg, barF0Global=10)
    barFlux, wCol, obsBarNorm, obsExtNorm, prePad, obsFloor, keysMf, pitchToTpl, wW, wWSqrt = _prepareAddSearchArrays(ctxShort)
    notesOut, _, _, _ = _tryAddAtFrame(
        ctxShort, [], ctxShort.evalCandidate([]), tPk=30, rPos=vObs, rPosW=wCol * vObs,
        barFlux=barFlux, obsExtNorm=obsExtNorm, prePad=prePad, keysMf=keysMf,
        pitchToTpl=pitchToTpl, wW=wW, wWSqrt=wWSqrt, recentPrevNotes=[], rt60GuardSec=0.8, addTrials=0,
    )
    assert isinstance(notesOut, list)


def test_rf2b3_16_bmnr_instrument_pitch_bounds_ssot_and_anti_hijack() -> None:
    """[RF2B3-16] BMNR uses SSOT pitch bounds (contrabassoon/english_horn/bass_clarinet) and rejects unknown preset inst."""
    from engine.Schema import InstrumentationPreset, InstrumentSpec
    import engine.synthesis.BusMissingNoteRecovery as bmnr

    assert bmnr._instrumentPitchBounds("contrabassoon", None) == (22, 58)
    assert bmnr._instrumentPitchBounds("english_horn", None) == (52, 81)
    assert bmnr._instrumentPitchBounds("bass_clarinet", None) == (38, 84)
    soloVln = InstrumentationPreset(
        name="solo_violin",
        instruments=[
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln.", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2, midiMin=55, midiMax=93,
            )
        ],
    )
    assert bmnr._instrumentPitchBounds("tuba", soloVln) == (1, 0)
    assert bmnr._instrumentPitchBounds("violin", soloVln) == (55, 93)


def test_rf2b3_17_piano_concerto_pitch_to_tpl_not_hijacked_by_violin() -> None:
    """[RF2B3-17] `_buildPitchToTplMap` must only index piano hands so concerto strings never hijack `piano_rh`."""
    concerto = InstrumentationPreset(
        name="piano_concerto",
        instruments=[
            InstrumentSpec(id="violin", name="Violin", abbreviation="Vln.", family="strings", musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2, midiMin=55, midiMax=93),
            InstrumentSpec(id="piano_rh", name="Piano RH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, clefSign="G", clefLine=2, midiMin=21, midiMax=108),
            InstrumentSpec(id="piano_lh", name="Piano LH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, clefSign="F", clefLine=4, midiMin=21, midiMax=108),
            InstrumentSpec(id="cello", name="Cello", abbreviation="Vc.", family="strings", musicxmlSound="strings.cello", midiProgram=43, clefSign="F", clefLine=4, midiMin=36, midiMax=72),
        ],
    )
    pitchToTpl = _buildPitchToTplMap([("violin", 55), ("piano_rh", 55), ("cello", 48)])
    resolved = _resolveCandidateInstrument("piano_rh", 55, pitchToTpl, concerto)
    assert resolved in ("piano_rh", "piano_lh"), f"Piano hand hijacked by orchestral string: got {resolved!r}"


def test_rf2b3_18_pickup_end_of_bar_and_nan_in_other_bar_obs_floor() -> None:
    """[RF2B3-18] End-of-bar pickups (tBar-2, tBar-1) must survive duration clamp, and Bar 3 NaN must not poison Bar 1 obsFloor."""
    cqtCfg = CQTConfig()
    F, tBar = int(cqtCfg.nBins), 172
    fsec = float(cqtCfg.frameDurationSec)
    barEndSec = round(tBar * fsec, 4)
    vObs = _mkTpl(67, cqtCfg)[:, None] * np.ones((1, tBar))
    mb = _mkBasis([("piano_rh", 67, 1.0)], cqtCfg)
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg), mb, cqtCfg)
    ctx.barEndSec = barEndSec
    pitchToTpl = _buildPitchToTplMap([("piano_rh", 67)])

    for tPk in (tBar - 2, tBar - 1):
        onsetSec = round(tPk * fsec, 4)
        cand = _buildMissingNoteCandidate(
            ctx, [], [], 0.0, vObs, rProfNorm=1.0, colScore=0.9, instId="piano_rh", pCand=67,
            pitchToTpl=pitchToTpl, tPk=tPk, onsetSec=onsetSec, obsJump=8.0, fluxVal=0.8,
        )
        assert cand is not None, f"End-of-bar pickup at tPk={tPk} (tBar={tBar}) wrongly dropped!"
        note, _ = cand
        assert (note.offsetSec - note.onsetSec) > 0.03, f"Pickup duration too short: {note.offsetSec - note.onsetSec:.4f}s"

    # [RF2B3-18b] Single NaN in Bar 3 (frame 160) must NOT turn Bar 1 obsFloor into NaN!
    vLong = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, 200))
    vLong[0, 160] = float("nan")
    hotNan = _mkHotDb(vLong, cqtCfg)
    ctxBar1 = _mkCtx(vLong[:, :40].copy(), hotNan, _mkBasis([("piano_rh", 60, 1.0)], cqtCfg), cqtCfg, barF0Global=0)
    _, _, _, _, _, obsFloor, _, _, _, _ = _prepareAddSearchArrays(ctxBar1)
    assert math.isfinite(obsFloor) and obsFloor > 0.0, f"Bar 3 NaN poisoned Bar 1 obsFloor={obsFloor!r}"


def test_ghp33_reverb_dedup_blocks_same_pitch_within_075s() -> None:
    """[GHP-33] Reverb double-trigger dedup window must block same-pitch onsets within 0.075s (up from 0.045s)."""
    existing = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.200, offsetSec=0.600, velocity=80)]
    assert _isBlockedByExistingOrReverb(
        existing, [], 0.8, rProfNorm=1.0, colScore=0.9, pCand=60, onsetSec=0.260, obsJump=2.5, fluxVal=0.8, instId="piano_rh"
    ) is True
    assert _isBlockedByExistingOrReverb(
        existing, [], 0.8, rProfNorm=1.0, colScore=0.9, pCand=60, onsetSec=0.285, obsJump=2.5, fluxVal=0.8, instId="piano_rh"
    ) is False

