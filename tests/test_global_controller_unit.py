from __future__ import annotations

import numpy as np
import pytest

from engine.conductor import GlobalController as gcMod
from engine.conductor.GlobalController import _buildSphereHairpinsForPreset, runGlobalController
from engine.Config import loadPreset
from engine.coupled.StateTensor import MotifLedger, NotePosteriorRecord, StateTensor
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, InstrumentSpec, MixerSolution, NoteEvent


def _makeSineAudio(durationSec: float, sr: int = 22050, ampLow: float = 0.04, ampHigh: float = 0.28) -> np.ndarray:
    n = int(round(durationSec * sr))
    t = np.linspace(0.0, durationSec, n, endpoint=False)
    env = np.linspace(ampLow, ampHigh, n)
    return (env * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def test_fx117_1_beat_times_reintegrated_with_smoothed_tempos() -> None:
    """
    Audit #40 [F-01]:
      After _smoothConnectedTempoWave smooths beatTemposBpm, updatedGraph.beatTimesSec MUST be
      re-integrated so 60.0 / diff(beatTimesSec) matches beatTemposBpm (single consistent timeline!).
    """
    preset = loadPreset("solo_piano")
    # Jittery 16-beat timeline alternating ~105 BPM (0.57s) and ~136 BPM (0.44s)
    bts = [0.0]
    for k in range(15):
        bts.append(round(bts[-1] + (0.57 if k % 2 == 0 else 0.44), 4))
    dur = bts[-1] + 0.50
    notes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=60 + (k % 8),
            onsetSec=bts[k], offsetSec=bts[k] + 0.35, velocity=80,
        )
        for k in range(len(bts))
    ]
    g = CandidateNoteGraph(
        presetName=preset.name, durationSec=dur, tempoBpm=120.0,
        beatTimesSec=bts, notes=notes,
    )
    y = _makeSineAudio(dur, sr=22050)
    gOut, _, _ = runGlobalController(g, y, preset, sampleRate=22050)

    assert len(gOut.beatTimesSec) == len(bts)
    assert gOut.beatTimesSec == bts
    rawBpms = [60.0 / (bts[k + 1] - bts[k]) for k in range(len(bts) - 1)]
    assert float(np.std(gOut.beatTemposBpm)) < float(np.std(rawBpms))


def test_fx117_2_single_hand_piano_not_multi_inst_and_no_empty_staff_hairpin() -> None:
    """
    Audit #40 [F-02]:
      (a) Solo piano with ONLY piano_lh notes MUST NOT enter orchestral isMultiInst mode
          and MUST NOT place hairpins onto the empty piano_rh staff.
      (b) Non-standard 2-staff keyboard presets (harp_rh/harp_lh) are recognized as grand-staff solo
          and also pick the non-empty staff for hairpins.
    """
    preset = loadPreset("solo_piano")
    bts = [k * 0.5 for k in range(16)]
    dur = 8.0
    lhOnlyNotes = [
        NoteEvent(
            instrumentId="piano_lh", midiPitch=48 + (k % 5),
            onsetSec=bts[k], offsetSec=bts[k] + 0.40, velocity=76, dynamic="p",
        )
        for k in range(16)
    ]
    g = CandidateNoteGraph(
        presetName=preset.name, durationSec=dur, tempoBpm=120.0,
        beatTimesSec=bts, notes=lhOnlyNotes,
    )
    y = _makeSineAudio(dur, sr=22050, ampLow=0.03, ampHigh=0.35)
    # Poison mixer solution with extreme fff on piano_lh: solo piano MUST NOT apply orchestral mixer dynamic shift
    mixer = MixerSolution(
        instrumentGains={"piano_rh": 1.0, "piano_lh": 1.0},
        instrumentDynamics={"piano_rh": "ff", "piano_lh": "pp"},
        mixerBypassed=False,
    )
    gBase, _, _ = runGlobalController(g, y, preset, sampleRate=22050, mixerSolution=None)
    gWithMix, _, _ = runGlobalController(g, y, preset, sampleRate=22050, mixerSolution=mixer)
    assert [n.dynamic for n in gWithMix.notes] == [n.dynamic for n in gBase.notes], (
        "Single-hand solo piano was falsely hijacked into orchestral isMultiInst mixer shift!"
    )
    assert len(gBase.hairpins) >= 1
    assert all(hp.instrumentId == "piano_lh" for hp in gBase.hairpins), (
        f"Hairpins attached to empty piano_rh staff: {[hp.instrumentId for hp in gBase.hairpins]}"
    )

    # (b) 2-staff solo harp preset (harp_rh / harp_lh) with only harp_lh active
    harpPreset = InstrumentationPreset(
        name="solo_harp",
        instruments=[
            InstrumentSpec(
                id="harp_rh", name="Harp RH", abbreviation="Hrp", family="strings",
                musicxmlSound="pluck.harp", midiProgram=47, midiMin=48, midiMax=103,
            ),
            InstrumentSpec(
                id="harp_lh", name="Harp LH", abbreviation="Hrp", family="strings",
                musicxmlSound="pluck.harp", midiProgram=47, midiMin=24, midiMax=72,
            ),
        ],
    )
    harpNotes = [
        NoteEvent(instrumentId="harp_lh", midiPitch=48, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=76)
        for k in range(16)
    ]
    gHarp = CandidateNoteGraph(
        presetName="solo_harp", durationSec=8.0, tempoBpm=120.0, beatTimesSec=bts, notes=harpNotes,
    )
    beatSpans = [(k * 0.5, (k + 1) * 0.5) for k in range(16)]
    rmsDb = np.linspace(-34.0, -20.0, 16)
    hidDyns = ["p"] * 4 + ["mp"] * 4 + ["mf"] * 4 + ["f"] * 4
    hpsHarp, nPr, nPf, _ = _buildSphereHairpinsForPreset(
        gHarp, harpPreset, hidDyns, 3, beatSpans, rmsDb, ["p", "mp", "mf", "f"], set(), set(), 4,
    )
    assert (nPr + nPf) >= 1 and hpsHarp
    assert all(hp.instrumentId == "harp_lh" for hp in hpsHarp)


def test_fx117_3_ergonomics_before_manifold_posterior_match_and_motif_ssa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Audit #40 [F-03]:
      (a) _enforceScalarRunErgonomics runs BEFORE buildSphereEmotionalManifold so manifold sees repaired notes.
      (b) Posterior velocity fusion (matchPosteriorRecord) still matches notes after an octave shift,
          without mutating stateTensor.posteriors.
      (c) GlobalController NEVER mutates stateTensor.motifLedger.motifGraph in-place (SSA 0 WAW).
    """
    preset = loadPreset("solo_piano")
    bts = [k * 0.5 for k in range(8)]
    dur = 4.0
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.4, velocity=70, rawVelocity=70),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.5, offsetSec=0.9, velocity=70, rawVelocity=70),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.0, offsetSec=1.4, velocity=70, rawVelocity=70),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=1.5, offsetSec=1.9, velocity=70, rawVelocity=70),
    ]
    g = CandidateNoteGraph(
        presetName=preset.name, durationSec=dur, tempoBpm=120.0, beatTimesSec=bts, notes=notes,
    )
    y = _makeSineAudio(dur, sr=22050, ampLow=0.05, ampHigh=0.08)

    # Simulate ergonomics shifting note 0 up 1 octave (60 -> 72) and spy on pitches seen by manifold
    seenManifoldPitches: list[int] = []
    origBuild = gcMod.buildSphereEmotionalManifold

    def _spyErgonomics(inNotes: list[NoteEvent], isTwoHandPiano: bool) -> tuple[list[NoteEvent], int, int]:
        out = [n.model_copy(update={"midiPitch": 72}) if (i == 0 and n.midiPitch == 60) else n for i, n in enumerate(inNotes)]
        return out, 1, 0

    def _spyManifold(*args, **kwargs):
        gr = kwargs["graph"] if "graph" in kwargs else args[0]
        seenManifoldPitches.extend(n.midiPitch for n in gr.notes)
        return origBuild(*args, **kwargs)

    monkeypatch.setattr(gcMod, "_enforceScalarRunErgonomics", _spyErgonomics)
    monkeypatch.setattr(gcMod, "buildSphereEmotionalManifold", _spyManifold)

    sentinelGraph = object()
    with StateTensor.openRun("fx117_test", sampleRate=22050, durationSec=dur) as z:
        ledger = MotifLedger(barFeats16=None, ssm=None, motifGraph=sentinelGraph)
        z.motifLedger = ledger
        z.commitSlot("motifLedger", "FormAnalyzer", ledger)
        # Posterior record is indexed at ORIGINAL pitch 60 with strong velocityMean=115.0!
        postRec = NotePosteriorRecord(
            midiPitch=60, onsetSec=0.0, offsetSec=0.4, acousticOffsetSec=0.4, notatedOffsetSec=0.4,
            pOnset=0.98, pActive=0.98, hBound=0.9, s0Nat=4.0, velocityMean=115.0, velocityEntropy=0.05,
        )
        z.posteriors = [postRec]
        origPostLen = len(z.posteriors)

        gNoPost, _, _ = runGlobalController(g, y, preset, sampleRate=22050, stateTensor=None)
        seenManifoldPitches.clear()
        gWithPost, _, _ = runGlobalController(g, y, preset, sampleRate=22050, stateTensor=z)

        # (a) Manifold saw repaired pitch 72 (not pre-ergonomics 60!)
        assert 72 in seenManifoldPitches and 60 not in seenManifoldPitches

        # (b) Octave-repaired note (pitch 72 at t=0.0) STILL matched posterior rec (velMean=115) -> higher velocity!
        vNoPost = [n.velocity for n in gNoPost.notes if n.midiPitch == 72 and abs(n.onsetSec) < 1e-4][0]
        vWithPost = [n.velocity for n in gWithPost.notes if n.midiPitch == 72 and abs(n.onsetSec) < 1e-4][0]
        assert vWithPost > vNoPost + 5, f"Octave-repaired note lost posterior velocity fusion: {vWithPost} vs {vNoPost}"
        assert len(z.posteriors) == origPostLen  # stateTensor.posteriors NOT mutated in-place

        # (c) SSA 0 WAW: stateTensor.motifLedger.motifGraph NOT mutated in-place by GlobalController!
        assert z.motifLedger.motifGraph is sentinelGraph


def test_fx118_1_knots_tacet_anacrusis_empty_nan_and_zerodiv_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Audit #40 [F-04, F-05, F-08, H-01]:
      (a) Multi-instrument ensemble: spherePerformKnots == 0 when spherePerformHairpins == 0 (not hiddenDynTransitions).
      (b) _collectBarVelocityStats: clamps mI >= 0 (no barVels[-1] wraparound) & sets tacet bars to 0.0 (not 64.0).
      (c) Guards empty beatSpans / smoothBeatRmsDb, len mismatch, NaN in RMS/sphere nodes, non-monotonic beatSpans,
          and timeSigDen == 0 / nBeats == 0.
    """
    from engine.synthesis.SphereManifold import SphereBarNode

    # (a) Multi-instrument ensemble must report 0 spherePerformKnots when dual-entity hairpins are disabled
    ensPreset = loadPreset("chamber_strings")
    bts = [k * 0.5 for k in range(16)]
    ensNotes = [
        NoteEvent(instrumentId=ensPreset.instruments[0].id, midiPitch=67, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=82)
        for k in range(16)
    ]
    gEns = CandidateNoteGraph(
        presetName=ensPreset.name, durationSec=8.0, tempoBpm=120.0, beatTimesSec=bts, notes=ensNotes,
    )
    yEns = _makeSineAudio(8.0, sr=22050, ampLow=0.03, ampHigh=0.35)
    _, _, repEns = runGlobalController(gEns, yEns, ensPreset, sampleRate=22050)
    assert repEns.spherePerformHairpins == 0
    assert repEns.spherePerformKnots == 0, (
        f"Multi-instrument ensemble polluted spherePerformKnots={repEns.spherePerformKnots} with hiddenDynTransitions"
    )

    # (b) _collectBarVelocityStats: tacet bar == 0.0 (not 64.0) & zero/negative bar index never wraps to barVels[-1]
    tacetNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.4, velocity=90),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=4.1, offsetSec=4.4, velocity=100),
    ]
    counts, peaks = gcMod._collectBarVelocityStats(tacetNotes, bts, 120.0, nBars=4, beatsPerBar=4)
    assert counts[1] == 0 and peaks[1] == 0.0, f"Tacet bar polluted with synthetic peak velocity: {peaks[1]}"

    monkeypatch.setattr(gcMod, "_noteBarIndex", lambda *a, **k: 0)
    cWrap, pWrap = gcMod._collectBarVelocityStats([tacetNotes[0]], bts, 120.0, nBars=4, beatsPerBar=4)
    assert cWrap[0] == 1 and cWrap[-1] == 0, f"Anacrusis/0-index wrapped into last bar barVels[-1]: {cWrap}"
    assert pWrap[-1] == 0.0

    # (c) Empty beatSpans / smoothBeatRmsDb / shorter beatSpans / NaN / non-monotonic beatSpans
    outEmpty = gcMod._shapeConnectedNoteVelocities(
        tacetNotes, [], np.array([], dtype=np.float64), np.zeros(4), ["mf"] * 4, set(), set(), 4, 4, True,
    )
    assert len(outEmpty) == len(tacetNotes)

    shortSpans = [(0.0, 0.5), (0.5, 1.0)]
    longRms = np.array([-24.0, -22.0, -20.0, -18.0], dtype=np.float64)
    outShort = gcMod._shapeConnectedNoteVelocities(
        tacetNotes, shortSpans, longRms, np.zeros(4), ["mf"] * 4, set(), set(), 4, 4, True,
    )
    assert len(outShort) == len(tacetNotes)

    with pytest.raises(ValueError):
        gcMod._shapeConnectedNoteVelocities(
            tacetNotes, [(0.0, 0.5), (0.5, 1.0)], np.array([-20.0, float("nan")]),
            np.zeros(2), ["mf", "mf"], set(), set(), 2, 4, True,
        )
    with pytest.raises(ValueError):
        gcMod._shapeConnectedNoteVelocities(
            tacetNotes, [(1.0, 1.5), (0.5, 1.0)], np.array([-20.0, -18.0]),
            np.zeros(2), ["mf", "mf"], set(), set(), 2, 4, True,
        )

    # (d) _smoothSphereBarNodes: len(baseBars) != nBars & NaN rejection (never silently masked to 0.05!)
    bn1 = SphereBarNode(measureNumber=1, radius=0.5, thetaRad=0.1, phiRad=0.2, rmsDb=-20.0, meanBpm=120.0)
    bn2 = SphereBarNode(measureNumber=2, radius=0.6, thetaRad=0.2, phiRad=0.3, rmsDb=-18.0, meanBpm=120.0)
    conn, phis = gcMod._smoothSphereBarNodes([bn1, bn2], [120.0] * 8, set(), nBars=5, beatsPerBar=4)
    assert len(conn) == 2 and len(phis) == 2

    bnNan = bn1.model_construct(measureNumber=1, radius=float("nan"), thetaRad=0.1, phiRad=0.2, rmsDb=-20.0, meanBpm=120.0)
    with pytest.raises(ValueError):
        gcMod._smoothSphereBarNodes([bnNan, bn2], [120.0] * 8, set(), nBars=2, beatsPerBar=4)

    # (e) timeSigDen == 0 fails loud
    presetPiano = loadPreset("solo_piano")
    gBadDen = gEns.model_construct(
        presetName=presetPiano.name, durationSec=2.0, tempoBpm=120.0,
        timeSigNum=4, timeSigDen=0, beatTimesSec=[0.0, 0.5, 1.0, 1.5], notes=[],
    )
    with pytest.raises(ValueError):
        runGlobalController(gBadDen, _makeSineAudio(2.0, sr=22050), presetPiano, sampleRate=22050)


def test_fx118_2_eight_level_dynamics_orchestral_voicing_hand_crossing_and_multi_archetype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Audit #40 [F-06, F-07, H-03]:
      (a) _resolveNoteDynamicWithMixer supports full 8-level ppp..fff (centered at mf index 4).
      (b) _shapeConnectedNoteVelocities uses absolute loudness anchor so quiet flat -40..-37 dB
          passages are NOT stretched to ff, while loud -10 dB climaxes reach ff/fff range.
      (c) _flagTopVoiceNotes(notes, isMultiInst=True) flags top voice per instrument & handles unison ties;
          _noteVoicingDelta boosts piano_lh (+3.0) during hand-crossing when isTop=True.
      (d) Multi-archetype ensemble selects dominant active instrument archetype instead of preset.instruments[0].
    """
    # (a) Full 8-level ppp..fff mixer dynamic blending
    mixExt = {"piccolo": "fff", "contrabass": "ppp", "violin": "ff", "cello": "pp"}
    assert gcMod._resolveNoteDynamicWithMixer("ff", "piccolo", True, mixExt) == "fff"
    assert gcMod._resolveNoteDynamicWithMixer("pp", "contrabass", True, mixExt) == "ppp"
    assert gcMod._resolveNoteDynamicWithMixer("mf", "violin", True, mixExt) == "f"
    assert gcMod._resolveNoteDynamicWithMixer("mf", "cello", True, mixExt) == "mp"

    # (b) Quiet flat -40..-37 dBFS passage must NOT be stretched to ff (~108)
    beatSpans = [(k * 0.5, (k + 1) * 0.5) for k in range(8)]
    quietRms = np.linspace(-40.0, -37.0, 8)
    quietNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=56, rawVelocity=56)
        for k in range(8)
    ]
    shapedQuiet = gcMod._shapeConnectedNoteVelocities(
        quietNotes, beatSpans, quietRms, np.zeros(2), ["pp", "pp"], set(), set(), 2, 4, True,
    )
    assert max(n.velocity for n in shapedQuiet) <= 78, (
        f"Quiet flat -40..-37 dB passage stretched into forte: {[n.velocity for n in shapedQuiet]}"
    )

    loudRms = np.array([-46.0, -44.0, -30.0, -24.0, -18.0, -14.0, -11.0, -10.0])
    loudNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=96, rawVelocity=96)
        for k in range(8)
    ]
    shapedLoud = gcMod._shapeConnectedNoteVelocities(
        loudNotes, beatSpans, loudRms, np.zeros(2), ["pp", "ff"], set(), set(), 2, 4, True,
    )
    assert shapedLoud[-1].velocity >= 105 and shapedLoud[0].velocity < shapedLoud[-1].velocity - 20

    # (c) Orchestral per-instrument voicing + unison tie + piano hand-crossing
    orchNotes = [
        NoteEvent(instrumentId="piccolo", midiPitch=96, onsetSec=0.0, offsetSec=0.5, velocity=80),
        NoteEvent(instrumentId="violin_1", midiPitch=76, onsetSec=0.0, offsetSec=0.5, velocity=80),
        NoteEvent(instrumentId="violin_1", midiPitch=69, onsetSec=0.0, offsetSec=0.5, velocity=80),
        NoteEvent(instrumentId="cello", midiPitch=55, onsetSec=0.0, offsetSec=0.5, velocity=80),
    ]
    topFlags = gcMod._flagTopVoiceNotes(orchNotes, isMultiInst=True)
    assert topFlags == [True, True, False, True], f"Orchestral per-instrument top-voice failed: {topFlags}"

    # Unison tie in solo mode: both notes at maxPitch get flagged
    unisonNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.5, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=72, onsetSec=0.005, offsetSec=0.5, velocity=80),
    ]
    assert gcMod._flagTopVoiceNotes(unisonNotes, isMultiInst=False) == [True, True]

    # Piano hand-crossing: piano_lh crosses above piano_rh -> isTop=True MUST get +3.0 melody boost!
    assert gcMod._noteVoicingDelta("piano_lh", isTop=True, isTwoHandPiano=True) == 3.0
    assert gcMod._noteVoicingDelta("piano_rh", isTop=False, isTwoHandPiano=True) == 1.0
    assert gcMod._noteVoicingDelta("piano_lh", isTop=False, isTwoHandPiano=True) == 0.0

    # (d) Multi-archetype selection: mixed piano+strings preset where strings carry all notes -> bowed_sustained!
    mixedPreset = InstrumentationPreset(
        name="piano_and_violin",
        instruments=[
            InstrumentSpec(
                id="piano_rh", name="Piano RH", abbreviation="Pno", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, midiMin=48, midiMax=108,
            ),
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=103,
            ),
        ],
    )
    violinOnlyNotes = [
        NoteEvent(instrumentId="violin", midiPitch=69 + (k % 5), onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.45, velocity=80)
        for k in range(8)
    ]
    seenArchs: list[str] = []
    origSolve = gcMod.solveMusesoundsInverseBeatDynamics

    def _spySolve(*args, **kwargs):
        seenArchs.append(args[7] if len(args) > 7 else kwargs["archetype"])
        return origSolve(*args, **kwargs)

    monkeypatch.setattr(gcMod, "solveMusesoundsInverseBeatDynamics", _spySolve)
    gMixed = CandidateNoteGraph(
        presetName=mixedPreset.name, durationSec=4.0, tempoBpm=120.0,
        beatTimesSec=[k * 0.5 for k in range(8)], notes=violinOnlyNotes,
    )
    runGlobalController(gMixed, _makeSineAudio(4.0, sr=22050), mixedPreset, sampleRate=22050)
    assert seenArchs == ["bowed_strings"], f"Locked onto silent preset.instruments[0] instead of active violin: {seenArchs}"


def test_fx118_3_explicit_all_form_marker_type_and_report_bounds() -> None:
    """
    Audit #40 [M-01, M-04]:
      (a) Explicit __all__ defined on GlobalController with public symbols only (0 private _* names).
      (b) GlobalControllerReport enforces ge=0 on non-negative counts/metrics and rejects NaN/Inf.
      (c) _fermataBeatIndices type annotation uses FormMarkerEvent (not untyped list).
    """
    import inspect
    from pydantic import ValidationError
    from engine.Schema import FormMarkerEvent

    assert hasattr(gcMod, "__all__"), "GlobalController must define explicit __all__"
    assert all(not name.startswith("_") for name in gcMod.__all__), (
        f"Private symbols leaked into GlobalController.__all__: {[n for n in gcMod.__all__ if n.startswith('_')]}"
    )
    for req in ("runGlobalController", "GlobalControllerReport", "buildDualEntitySphereHairpins", "planFeatureRouting"):
        assert req in gcMod.__all__

    with pytest.raises(ValidationError):
        gcMod.GlobalControllerReport(totalBars=-1)
    with pytest.raises(ValidationError):
        gcMod.GlobalControllerReport(spherePerformKnots=-1)
    with pytest.raises(ValidationError):
        gcMod.GlobalControllerReport(timeIntegralDriftMs=float("nan"))

    sig = inspect.signature(gcMod._fermataBeatIndices)
    ann = str(sig.parameters["formMarkers"].annotation)
    assert "FormMarkerEvent" in ann, f"_fermataBeatIndices formMarkers annotation untyped: {ann}"
    fm = FormMarkerEvent(measureNumber=2, markerType="fermata")
    assert gcMod._fermataBeatIndices([fm], beatsPerBar=4, nBeats=16) == {7}


def test_rf2b3_33_reintegrate_beat_times_preserves_15_bpm_fermata() -> None:
    """[RF2B3-33] _reintegrateBeatTimesFromBpms floors at 15.0 BPM (SphereManifold._MIN_BPM), not 20.0 BPM."""
    bts = [0.0, 0.5, 1.0, 1.5, 5.5, 6.0]
    bpms = [120.0, 120.0, 120.0, 15.0, 120.0, 120.0]
    synced = gcMod._reintegrateBeatTimesFromBpms(bts, bpms)
    assert (synced[4] - synced[3]) == pytest.approx(4.0, abs=1e-4)
    assert (60.0 / (synced[4] - synced[3])) == pytest.approx(15.0, abs=1e-3)


def test_rf2b3_34_piano_concerto_enables_multi_inst_mixer_dynamics_and_voicing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[RF2B3-34] Piano concerto (piano_rh/lh + violin + cello) enables isMultiInst=True for mixer & voicing."""
    from engine.Schema import DYNAMICS_ORDER_8

    concertoPreset = InstrumentationPreset(
        name="piano_concerto",
        instruments=[
            InstrumentSpec(
                id="piano_rh", name="Piano RH", abbreviation="Pno", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, midiMin=48, midiMax=108,
            ),
            InstrumentSpec(
                id="piano_lh", name="Piano LH", abbreviation="Pno", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=72,
            ),
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=103,
            ),
            InstrumentSpec(
                id="cello", name="Cello", abbreviation="Vc", family="strings",
                musicxmlSound="strings.cello", midiProgram=43, midiMin=36, midiMax=76,
            ),
        ],
    )
    bts = [k * 0.5 for k in range(16)]
    notes: list[NoteEvent] = []
    for k in range(16):
        t0, t1 = bts[k], bts[k] + 0.4
        notes.extend([
            NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=t0, offsetSec=t1, velocity=80),
            NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=t0, offsetSec=t1, velocity=80),
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=t0, offsetSec=t1, velocity=80),
            NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=t0, offsetSec=t1, velocity=80),
        ])
    g = CandidateNoteGraph(
        presetName="piano_concerto", durationSec=8.0, tempoBpm=120.0, beatTimesSec=bts, notes=notes,
    )
    mixer = MixerSolution(
        instrumentGains={"piano_rh": 1.0, "piano_lh": 1.0, "violin": 1.2, "cello": 0.7},
        instrumentDynamics={"violin": "ff", "cello": "pp", "piano_rh": "mf", "piano_lh": "mf"},
        mixerBypassed=False,
    )
    seenMulti: list[bool] = []
    origFlag = gcMod._flagTopVoiceNotes

    def _spyFlag(inNotes, isMultiInst: bool = False):
        seenMulti.append(bool(isMultiInst))
        return origFlag(inNotes, isMultiInst=isMultiInst)

    monkeypatch.setattr(gcMod, "_flagTopVoiceNotes", _spyFlag)
    gOut, _, _ = runGlobalController(g, _makeSineAudio(8.0, sr=22050), concertoPreset, sampleRate=22050, mixerSolution=mixer)

    assert seenMulti == [True]
    vlnDyns = [n.dynamic for n in gOut.notes if n.instrumentId == "violin"]
    cloDyns = [n.dynamic for n in gOut.notes if n.instrumentId == "cello"]
    assert vlnDyns and cloDyns
    assert vlnDyns[0] != cloDyns[0]
    assert DYNAMICS_ORDER_8.index(vlnDyns[0]) > DYNAMICS_ORDER_8.index(cloDyns[0])


def test_rf2b3_35_smooth_sphere_bar_nodes_uses_harmonic_mean_bpm() -> None:
    """[RF2B3-35] _smoothSphereBarNodes computes harmonic mean BPM (~53.33) on fermata bar [120,120,120,20]."""
    from engine.synthesis.SphereManifold import SphereBarNode

    bn = SphereBarNode(measureNumber=1, radius=0.5, thetaRad=0.1, phiRad=0.2, rmsDb=-20.0, meanBpm=53.33)
    conn, _ = gcMod._smoothSphereBarNodes([bn], [120.0, 120.0, 120.0, 20.0], set(), nBars=1, beatsPerBar=4)
    assert conn[0].meanBpm == pytest.approx(53.33, abs=0.05)


def test_rf2b3_36_compound_6_8_eighth_note_resolves_6_beats_per_bar_and_4_bars() -> None:
    """[RF2B3-36] 4-bar 6/8 eighth-note piece (24 beats, dt=0.25s, 6.0s, 120 BPM) resolves 6 beats/bar & 4 bars."""
    preset = loadPreset("solo_piano")
    bts = [0.25 * i for i in range(24)]
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64 + (k % 6), onsetSec=bts[k], offsetSec=bts[k] + 0.20, velocity=80)
        for k in range(24)
    ]
    g = CandidateNoteGraph(
        presetName=preset.name, durationSec=6.0, tempoBpm=120.0,
        timeSigNum=6, timeSigDen=8, beatTimesSec=bts, notes=notes,
    )
    _, prof, gcRep = runGlobalController(g, _makeSineAudio(6.0, sr=22050), preset, sampleRate=22050)
    assert gcRep.totalBars == 4
    assert len(prof.bars) == 4
    assert len(prof.bars[0].beatBpms) == 6


def test_ghp14_global_controller_preserves_audio_beat_times_and_uses_34db_hysteresis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[GHP-14] Do not overwrite graph.beatTimesSec with reintegrated BPMs; pass hysteresisDb=3.4 to inverse solver."""
    preset = loadPreset("solo_piano")
    bts = [0.0]
    for k in range(15):
        bts.append(round(bts[-1] + (0.57 if k % 2 == 0 else 0.44), 4))
    dur = bts[-1] + 0.50
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + (k % 8), onsetSec=bts[k], offsetSec=bts[k] + 0.35, velocity=80)
        for k in range(len(bts))
    ]
    g = CandidateNoteGraph(presetName=preset.name, durationSec=dur, tempoBpm=120.0, beatTimesSec=bts, notes=notes)
    seenHyst: list[float] = []
    origSolve = gcMod.solveMusesoundsInverseBeatDynamics

    def _spySolve(*args, **kwargs):
        seenHyst.append(float(kwargs.get("hysteresisDb", 0.0)))
        return origSolve(*args, **kwargs)

    monkeypatch.setattr(gcMod, "solveMusesoundsInverseBeatDynamics", _spySolve)
    gOut, _, _ = runGlobalController(g, _makeSineAudio(dur, sr=22050), preset, sampleRate=22050)
    assert gOut.beatTimesSec == bts, f"graph.beatTimesSec was corrupted away from audio beats: {gOut.beatTimesSec[:5]} vs {bts[:5]}"
    assert seenHyst and seenHyst[0] == pytest.approx(3.4)


