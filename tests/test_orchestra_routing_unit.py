"""Unit tests for FX68 (Audit #95): NeuralOrchestraRouting twin-instrument split, Clarinet/Trumpet/Piccolo, & voice-crossing."""
from __future__ import annotations

from engine.Config import loadPreset
from engine.Schema import InstrumentationPreset, InstrumentSpec
from engine.spectral.NeuralOrchestra import RawMT3Note
from engine.spectral.NeuralOrchestraRouting import (
    _assignFamilyClusterToSpecs,
    _specialGmChoice,
    mapYourmt3ToOrchestraPreset,
)


def test_fx68_twin_gm_instruments_split_not_collapsed() -> None:
    """[FX68.1] Twin-GM instruments (piano_rh+piano_lh, violin_1+violin_2) must route to BOTH instruments (no 100% collapse)."""
    # 1. Solo piano (piano_rh & piano_lh both midiProgram=1)
    pianoPreset = loadPreset("solo_piano")
    rawPiano = [
        RawMT3Note(gmProgram=0, isDrum=False, midiPitch=36, onsetSec=0.1, offsetSec=0.6, velocity=80),
        RawMT3Note(gmProgram=0, isDrum=False, midiPitch=48, onsetSec=0.1, offsetSec=0.6, velocity=80),
        RawMT3Note(gmProgram=0, isDrum=False, midiPitch=72, onsetSec=0.1, offsetSec=0.6, velocity=80),
        RawMT3Note(gmProgram=0, isDrum=False, midiPitch=84, onsetSec=0.1, offsetSec=0.6, velocity=80),
    ]
    routedPiano = mapYourmt3ToOrchestraPreset(rawPiano, pianoPreset)
    instsPiano = {n.instrumentId for n in routedPiano}
    assert "piano_rh" in instsPiano and "piano_lh" in instsPiano, f"piano_lh collapsed to 0: {instsPiano}"

    # 2. String quartet (violin_1 & violin_2 both midiProgram=41) with simultaneous divisi + unison
    quartet = InstrumentationPreset(
        name="quartet_test",
        instruments=[
            InstrumentSpec(id="violin_1", name="Violin I", abbreviation="Vln.1", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=96),
            InstrumentSpec(id="violin_2", name="Violin II", abbreviation="Vln.2", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=96),
            InstrumentSpec(id="cello", name="Cello", abbreviation="Vc.", family="strings", musicxmlSound="strings.cello", midiProgram=43, midiMin=36, midiMax=72),
        ],
    )
    rawVln = [
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=67, onsetSec=0.2, offsetSec=0.8, velocity=80),
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=67, onsetSec=0.2, offsetSec=0.8, velocity=80),
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=0.2, offsetSec=0.8, velocity=80),
    ]
    routedVln = mapYourmt3ToOrchestraPreset(rawVln, quartet)
    instsVln = {n.instrumentId for n in routedVln}
    assert "violin_1" in instsVln and "violin_2" in instsVln, f"violin_2 collapsed to 0: {instsVln}"


def test_fx68_special_gm_no_clarinet_trumpet_piccolo_register_theft() -> None:
    """[FX68.2] _specialGmChoice must not steal Clarinet 50..56 to Bassoon, quiet Trumpet to Horn, or Piccolo to Flute."""
    orch = InstrumentationPreset(
        name="orch_special_test",
        instruments=[
            InstrumentSpec(id="piccolo", name="Piccolo", abbreviation="Picc.", family="woodwinds", musicxmlSound="wind.flutes.flute.piccolo", midiProgram=73, midiMin=74, midiMax=108),
            InstrumentSpec(id="flute", name="Flute", abbreviation="Fl.", family="woodwinds", musicxmlSound="wind.flutes.flute", midiProgram=74, midiMin=60, midiMax=96),
            InstrumentSpec(id="clarinet", name="Clarinet", abbreviation="Cl.", family="woodwinds", musicxmlSound="wind.reed.clarinet.bflat", midiProgram=72, midiMin=50, midiMax=94),
            InstrumentSpec(id="bassoon", name="Bassoon", abbreviation="Bsn.", family="woodwinds", musicxmlSound="wind.reed.bassoon", midiProgram=71, midiMin=34, midiMax=75),
            InstrumentSpec(id="trumpet", name="Trumpet", abbreviation="Tpt.", family="brass", musicxmlSound="brass.trumpet.bflat", midiProgram=57, midiMin=55, midiMax=82),
            InstrumentSpec(id="horn", name="Horn", abbreviation="Hn.", family="brass", musicxmlSound="brass.french-horn", midiProgram=61, midiMin=41, midiMax=77),
        ],
    )
    specById = {s.id: s for s in orch.instruments}
    gmMap: dict[int, list[InstrumentSpec]] = {}
    for s in orch.instruments:
        gmMap.setdefault(max(0, s.midiProgram - 1), []).append(s)

    # Clarinet chalumeau (GM 71, MIDI 50..56) must stay clarinet (NOT stolen by bassoon!)
    for p in (50, 53, 56):
        rn = RawMT3Note(gmProgram=71, isDrum=False, midiPitch=p, onsetSec=0.1, offsetSec=0.5, velocity=70)
        got = _specialGmChoice(rn, quietSection=False, specById=specById, gmExactMap=gmMap)  # type: ignore[arg-type]
        assert got is not None and got.id == "clarinet", f"Clarinet MIDI {p} stolen by {got}"

    # Quiet Trumpet (GM 56, MIDI 60..69) must stay trumpet (NOT stolen by horn!)
    for p in (60, 64, 69):
        rn = RawMT3Note(gmProgram=56, isDrum=False, midiPitch=p, onsetSec=0.1, offsetSec=0.5, velocity=48)
        got = _specialGmChoice(rn, quietSection=True, specById=specById, gmExactMap=gmMap)  # type: ignore[arg-type]
        assert got is not None and got.id == "trumpet", f"Quiet Trumpet MIDI {p} stolen by {got}"

    # Piccolo (GM 72, MIDI 74..96) must stay piccolo (NOT stolen by flute!)
    for p in (74, 84, 96):
        rn = RawMT3Note(gmProgram=72, isDrum=False, midiPitch=p, onsetSec=0.1, offsetSec=0.5, velocity=75)
        got = _specialGmChoice(rn, quietSection=False, specById=specById, gmExactMap=gmMap)  # type: ignore[arg-type]
        assert got is not None and got.id == "piccolo", f"Piccolo MIDI {p} stolen by {got}"


def test_fx68_no_voice_crossing_ghost_tiebreak_and_rapid_tremolo() -> None:
    """[FX68.3] Prevent [G#4, A4] voice-crossing, protect real 2.0s note from 25ms ghost, & keep rapid <=40ms tremolo."""
    chamber = loadPreset("chamber_strings")
    familySpecs = [s for s in chamber.instruments if s.family == "strings"]
    gmMap: dict[int, list[InstrumentSpec]] = {}
    for s in familySpecs:
        gmMap.setdefault(max(0, s.midiProgram - 1), []).append(s)

    # 1. [G#4 (68), A4 (69)] String Ensemble GM 48: violin MUST get upper A4(69), viola gets lower G#4(68) (no crossing!)
    clusterCross = [
        RawMT3Note(gmProgram=48, isDrum=False, midiPitch=68, onsetSec=0.5, offsetSec=1.0, velocity=80),
        RawMT3Note(gmProgram=48, isDrum=False, midiPitch=69, onsetSec=0.5, offsetSec=1.0, velocity=80),
    ]
    assignedCross = _assignFamilyClusterToSpecs(clusterCross, familySpecs, gmMap)  # type: ignore[arg-type]
    byInst = {sp.id: rn.midiPitch for rn, sp in assignedCross}
    assert byInst.get("violin", 0) > byInst.get("viola", 999), f"Voice-crossing occurred: {byInst}"

    # 2. Ghost 25ms (conf=0.05) before real 2.0s note (conf=0.98) on same pitch C4(60) must NOT kill the 2.0s note!
    ghost = RawMT3Note(gmProgram=41, isDrum=False, midiPitch=60, onsetSec=1.0, offsetSec=1.025, velocity=30, confidence=0.05)
    real = RawMT3Note(gmProgram=41, isDrum=False, midiPitch=60, onsetSec=1.0, offsetSec=3.0, velocity=110, confidence=0.98)
    assignedTie = _assignFamilyClusterToSpecs([ghost, real], familySpecs, gmMap)  # type: ignore[arg-type]
    assert any(rn.offsetSec == 3.0 and sp.id == "viola" for rn, sp in assignedTie), f"Ghost killed 2.0s note: {assignedTie}"

    # 3. Non-overlapping rapid tremolo <= 40ms ([1.000..1.030], [1.035..1.070]) preserves both re-strikes
    t1 = RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=1.000, offsetSec=1.030, velocity=80, confidence=0.9)
    t2 = RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=1.035, offsetSec=1.070, velocity=80, confidence=0.9)
    assignedTrem = _assignFamilyClusterToSpecs([t1, t2], familySpecs, gmMap)  # type: ignore[arg-type]
    assert len(assignedTrem) == 2, f"Rapid tremolo <=40ms dropped 2nd strike: {assignedTrem}"


def test_fx69_midi49_gap_dict_order_independence_and_gm_families() -> None:
    """[FX69.1] Close MIDI 49 gap, eliminate JSON dict-order bias in _findPlayableFamily, & map GM 8..23 / 52..55 accurately."""
    from engine.spectral.NeuralOrchestraRouting import (
        _findPlayableFamily,
        _gmLoudClimaxFamily,
        _gmToTargetFamily,
    )

    # 1. MIDI 49 (C#3) must not fall into dead gap between <=48 and >=50
    assert _gmLoudClimaxFamily(0, 49, velocity=95, hasPercussion=True) == "brass"

    # 2. _findPlayableFamily must return the SAME family regardless of JSON dict key order
    tuba = InstrumentSpec(id="tuba", name="Tuba", abbreviation="Tba.", family="brass", musicxmlSound="brass.tuba", midiProgram=59, midiMin=28, midiMax=58)
    cb = InstrumentSpec(id="contrabass", name="Contrabass", abbreviation="Cb.", family="strings", musicxmlSound="strings.contrabass", midiProgram=44, midiMin=28, midiMax=67)
    timp = InstrumentSpec(id="timpani", name="Timpani", abbreviation="Timp.", family="percussion", musicxmlSound="drum.timpani", midiProgram=48, midiMin=38, midiMax=62)
    byFamA = {"brass": [tuba], "percussion": [timp], "strings": [cb]}
    byFamB = {"strings": [cb], "percussion": [timp], "brass": [tuba]}
    famA = _findPlayableFamily("percussion", 30, byFamA, fallbackFam="strings")
    famB = _findPlayableFamily("percussion", 30, byFamB, fallbackFam="strings")
    assert famA == famB == "strings", f"JSON dict-order bias: A={famA}, B={famB}"

    # 3. GM 8..15 (Chromatic Perc), 16..23 (Organ), 52..55 (Choir) not all dumped to strings
    assert _gmToTargetFamily(11, midiPitch=72, velocity=70, hasPiano=False, hasPercussion=True) == "percussion"
    assert _gmToTargetFamily(19, midiPitch=60, velocity=70, hasPiano=True, hasPercussion=True) == "keyboard"
    assert _gmToTargetFamily(52, midiPitch=67, velocity=70, hasPiano=False, hasPercussion=True) == "woodwinds"


def test_fx69_dedupe_before_prune_timpani_climax_protection_and_unknown_inst_safe() -> None:
    """[FX69.2] Run dedupe before prune (kills 3x dup ghosts), protect ff timpani climax, & guard unknown instId."""
    from engine.Schema import NoteEvent
    from engine.spectral.NeuralOrchestraRouting import _pruneMicroBleed

    orch = InstrumentationPreset(
        name="orch_bleed_test",
        instruments=[
            InstrumentSpec(id="violin", name="Violin", abbreviation="Vln.", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=96),
            InstrumentSpec(id="trumpet", name="Trumpet", abbreviation="Tpt.", family="brass", musicxmlSound="brass.trumpet.bflat", midiProgram=57, midiMin=55, midiMax=82),
            InstrumentSpec(id="timpani", name="Timpani", abbreviation="Timp.", family="percussion", musicxmlSound="drum.timpani", midiProgram=48, midiMin=38, midiMax=62),
        ],
    )
    # 1. 3 duplicate low-conf/quiet trumpet ghosts within 40ms in a 35s piece MUST be deduped to 1 -> then pruned!
    rawDupGhosts = [
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=69, onsetSec=0.5, offsetSec=35.5, velocity=80, confidence=0.9),
        RawMT3Note(gmProgram=56, isDrum=False, midiPitch=65, onsetSec=10.00, offsetSec=10.08, velocity=40, confidence=0.35),
        RawMT3Note(gmProgram=56, isDrum=False, midiPitch=65, onsetSec=10.01, offsetSec=10.09, velocity=40, confidence=0.35),
        RawMT3Note(gmProgram=56, isDrum=False, midiPitch=65, onsetSec=10.02, offsetSec=10.10, velocity=40, confidence=0.35),
    ]
    routedGhosts = mapYourmt3ToOrchestraPreset(rawDupGhosts, orch)
    assert not any(n.instrumentId == "trumpet" for n in routedGhosts), (
        f"3x duplicate ghost survived due to prune-before-dedupe order: {routedGhosts}"
    )

    # 2. Genuine fortissimo timpani climax (2 hits, 0.8s, vel=120, conf=0.99) in a 35s piece MUST be preserved!
    vlnLong = NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=35.0, velocity=80, confidence=0.9)
    timp1 = NoteEvent(instrumentId="timpani", midiPitch=45, onsetSec=15.0, offsetSec=15.8, velocity=120, confidence=0.99)
    timp2 = NoteEvent(instrumentId="timpani", midiPitch=45, onsetSec=32.0, offsetSec=32.8, velocity=120, confidence=0.99)
    kept = _pruneMicroBleed([vlnLong, timp1, timp2], orch)
    assert sum(1 for n in kept if n.instrumentId == "timpani") == 2, "Fortissimo timpani climax was wiped by _pruneMicroBleed!"

    # 3. Empty list & unknown instrumentId must NOT crash KeyError
    assert _pruneMicroBleed([], orch) == []
    stranger = NoteEvent(instrumentId="harp", midiPitch=60, onsetSec=20.0, offsetSec=20.5, velocity=70, confidence=0.8)
    assert len(_pruneMicroBleed([vlnLong, stranger], orch)) == 2


def test_fx69_nan_confidence_empty_cluster_and_no_inplace_mutation() -> None:
    """[FX69.3] confidenceFromLogProb(NaN)->0.5, _resolveRawConfidence NaN-safe, empty cluster safe, & zero in-place .sort()."""
    from types import SimpleNamespace
    from engine.Schema import NoteEvent
    from engine.spectral.NeuralOrchestraRouting import (
        _clusterSimultaneousOnsets,
        _dedupeOverlappingNotes,
        _resolveRawConfidence,
        confidenceFromLogProb,
    )

    assert confidenceFromLogProb(float("nan")) == 0.5
    assert confidenceFromLogProb(float("inf")) == 0.5
    assert confidenceFromLogProb(float("-inf")) == 0.5
    assert _resolveRawConfidence(SimpleNamespace(confidence=float("nan"), tokenLogProb=None)) == 0.5  # type: ignore[arg-type]

    # Empty cluster must not crash IndexError
    assert _clusterSimultaneousOnsets([]) == []

    # Caller input lists must NOT be mutated in-place
    rLate = RawMT3Note(gmProgram=40, isDrum=False, midiPitch=72, onsetSec=2.0, offsetSec=2.5, velocity=80)
    rEarly = RawMT3Note(gmProgram=40, isDrum=False, midiPitch=60, onsetSec=0.5, offsetSec=1.0, velocity=80)
    rawList = [rLate, rEarly]
    _ = _clusterSimultaneousOnsets(rawList)
    assert rawList == [rLate, rEarly], "_clusterSimultaneousOnsets mutated caller list in-place!"

    nLate = NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=2.0, offsetSec=2.5, velocity=80)
    nEarly = NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.5, offsetSec=1.0, velocity=80)
    noteList = [nLate, nEarly]
    _ = _dedupeOverlappingNotes(noteList)
    assert noteList == [nLate, nEarly], "_dedupeOverlappingNotes mutated caller list in-place!"


def test_rf2b2_21_22_tremolo_via_map_and_piano_concerto_dup_e4() -> None:
    """[RF2B2-21/22] Preserve <=40ms non-overlapping tremolo in mapYourmt3ToOrchestraPreset & keep dup E4 on piano_rh."""
    chamber = loadPreset("chamber_strings")
    rawTrem = [
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=1.000, offsetSec=1.030, velocity=82, confidence=0.92),
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=1.035, offsetSec=1.065, velocity=82, confidence=0.92),
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=1.070, offsetSec=1.100, velocity=82, confidence=0.92),
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=1.105, offsetSec=1.135, velocity=82, confidence=0.92),
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=2.000, offsetSec=2.120, velocity=82, confidence=0.92),
        RawMT3Note(gmProgram=40, isDrum=False, midiPitch=76, onsetSec=2.015, offsetSec=2.130, velocity=80, confidence=0.90),
    ]
    routedTrem = mapYourmt3ToOrchestraPreset(rawTrem, chamber)
    tremNotes = [n for n in routedTrem if n.onsetSec < 1.5]
    overlapNotes = [n for n in routedTrem if n.onsetSec >= 1.5]
    assert len(tremNotes) == 4, f"Rapid tremolo collapsed in mapYourmt3ToOrchestraPreset: {tremNotes}"
    assert len(overlapNotes) == 1, f"Overlapping duplicate failed to dedupe: {overlapNotes}"

    pianoConcerto = InstrumentationPreset(
        name="piano_concerto_test",
        instruments=[
            InstrumentSpec(id="piano_rh", name="Piano RH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, midiMin=48, midiMax=108),
            InstrumentSpec(id="piano_lh", name="Piano LH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=72),
            InstrumentSpec(id="violin", name="Violin", abbreviation="Vln.", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=100),
        ],
    )
    rawDupE4 = [
        RawMT3Note(gmProgram=0, isDrum=False, midiPitch=64, onsetSec=0.50, offsetSec=1.00, velocity=84, confidence=0.92),
        RawMT3Note(gmProgram=0, isDrum=False, midiPitch=64, onsetSec=0.51, offsetSec=1.01, velocity=80, confidence=0.88),
        RawMT3Note(gmProgram=0, isDrum=False, midiPitch=48, onsetSec=0.50, offsetSec=1.00, velocity=80, confidence=0.90),
    ]
    routedConc = mapYourmt3ToOrchestraPreset(rawDupE4, pianoConcerto)
    e4Notes = [n for n in routedConc if n.midiPitch == 64]
    assert len(e4Notes) == 1 and e4Notes[0].instrumentId == "piano_rh", (
        f"Duplicate E4 spilled into piano_lh instead of deduping on piano_rh: {e4Notes}"
    )


