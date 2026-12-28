"""FX128 Red-to-Green unit tests for RTree2D.py (#110) and ConductorPass.py (#109)."""
from __future__ import annotations

import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from engine.conductor import ConductorPass as cp_mod
from engine.conductor.ConductorPass import (
    _consolidateHairpins,
    _detectTempoCurves,
    _extendTempoCurve,
    _promoteFamilyDynamics,
    _smoothWindowStaffOutliers,
    runConductorPass,
)
from engine.conductor.RTree2D import Rect2D, RTree2D, SpatialNoteItem, buildInstrumentRankMap
from engine.Config import ConductorConfig, loadPreset
from engine.Schema import (
    BeatWindow,
    CandidateNoteGraph,
    NoteEvent,
    SegmentStructure,
    StructureMap,
)


def _inst(instId: str, fam: str) -> SimpleNamespace:
    return SimpleNamespace(id=instId, family=fam)


def _note(
    instId: str,
    onset: float,
    offset: float,
    pitch: int = 64,
    dyn: str = "mf",
    voice: int = 1,
) -> NoteEvent:
    return NoteEvent(
        instrumentId=instId,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        dynamic=dyn,  # type: ignore[arg-type]
        voice=voice,
    )


# ---------------------------------------------------------------------------
# FX128.1: RTree2D (#110) — Ghost Rank-0, NaN wipeout, radius<0/tMin>tMax, dup ID, STR Y-axis
# ---------------------------------------------------------------------------


def test_fx128_1_rtree_no_ghost_rank0_injection() -> None:
    """#110 F-01: Unregistered instrumentId must NOT be injected into Rank-0 / woodwinds."""
    preset = SimpleNamespace(
        instruments=[
            _inst("flute_1", "woodwinds"),
            _inst("oboe_1", "woodwinds"),
            _inst("violin_1", "strings"),
        ]
    )
    notes = [
        _note("flute_1", 0.0, 1.0, 72),
        _note("timpani", 0.2, 0.8, 45),  # NOT in preset!
    ]
    rt = RTree2D(notes, preset)  # type: ignore[arg-type]
    fluteHits = rt.queryTimeCircle(0.5, 0.5, "flute_1")
    wwHits = rt.queryEnsembleCircle(0.5, 0.5, "woodwinds")
    strHits = rt.queryEnsembleCircle(0.5, 0.5, "strings")

    assert [h.note.instrumentId for h in fluteHits] == ["flute_1"]
    assert len(wwHits) == 1 and all(h.note.instrumentId != "timpani" for h in wwHits)
    assert strHits == []


def test_fx128_1_rtree_rejects_nan_inf_and_inverted_bounds() -> None:
    """#110 F-02 & F-03: NaN/Inf and radiusSec < 0 / tMin > tMax must raise ValueError."""
    preset = loadPreset("chamber_strings")

    # Rect2D direct guards
    with pytest.raises(ValueError):
        Rect2D(float("nan"), 1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        Rect2D(0.0, float("inf"), 0.0, 1.0)
    with pytest.raises(ValueError):
        Rect2D(2.0, 1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        Rect2D.union([])

    # NaN note in RTree2D.__init__ must fail loud (no silent total tree wipeout)
    badNote = _note("violin", 0.0, 1.0).model_copy(update={"onsetSec": float("nan")})
    with pytest.raises(ValueError):
        RTree2D([badNote, _note("violin", 1.0, 2.0)], preset)

    # Inverted queryRect and negative radiusSec must raise ValueError (no superset inversion)
    rt = RTree2D([_note("violin", 2.0, 8.0)], preset)
    with pytest.raises(ValueError):
        rt.queryRect(6.0, 4.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        rt.queryRect(float("nan"), 5.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        rt.queryTimeCircle(5.0, -1.0, "violin")
    with pytest.raises(ValueError):
        rt.queryEnsembleCircle(5.0, -0.5, "strings")


def test_fx128_1_rtree_rejects_duplicate_inst_id_and_preserves_str_y_locality() -> None:
    """#110 F-04 & T-01: Duplicate inst.id raises ValueError; internal STR preserves Y-axis locality."""
    dupPreset = SimpleNamespace(
        instruments=[
            _inst("harp", "strings"),
            _inst("harp", "woodwinds"),
        ]
    )
    with pytest.raises(ValueError):
        buildInstrumentRankMap(dupPreset)  # type: ignore[arg-type]

    # 24-instrument orchestra, 9600 notes -> Level-1 internal STR nodes must preserve Y locality (< 40% span)
    rng = random.Random(42)
    fams = ["woodwinds", "brass", "percussion", "keyboard"]
    orch = SimpleNamespace(instruments=[_inst(f"inst_{k}", fams[k // 6]) for k in range(24)])
    orchNotes = [
        SimpleNamespace(
            instrumentId=f"inst_{k}",
            onsetSec=j * 0.5 + rng.uniform(0.0, 0.25),
            offsetSec=j * 0.5 + 0.55 + rng.uniform(0.0, 0.25),
            midiPitch=60,
            voice=1,
        )
        for k in range(24)
        for j in range(400)
    ]
    rt = RTree2D(orchNotes, orch, maxEntries=8)  # type: ignore[arg-type]
    l1Nodes = []

    def _collectL1(nd: object) -> None:
        if not nd.isLeaf and all(c.isLeaf for c in nd.children):  # type: ignore[attr-defined]
            l1Nodes.append(nd)
        else:
            for c in nd.children:  # type: ignore[attr-defined]
                _collectL1(c)

    assert rt.root is not None
    _collectL1(rt.root)
    avgYSpan = sum(nd.bbox.yMax - nd.bbox.yMin for nd in l1Nodes) / float(len(l1Nodes))
    assert avgYSpan < 8.0, f"STR internal Y-axis locality destroyed: avgYSpan={avgYSpan:.2f}/23.0"


# ---------------------------------------------------------------------------
# FX128.2: ConductorPass (#109) — Tutti crescendo, soloist protect, tempo curve, 8-level dyn
# ---------------------------------------------------------------------------


def test_fx128_2_promote_protects_tutti_crescendo_and_soloist_melody() -> None:
    """#109 F-01 & T-01: Tutti crescendo [p,mp,mf,f] is NOT flattened; solo 'f' over 3 'mp' is NOT demoted."""
    chamber = loadPreset("chamber_strings")
    cfg = ConductorConfig()

    # Bar 1: all 4 strings play synchronized tutti crescendo p -> mp -> mf -> f
    tuttiNotes = []
    for instId, pitch in [("violin", 76), ("viola", 64), ("cello", 48), ("contrabass", 36)]:
        for k, d in enumerate(["p", "mp", "mf", "f"]):
            tuttiNotes.append(_note(instId, k * 0.5, k * 0.5 + 0.45, pitch=pitch, dyn=d))
    rtTutti = RTree2D(tuttiNotes, chamber)
    outTutti, promosTutti = _promoteFamilyDynamics(tuttiNotes, rtTutti, chamber, 0.5, 4.0, cfg)
    assert promosTutti == 0
    vlnDyns = [n.dynamic for n in outTutti if n.instrumentId == "violin"]
    assert vlnDyns == ["p", "mp", "mf", "f"]

    # Bar 1: Soloist violin at 'f' over 3 accompaniment strings at 'mp' -> MUST NOT demote violin!
    soloNotes = [
        _note("violin", 0.0, 1.8, 79, dyn="f"),
        _note("viola", 0.0, 1.8, 64, dyn="mp"),
        _note("cello", 0.0, 1.8, 48, dyn="mp"),
        _note("contrabass", 0.0, 1.8, 36, dyn="mp"),
    ]
    rtSolo = RTree2D(soloNotes, chamber)
    outSolo, promosSolo = _promoteFamilyDynamics(soloNotes, rtSolo, chamber, 0.5, 4.0, cfg)
    assert promosSolo == 0
    assert outSolo[0].dynamic == "f"


def test_fx128_2_tempo_curve_stops_on_plateau_and_reversal_and_rejects_subito(tmp_path) -> None:
    """#109 F-02 & F-03: _extendTempoCurve stops on plateau/reversal; subito step change is rejected."""
    # F-03a: Plateau (stepDelta == 0) must stop immediately at startEndK
    dtsPlat = np.array([0.50, 0.55, 0.60, 0.65, 0.65, 0.65, 0.65], dtype=np.float64)
    validPlat = np.ones_like(dtsPlat, dtype=bool)
    assert _extendTempoCurve(dtsPlat, validPlat, 4, +1, float(np.mean(dtsPlat[:4]))) == 4

    # F-03b: Gradual reversal (-0.02s/beat after rit.) must stop immediately (never emit inverted rit.!)
    dtsRev = np.array([0.50, 0.55, 0.60, 0.65] + [0.65 - 0.02 * i for i in range(1, 16)], dtype=np.float64)
    validRev = np.ones_like(dtsRev, dtype=bool)
    assert _extendTempoCurve(dtsRev, validRev, 4, +1, float(np.mean(dtsRev[:4]))) == 4

    # F-02: Subito tempo jump (72 BPM -> 144 BPM step function) has R^2=0.80 but MUST be rejected
    dtsSubito = [0.83, 0.83, 0.83, 0.42, 0.42, 0.42]
    beatsSubito = [0.0]
    for dt in dtsSubito:
        beatsSubito.append(round(beatsSubito[-1] + dt, 4))
    structSubito = StructureMap(
        sourcePath=tmp_path / "subito.wav",
        durationSec=beatsSubito[-1] + 0.5,
        sampleRate=44100,
        globalTempoBpm=100.0,
        segments=[
            SegmentStructure(
                segmentIndex=0, startSec=0.0, endSec=beatsSubito[-1] + 0.5, tempoBpm=100.0, beatTimesSec=beatsSubito
            )
        ],
    )
    curvesSubito = _detectTempoCurves(structSubito, [], ConductorConfig())
    assert curvesSubito == [], f"Subito step tempo falsely emitted as curve: {curvesSubito}"


def test_fx128_2_supports_full_8_level_ppp_to_fff_dynamics() -> None:
    """#109 F-04: ppp..fff crescendo must not collapse ff->fff into diminuendo or corrupt ppp/fff."""
    chamber = loadPreset("chamber_strings")
    cfg = ConductorConfig()
    # Full 8-level crescendo ppp -> pp -> p -> mp -> mf -> f -> ff -> fff
    ramp8 = [
        _note("violin", k * 0.4, k * 0.4 + 0.35, 72 + k, dyn=d)
        for k, d in enumerate(["ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"])
    ]
    rt = RTree2D(ramp8, chamber)
    hps = _consolidateHairpins(ramp8, rt, chamber, 0.5, cfg)
    assert len(hps) >= 1
    assert all(h.wedgeType == "crescendo" for h in hps)
    assert hps[0].startDynamic == "ppp"
    assert hps[-1].endDynamic == "fff"


# ---------------------------------------------------------------------------
# FX128.3: Single RTree2D build, voice>1 & chordal hairpins, sorted hits, 0-div/NaN guards
# ---------------------------------------------------------------------------


def test_fx128_3_builds_rtree_once_and_supports_voice2_and_chordal_hairpins(tmp_path) -> None:
    """#109 T-03, T-04, T-06, T-08, S-07: Single RTree2D build, voice>1, voiced chords, sorted hits, 0-div guard."""
    piano = loadPreset("solo_piano")
    cfg = ConductorConfig()

    # Voiced chord crescendo in voice=2: soprano 1 rank louder than inner chord notes
    # [mp, p, p] -> [mf, mp, mp] -> [f, mf, mf] -> [ff, f, f]
    chordRamp: list[NoteEvent] = []
    chordDyns = [("mp", "p"), ("mf", "mp"), ("f", "mf"), ("ff", "f")]
    for k, (topD, innerD) in enumerate(chordDyns):
        t0 = k * 0.5
        chordRamp.append(_note("piano_rh", t0, t0 + 0.45, pitch=76, dyn=topD, voice=2))
        chordRamp.append(_note("piano_rh", t0, t0 + 0.45, pitch=72, dyn=innerD, voice=2))
        chordRamp.append(_note("piano_rh", t0, t0 + 0.45, pitch=67, dyn=innerD, voice=2))

    struct = StructureMap(
        sourcePath=tmp_path / "p.wav",
        durationSec=4.0,
        sampleRate=44100,
        globalTempoBpm=120.0,
        segments=[
            SegmentStructure(
                segmentIndex=0,
                startSec=0.0,
                endSec=4.0,
                tempoBpm=120.0,
                beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                windows=[BeatWindow(windowIndex=0, startBeat=0.0, endBeat=4.0, startSec=0.0, endSec=2.0, label="1/4-4/4")],
            )
        ],
    )
    graph = CandidateNoteGraph(
        presetName=piano.name, durationSec=4.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4, notes=chordRamp
    )

    # T-08: Verify RTree2D is built AT MOST ONCE during runConductorPass (not 3x!)
    origRTree = cp_mod.RTree2D
    buildCount = 0

    def _countingRTree(*args, **kwargs):
        nonlocal buildCount
        buildCount += 1
        return origRTree(*args, **kwargs)

    with patch.object(cp_mod, "RTree2D", side_effect=_countingRTree):
        outGraph, report = runConductorPass(graph, piano, structure=struct, cfg=cfg)

    assert buildCount == 1, f"Expected 1 RTree2D construction, got {buildCount}"
    assert len(report.hairpins) >= 1
    assert report.hairpins[0].wedgeType == "crescendo"
    assert report.hairpins[0].startDynamic == "mp"
    assert report.hairpins[0].endDynamic == "ff"

    # T-06: _smoothWindowStaffOutliers sorts unsorted hits chronologically before smoothing
    unsortedNotes = [
        _note("piano_rh", 0.0, 0.4, 72, dyn="p"),
        _note("piano_rh", 0.5, 0.9, 72, dyn="f"),  # true middle outlier (rank 5 vs neighbors 2)
        _note("piano_rh", 1.0, 1.4, 72, dyn="p"),
        _note("piano_rh", 1.5, 1.9, 72, dyn="p"),
    ]
    # Supply hits in scrambled order [2, 0, 3, 1] -> must still smooth index 1 (t=0.5) to 'p'!
    scrambledHits = [
        SpatialNoteItem(i, unsortedNotes[i], 0, "keyboard", Rect2D(unsortedNotes[i].onsetSec, unsortedNotes[i].offsetSec, 0.0, 0.0))
        for i in (2, 0, 3, 1)
    ]
    _smoothWindowStaffOutliers(unsortedNotes, scrambledHits)
    assert unsortedNotes[1].dynamic == "p"

    # S-07: timeSigDen == 0 or NaN tempoBpm must fail loud with ValueError (not ZeroDivisionError)
    badGraph = graph.model_copy(update={"timeSigDen": 0})
    with pytest.raises(ValueError):
        runConductorPass(badGraph, piano, cfg=cfg)
    nanGraph = graph.model_copy(update={"tempoBpm": float("nan")})
    with pytest.raises(ValueError):
        runConductorPass(nanGraph, piano, cfg=cfg)


def test_ghp17_circle2_two_instrument_family_and_opening_rit_defers_beat0(tmp_path) -> None:
    """[GHP-17] Family span guard skips only single-instrument families (rHi-rLo<1); opening rit. starts at idx=1."""
    soloPreset = SimpleNamespace(instruments=[_inst("flute_1", "woodwinds")])
    soloNotes = [_note("flute_1", 0.0, 1.5, 76, dyn="f")]
    rtSolo = RTree2D(soloNotes, soloPreset)  # type: ignore[arg-type]
    with patch.object(rtSolo, "queryFamilyRange", wraps=rtSolo.queryFamilyRange) as spySolo:
        _promoteFamilyDynamics(soloNotes, rtSolo, soloPreset, 0.5, 4.0, ConductorConfig())  # type: ignore[arg-type]
        assert spySolo.call_count == 0

    duoPreset = SimpleNamespace(instruments=[_inst("flute_1", "woodwinds"), _inst("oboe_1", "woodwinds")])
    duoNotes = [
        _note("flute_1", 0.0, 0.9, 76, dyn="f"),
        _note("oboe_1", 0.0, 0.9, 69, dyn="p"),
    ]
    rtDuo = RTree2D(duoNotes, duoPreset)  # type: ignore[arg-type]
    with patch.object(rtDuo, "queryFamilyRange", wraps=rtDuo.queryFamilyRange) as spyDuo:
        _, promosDuo = _promoteFamilyDynamics(duoNotes, rtDuo, duoPreset, 0.5, 4.0, ConductorConfig())  # type: ignore[arg-type]
        assert spyDuo.call_count >= 1, "Off-by-one rHi-rLo<2 skipped 2-instrument family sweep entirely"
        assert promosDuo == 0

    dtsRit = [0.50, 0.58, 0.66, 0.74, 0.82]
    beatsRit = [0.0]
    for dt in dtsRit:
        beatsRit.append(round(beatsRit[-1] + dt, 4))
    structRit = StructureMap(
        sourcePath=tmp_path / "open_rit.wav", durationSec=beatsRit[-1] + 0.5, sampleRate=44100, globalTempoBpm=100.0,
        segments=[SegmentStructure(segmentIndex=0, startSec=0.0, endSec=beatsRit[-1] + 0.5, tempoBpm=100.0, beatTimesSec=beatsRit)],
    )
    curvesRit = _detectTempoCurves(structRit, [], ConductorConfig())
    assert len(curvesRit) == 1 and curvesRit[0].label == "rit."
    assert curvesRit[0].startSec >= beatsRit[1] - 1e-4, f"Opening rit. collided with Beat 0: {curvesRit[0]}"

