from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import engine.coupled.UrtextArbitrator as ua
from engine.conductor.RoutingPolicy import FeatureRoutingPlan
from engine.coupled.UrtextArbitrator import (
    IDIOM_PRIOR_TABLE,
    IdiomPriorTuple,
    _alignPeerSlots,
    _buildSlotMapping,
    _candidatePeersFromMotifGraph,
    _collectPeerVotes,
    _evaluateCandidateSlot,
    _isOddMeter,
    _passesHotDbGuard,
    _queryFrameS0AtPitch,
    arbitrateUrtextGraph,
    computeBarBounds,
    computeSequentialityPrior,
    resolveIdiomPriors,
)
from engine.Schema import CandidateNoteGraph, NoteEvent


def _pianoPlan(mode: str = "single_instrument") -> FeatureRoutingPlan:
    return FeatureRoutingPlan(
        ensembleTier="tier_1b_solo_polyphonic",
        presetName="solo_piano",
        presetInstrumentCount=2,
        logicalPlayerCount=1,
        primaryArchetype="hammered_plucked_poly",
        urtextArbitratorMode=mode,
    )


def _makeRepriseGraph(
    nBars: int = 8,
    slipOnBar: int = 2,
    slipVel: int = 74,
    keepVel: int = 74,
    slipConf: float = 0.99,
) -> CandidateNoteGraph:
    beatSec = 0.50
    beats = [round(k * beatSec, 4) for k in range(nBars * 4 + 1)]
    dbs = [k * 4 for k in range(nBars)]
    motif = [76, 72, 75, 71, 74, 69, 72, 67, 71, 65, 69, 64]
    notes: list[NoteEvent] = []
    for m in range(nBars):
        tBar = m * 4 * beatSec
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=round(tBar, 4), offsetSec=round(tBar + 0.90, 4), velocity=70, confidence=0.98))
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=round(tBar + 1.0, 4), offsetSec=round(tBar + 1.85, 4), velocity=68, confidence=0.98))
        for sIdx, p in enumerate(motif):
            onT = round(tBar + sIdx * (4 * beatSec / 12.0), 4)
            offT = round(onT + 0.080, 4)
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=onT, offsetSec=offT, velocity=keepVel, confidence=0.98))
            if m + 1 == slipOnBar and sIdx == 1:
                notes.append(NoteEvent(
                    instrumentId="piano_rh", midiPitch=p + 1, onsetSec=round(onT + 0.002, 4),
                    offsetSec=round(offT + 0.002, 4), velocity=slipVel, confidence=slipConf,
                ))
    return CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=float(nBars * 4 * beatSec),
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=beats,
        downbeatBeatIndices=dbs,
        notes=notes,
    )


def test_fx146_1a_resolve_idiom_priors_dominant_style_fallback_and_style_override() -> None:
    """[FX146.1|FATAL] Fix if/elif dropping dominantStyle, fail-loud unknown styleOverride, and blend sequentiality."""
    # 1. composerAffinity has unknown composers (totW==0) -> MUST fall back to songDna.dominantStyle!
    dna = SimpleNamespace(composerAffinity={"beethoven": 0.6, "rachmaninoff": 0.4}, dominantStyle="bartok_cluster")
    p = resolveIdiomPriors(songDna=dna)
    assert p == IDIOM_PRIOR_TABLE["bartok_cluster"], f"if/elif bug dropped dominantStyle: got {p}"

    # 2. Case-insensitive composerAffinity lookup
    dnaCase = SimpleNamespace(composerAffinity={"Chopin": 1.0}, dominantStyle="unknown")
    assert resolveIdiomPriors(songDna=dnaCase) == IDIOM_PRIOR_TABLE["chopin"]

    # 3. Unknown styleOverride MUST fail-loud with ValueError (never silent ignore!)
    with pytest.raises(ValueError, match="styleOverride"):
        resolveIdiomPriors(styleOverride="chopin_nonexistent_typo")

    # 4. Valid styleOverride with graph=None returns exact table entry; with 7/8 graph blends rhoOdd >= 0.85!
    assert resolveIdiomPriors(styleOverride="chopin") == IDIOM_PRIOR_TABLE["chopin"]
    gOdd = CandidateNoteGraph(
        presetName="solo_piano", durationSec=7.0, tempoBpm=120.0, timeSigNum=7, timeSigDen=8,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60 + (k % 7), onsetSec=k * 0.25, offsetSec=k * 0.25 + 0.2, velocity=80) for k in range(28)],
    )
    pOdd = resolveIdiomPriors(styleOverride="chopin", graph=gOdd)
    assert pOdd.rhoOdd >= 0.85, f"styleOverride bypassed sequentiality odd-meter blend: {pOdd}"


def test_fx146_1b_odd_meter_detection_binary_8_vs_irregular_15_8_and_bar_grid_ssot() -> None:
    """[FX146.1|FATAL] 2/8, 4/8, 8/8 must NOT trigger oddMeter=1.0; 15/8, 5/16, 7/8 MUST trigger oddMeter=1.0."""
    for num, den in ((2, 8), (4, 8), (8, 8), (3, 8), (6, 8), (9, 8), (12, 8), (4, 4), (3, 4)):
        g = CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, timeSigNum=num, timeSigDen=den, notes=[])
        assert computeSequentialityPrior(g)["oddMeterFrac"] == 0.0, f"{num}/{den} falsely flagged as oddMeter=1.0!"

    for num, den in ((5, 4), (7, 4), (5, 8), (7, 8), (11, 8), (15, 8), (5, 16), (7, 16), (13, 16)):
        g = CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, timeSigNum=num, timeSigDen=den, notes=[])
        assert computeSequentialityPrior(g)["oddMeterFrac"] == 1.0, f"{num}/{den} missed as oddMeter!"

    # BarGridSSOT consistency on 5/8
    g58 = CandidateNoteGraph(presetName="solo_piano", durationSec=5.0, tempoBpm=120.0, timeSigNum=5, timeSigDen=8, notes=[])
    bounds = computeBarBounds(g58)
    assert len(bounds) == 4 and abs((bounds[0][2] - bounds[0][1]) - 1.25) < 1e-4


def test_fx146_2a_slot_mapping_nearest_time_alignment_when_lsrc_ne_ldst() -> None:
    """[FX146.2|FATAL] When lSrc != lDst, align by bar-relative onset time (not uniform index stretch!)."""
    # Bar 1 (src, [0, 2.0)): 12 slots at k/12 of bar, pitches = motif
    # Bar 2 (dst, [2.0, 4.0)): slot 0 dropped -> 11 slots at [1/12..11/12] of bar, identical pitches (deltaP=0)!
    motif = [76, 72, 75, 71, 74, 69, 72, 67, 71, 65, 69, 64]
    notes: list[NoteEvent] = []
    srcSlots: list[list[int]] = []
    for k, p in enumerate(motif):
        on = round(k * (2.0 / 12.0), 4)
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=on, offsetSec=round(on + 0.1, 4), velocity=80))
        srcSlots.append([len(notes) - 1])
    dstSlots: list[list[int]] = []
    for k in range(1, 12):
        on = round(2.0 + k * (2.0 / 12.0), 4)
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=motif[k], onsetSec=on, offsetSec=round(on + 0.1, 4), velocity=80))
        dstSlots.append([len(notes) - 1])

    # Candidate is src slot 1 (at 1/12, pitch 72) -> MUST align to dst slot 0 (at 1/12, pitch 72) with deltaP=0!
    aligned = _alignPeerSlots(srcSlots, dstSlots, candIdx=1, notes=notes, srcBarSpan=(0.0, 2.0), dstBarSpan=(2.0, 4.0))
    assert aligned == (0, 0), f"Uniform stretch corrupted alignment on missing slot 0: got {aligned}"

    # Rhythmically mismatched 4-slot bars: 4 quarter notes [0, 0.5, 1.0, 1.5] vs 4 sixteenth notes [2.0, 2.125, 2.25, 2.375]
    notesMis: list[NoteEvent] = []
    sQuarter, sSixteenth = [], []
    for k, p in enumerate((60, 62, 64, 65)):
        notesMis.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=80))
        sQuarter.append([len(notesMis) - 1])
    for k, p in enumerate((60, 62, 64, 65)):
        notesMis.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=2.0 + k * 0.125, offsetSec=2.0 + k * 0.125 + 0.1, velocity=80))
        sSixteenth.append([len(notesMis) - 1])
    alignedMis = _alignPeerSlots(sQuarter, sSixteenth, candIdx=2, notes=notesMis, srcBarSpan=(0.0, 2.0), dstBarSpan=(2.0, 4.0))
    assert alignedMis is None, f"Falsely aligned quarter-note bar to sixteenth-note bar: {alignedMis}"


def test_fx146_2b_acoustic_delete_guard_and_bartok_modern_prior_protection() -> None:
    """[FX146.2|FATAL] Bartok/atonal priors must not be steamrolled by Bayes factor; strong acoustic evidence vetoes delete."""
    plan = _pianoPlan()

    # 1. Bartok cluster & atonal serial style priors MUST abstain from deleting cluster dyads!
    g = _makeRepriseGraph(nBars=8, slipOnBar=2, slipVel=74, keepVel=74)
    resBartok = arbitrateUrtextGraph(g, plan, styleOverride="bartok_cluster")
    resAtonal = arbitrateUrtextGraph(g, plan, styleOverride="atonal_serial")
    assert len(resBartok.edits) == 0, f"Bayes factor steamrolled bartok_cluster prior: {resBartok.edits}"
    assert len(resAtonal.edits) == 0, f"Bayes factor steamrolled atonal_serial prior: {resAtonal.edits}"

    # 2. Strong fortissimo accented dissonance (vel=115 vs neighbor 74, conf=0.99) -> acoustic guard vetoes delete!
    gAccent = _makeRepriseGraph(nBars=8, slipOnBar=2, slipVel=115, keepVel=74, slipConf=0.99)
    resAccent = arbitrateUrtextGraph(gAccent, plan, styleOverride="chopin")
    assert len(resAccent.edits) == 0, f"Deleted fortissimo accented dissonance without acoustic guard: {resAccent.edits}"

    # 3. Explicit StateTensor transkunFrameS0 confirming strong independent onset at dropped pitch -> VETO delete!
    fakeS0 = np.full((88, 1000), -4.0, dtype=np.float16)
    # Kept pitch 72 (idx 51) and dropped pitch 73 (idx 52) at bar 2 slot 1 (~2.1667 s -> frame ~93)
    fakeS0[72 - 21, 90:98] = np.float16(4.2)
    fakeS0[73 - 21, 90:98] = np.float16(5.0)
    fakeTensor = SimpleNamespace(transkunFrameS0=fakeS0)
    resTensor = arbitrateUrtextGraph(g, plan, styleOverride="chopin", stateTensor=fakeTensor)
    assert len(resTensor.edits) == 0, f"Deleted acoustically confirmed note despite strong transkunFrameS0: {resTensor.edits}"


def test_fx146_3a_collect_peer_votes_excludes_self_peer_duplicates_and_counts_poly_contra() -> None:
    """[FX146.3|FATAL] _collectPeerVotes must exclude self-peer, deduplicate peerBars, and count polyphonic peers as contra."""
    # Bar 1 (witness) and Bar 2 (target with dyad {72, 73} at slot 1) and Bar 3 (polyphonic peer {72, 79} at slot 1)
    motif = [76, 72, 75, 71, 74, 69]
    notes: list[NoteEvent] = []
    handSlots: dict[tuple[int, str], list[list[int]]] = {}
    acc: dict[tuple[int, str], np.ndarray] = {}
    for mNum in (1, 2, 3):
        t0 = (mNum - 1) * 2.0
        slList: list[list[int]] = []
        for k, p in enumerate(motif):
            on = round(t0 + k * 0.25, 4)
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=on, offsetSec=on + 0.1, velocity=80))
            idxs = [len(notes) - 1]
            if mNum == 2 and k == 1:
                notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=73, onsetSec=on + 0.002, offsetSec=on + 0.1, velocity=80))
                idxs.append(len(notes) - 1)
            elif mNum == 3 and k == 1:
                notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=79, onsetSec=on + 0.002, offsetSec=on + 0.1, velocity=80))
                idxs.append(len(notes) - 1)
            slList.append(idxs)
        handSlots[(mNum, "piano_rh")] = slList
        acc[(mNum, "piano_rh")] = np.zeros(12, dtype=np.float64)

    # Duplicate peer 1 repeated 3x + self-peer 2 repeated 2x -> MUST yield exactly 1 unique witness bar [1]!
    votes, nContra = _collectPeerVotes(2, 1, "piano_rh", 72, 73, [2, 2, 1, 1, 1], handSlots, acc, notes)
    assert votes[72] == [1] and votes[73] == [] and nContra == 0, f"Self-peer/duplicate inflated votes: {votes}, nContra={nContra}"

    # Peer 3 has a different 2-note dyad {72, 79} at slot 1 -> MUST count as nContra >= 1!
    _, nContraPoly = _collectPeerVotes(2, 1, "piano_rh", 72, 73, [1, 3], handSlots, acc, notes)
    assert nContraPoly >= 1, f"Polyphonic peer bar ignored instead of counting nContra: {nContraPoly}"


def test_fx146_3b_consistent_piece_cluster_rate_no_motif_cache_mutation_and_fast_off_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX146.3|FATAL] Consistent pieceClusterRate, no in-place motifGraph cache mutation, and fast-return on mode='off'."""
    # 1. Consistent pieceClusterRate between result & edit records
    g = _makeRepriseGraph(nBars=8, slipOnBar=2, slipVel=74, keepVel=74)
    res = arbitrateUrtextGraph(g, _pianoPlan("single_instrument"), styleOverride="chopin")
    assert len(res.edits) == 1
    assert res.edits[0].pieceClusterRate == res.pieceClusterRate, (
        f"pieceClusterRate split-brain: edit={res.edits[0].pieceClusterRate} vs result={res.pieceClusterRate}"
    )

    # 2. _candidatePeersFromMotifGraph must NOT mutate cached list returned by candidateBarsForMeasure!
    cachedPeers = [2]
    barChroma = np.eye(12, dtype=np.float32)[:4]
    barChroma[3] = barChroma[0]  # bar 4 chroma matches bar 1 -> fallback extends peers
    fakeMg = SimpleNamespace(
        nMeasures=4,
        barChroma=barChroma,
        candidateBarsForMeasure=lambda *a, **kw: cachedPeers,
    )
    peers = _candidatePeersFromMotifGraph(fakeMg, 1)  # type: ignore[arg-type]
    assert 4 in peers and cachedPeers == [2], f"In-place mutation of motifGraph peer cache: cachedPeers={cachedPeers}"

    # 3. mode='off' MUST early-return without invoking computeBarBounds or buildScoreMotifGraph!
    def _boom(*_args, **_kwargs):
        raise AssertionError("mode='off' must fast-return without running bar/motif computation!")

    monkeypatch.setattr(ua, "computeBarBounds", _boom)
    monkeypatch.setattr(ua, "buildScoreMotifGraph", _boom)
    resOff = arbitrateUrtextGraph(g, _pianoPlan("off"), styleOverride="chopin")
    assert resOff.applied is False and resOff.mode == "off" and resOff.edits == []


def test_rf2b4_11_hot_db_guard_uses_real_hot_spectral_db_and_preserves_mock() -> None:
    """[RF2B4-11|HIGH] _passesHotDbGuard must call real HotSpectralDB pitchTonalMetrics + pitchMagH1 and still support mock."""
    import librosa
    from engine.Config import CQTConfig
    from engine.spectral.HotSpectralDB import buildHotSpectralDb

    sr = 44100
    t = np.arange(int(sr * 3.0), dtype=np.float64) / float(sr)
    f72 = float(librosa.midi_to_hz(72))
    f74 = float(librosa.midi_to_hz(74))
    envBoth = ((t >= 0.4) & (t <= 1.4)).astype(np.float64)
    envOnly72 = ((t >= 1.8) & (t <= 2.8)).astype(np.float64)
    y = (0.25 * (envBoth + envOnly72) * np.sin(2.0 * np.pi * f72 * t) + 0.25 * envBoth * np.sin(2.0 * np.pi * f74 * t)).astype(np.float32)
    realDb = buildHotSpectralDb(y, CQTConfig())

    nKeepBoth = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.6, offsetSec=1.2, velocity=74)
    nDropBoth = NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.6, offsetSec=1.2, velocity=74)
    assert _passesHotDbGuard(nDropBoth, nKeepBoth, realDb) is False, "Real HotSpectralDB failed to veto acoustically strong dropped note!"

    nKeepSilent = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=2.0, offsetSec=2.6, velocity=74)
    nDropSilent = NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=2.0, offsetSec=2.6, velocity=74)
    assert _passesHotDbGuard(nDropSilent, nKeepSilent, realDb) is True, "Real HotSpectralDB falsely vetoed silent dropped note!"

    mockStrong = SimpleNamespace(queryPitchWindow=lambda p, t0, t1: -10.0)
    mockWeak = SimpleNamespace(queryPitchWindow=lambda p, t0, t1: -40.0 if p == 74 else -10.0)
    assert _passesHotDbGuard(nDropBoth, nKeepBoth, mockStrong) is False
    assert _passesHotDbGuard(nDropBoth, nKeepBoth, mockWeak) is True


def test_rf2b4_12_query_frame_s0_uses_custom_hop_and_tuning_cents() -> None:
    """[RF2B4-12|HIGH] _queryFrameS0AtPitch must read stateTensor.transkunHopSec and apply tuningCents time scaling."""
    s0Hop = np.full((88, 250), -10.0, dtype=np.float16)
    s0Hop[69 - 21, 100] = np.float16(5.0)
    stHop = SimpleNamespace(transkunFrameS0=s0Hop, transkunHopSec=0.010, tuningCents=0.0)
    valHop = _queryFrameS0AtPitch(stHop, 69, 1.0)
    assert valHop is not None and valHop > 4.5, f"Custom transkunHopSec ignored: got {valHop}"

    hop = 1024.0 / 44100.0
    rho = 2.0 ** (50.0 / 1200.0)
    targetFrame = int(round((10.0 * rho) / hop))
    s0Tune = np.full((88, 600), -10.0, dtype=np.float16)
    s0Tune[69 - 21, targetFrame] = np.float16(4.5)
    stTune = SimpleNamespace(transkunFrameS0=s0Tune, transkunHopSec=hop, tuningCents=50.0)
    valTune = _queryFrameS0AtPitch(stTune, 69, 10.0)
    assert valTune is not None and valTune > 4.0, f"tuningCents (+50c) scaling ignored: got {valTune}"


def test_rf2b4_13_is_odd_meter_supports_compound_quarter_meters() -> None:
    """[RF2B4-13|MED] 6/4, 9/4, 12/4 are compound meters and must NOT be classified as odd meters."""
    for num in (6, 9, 12):
        assert _isOddMeter(num, 4) is False, f"{num}/4 falsely flagged as odd meter!"
        g = CandidateNoteGraph(presetName="solo_piano", durationSec=6.0, tempoBpm=120.0, timeSigNum=num, timeSigDen=4, notes=[])
        assert computeSequentialityPrior(g)["oddMeterFrac"] == 0.0
    for num, den in ((5, 4), (7, 4), (5, 8), (7, 8)):
        assert _isOddMeter(num, den) is True


def test_ghp32_softened_rv_cliff_and_rubato_dp_slot_mapping_tolerance() -> None:
    """[GHP-32] Soften rv cliff (-4*(rv-0.18)) and relax rubato DP tolerance (0.20 equal, min(0.14, 0.78/N) unequal)."""
    srcEq = [0.0, 0.25, 0.50, 0.75]
    dstEq = [0.0, 0.25, 0.67, 0.85]
    assert _buildSlotMapping(4, 4, 2, srcEq, dstEq) is not None, "Equal-length 0.17 rubato shift rejected!"

    srcUn = [0.0, 0.20, 0.40, 0.70, 0.85]
    dstUn = [0.0, 0.20, 0.52, 0.85]
    assert _buildSlotMapping(5, 4, 2, srcUn, dstUn) is not None, "Unequal-length 0.12 rubato shift rejected!"

    g = _makeRepriseGraph(nBars=8, slipOnBar=2)
    notes = g.notes
    bounds = computeBarBounds(g)
    boundsByBar = {m: (t0, t1) for m, t0, t1 in bounds}
    barIndex = ua._indexBarHands(notes, bounds)
    handSlots, handIoi, accByBarHand, _, _ = barIndex
    priors = IdiomPriorTuple(rhoVert=0.16, rhoMel=0.45, rhoImp=0.02, rhoOdd=0.02)
    res = _evaluateCandidateSlot(
        2, 1, "piano_rh", handSlots[(2, "piano_rh")][1], 11.0 / 12.0, handIoi[(2, "piano_rh")],
        handSlots, accByBarHand, [1, 3], notes, priors, 0.005, boundsByBar=boundsByBar,
    )
    assert res is not None and res[0].logOddsNats > 4.00, f"Softened rv=0.16 cliff still overly penalized: {res}"


