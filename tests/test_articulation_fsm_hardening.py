from __future__ import annotations

from pathlib import Path

import pytest

from engine.Config import SynthesisConfig
from engine.Schema import NoteEvent, PedalEvent
from engine.synthesis.ArticulationFSM import (
    _articulateStream,
    _clusterStream,
    _effectiveClusterDuration,
    _isGraceAppoggiatura,
    _isReleaseUnderSustain,
    applyArticulationFsm,
    extractLegatoSlurGroups,
)


def test_chordal_legato_no_zero_duration_intra_chord_slurs() -> None:
    """[FX108.1 / Audit F-01] 3 legato 3-note chords must form ONE horizontal slur (0, 6), NOT 0s vertical slurs."""
    cfg = SynthesisConfig()
    chords: list[NoteEvent] = []
    for cIdx, pitches in enumerate([(67, 64, 60), (69, 65, 62), (71, 67, 64)]):
        for p in pitches:
            chords.append(
                NoteEvent(
                    instrumentId="piano_rh", voice=1, midiPitch=p,
                    onsetSec=float(cIdx), offsetSec=float(cIdx) + 0.96, velocity=78,
                )
            )
    artChords = _articulateStream(chords, effAccentVel=115, secPerBeat=0.5, maxPhraseIoi=2.0, cfg=cfg)
    slurs = extractLegatoSlurGroups(artChords, maxGapSec=0.35)
    assert ("piano_rh", 1) in slurs
    seq = sorted(artChords, key=lambda x: (x.onsetSec, -x.midiPitch, -x.offsetSec))
    for sIdx, eIdx in slurs[("piano_rh", 1)]:
        # Every slur MUST connect distinct temporal clusters (never 0s vertical intra-chord slur!)
        assert seq[eIdx].onsetSec - seq[sIdx].onsetSec > 0.05
    assert slurs[("piano_rh", 1)] == [(0, 6)]


def test_piano_sustain_pedal_isolated_from_orchestral_instruments() -> None:
    """[FX108.2 / Audit F-02] Piano CC64 sustain must NOT suppress violin/flute staccato."""
    cfg = SynthesisConfig()
    violinStac = [
        NoteEvent(instrumentId="violin", voice=1, midiPitch=72 + i, onsetSec=i * 0.5, offsetSec=i * 0.5 + 0.12, velocity=78)
        for i in range(4)
    ]
    pianoPedal = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=3.0)]
    out = applyArticulationFsm(violinStac, tempoBpm=120.0, synthCfg=cfg, pedals=pianoPedal)
    assert [n.articulation for n in out[:3]] == ["staccato", "staccato", "staccato"]


def test_sustain_causality_flutter_pedal_and_lead_note_duration() -> None:
    """[FX108.2 / Audit F-03] Causal sustain (no future pedal), flutter pedal <0.05s, and lead-note duration."""
    # (a) Note released 15ms BEFORE pedal pressed (tRel=0.985, pedal=[1.0, 2.0]) is NOT under sustain!
    assert _isReleaseUnderSustain(0.80, 0.185, [(1.0, 2.0)]) is False
    # (b) Short flutter pedal [1.00, 1.04] (<0.05s) still catches release at tRel=1.02
    assert _isReleaseUnderSustain(0.90, 0.12, [(1.00, 1.04)]) is True

    # (c) Chord mixing staccato melody (top G4, dur=0.10s) with sustained lower note (C4, dur=0.48s)
    #     must use lead note's duration (staccato), NOT max chord duration (legato)!
    cfg = SynthesisConfig()
    seq = [
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=67, onsetSec=0.0, offsetSec=0.10, velocity=80),
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=60, onsetSec=0.0, offsetSec=0.48, velocity=75),
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=69, onsetSec=0.5, offsetSec=0.95, velocity=80),
    ]
    art = _articulateStream(seq, effAccentVel=115, secPerBeat=0.5, maxPhraseIoi=2.0, cfg=cfg)
    topFirst = [n for n in art if n.onsetSec == 0.0 and n.midiPitch == 67][0]
    assert topFirst.articulation == "staccato"


def test_per_instrument_accent_threshold_and_no_first_note_false_positive() -> None:
    """[FX108.2 / Audit F-04] Brass ff must not blind flute accents; 1st note of stream gets no FP accent."""
    cfg = SynthesisConfig(accentVelocityMin=95)
    # 12 loud brass notes (vel 122..127) + 4 flute notes where note 2 surges from 60 -> 102 (+42!)
    brass = [
        NoteEvent(instrumentId="trumpet", voice=1, midiPitch=70 + (i % 3), onsetSec=i * 0.5, offsetSec=i * 0.5 + 0.30, velocity=124)
        for i in range(14)
    ]
    flute = [
        NoteEvent(instrumentId="flute", voice=1, midiPitch=76, onsetSec=0.0, offsetSec=0.30, velocity=100),  # 1st note: NO FP accent!
        NoteEvent(instrumentId="flute", voice=1, midiPitch=77, onsetSec=0.5, offsetSec=0.80, velocity=60),
        NoteEvent(instrumentId="flute", voice=1, midiPitch=79, onsetSec=1.0, offsetSec=1.30, velocity=102),  # +42 surge -> ACCENT!
        NoteEvent(instrumentId="flute", voice=1, midiPitch=77, onsetSec=1.5, offsetSec=1.80, velocity=65),
    ]
    out = applyArticulationFsm(brass + flute, tempoBpm=120.0, synthCfg=cfg)
    fluteOut = sorted([n for n in out if n.instrumentId == "flute"], key=lambda n: n.onsetSec)
    assert fluteOut[0].articulation != "accent"
    assert fluteOut[2].articulation == "accent"


def test_preserves_upstream_articulations_red_notes_and_no_inplace_mutation() -> None:
    """[FX108.1 & FX108.3 / Audit F-05, T-05] Keep upstream non-default articulation & red notes; never mutate input."""
    cfg = SynthesisConfig()
    nUpstream = NoteEvent.model_construct(
        instrumentId="violin", voice=1, midiPitch=72, onsetSec=0.0, offsetSec=0.48,
        velocity=80, rawVelocity=80, rawDurationSec=0.48, dynamic="mf",
        articulation="pizzicato", source="nmf", isAdvisoryRedNote=False,
    )
    nRed = NoteEvent(
        instrumentId="violin", voice=1, midiPitch=74, onsetSec=0.5, offsetSec=0.60,
        velocity=80, articulation="none", source="advisory_red_imputation", isAdvisoryRedNote=True,
    )
    nNormal = NoteEvent(
        instrumentId="violin", voice=1, midiPitch=76, onsetSec=1.0, offsetSec=1.12,
        velocity=80, articulation="none",
    )
    nEnd = NoteEvent(
        instrumentId="violin", voice=1, midiPitch=77, onsetSec=1.5, offsetSec=1.95,
        velocity=80, articulation="none",
    )
    inputs = [nUpstream, nRed, nNormal, nEnd]
    beforeArts = [n.articulation for n in inputs]
    out = applyArticulationFsm(inputs, tempoBpm=120.0, synthCfg=cfg)

    # Input list untouched (no in-place mutation!)
    assert [n.articulation for n in inputs] == beforeArts
    byOnset = {n.onsetSec: n for n in out}
    assert byOnset[0.0].articulation == "pizzicato"
    assert byOnset[0.5].articulation == "none"
    assert byOnset[1.0].articulation == "staccato"


def test_tempo_scaled_thresholds_empty_cluster_grace_chord_nan_and_direct_import() -> None:
    """[FX108.3 / Audit F-07, T-02, T-03, T-04, T-07, R-02] Tempo scaling, _clusterStream([]), grace chord, NaN, clean import."""
    cfg = SynthesisConfig()

    # (a) 120 BPM 8th-note legato (IOI=0.25s) and 140 BPM 8th-note staccato (IOI=0.214s) MUST work!
    leg120 = [
        NoteEvent(instrumentId="flute", voice=1, midiPitch=72 + (i % 4), onsetSec=i * 0.25, offsetSec=i * 0.25 + 0.24, velocity=78)
        for i in range(6)
    ]
    art120 = _articulateStream(leg120, effAccentVel=115, secPerBeat=0.5, maxPhraseIoi=2.0, cfg=cfg)
    assert sum(1 for n in art120[:-1] if n.articulation == "legato") >= 4

    ioi140 = 60.0 / 280.0
    stac140 = [
        NoteEvent(instrumentId="flute", voice=1, midiPitch=72 + (i % 4), onsetSec=i * ioi140, offsetSec=i * ioi140 + 0.08, velocity=78)
        for i in range(6)
    ]
    art140 = _articulateStream(stac140, effAccentVel=115, secPerBeat=60.0 / 140.0, maxPhraseIoi=2.0, cfg=cfg)
    assert sum(1 for n in art140[:-1] if n.articulation == "staccato") >= 4

    # (b) Adagio 50 BPM quarter-note staccato (IOI=1.20s, D=0.40s, ratio=0.333) MUST work!
    stac50 = [
        NoteEvent(instrumentId="cello", voice=1, midiPitch=48 + i, onsetSec=i * 1.2, offsetSec=i * 1.2 + 0.40, velocity=78)
        for i in range(4)
    ]
    art50 = _articulateStream(stac50, effAccentVel=115, secPerBeat=1.2, maxPhraseIoi=4.8, cfg=cfg)
    assert [n.articulation for n in art50[:3]] == ["staccato", "staccato", "staccato"]

    # (c) _clusterStream([]) safe; smooth hallPad continuity (no -70% cliff at 0.120 vs 0.121)
    assert _clusterStream([]) == []
    dLo, _ = _effectiveClusterDuration(0.0, 0.120, 0.085, [])
    dHi, _ = _effectiveClusterDuration(0.0, 0.121, 0.085, [])
    assert abs(dHi - dLo) < 0.01

    # (d) _isGraceAppoggiatura rejects multi-note chords AND huge silence gaps (20ms note + 75ms silence)
    nA = NoteEvent(instrumentId="piano_rh", midiPitch=73, onsetSec=0.0, offsetSec=0.05)
    nB = NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=0.0, offsetSec=0.05)
    nTgt = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.06, offsetSec=0.40)
    assert _isGraceAppoggiatura(nA, [nTgt], 0.05, 0.06, 0.34, cfg, grpSize=2) is False
    assert _isGraceAppoggiatura(nA, [nTgt], 0.02, 0.095, 0.34, cfg, grpSize=1) is False

    # (e) NaN tempoBpm fails loud with ValueError
    with pytest.raises(ValueError):
        applyArticulationFsm(leg120, tempoBpm=float("nan"))

    # (f) Direct VoiceAllocator import and zero `# type: ignore`
    src = Path("engine/synthesis/ArticulationFSM.py").read_text(encoding="utf-8")
    assert "from engine.calibration.VoiceAllocator import assignDuplicateTailVoices" in src
    assert "type: ignore" not in src


def test_rf3b2_07_pedaled_staccato_suppression_at_allegro_ioi() -> None:
    """[RF3B2-07] Pedaled Allegro LH notes with ioi in [0.22, 0.35) must suppress spurious staccato."""
    from engine.synthesis.ArticulationFSM import _isPedalSuppressedStaccato

    # At 128 BPM (secPerBeat ~ 0.46875s): min(0.22, 0.45 * 0.46875) = 0.2109s; ioi=0.25s MUST be suppressed!
    assert _isPedalSuppressedStaccato(
        cDur=0.09, cVel=80, ioi=0.25, effAccentVel=115, underSustain=True, secPerBeat=60.0 / 128.0
    ) is True
    # Dry (no sustain) or martellato must still remain False
    assert _isPedalSuppressedStaccato(
        cDur=0.09, cVel=80, ioi=0.25, effAccentVel=115, underSustain=False, secPerBeat=60.0 / 128.0
    ) is False
    assert _isPedalSuppressedStaccato(
        cDur=0.08, cVel=112, ioi=0.25, effAccentVel=115, underSustain=True, secPerBeat=60.0 / 128.0
    ) is False


def test_ghp08_syncopated_keydown_pedal_sustain_preserves_pre_pedal_causality() -> None:
    """[GHP-08 / B5-09] Syncopated pedal pressed at key-down (s0<=cOnset+0.10, e0>tRel+0.05) catches release while dry staccato survives."""
    assert _isReleaseUnderSustain(0.80, 0.08, [(0.895, 1.60)]) is True
    assert _isReleaseUnderSustain(0.80, 0.185, [(1.00, 2.00)]) is False
    assert _isReleaseUnderSustain(0.80, 0.04, [(0.895, 1.60)]) is False
    assert _isReleaseUnderSustain(0.80, 0.07, [(0.91, 1.60)]) is False

    cfg = SynthesisConfig()
    dryStacNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.80, offsetSec=0.87, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.30, offsetSec=1.70, velocity=80),
    ]
    outDry = _articulateStream(
        dryStacNotes, effAccentVel=115, secPerBeat=0.50, maxPhraseIoi=2.0, cfg=cfg, sustainSpans=[(0.91, 1.60)]
    )
    assert outDry[0].articulation == "staccato", f"Dry 0.07s staccato masked by future pedal: {outDry[0].articulation}"


def test_cp3a_r09_per_staff_lh_accents_staccatissimo_and_no_pedaled_tenuto() -> None:
    """[CP3A R-09] Per-staff piano_lh accent calibration, local rolling median accents, unpedaled staccatissimo, and no false pedaled tenuto."""
    cfg = SynthesisConfig(accentVelocityMin=95)

    # (a) Loud RH (vel 120) must NOT blind LH (vel 70..102) accents when piano_lh has >= 12 notes,
    #     AND consecutive accented LH notes above the local rolling median must survive (while i==0 gets 0 FP!)
    rh = [
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=76 + (i % 4), onsetSec=i * 0.25, offsetSec=i * 0.25 + 0.20, velocity=120)
        for i in range(16)
    ]
    lhVels = [100, 72, 74, 70, 72, 102, 104, 72, 70, 74, 72, 70, 72, 74]
    lh = [
        NoteEvent(instrumentId="piano_lh", voice=1, midiPitch=45 + (i % 3), onsetSec=i * 0.50, offsetSec=i * 0.50 + 0.30, velocity=v)
        for i, v in enumerate(lhVels)
    ]
    out = applyArticulationFsm(rh + lh, tempoBpm=120.0, synthCfg=cfg)
    lhOut = sorted([n for n in out if n.instrumentId == "piano_lh"], key=lambda n: n.onsetSec)
    assert lhOut[0].articulation != "accent", "First LH note got false-positive accent!"
    assert lhOut[5].articulation == "accent", f"LH accent at idx 5 blinded by loud RH: {lhOut[5].articulation}"
    assert lhOut[6].articulation == "accent", f"Consecutive accented LH note at idx 6 missed rolling-median rule: {lhOut[6].articulation}"

    # (b) Unpedaled razor-sharp <= 65 ms dry attack (ratio <= 0.22, vel >= 92) -> staccatissimo
    crispSeq = [
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=72, onsetSec=0.0, offsetSec=0.055, velocity=98),
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=74, onsetSec=0.5, offsetSec=0.95, velocity=80),
    ]
    crispOut = _articulateStream(crispSeq, effAccentVel=115, secPerBeat=0.50, maxPhraseIoi=2.0, cfg=cfg)
    assert crispOut[0].articulation == "staccatissimo", f"Expected staccatissimo for crisp dry 55ms attack, got {crispOut[0].articulation}"

    # (c) Pedaled chord with release ratio 0.80 must NOT receive false tenuto!
    pedTenSeq = [
        NoteEvent(instrumentId="piano_lh", voice=1, midiPitch=48, onsetSec=0.0, offsetSec=0.40, velocity=80),
        NoteEvent(instrumentId="piano_lh", voice=1, midiPitch=52, onsetSec=0.5, offsetSec=0.95, velocity=80),
    ]
    pedTenOut = _articulateStream(
        pedTenSeq, effAccentVel=115, secPerBeat=0.50, maxPhraseIoi=2.0, cfg=cfg, sustainSpans=[(0.0, 1.0)]
    )
    assert pedTenOut[0].articulation != "tenuto", f"Pedaled chord received false tenuto: {pedTenOut[0].articulation}"



