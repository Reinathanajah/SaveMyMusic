"""Unit tests for CP1A Wave 2b AcousticBleedAndEchoSanitizer (real harmonic/transient physics, zero false deletions)."""
from __future__ import annotations

import numpy as np

from engine.Config import loadPreset
from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.spectral.AcousticBleedAndEchoSanitizer import sanitizeAcousticBleedAndEchoes


def _synthTone(
    sr: int,
    durSec: float,
    midiPitch: int,
    onsetSec: float,
    offsetSec: float,
    amp: float = 0.5,
    nHarm: int = 8,
    addHammerTransient: bool = False,
) -> np.ndarray:
    nSamp = int(round(durSec * sr))
    y = np.zeros(nSamp, dtype=np.float64)
    i0 = max(0, int(round(onsetSec * sr)))
    i1 = min(nSamp, int(round(offsetSec * sr)))
    if i1 <= i0:
        return y
    t = np.arange(i1 - i0, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((midiPitch - 69) / 12.0))
    env = np.exp(-2.0 * t)
    sig = np.zeros_like(t)
    for k in range(1, nHarm + 1):
        fk = k * f0
        if fk >= 0.45 * sr:
            break
        sig += (amp / float(k)) * np.sin(2.0 * np.pi * fk * t)
    y[i0:i1] += sig * env
    if addHammerTransient:
        rng = np.random.default_rng(1234 + midiPitch)
        iAtk1 = min(nSamp, i0 + int(round(0.020 * sr)))
        if iAtk1 > i0:
            burst = rng.standard_normal(iAtk1 - i0)
            spec = np.fft.rfft(burst)
            freqs = np.fft.rfftfreq(len(burst), 1.0 / float(sr))
            spec[(freqs < 2200.0) | (freqs > 7500.0)] = 0.0
            hf = np.fft.irfft(spec, n=len(burst))
            hf /= float(np.max(np.abs(hf)) + 1e-12)
            y[i0:iAtk1] += 0.35 * amp * hf
    return y


def _mkGraph(notes: list[NoteEvent], durationSec: float = 2.0, pedals: list[PedalEvent] | None = None) -> CandidateNoteGraph:
    counts: dict[str, int] = {}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=durationSec,
        tempoBpm=120.0,
        notes=notes,
        notesPerInstrument=counts,
        pedals=pedals or [],
    )


def test_cp1a_pass1_merges_sustained_fracture_and_hard_refractory_but_protects_tremolo_and_real_reattack() -> None:
    sr = 44100
    # 1. Sustained D2(38) decaying continuously across 0.20..1.40s -> Transkun fractured at 0.34s (gap=0, no HF transient)
    audio = _synthTone(sr, 2.0, 38, 0.20, 1.40, amp=0.6, nHarm=6, addHammerTransient=False)
    n1 = NoteEvent(instrumentId="piano_lh", midiPitch=38, onsetSec=0.20, offsetSec=0.34, velocity=70, rawVelocity=70)
    n2 = NoteEvent(instrumentId="piano_lh", midiPitch=38, onsetSec=0.34, offsetSec=1.40, velocity=62, rawVelocity=62)
    # 2. Hard refractory echo (<45ms) on C4(60)
    audio += _synthTone(sr, 2.0, 60, 0.80, 1.05, amp=0.5, nHarm=5, addHammerTransient=True)
    c1 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.80, offsetSec=0.83, velocity=85, rawVelocity=85)
    c2 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.83, offsetSec=1.05, velocity=80, rawVelocity=80)
    # 3. Genuine 4-note rapid repeated-note run on E5(76) spaced 75ms apart -> MUST BE 100% PROTECTED!
    trem = [
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=1.10 + 0.075 * k, offsetSec=1.17 + 0.075 * k, velocity=82 - k, rawVelocity=82 - k)
        for k in range(4)
    ]
    for tn in trem:
        audio += _synthTone(sr, 2.0, 76, tn.onsetSec, tn.offsetSec, amp=0.4, nHarm=4, addHammerTransient=False)
    # 4. Genuine 2-note re-attack on G3(55) with strong 2-8 kHz hammer transient (non-overlapping window!) -> MUST BE PROTECTED!
    audio += _synthTone(sr, 2.0, 55, 1.55, 1.67, amp=0.5, nHarm=5, addHammerTransient=True)
    audio += _synthTone(sr, 2.0, 55, 1.675, 1.90, amp=0.5, nHarm=5, addHammerTransient=True)
    g1 = NoteEvent(instrumentId="piano_lh", midiPitch=55, onsetSec=1.55, offsetSec=1.67, velocity=80, rawVelocity=80)
    g2 = NoteEvent(instrumentId="piano_lh", midiPitch=55, onsetSec=1.675, offsetSec=1.90, velocity=78, rawVelocity=78)

    with StateTensor.openRun("cp1a_pass1") as st:
        st.posteriors = [
            NotePosteriorRecord(midiPitch=n.midiPitch, onsetSec=n.onsetSec, offsetSec=n.offsetSec, acousticOffsetSec=n.offsetSec, notatedOffsetSec=n.offsetSec, pOnset=0.9, pActive=0.9, hBound=0.1, s0Nat=4.0, velocityMean=float(n.velocity))
            for n in [n1, n2, c1, c2, *trem, g1, g2]
        ]
        outG, rep = sanitizeAcousticBleedAndEchoes(_mkGraph([n1, n2, c1, c2, *trem, g1, g2]), audio, sr, stateTensor=st)
        assert rep.mergedEchoes == 2
        d2Notes = [n for n in outG.notes if n.midiPitch == 38]
        assert len(d2Notes) == 1 and d2Notes[0].offsetSec >= 1.39
        c4Notes = [n for n in outG.notes if n.midiPitch == 60]
        assert len(c4Notes) == 1 and c4Notes[0].offsetSec >= 1.04
        assert len([n for n in outG.notes if n.midiPitch == 76]) == 4
        assert len([n for n in outG.notes if n.midiPitch == 55]) == 2
        assert len(st.posteriors) == len(outG.notes)


def test_cp1a_pass2_prunes_post_chord_ghost_but_protects_real_harmony_and_melodic_runs() -> None:
    sr = 44100
    # Loud A3(57) + C4(60) + E4(64) chord at t=0.20s; ghost Bb3(58) at t=0.25s is NOT in audio!
    audio = (
        _synthTone(sr, 2.0, 57, 0.20, 0.70, amp=0.5, nHarm=6, addHammerTransient=True)
        + _synthTone(sr, 2.0, 60, 0.20, 0.70, amp=0.5, nHarm=6)
        + _synthTone(sr, 2.0, 64, 0.20, 0.70, amp=0.5, nHarm=6)
    )
    # Real harmonic B3(59) at t=0.90s IS present in audio with strong harmonics AND hammer transient
    audio += (
        _synthTone(sr, 2.0, 57, 0.85, 1.40, amp=0.5, nHarm=6)
        + _synthTone(sr, 2.0, 60, 0.85, 1.40, amp=0.5, nHarm=6)
        + _synthTone(sr, 2.0, 59, 0.90, 0.96, amp=0.45, nHarm=6, addHammerTransient=True)
    )
    # Single-line fast treble run F6(89) -> E6(88) at t=1.50 -> 1.535 (NO chord peer within 14st of F6!)
    audio += _synthTone(sr, 2.0, 89, 1.50, 1.54, amp=0.35, nHarm=3)

    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=0.20, offsetSec=0.70, velocity=92, rawVelocity=92),
        NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.20, offsetSec=0.70, velocity=90, rawVelocity=90),
        NoteEvent(instrumentId="piano_lh", midiPitch=64, onsetSec=0.20, offsetSec=0.70, velocity=88, rawVelocity=88),
        NoteEvent(instrumentId="piano_lh", midiPitch=58, onsetSec=0.25, offsetSec=0.295, velocity=42, rawVelocity=42, confidence=0.65),
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=0.85, offsetSec=1.40, velocity=92, rawVelocity=92),
        NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.85, offsetSec=1.40, velocity=90, rawVelocity=90),
        NoteEvent(instrumentId="piano_lh", midiPitch=59, onsetSec=0.90, offsetSec=0.96, velocity=55, rawVelocity=55, confidence=0.68),
        NoteEvent(instrumentId="piano_rh", midiPitch=89, onsetSec=1.50, offsetSec=1.54, velocity=82, rawVelocity=82),
        NoteEvent(instrumentId="piano_rh", midiPitch=88, onsetSec=1.535, offsetSec=1.568, velocity=48, rawVelocity=48, confidence=0.65),
    ]
    with StateTensor.openRun("cp1a_pass2") as st:
        st.posteriors = [
            NotePosteriorRecord(midiPitch=n.midiPitch, onsetSec=n.onsetSec, offsetSec=n.offsetSec, acousticOffsetSec=n.offsetSec, notatedOffsetSec=n.offsetSec, pOnset=0.9, pActive=0.9, hBound=0.1, s0Nat=0.5 if n.midiPitch in (58, 59, 88) else 5.0, velocityMean=float(n.velocity))
            for n in notes
        ]
        outG, rep = sanitizeAcousticBleedAndEchoes(_mkGraph(notes), audio, sr, stateTensor=st)
        assert rep.prunedPostChordGhosts == 1
        pitches = [n.midiPitch for n in outG.notes]
        assert 58 not in pitches
        assert 59 in pitches
        assert 88 in pitches


def test_cp1a_pass3_prunes_sub_contra_bleed_but_protects_real_sub_contra_cluster_and_mid_bass() -> None:
    sr = 44100
    # 1. E1(28) alone in audio; spurious bleed F1(29) at +6ms has NO disjoint H4..H10 harmonics!
    audio = _synthTone(sr, 2.0, 28, 0.20, 0.70, amp=0.6, nHarm=12)
    # 2. Real deliberate cluster A1(33) + G1(31) where BOTH strings ring out in audio (strong disjoint H4..H10)
    audio += _synthTone(sr, 2.0, 33, 0.80, 1.30, amp=0.5, nHarm=12)
    audio += _synthTone(sr, 2.0, 31, 0.805, 1.20, amp=0.45, nHarm=12)
    # 3. Mid-bass chromatic pair E2(40) + F2(41) (>35) -> NEVER touched by sub-contra bleed pruner!
    audio += _synthTone(sr, 2.0, 40, 1.40, 1.80, amp=0.5, nHarm=8)

    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=28, onsetSec=0.20, offsetSec=0.70, velocity=108, rawVelocity=108),
        NoteEvent(instrumentId="piano_lh", midiPitch=29, onsetSec=0.206, offsetSec=0.245, velocity=92, rawVelocity=92),
        NoteEvent(instrumentId="piano_lh", midiPitch=33, onsetSec=0.80, offsetSec=1.30, velocity=100, rawVelocity=100),
        NoteEvent(instrumentId="piano_lh", midiPitch=31, onsetSec=0.805, offsetSec=0.855, velocity=86, rawVelocity=86),
        NoteEvent(instrumentId="piano_lh", midiPitch=40, onsetSec=1.40, offsetSec=1.80, velocity=90, rawVelocity=90),
        NoteEvent(instrumentId="piano_lh", midiPitch=41, onsetSec=1.404, offsetSec=1.445, velocity=78, rawVelocity=78),
    ]
    outG, rep = sanitizeAcousticBleedAndEchoes(_mkGraph(notes), audio, sr)
    assert rep.prunedSubContraBleeds == 1
    pitches = [n.midiPitch for n in outG.notes]
    assert 29 not in pitches
    assert 31 in pitches
    assert 41 in pitches


def test_echo_sanitizer_presto_190bpm_32nd_reattack_protected() -> None:
    """Presto 190 BPM genuine 32nd-note re-attack must not be killed by fixed refractory window."""
    sr = 22050
    spbPresto = 60.0 / 190.0
    dt32 = spbPresto / 8.0
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    audio = np.zeros_like(t)
    prestoNotes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=72, onsetSec=0.20 + k * dt32,
            offsetSec=0.20 + (k + 0.8) * dt32, velocity=85, rawVelocity=85,
        )
        for k in range(2)
    ]
    for n in prestoNotes:
        m = (t >= n.onsetSec) & (t < n.offsetSec)
        audio[m] += 0.4 * np.sin(2.0 * np.pi * 523.25 * (t[m] - n.onsetSec))
    gPresto = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=190.0,
        beatTimesSec=[k * spbPresto for k in range(7)], notes=prestoNotes,
    )
    outPresto, repPresto = sanitizeAcousticBleedAndEchoes(gPresto, audio, sr)
    assert len(outPresto.notes) == 2 and repPresto.mergedEchoes == 0


def test_yourmt3_sustained_bow_fractures_merge_while_articulated_reattacks_and_unisons_survive() -> None:
    sr = 44100
    t = np.arange(sr * 3, dtype=np.float64) / float(sr)
    audio = np.zeros_like(t)
    # 1. Flat sustained cello B4(71) across 0.20..1.10s fractured into 6 back-to-back 150ms YourMT3 chunks
    mSus = (t >= 0.20) & (t < 1.10)
    audio[mSus] += 0.4 * np.sin(2.0 * np.pi * 493.88 * (t[mSus] - 0.20))
    fracturedCello = [
        NoteEvent(
            instrumentId="cello", midiPitch=71, onsetSec=round(0.20 + k * 0.15, 4),
            offsetSec=round(0.20 + (k + 1) * 0.15, 4), velocity=80, rawVelocity=80, source="neural_orchestra",
        )
        for k in range(6)
    ]
    # 2. Genuine articulated cello repeated strokes on D3(50) with clear dip/re-attack gap (35ms)
    for k in range(3):
        on = 1.40 + k * 0.20
        audio += _synthTone(sr, 3.0, 50, on, on + 0.16, amp=0.5, nHarm=6, addHammerTransient=True)
    articulatedCello = [
        NoteEvent(
            instrumentId="cello", midiPitch=50, onsetSec=round(1.40 + k * 0.20, 4),
            offsetSec=round(1.40 + k * 0.20 + 0.16, 4), velocity=80, rawVelocity=80, source="neural_orchestra",
        )
        for k in range(3)
    ]
    # 3. Orchestral unison: violin_1 + flute play C5(72) within 15ms -> MUST NOT merge across instruments!
    unisonNotes = [
        NoteEvent(instrumentId="violin_1", midiPitch=72, onsetSec=2.20, offsetSec=2.70, velocity=80, source="neural_orchestra"),
        NoteEvent(instrumentId="flute", midiPitch=72, onsetSec=2.215, offsetSec=2.70, velocity=80, source="neural_orchestra"),
    ]
    audio += _synthTone(sr, 3.0, 72, 2.20, 2.70, amp=0.4, nHarm=5)
    gOrch = CandidateNoteGraph(
        presetName="full_orchestra", durationSec=3.0, tempoBpm=100.0,
        notes=[*fracturedCello, *articulatedCello, *unisonNotes],
        notesPerInstrument={"cello": 9, "violin_1": 1, "flute": 1},
    )
    outG, rep = sanitizeAcousticBleedAndEchoes(gOrch, audio, sr)
    b4Notes = [n for n in outG.notes if n.instrumentId == "cello" and n.midiPitch == 71]
    d3Notes = [n for n in outG.notes if n.instrumentId == "cello" and n.midiPitch == 50]
    unisonOut = [n for n in outG.notes if n.midiPitch == 72]
    assert rep.mergedEchoes == 5
    assert len(b4Notes) == 1 and b4Notes[0].offsetSec >= 1.09
    assert len(d3Notes) == 3
    assert {n.instrumentId for n in unisonOut} == {"violin_1", "flute"}


def test_phase3_d5_drum_roll_survives_bleed_sanitizer_while_bounce_glitch_merges() -> None:
    """D5: Unpitched drums preserve 35ms snare rolls (no sustained fracture merge) while merging <28ms bounce glitches."""
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    audio = 0.25 * np.sin(2.0 * np.pi * 200.0 * t)
    rollNotes = [
        # 20ms bounce glitch (< 28ms refractory) -> merges into 1
        NoteEvent(instrumentId="drums", midiPitch=36, onsetSec=0.200, offsetSec=0.220, velocity=90, rawVelocity=90, source="neural_orchestra"),
        NoteEvent(instrumentId="drums", midiPitch=36, onsetSec=0.220, offsetSec=0.260, velocity=82, rawVelocity=82, source="neural_orchestra"),
        # 35ms snare roll (>= 28ms refractory, zero gap, flat audio) -> MUST stay 4 distinct hits!
        *[
            NoteEvent(
                instrumentId="drums", midiPitch=38, onsetSec=round(0.800 + k * 0.035, 4),
                offsetSec=round(0.800 + (k + 1) * 0.035, 4), velocity=88 - k, rawVelocity=88 - k, source="neural_orchestra",
            )
            for k in range(4)
        ],
    ]
    gDrums = CandidateNoteGraph(presetName="solo_drums", durationSec=2.0, tempoBpm=120.0, notes=rollNotes, notesPerInstrument={"drums": 6})
    outG, rep = sanitizeAcousticBleedAndEchoes(gDrums, audio, sr, preset=loadPreset("solo_drums"))
    assert rep.mergedEchoes == 1
    assert len([n for n in outG.notes if n.midiPitch == 36]) == 1
    assert len([n for n in outG.notes if n.midiPitch == 38]) == 4
