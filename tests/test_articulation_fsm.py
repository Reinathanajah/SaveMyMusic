from __future__ import annotations

from engine.Config import SynthesisConfig
from engine.Schema import NoteEvent
from engine.synthesis.ArticulationFSM import applyArticulationFsm, extractLegatoSlurGroups


def test_lookahead_staccato_legato_tenuto_accent_appoggiatura() -> None:
    """
    Verify 1-step look-ahead articulation FSM rules:
      - note 0: 50 ms stepwise anticipation into note 1 -> appoggiatura
      - note 1: D=0.18s, IOI=0.50s (ratio=0.36 <= 0.50) -> staccato
      - note 2: D=0.49s, IOI=0.50s (ratio=0.98 ~ 1.0) -> legato
      - note 3: D=0.48s, IOI=0.50s (ratio=0.96 ~ 1.0) -> legato
      - note 4: D=0.38s, IOI=0.50s (ratio=0.76) -> tenuto
      - note 5: D=0.30s, IOI=0.50s (ratio=0.60), vel=116 -> accent
      - note 6: phrase-ending sustained note (vel=80) -> none
    """
    notes = [
        NoteEvent(instrumentId="violin", midiPitch=73, onsetSec=0.00, offsetSec=0.05, velocity=78),
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.06, offsetSec=0.24, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.56, offsetSec=1.05, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=1.06, offsetSec=1.54, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=77, onsetSec=1.56, offsetSec=1.94, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=2.06, offsetSec=2.36, velocity=116),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=2.56, offsetSec=3.10, velocity=80),
    ]
    out = applyArticulationFsm(notes, tempoBpm=120.0, synthCfg=SynthesisConfig())
    arts = [n.articulation for n in out]
    assert arts == [
        "appoggiatura",
        "staccato",
        "legato",
        "legato",
        "tenuto",
        "accent",
        "none",
    ]

    slurs = extractLegatoSlurGroups(out)
    assert ("violin", 1) in slurs
    # Legato notes at indices 2 & 3 resolve onto index 4
    assert slurs[("violin", 1)] == [(2, 4)]


def test_articulation_fsm_voice1_voice2_simultaneous_split() -> None:
    """
    Simultaneous double-stop notes on Violin must split into Voice 1 (upper) & Voice 2 (lower)
    BEFORE computing IOI so upper staccato notes are not corrupted by a sustained lower pedal.
    """
    notes = [
        # Sustained lower pedal (Voice 2)
        NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.0, offsetSec=1.5, velocity=75),
        # Upper staccato notes (Voice 1): D=0.15s, IOI=0.50s -> ratio=0.30 -> staccato
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=0.15, velocity=82),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.5, offsetSec=0.65, velocity=82),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=1.0, offsetSec=1.45, velocity=82),
    ]
    out = applyArticulationFsm(notes, tempoBpm=120.0)
    byPitch = {n.midiPitch: n for n in out}

    assert byPitch[60].voice == 2
    assert byPitch[72].voice == 1 and byPitch[72].articulation == "staccato"
    assert byPitch[74].voice == 1 and byPitch[74].articulation == "staccato"
    assert byPitch[76].voice == 1
