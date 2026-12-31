"""Unit tests for `engine.export.HarmonicPitchSpeller.midiToStepAlterOctave`."""
from __future__ import annotations

import pytest

from engine.export.HarmonicPitchSpeller import (
    midiToStepAlterOctave,
    reconcileSpellingFifths,
    spellPitchSequenceViterbi,
)


def test_extreme_major_minor_octave_carry() -> None:
    """Major 6-7#/-b (E#, B#3, Cb4, Fb) & sharp minor leading tones with exact octave carry."""
    cases = [
        ((65, 6, "major", 0), ("E", 1, 4)),
        ((60, 7, "major", 0), ("B", 1, 3)),
        ((59, -6, "major", 0), ("C", -1, 4)),
        ((64, -7, "major", 0), ("F", -1, 4)),
        ((48, 7, "major", 0), ("B", 1, 2)),
        ((71, -6, "major", 0), ("C", -1, 5)),
        ((65, 3, "minor", 0), ("E", 1, 4)),
        ((60, 4, "minor", 0), ("B", 1, 3)),
        ((67, 5, "minor", 0), ("F", 2, 4)),
        ((62, 6, "minor", 0), ("C", 2, 4)),
        ((69, 7, "minor", 0), ("G", 2, 4)),
        ((65, 3, "minor", -1), ("E", 1, 4)),
        ((60, 4, "minor", -1), ("B", 1, 3)),
    ]
    for args, expected in cases:
        assert midiToStepAlterOctave(*args) == expected


def test_contextual_voice_leading_spelling() -> None:
    """Contextual voice-leading and local modulation spelling."""
    cases = [
        ((63, 0, "minor", -1), ("E", -1)),
        ((63, 0, "minor", 1), ("D", 1)),
        ((70, 0, "minor", -1), ("B", -1)),
        ((70, 0, "minor", 1), ("A", 1)),
        ((68, 0, "minor", -1), ("G", 1)),
        ((61, -1, "minor", -1), ("C", 1)),
        ((70, 1, "minor", 0), ("B", -1)),
        ((66, 2, "major", -1), ("F", 1)),
        ((66, -2, "minor", 0), ("F", 1)),
        ((63, -3, "major", 0), ("E", -1)),
    ]
    for args, expected in cases:
        assert midiToStepAlterOctave(*args)[:2] == expected


def test_validation_and_melodic_dir_guards() -> None:
    """Fail loud on OOB midi, OOB keyFifths, invalid keyMode, and invalid melodicDir."""
    for badMidi in (-1, 128, 999):
        with pytest.raises(ValueError, match="midi"):
            midiToStepAlterOctave(badMidi)
    for badFifths in (-8, 8, 12, -12):
        with pytest.raises(ValueError, match="keyFifths"):
            midiToStepAlterOctave(60, keyFifths=badFifths)
    with pytest.raises(ValueError, match="keyMode"):
        midiToStepAlterOctave(60, keyFifths=0, keyMode="dorian")
    for badDir in (float("nan"), float("inf"), float("-inf"), True, False, "up", 1.5):
        with pytest.raises(ValueError, match="melodicDir"):
            midiToStepAlterOctave(61, keyFifths=0, keyMode="major", melodicDir=badDir)  # type: ignore[arg-type]


def test_viterbi_spelling_and_reconcile_fifths() -> None:
    """Viterbi pitch speller keeps ascending/descending voice-leading smooth and reconciles distant local keys."""
    asc = spellPitchSequenceViterbi([(60,), (61,), (62,)], keyFifths=0, keyMode="major")
    assert asc[1][0][:2] == ("C", 1)
    desc = spellPitchSequenceViterbi([(64,), (63,), (62,)], keyFifths=0, keyMode="major")
    assert desc[1][0][:2] == ("E", -1)

    assert reconcileSpellingFifths(localFifths=4, printedFifths=0) == 4
    assert reconcileSpellingFifths(localFifths=6, printedFifths=-6) == -6
    assert reconcileSpellingFifths(localFifths=-7, printedFifths=5) == 5
