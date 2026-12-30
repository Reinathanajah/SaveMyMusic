from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests._audio_helpers import SR, SR_OPUS, synthesizeHarmonicTone

if TYPE_CHECKING:
    from engine.Schema import InstrumentationPreset


def makeDuetPreset() -> InstrumentationPreset:
    """Compact 2-instrument Violin + Cello preset derived from SSOT chamber_strings.json."""
    from engine.Config import loadPreset
    from engine.Schema import InstrumentationPreset

    chamber = loadPreset("chamber_strings")
    duetInsts = [inst.model_copy() for inst in chamber.instruments if inst.id in ("violin", "cello")]
    return InstrumentationPreset(
        name="duet_violin_cello",
        description="Two-instrument chamber strings duet (Violin + Cello) derived from chamber_strings SSOT.",
        instruments=duetInsts,
    )


@pytest.fixture(scope="session")
def musescore_bin() -> Path:
    from engine.Config import resolveMusescorePath

    return resolveMusescorePath()


@pytest.fixture(scope="session")
def ffmpeg_bin() -> Path:
    from engine.Config import resolveFfmpegPath

    return resolveFfmpegPath()


@pytest.fixture(scope="session")
def duet_preset() -> InstrumentationPreset:
    return makeDuetPreset()


__all__ = [
    "SR",
    "SR_OPUS",
    "makeDuetPreset",
    "synthesizeHarmonicTone",
]
