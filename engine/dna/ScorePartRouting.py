from __future__ import annotations

from engine.Schema import InstrumentationPreset, InstrumentSpec

_PART_NAME_KEYWORDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("contrabass", "double bass", "kontrabass", "string bass"), "contrabass"),
    (("violoncello", "cello"), "cello"),
    (("viola", "bratsche"), "viola"),
    (("violin", "violino", "geige"), "violin"),
    (("piccolo", "flute", "flauto", "flöte", "flote"), "flute"),
    (("oboe", "english horn", "cor anglais"), "oboe"),
    (("clarinet", "klarinette"), "clarinet"),
    (("bassoon", "fagott", "fagotto"), "bassoon"),
    (("french horn", "waldhorn", "corno", "horn"), "horn"),
    (("trumpet", "tromba", "trompete"), "trumpet"),
    (("trombone", "posaune"), "trombone"),
    (("tuba",), "tuba"),
    (("timpani", "pauken", "kettledrum"), "timpani"),
    (("harp", "harfe", "arpa"), "harp"),
)

_KEYBOARD_PART_KW: tuple[str, ...] = (
    "piano", "klavier", "cembalo", "harpsichord", "organ", "clavichord", "forte", "keyboard",
)

_NON_KEYBOARD_PART_KW: tuple[str, ...] = (
    "violin", "violino", "geige", "viola", "bratsche", "cello", "violoncello",
    "contrabass", "double bass", "kontrabass", "flute", "flauto", "piccolo",
    "oboe", "clarinet", "bassoon", "fagott", "horn", "corno", "trumpet",
    "trombone", "tuba", "timpani", "harp", "sax", "voice", "vocal", "soprano",
    "alto", "tenor", "baritone", "singstimme", "gesang", "choir", "chorus",
)


def _isNonKeyboardPart(midiProgram: int | None, partName: str) -> bool:
    """H-05: Reject non-keyboard strings/vocal/wind/brass parts from contaminating solo_piano DNA."""
    if midiProgram is not None and not (1 <= midiProgram <= 24):
        return True
    pname = partName.strip().lower()
    if not pname or any(k in pname for k in _KEYBOARD_PART_KW):
        return False
    return any(k in pname for k in _NON_KEYBOARD_PART_KW)


def _routePianoStaff(
    instIds: dict[str, InstrumentSpec],
    avgPitch: float,
    staffNum: int | None,
    partName: str,
    midiProgram: int | None = None,
) -> InstrumentSpec | None:
    if _isNonKeyboardPart(midiProgram, partName):
        return None
    pname = partName.lower()
    if any(k in pname for k in ("left", "l.h.", "lh")) or staffNum == 2:
        return instIds["piano_lh"]
    if any(k in pname for k in ("right", "r.h.", "rh")) or staffNum == 1:
        return instIds["piano_rh"]
    return instIds["piano_rh"] if avgPitch >= 60.0 else instIds["piano_lh"]


def _gmProgramFamily(midiProgram: int | None) -> str | None:
    if midiProgram is None:
        return None
    if 1 <= midiProgram <= 8:
        return "keyboard"
    if midiProgram in (41, 42, 43, 44, 45, 46, 49, 50):
        return "strings"
    if midiProgram == 48:
        return "percussion"
    if 57 <= midiProgram <= 64:
        return "brass"
    if 65 <= midiProgram <= 80:
        return "woodwinds"
    return None


def _matchPresetByPartName(partName: str, preset: InstrumentationPreset) -> InstrumentSpec | None:
    pname = partName.strip().lower()
    if not pname:
        return None
    for keywords, canonical in _PART_NAME_KEYWORDS:
        if any(kw in pname for kw in keywords):
            for inst in preset.instruments:
                if canonical in inst.id.lower() or canonical in inst.name.lower():
                    return inst
    return None


def _nearestByMidpoint(cands: list[InstrumentSpec], avgPitch: float) -> InstrumentSpec:
    return min(cands, key=lambda i: abs(avgPitch - 0.5 * (i.midiMin + i.midiMax)))


def _fallbackStringsTranscription(avgPitch: float, preset: InstrumentationPreset) -> InstrumentSpec | None:
    # shortcut: v1 chamber_strings test compat on piano external_corpus, remove when chamber_strings tests use native StringQuartets
    if not preset.instruments or any(i.family != "strings" for i in preset.instruments):
        return None
    inRange = [i for i in preset.instruments if i.midiMin <= avgPitch <= i.midiMax]
    return _nearestByMidpoint(inRange if inRange else preset.instruments, avgPitch)


def _mapInstrumentForExternal(
    midiProgram: int | None,
    avgPitch: float,
    preset: InstrumentationPreset,
    staffNum: int | None = None,
    partName: str = "",
    *,
    allowStringsTranscription: bool = False,
) -> InstrumentSpec | None:
    """Strict external part-to-preset mapper (B8 + H-05: zero cross-family or non-keyboard contamination)."""
    instIds = {i.id: i for i in preset.instruments}
    if "piano_rh" in instIds and "piano_lh" in instIds:
        return _routePianoStaff(instIds, avgPitch, staffNum, partName, midiProgram=midiProgram)
    if midiProgram is not None:
        exact = next((i for i in preset.instruments if i.midiProgram == midiProgram), None)
        if exact is not None:
            return exact
    byName = _matchPresetByPartName(partName, preset)
    if byName is not None:
        return byName
    gmFam = _gmProgramFamily(midiProgram)
    sameFam = [i for i in preset.instruments if i.family == gmFam] if gmFam is not None else []
    if sameFam:
        return _nearestByMidpoint(sameFam, avgPitch)
    return _fallbackStringsTranscription(avgPitch, preset) if allowStringsTranscription else None
