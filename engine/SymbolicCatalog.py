"""Layer-0 ABRSM Grade 1-5+ Pure Data Catalog & Continuous 42-Word Acoustic Classifier (zero engine.* imports)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

SymbolTrack = Literal["tempo_heading", "tempo_transition", "character", "technique_dynamic"]
BAR_FEAT_DIM: int = 6


@dataclass(frozen=True)
class AbrsmSymbolEntry:
    symbol: str
    category: str
    track: SymbolTrack
    archetypeId: str
    eraAffinity: str
    ms4NativePlayback: bool
    spanPriorKind: str


def _buildCatalog() -> tuple[AbrsmSymbolEntry, ...]:
    tempoHeadings = (
        ("Larghissimo", "tempo_very_slow", "arch_bpm_0", "any"), ("Grave", "tempo_very_slow", "arch_bpm_1", "any"),
        ("Largo", "tempo_slow", "arch_bpm_2", "any"), ("Larghetto", "tempo_slow", "arch_bpm_3", "any"),
        ("Lento", "tempo_slow", "arch_bpm_4", "any"), ("Adagio", "tempo_slow", "arch_bpm_5", "any"),
        ("Adagietto", "tempo_walking", "arch_bpm_6", "any"), ("Andante", "tempo_walking", "arch_bpm_6", "any"),
        ("Andantino", "tempo_walking", "arch_bpm_6", "any"), ("Moderato", "tempo_moderate", "arch_bpm_7", "any"),
        ("Allegretto", "tempo_moderate", "arch_bpm_8", "any"), ("Allegro moderato", "tempo_fast", "arch_bpm_9", "any"),
        ("Allegro", "tempo_fast", "arch_bpm_9", "any"), ("Allegro assai", "tempo_fast", "arch_bpm_9", "any"),
        ("Allegro con brio", "tempo_fast", "arch_bpm_9", "romantic"), ("Allegro vivace", "tempo_very_fast", "arch_bpm_10", "any"),
        ("Vivace", "tempo_very_fast", "arch_bpm_10", "any"), ("Vivo", "tempo_very_fast", "arch_bpm_10", "any"),
        ("Presto", "tempo_very_fast", "arch_bpm_11", "any"), ("Prestissimo", "tempo_very_fast", "arch_bpm_12", "any"),
        ("ma non troppo", "tempo_qualifier", "arch_qual", "any"), ("molto", "tempo_qualifier", "arch_qual", "any"),
        ("assai", "tempo_qualifier", "arch_qual", "any"), ("poco", "tempo_qualifier", "arch_qual", "any"),
    )
    tempoTransitions = (
        ("rit.", "tempo_decel", "arch_rit", "any"), ("ritardando", "tempo_decel", "arch_rit", "any"),
        ("rall.", "tempo_decel", "arch_rit", "any"), ("rallentando", "tempo_decel", "arch_rit", "any"),
        ("allargando", "tempo_decel_loud", "arch_allarg", "any"), ("slargando", "tempo_decel_loud", "arch_allarg", "any"),
        ("calando", "tempo_decel_soft", "arch_morendo", "any"), ("morendo", "tempo_decel_soft", "arch_morendo", "any"),
        ("smorzando", "tempo_decel_soft", "arch_morendo", "any"), ("accel.", "tempo_accel", "arch_accel", "any"),
        ("accelerando", "tempo_accel", "arch_accel", "any"), ("stringendo", "tempo_accel_loud", "arch_stringendo", "any"),
        ("affrettando", "tempo_accel_loud", "arch_stringendo", "any"), ("rubato", "tempo_flex", "arch_rubato", "romantic"),
        ("a tempo", "tempo_resume", "arch_atempo", "any"), ("Tempo I", "tempo_resume", "arch_atempo", "any"),
    )
    characters = (
        ("mesto", "char_sorrow", "arch_sorrowful_grave", "romantic", "soft_minor_lyric"),
        ("dolente", "char_sorrow", "arch_sorrowful_grave", "classical", "soft_minor_lyric"),
        ("lagrimoso", "char_sorrow", "arch_sorrowful_grave", "any", "soft_minor_lyric"),
        ("flebilmente", "char_sorrow", "arch_sorrowful_grave", "modern", "soft_minor_lyric"),
        ("cantabile", "char_lyric", "arch_serene_lyric", "romantic", "legato_singing"),
        ("dolce", "char_lyric", "arch_serene_lyric", "any", "legato_singing"),
        ("tranquillo", "char_lyric", "arch_serene_lyric", "modern", "legato_singing"),
        ("soave", "char_lyric", "arch_serene_lyric", "any", "legato_singing"),
        ("teneramente", "char_lyric", "arch_serene_lyric", "romantic", "legato_singing"),
        ("delicato", "char_lyric", "arch_serene_lyric", "classical", "legato_singing"),
        ("calmato", "char_lyric", "arch_serene_lyric", "any", "legato_singing"),
        ("espressivo", "char_warm", "arch_expressive_warm", "any", "expressive_rubato"),
        ("lusingando", "char_warm", "arch_expressive_warm", "romantic", "expressive_rubato"),
        ("sostenuto", "char_warm", "arch_expressive_warm", "any", "expressive_rubato"),
        ("sonore", "char_warm", "arch_expressive_warm", "romantic", "expressive_rubato"),
        ("con moto", "char_warm", "arch_expressive_warm", "classical", "expressive_rubato"),
        ("grazioso", "char_light", "arch_light_playful", "classical", "crisp_articulation"),
        ("leggiero", "char_light", "arch_light_playful", "romantic", "crisp_articulation"),
        ("scherzando", "char_light", "arch_light_playful", "any", "crisp_articulation"),
        ("giocoso", "char_light", "arch_light_playful", "any", "crisp_articulation"),
        ("brillante", "char_light", "arch_light_playful", "romantic", "crisp_articulation"),
        ("con fuoco", "char_fiery", "arch_fiery_passionate", "romantic", "high_energy_drive"),
        ("appassionato", "char_fiery", "arch_fiery_passionate", "any", "high_energy_drive"),
        ("agitato", "char_fiery", "arch_fiery_passionate", "classical", "high_energy_drive"),
        ("animato", "char_fiery", "arch_fiery_passionate", "any", "high_energy_drive"),
        ("con brio", "char_fiery", "arch_fiery_passionate", "classical", "high_energy_drive"),
        ("con spirito", "char_fiery", "arch_fiery_passionate", "any", "high_energy_drive"),
        ("tempestoso", "char_fiery", "arch_fiery_passionate", "romantic", "high_energy_drive"),
        ("feroce", "char_fiery", "arch_fiery_passionate", "modern", "high_energy_drive"),
        ("maestoso", "char_heroic", "arch_heroic_weighty", "any", "weighty_marcato"),
        ("pesante", "char_heroic", "arch_heroic_weighty", "romantic", "weighty_marcato"),
        ("marcato", "char_heroic", "arch_heroic_weighty", "any", "weighty_marcato"),
        ("marcatissimo", "char_heroic", "arch_heroic_weighty", "romantic", "weighty_marcato"),
        ("risoluto", "char_heroic", "arch_heroic_weighty", "classical", "weighty_marcato"),
        ("con forza", "char_heroic", "arch_heroic_weighty", "any", "weighty_marcato"),
        ("vigoroso", "char_heroic", "arch_heroic_weighty", "any", "weighty_marcato"),
        ("energico", "char_heroic", "arch_heroic_weighty", "modern", "weighty_marcato"),
        ("sotto voce", "char_hushed", "arch_hushed_mysterious", "any", "hushed_ceiling"),
        ("mezza voce", "char_hushed", "arch_hushed_mysterious", "romantic", "hushed_ceiling"),
        ("misterioso", "char_hushed", "arch_hushed_mysterious", "modern", "hushed_ceiling"),
        ("semplice", "char_baroque", "arch_baroque_clear", "baroque", "terraced_clarity"),
        ("molto colorato", "char_color", "arch_impressionist_color", "modern", "coloristic_pedal"),
    )
    techDyns = (
        ("ppp", "dynamic", True), ("pp", "dynamic", True), ("p", "dynamic", True), ("mp", "dynamic", True),
        ("mf", "dynamic", True), ("f", "dynamic", True), ("ff", "dynamic", True), ("fff", "dynamic", True),
        ("fp", "transient_dyn", True), ("sf", "transient_dyn", True), ("sfz", "transient_dyn", True),
        ("sffz", "transient_dyn", True), ("fz", "transient_dyn", True), ("rfz", "transient_dyn", True),
        ("sfp", "transient_dyn", True), ("subito p", "dynamic_mod", True), ("subito f", "dynamic_mod", True),
        ("cresc.", "dynamic_ramp", True), ("dim.", "dynamic_ramp", True),
        ("perdendosi", "dynamic_ramp", True), ("mancando", "dynamic_ramp", True),
        ("una corda", "pedal_tech", True), ("tre corde", "pedal_tech", True),
        ("con pedale", "pedal_tech", True), ("senza pedale", "pedal_tech", True),
        ("legato", "articulation", True), ("legatissimo", "articulation", True),
        ("staccato", "articulation", True), ("staccatissimo", "articulation", True),
        ("martellato", "articulation", False), ("non legato", "articulation", False),
        ("portato", "articulation", False), ("sim.", "modifier", False),
        ("loco", "octave_tech", True), ("arpeggio", "ornament", True),
        ("pizz.", "string_tech", True), ("arco", "string_tech", True),
        ("con sordino", "mute_tech", True), ("senza sordino", "mute_tech", True),
    )
    entries: list[AbrsmSymbolEntry] = []
    entries.extend(AbrsmSymbolEntry(s, cat, "tempo_heading", aid, era, True, "tempo_anchor") for s, cat, aid, era in tempoHeadings)
    entries.extend(AbrsmSymbolEntry(s, cat, "tempo_transition", aid, era, True, "tempo_slope") for s, cat, aid, era in tempoTransitions)
    entries.extend(AbrsmSymbolEntry(s, cat, "character", aid, era, False, sp) for s, cat, aid, era, sp in characters)
    entries.extend(AbrsmSymbolEntry(s, cat, "technique_dynamic", f"arch_{cat}", "any", ms4, cat) for s, cat, ms4 in techDyns)
    return tuple(entries)


ABRSM_SYMBOL_CATALOG: tuple[AbrsmSymbolEntry, ...] = _buildCatalog()

_TEMPO_BINS: tuple[tuple[float, str], ...] = (
    (40.0, "Larghissimo"), (46.0, "Grave"), (52.0, "Largo"), (62.0, "Lento"),
    (72.0, "Adagio"), (86.0, "Andante"), (102.0, "Moderato"), (114.0, "Allegretto"),
    (144.0, "Allegro"), (166.0, "Vivace"), (192.0, "Presto"),
)

CHARACTER_ARCHETYPES: tuple[str, ...] = (
    "arch_sorrowful_grave",
    "arch_serene_lyric",
    "arch_expressive_warm",
    "arch_light_playful",
    "arch_fiery_passionate",
    "arch_heroic_weighty",
    "arch_hushed_mysterious",
    "arch_baroque_clear",
    "arch_impressionist_color",
)

ARCHETYPE_PROTOTYPES: np.ndarray = np.array(
    [
        [-0.65, -4.90, 1.05, 0.30, 0.10, 1.25],
        [-0.22, -4.65, 2.00, 0.45, 0.25, 1.50],
        [0.02, -3.70, 2.35, 0.25, 0.15, 2.00],
        [0.32, -4.55, 2.65, -0.35, 0.40, 1.50],
        [0.52, -2.45, 3.35, -0.05, 0.25, 1.85],
        [0.05, -2.20, 2.00, -0.15, -0.25, 3.80],
        [0.08, -5.75, 2.40, 0.10, -0.15, 1.80],
        [0.00, -4.10, 2.25, 0.00, 0.05, 1.80],
        [-0.10, -4.90, 2.55, 0.25, 0.35, 2.55],
    ],
    dtype=np.float64,
)

_ARCH_INDEX: dict[str, int] = {a: i for i, a in enumerate(CHARACTER_ARCHETYPES)}

_CHAR_SUB_OFFSETS: dict[str, tuple[float, float, float, float, float, float]] = {
    "mesto": (0.00, -0.35, 0.00, 0.00, 0.00, 0.00),
    "dolente": (0.15, 0.35, 0.25, 0.15, 0.20, 0.20),
    "lagrimoso": (-0.25, -0.45, -0.25, 0.45, -0.35, 0.50),
    "flebilmente": (-0.10, -0.25, -0.15, -0.25, 0.55, -0.35),
    "cantabile": (0.00, 0.40, 0.05, 0.20, 0.05, 0.15),
    "dolce": (0.02, -0.25, -0.20, 0.50, 0.45, -0.35),
    "tranquillo": (-0.28, -0.55, -0.38, 0.15, -0.10, 0.35),
    "soave": (0.12, -0.05, 0.30, 0.35, -0.40, 0.25),
    "teneramente": (-0.20, 0.15, 0.38, -0.15, 0.25, -0.30),
    "delicato": (-0.15, -0.45, -0.10, 0.25, 0.55, -0.35),
    "calmato": (-0.24, 0.30, -0.42, -0.20, -0.38, 0.60),
    "espressivo": (0.00, 0.00, 0.00, 0.15, 0.10, 0.00),
    "lusingando": (0.10, -0.40, 0.30, 0.30, 0.35, -0.35),
    "sostenuto": (-0.22, 0.15, -0.35, 0.35, -0.25, 0.55),
    "sonore": (-0.10, 0.65, -0.10, 0.05, -0.45, 0.70),
    "con moto": (0.28, 0.10, 0.30, -0.20, 0.15, -0.20),
    "grazioso": (-0.10, 0.20, -0.25, 0.15, 0.25, 0.10),
    "leggiero": (0.05, -0.50, 0.20, -0.20, 0.40, -0.35),
    "scherzando": (0.22, 0.10, 0.25, -0.45, -0.20, 0.25),
    "giocoso": (-0.08, 0.45, -0.10, -0.25, -0.35, 0.55),
    "brillante": (0.30, 0.55, 0.50, -0.15, 0.50, -0.10),
    "con fuoco": (0.00, -0.35, 0.00, 0.00, 0.00, 0.00),
    "appassionato": (-0.20, 0.15, -0.30, 0.45, -0.10, 0.45),
    "agitato": (0.15, -0.25, 0.25, -0.35, 0.15, -0.25),
    "animato": (-0.18, -0.75, -0.45, -0.15, 0.35, -0.35),
    "con brio": (0.18, 0.25, -0.20, -0.25, 0.45, 0.35),
    "con spirito": (0.05, -0.35, 0.30, -0.40, -0.35, 0.25),
    "tempestoso": (0.12, 0.45, 0.25, 0.20, -0.50, 0.85),
    "feroce": (0.30, 0.75, 0.35, -0.50, -0.30, 0.60),
    "maestoso": (-0.18, 0.15, -0.25, 0.25, -0.20, 0.45),
    "pesante": (-0.25, 0.40, -0.30, -0.10, -0.55, 0.85),
    "marcato": (0.05, 0.00, 0.05, -0.35, 0.05, -0.20),
    "marcatissimo": (0.12, 0.65, 0.15, -0.60, -0.30, 0.50),
    "risoluto": (0.15, 0.10, -0.15, -0.20, 0.35, -0.35),
    "con forza": (-0.05, 0.70, 0.25, 0.15, 0.25, 0.30),
    "vigoroso": (0.28, 0.25, 0.40, -0.20, -0.10, -0.25),
    "energico": (0.25, -0.30, 0.35, -0.35, 0.40, -0.55),
    "sotto voce": (0.00, -0.35, 0.00, 0.15, 0.20, -0.25),
    "mezza voce": (-0.10, 0.45, -0.20, 0.30, -0.10, 0.20),
    "misterioso": (0.15, -0.20, 0.25, -0.25, -0.45, 0.45),
    "semplice": (0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
    "molto colorato": (0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
}

FEAT_WEIGHTS: np.ndarray = np.array([2.2, 1.15, 1.45, 1.1, 0.45, 0.45], dtype=np.float64)

_STYLE_TO_ERA: dict[str, str] = {
    "bach": "baroque", "baroque": "baroque",
    "mozart": "classical", "classical": "classical",
    "chopin": "romantic", "liszt": "romantic", "mahler": "romantic",
    "romantic_lyric": "romantic", "romantic_virtuoso": "romantic", "late_romantic": "romantic",
    "romantic": "romantic",
    "extended_modern": "modern", "modern_extended": "modern", "modern": "modern",
}

_STYLE_DEFAULT_ARCHETYPE: dict[str, str] = {
    "bach": "arch_baroque_clear",
    "mozart": "arch_light_playful",
    "chopin": "arch_serene_lyric",
    "liszt": "arch_fiery_passionate",
    "mahler": "arch_expressive_warm",
    "extended_modern": "arch_impressionist_color",
}


def classifyTempoHeading(bpm: float) -> str:
    """Monotonic 1D log2-ordered ABRSM Grade 1-5 tempo heading lookup."""
    val = float(bpm)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"bpm must be finite and > 0, got {bpm!r}")
    for hiBpm, label in _TEMPO_BINS:
        if val < hiBpm:
            return label
    return "Prestissimo"


def resolveEra(styleOrEra: str) -> str:
    return _STYLE_TO_ERA.get(str(styleOrEra).strip().lower(), "any")


def _pickClosestCharacterEntry(
    cands: list[AbrsmSymbolEntry], archetypeId: str, era: str, featVec: np.ndarray, meanDynRank: float | None,
) -> AbrsmSymbolEntry:
    base = ARCHETYPE_PROTOTYPES[_ARCH_INDEX[archetypeId]]
    z = np.asarray(featVec, dtype=np.float64)
    bestEntry, bestScore = cands[0], float("inf")
    for e in cands:
        proto = base + np.asarray(_CHAR_SUB_OFFSETS.get(e.symbol, (0.0,) * BAR_FEAT_DIM), dtype=np.float64)
        diff = z - proto
        eraBonus = -0.48 if e.eraAffinity == era else (0.45 if e.eraAffinity != "any" else 0.0)
        dynPen = 4.0 if (meanDynRank is not None and meanDynRank <= 3.2 and e.symbol == "brillante") else 0.0
        score = float(np.dot(FEAT_WEIGHTS, diff * diff)) + eraBonus + dynPen
        if score < bestScore:
            bestScore, bestEntry = score, e
    return bestEntry


def selectSymbolForArchetype(
    archetypeId: str,
    era: str,
    featVec: np.ndarray | None = None,
    meanDynRank: float | None = None,
) -> AbrsmSymbolEntry:
    cands = [e for e in ABRSM_SYMBOL_CATALOG if e.track == "character" and e.archetypeId == archetypeId]
    if featVec is not None and len(cands) > 1:
        return _pickClosestCharacterEntry(cands, archetypeId, era, featVec, meanDynRank)
    for e in cands:
        if e.eraAffinity == era:
            return e
    for e in cands:
        if e.eraAffinity == "any":
            return e
    return cands[0]


def defaultEraExpression(styleLabel: str) -> str:
    """Single source of truth for corpus exemplar hint default character word."""
    key = str(styleLabel).strip().lower()
    arch = _STYLE_DEFAULT_ARCHETYPE.get(key, "arch_expressive_warm")
    return selectSymbolForArchetype(arch, resolveEra(key)).symbol


def _dynamicRankArchetypePenalty(arch: str, meanDynRank: float | None) -> float:
    if meanDynRank is None:
        return 0.0
    if meanDynRank <= 3.2 and arch in ("arch_fiery_passionate", "arch_heroic_weighty"):
        return 18.0
    if meanDynRank >= 5.5 and arch in ("arch_hushed_mysterious", "arch_sorrowful_grave", "arch_serene_lyric"):
        return 18.0
    return 0.0


def archetypeEraBias(
    archIdx: int, era: str, modeMinorFrac: float, meanNps: float, meanDynRank: float | None = None,
) -> float:
    arch = CHARACTER_ARCHETYPES[archIdx]
    bias = 0.0
    if arch == "arch_sorrowful_grave":
        bias += -1.35 if modeMinorFrac >= 0.50 else 1.40
    elif arch == "arch_baroque_clear":
        bias += -1.20 if (era == "baroque" and meanNps < 6.0) else 1.35
    elif arch == "arch_impressionist_color":
        bias += -0.90 if era == "modern" else 3.50
    elif arch == "arch_light_playful" and era == "classical":
        bias -= 0.70
    elif arch == "arch_serene_lyric" and era == "romantic":
        bias -= 0.30
    return bias + _dynamicRankArchetypePenalty(arch, meanDynRank)


def classifyBarCharacterSymbol(
    tempoBpm: float,
    lDynDb: float,
    perStaffNps: float,
    legMinusStac: float,
    meanPitch: float,
    polyDensity: float,
    keyMode: str = "major",
    styleOrEra: str = "romantic",
) -> str:
    """Pure 6D continuous acoustic prototype classification across all 42 ABRSM character symbols."""
    era = resolveEra(styleOrEra)
    z = np.array(
        [
            math.log2(max(20.0, float(tempoBpm)) / 90.0),
            float(lDynDb) / 6.0,
            math.log2(1.0 + max(0.0, float(perStaffNps))),
            float(legMinusStac),
            (float(meanPitch) - 60.0) / 24.0,
            float(polyDensity),
        ],
        dtype=np.float64,
    )
    minorFrac = 1.0 if str(keyMode).strip().lower() == "minor" else 0.0
    bestIdx, bestCost = 0, float("inf")
    for k in range(len(CHARACTER_ARCHETYPES)):
        diff = z - ARCHETYPE_PROTOTYPES[k]
        c = float(np.dot(FEAT_WEIGHTS, diff * diff)) + archetypeEraBias(k, era, minorFrac, perStaffNps)
        if c < bestCost:
            bestCost, bestIdx = c, k
    return selectSymbolForArchetype(CHARACTER_ARCHETYPES[bestIdx], era, featVec=z).symbol
