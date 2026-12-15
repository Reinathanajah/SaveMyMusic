from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field

from engine.Schema import CamelModel, InstrumentSpec, InstrumentationPreset

if TYPE_CHECKING:
    from engine.Config import EngineConfig

_DYN_LEVELS: tuple[str, ...] = ("pp", "p", "mp", "mf", "f", "ff")
_MUSESOUNDS_DYN_ORDER: tuple[str, ...] = ("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff")

# Empirically measured MuseScore 4.7.8 + MuseSounds Core single-note RMS transfer table (dBFS).
# Piano table measured directly via 24-bar batched MuseScore4.exe probe (Sprint 2).
MUSESOUNDS_1NOTE_DBFS: dict[str, dict[str, float]] = {
    "hammered_plucked_poly": {
        "ppp": -60.35, "pp": -55.19, "p": -49.64, "mp": -43.30,
        "mf": -37.09, "f": -33.67, "ff": -31.99, "fff": -31.45,
    },
    "bowed_strings": {
        "ppp": -56.0, "pp": -50.0, "p": -44.5, "mp": -39.0,
        "mf": -34.0, "f": -29.8, "ff": -26.8, "fff": -24.8,
    },
    "woodwinds": {
        "ppp": -54.0, "pp": -48.5, "p": -43.0, "mp": -38.0,
        "mf": -33.5, "f": -29.5, "ff": -26.5, "fff": -24.5,
    },
    "brass": {
        "ppp": -58.0, "pp": -51.5, "p": -45.0, "mp": -39.0,
        "mf": -33.5, "f": -28.5, "ff": -25.0, "fff": -23.0,
    },
    "unpitched_percussion": {
        "ppp": -58.0, "pp": -52.0, "p": -46.0, "mp": -40.0,
        "mf": -34.5, "f": -30.0, "ff": -26.5, "fff": -24.0,
    },
}

EnsembleTier = Literal[
    "tier_1a_solo_melodic",
    "tier_1b_solo_polyphonic",
    "tier_2_chamber",
    "tier_3_orchestra",
]

InstrumentArchetype = Literal[
    "hammered_plucked_poly",
    "bowed_strings",
    "woodwinds",
    "brass",
    "unpitched_percussion",
]

PitchFrontendMode = Literal[
    "transkun_piano",
    "monophonic_f0",
    "yourmt3_orchestra",
    "dual_head_concerto",
    "nmf_spectral",
]

_WOODWIND_KW = ("flute", "piccolo", "oboe", "english_horn", "cor_anglais", "clarinet", "bassoon")
_BRASS_KW = ("horn", "trumpet", "trombone", "tuba")
_STRING_KW = ("violin", "viola", "cello", "contrabass", "double_bass")


class FeatureRoutingPlan(CamelModel):
    """Self-Aware GlobalController Front-Gate Plan (Tier 1A / 1B / 2 / 3 x 5 Acoustic Archetypes)."""

    ensembleTier: EnsembleTier
    presetName: str
    presetInstrumentCount: int = Field(ge=1)
    logicalPlayerCount: int = Field(ge=1)
    archetypesPresent: list[InstrumentArchetype] = Field(default_factory=list)
    primaryArchetype: InstrumentArchetype = "hammered_plucked_poly"
    hasPianoOrHarp: bool = False

    # Acoustic condition probes (Layer 0)
    tuningCentsDetected: float = 0.0
    hallRt60Sec: float = 0.0
    hfRolloffRatio: float = 0.0
    enableTuningShift: bool = False
    enableLossyCodecWeights: bool = True

    # Layer 1-6 dynamic feature switches
    pitchFrontend: PitchFrontendMode = "nmf_spectral"
    neuralBusFeedbackMode: Literal["off", "light", "standard", "full"] = "off"
    enableBeamViterbiHandSplit: bool = False
    enablePedalDemudder: bool = False
    enableBowBreathVibratoGuard: bool = False
    enableLsqMultitrackMixer: bool = False
    enableRtreeCircle2FamilyPromotion: bool = False
    ropetreeMaxDepth: int = Field(default=1, ge=1, le=3)
    eigenNewtonMode: Literal["light", "targeted_swap", "medium", "full"] = "light"
    byokMode: Literal["light", "targeted_swap", "medium", "full_xhigh"] = "light"
    enableConnectedSphere: bool = True
    enablePopulisNode: bool = True
    enableLayer2AcousticMixer: bool = False
    urtextArbitratorMode: Literal["off", "single_instrument", "orchestral_cross_inst"] = "off"
    featuresSleeping: list[str] = Field(default_factory=list)


def _isHammeredOrPlucked(iid: str, iname: str, fam: str, sound: str) -> bool:
    if fam == "keyboard" or "pluck.harp" in sound:
        return True
    return any(k in iid for k in ("piano", "harp", "timpani")) or any(k in iname for k in ("harp", "timpani"))


def classifyInstrumentArchetype(inst: InstrumentSpec) -> InstrumentArchetype:
    """Map any orchestral/solo instrument deterministically to one of the 5 acoustic archetypes."""
    iid, iname = inst.id.lower(), inst.name.lower()
    fam, sound = inst.family.lower(), inst.musicxmlSound.lower()
    if _isHammeredOrPlucked(iid, iname, fam, sound):
        return "hammered_plucked_poly"
    if fam == "woodwinds" or any(k in iid for k in _WOODWIND_KW):
        return "woodwinds"
    if fam == "brass" or any(k in iid for k in _BRASS_KW):
        return "brass"
    if fam == "strings" or any(k in iid for k in _STRING_KW):
        return "bowed_strings"
    return "unpitched_percussion"


def _countLogicalPlayers(preset: InstrumentationPreset) -> tuple[int, bool, bool]:
    """Compute logical player count (collapsing `piano_rh`+`piano_lh`), `has_piano_or_harp`, and `is_pure_solo_poly`."""
    ids = {i.id.lower() for i in preset.instruments}
    hasPianoPair = "piano_rh" in ids and "piano_lh" in ids
    logical = max(1, len(preset.instruments) - (1 if hasPianoPair else 0))
    hasPianoOrHarp = any(
        i.family == "keyboard" or "piano" in i.id.lower() or "harp" in i.id.lower() for i in preset.instruments
    )
    return logical, hasPianoOrHarp, (logical == 1 and hasPianoOrHarp)


def _probeHfRolloffRatio(audio: np.ndarray | None, sampleRate: int) -> float:
    """Fast (< 20 ms) spectral rolloff ratio `E(11..18 kHz) / E(1..8 kHz)` to detect lossy compression."""
    if audio is None or len(audio) < 4096 or sampleRate < 32000:
        return 0.0
    nFft = 4096
    stride = max(1, (len(audio) - nFft) // (16 * 2048))
    win = np.hanning(nFft).astype(np.float64)
    freqs = np.fft.rfftfreq(nFft, d=1.0 / float(sampleRate))
    midM = (freqs >= 1000.0) & (freqs <= 8000.0)
    hiM = (freqs >= 11000.0) & (freqs <= min(18000.0, 0.48 * sampleRate))
    eMid = eHi = 0.0
    nAvail = max(1, (len(audio) - nFft) // 2048)
    for idx in range(0, nAvail, stride):
        seg = audio[idx * 2048 : idx * 2048 + nFft].astype(np.float64)
        if float(np.sqrt(np.mean(seg * seg))) < 0.005:
            continue
        p = np.abs(np.fft.rfft(seg * win)) ** 2
        eMid += float(np.sum(p[midM]))
        eHi += float(np.sum(p[hiM]))
    return round(float(eHi / eMid), 6) if eMid > 1e-12 else 0.0


def _determineEnsembleTier(logicalN: int, isPureSoloPoly: bool) -> EnsembleTier:
    if logicalN == 1:
        return "tier_1b_solo_polyphonic" if isPureSoloPoly else "tier_1a_solo_melodic"
    return "tier_2_chamber" if logicalN <= 5 else "tier_3_orchestra"


def _ensembleTierSwitches(
    isChamber: bool,
    hasPianoOrHarp: bool,
    hasPianoSplit: bool,
    hasBowOrWindOrBrass: bool,
    neuralOrchAvailable: bool,
    durationSec: float,
) -> tuple[dict, list[str]]:
    pitchFe: PitchFrontendMode = (
        ("dual_head_concerto" if hasPianoOrHarp else "yourmt3_orchestra")
        if (neuralOrchAvailable and durationSec >= 15.0)
        else "nmf_spectral"
    )
    sleepExtra = [
        tag
        for flag, tag in (
            (not hasPianoSplit, "F15_beam_viterbi_hand_split"),
            (not hasPianoOrHarp, "F21_pedal_cc64_demudder"),
            (isChamber, "F27_ropetree_tutti_beam_depth3"),
        )
        if flag
    ]
    return (
        dict(
            pitch_frontend=pitchFe,
            neural_bus_feedback_mode="standard" if isChamber else "full",
            enable_beam_viterbi_hand_split=hasPianoSplit,
            enable_pedal_demudder=hasPianoOrHarp,
            enable_bow_breath_vibrato_guard=hasBowOrWindOrBrass,
            enable_lsq_multitrack_mixer=True,
            enable_rtree_circle2_family_promotion=True,
            ropetree_max_depth=2 if isChamber else 3,
            eigen_newton_mode="medium" if isChamber else "full",
            byok_mode="medium" if isChamber else "full_xhigh",
            urtext_arbitrator_mode="off",
        ),
        sleepExtra,
    )


def _tierRoutingSwitches(
    tier: EnsembleTier,
    preset: InstrumentationPreset,
    hasPianoOrHarp: bool,
    hasPianoSplit: bool,
    hasBowOrWindOrBrass: bool,
    neuralOrchAvailable: bool,
    durationSec: float,
) -> tuple[dict, list[str]]:
    """Compute tier-specific feature switches and sleeping feature tags."""
    if tier == "tier_1a_solo_melodic":
        return (
            dict(
                pitch_frontend="monophonic_f0" if durationSec >= 8.0 else "nmf_spectral",
                neural_bus_feedback_mode="off",
                enable_beam_viterbi_hand_split=False,
                enable_pedal_demudder=False,
                enable_bow_breath_vibrato_guard=hasBowOrWindOrBrass,
                enable_lsq_multitrack_mixer=False,
                enable_rtree_circle2_family_promotion=False,
                ropetree_max_depth=1,
                eigen_newton_mode="light",
                byok_mode="light",
                urtext_arbitrator_mode="single_instrument",
            ),
            [
                "F05_transkun_piano", "F15_beam_viterbi_hand_split", "F21_pedal_cc64_demudder",
                "F22b_lsq_multitrack_mixer", "F23_rtree_circle2_family_promotion", "F27_ropetree_tutti_beam_depth3",
            ],
        )
    if tier == "tier_1b_solo_polyphonic":
        hasPianoId = any("piano" in i.id.lower() for i in preset.instruments)
        return (
            dict(
                pitch_frontend="transkun_piano" if hasPianoId else "nmf_spectral",
                neural_bus_feedback_mode="light",
                enable_beam_viterbi_hand_split=hasPianoSplit,
                enable_pedal_demudder=hasPianoOrHarp,
                enable_bow_breath_vibrato_guard=False,
                enable_lsq_multitrack_mixer=False,
                enable_rtree_circle2_family_promotion=False,
                ropetree_max_depth=2,
                eigen_newton_mode="targeted_swap",
                byok_mode="targeted_swap",
                urtext_arbitrator_mode="single_instrument",
            ),
            [
                "F05b_yourmt3_orchestra", "F21b_bow_breath_vibrato_guard", "F22b_lsq_multitrack_mixer",
                "F23_rtree_circle2_family_promotion", "F27_ropetree_tutti_beam_depth3",
            ],
        )
    return _ensembleTierSwitches(
        tier == "tier_2_chamber", hasPianoOrHarp, hasPianoSplit,
        hasBowOrWindOrBrass, neuralOrchAvailable, durationSec,
    )


def planFeatureRouting(
    preset: InstrumentationPreset,
    audio: np.ndarray | None = None,
    sampleRate: int = 44100,
    cfg: "EngineConfig | None" = None,
    hallRt60Sec: float = 0.0,
    tuningCents: float = 0.0,
    neuralOrchAvailable: bool = False,
    durationSec: float = 0.0,
) -> FeatureRoutingPlan:
    """GlobalController Front-Gate Decision Engine: Ensemble Tier x 5 Acoustic Archetypes."""
    logicalN, hasPianoOrHarp, isPureSoloPoly = _countLogicalPlayers(preset)
    archetypesOrd: list[InstrumentArchetype] = []
    for inst in preset.instruments:
        arch = classifyInstrumentArchetype(inst)
        if arch not in archetypesOrd:
            archetypesOrd.append(arch)
    primaryArch: InstrumentArchetype = archetypesOrd[0] if archetypesOrd else "hammered_plucked_poly"
    tier = _determineEnsembleTier(logicalN, isPureSoloPoly)

    hfRatio = _probeHfRolloffRatio(audio, sampleRate)
    enableTuning = abs(float(tuningCents)) >= 4.0
    codecCfg = cfg.calibration.youtubeCodec if cfg is not None else "youtube_opus128"
    enableLossy = (codecCfg != "none") or (audio is not None and hfRatio < 0.004)
    enableLayer2 = bool(cfg.export.applyMusescoreMixerAdapter) if cfg is not None else False

    sleeping: list[str] = []
    if not enableTuning:
        sleeping.append("F04_tuning_shift")
    if not enableLossy:
        sleeping.append("F02_lossy_codec_weights")
    if not enableLayer2:
        sleeping.append("F32_layer2_acoustic_mixer")

    ids = {i.id for i in preset.instruments}
    switches, tierSleep = _tierRoutingSwitches(
        tier=tier,
        preset=preset,
        hasPianoOrHarp=hasPianoOrHarp,
        hasPianoSplit=("piano_rh" in ids and "piano_lh" in ids),
        hasBowOrWindOrBrass=any(a in ("bowed_strings", "woodwinds", "brass") for a in archetypesOrd),
        neuralOrchAvailable=neuralOrchAvailable,
        durationSec=durationSec,
    )
    sleeping.extend(tierSleep)

    return FeatureRoutingPlan(
        ensembleTier=tier,
        presetName=preset.name,
        presetInstrumentCount=len(preset.instruments),
        logicalPlayerCount=logicalN,
        archetypesPresent=archetypesOrd,
        primaryArchetype=primaryArch,
        hasPianoOrHarp=hasPianoOrHarp,
        tuningCentsDetected=round(float(tuningCents), 2),
        hallRt60Sec=round(float(hallRt60Sec), 3),
        hfRolloffRatio=hfRatio,
        enableTuningShift=enableTuning,
        enableLossyCodecWeights=enableLossy,
        enableConnectedSphere=True,
        enablePopulisNode=True,
        enableLayer2AcousticMixer=enableLayer2,
        featuresSleeping=sleeping,
        **switches,
    )
