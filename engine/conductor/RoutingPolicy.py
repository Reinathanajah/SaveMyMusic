from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import Field

from engine.Schema import CamelModel, InstrumentSpec, InstrumentationPreset

if TYPE_CHECKING:
    from engine.Config import EngineConfig

DYN_LEVELS: tuple[str, ...] = ("pp", "p", "mp", "mf", "f", "ff")
MUSESOUNDS_DYN_ORDER: tuple[str, ...] = ("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff")
# Backward-compatible private aliases imported by conductor submodules & tests
_DYN_LEVELS: tuple[str, ...] = DYN_LEVELS
_MUSESOUNDS_DYN_ORDER: tuple[str, ...] = MUSESOUNDS_DYN_ORDER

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

_WOODWIND_KW = (
    "flute", "piccolo", "oboe", "english_horn", "cor_anglais", "basset_horn",
    "clarinet", "bassoon", "saxophone", "sax",
)
_BRASS_KW = ("horn", "trumpet", "trombone", "tuba")
_STRING_KW = ("violin", "viola", "cello", "contrabass", "double_bass")
_HAMMERED_PLUCKED_KW = ("piano", "harp", "organ", "harpsichord", "celesta", "guitar")
_ARCH_TIE_ORDER: tuple[InstrumentArchetype, ...] = (
    "bowed_strings", "hammered_plucked_poly", "woodwinds", "brass", "unpitched_percussion",
)
_MULTI_STAFF_SUFFIXES = ("_rh", "_lh", "_ped", "_pedal")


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
    tuningCentsDetected: float = Field(default=0.0, allow_inf_nan=False)
    hallRt60Sec: float = Field(default=0.0, allow_inf_nan=False)
    hfRolloffRatio: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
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
    enableConnectedSphere: bool = True
    enablePopulisNode: bool = True
    enableLayer2AcousticMixer: bool = False
    urtextArbitratorMode: Literal["off", "single_instrument", "orchestral_cross_inst"] = "off"
    featuresSleeping: list[str] = Field(default_factory=list)


def _isHammeredOrPlucked(iid: str, iname: str, fam: str, sound: str) -> bool:
    if fam == "keyboard" or "pluck.harp" in sound or "pluck.guitar" in sound:
        return True
    return any(k in iid or k in iname for k in _HAMMERED_PLUCKED_KW)


def classifyInstrumentArchetype(inst: InstrumentSpec) -> InstrumentArchetype:
    """Map any orchestral/solo instrument deterministically to one of the 5 acoustic archetypes."""
    iid, iname = inst.id.lower(), inst.name.lower()
    fam, sound = inst.family.lower(), inst.musicxmlSound.lower()
    if _isHammeredOrPlucked(iid, iname, fam, sound):
        return "hammered_plucked_poly"
    if fam == "woodwinds" or any(k in iid or k in iname for k in _WOODWIND_KW):
        return "woodwinds"
    if fam == "brass" or any(k in iid for k in _BRASS_KW):
        return "brass"
    if fam == "strings" or any(k in iid for k in _STRING_KW):
        return "bowed_strings"
    return "unpitched_percussion"


def _uniqueInstruments(preset: InstrumentationPreset) -> list[InstrumentSpec]:
    if not preset.instruments:
        raise ValueError(f"InstrumentationPreset {preset.name!r} must contain at least one instrument")
    seen: set[str] = set()
    uniq: list[InstrumentSpec] = []
    for inst in preset.instruments:
        low = inst.id.lower()
        if low not in seen:
            seen.add(low)
            uniq.append(inst)
    return uniq


def _logicalPlayerKey(iidLower: str) -> str:
    for suf in _MULTI_STAFF_SUFFIXES:
        if iidLower.endswith(suf) and len(iidLower) > len(suf):
            return iidLower[: -len(suf)]
    return iidLower


def _hasPianoSoloist(uniqInsts: list[InstrumentSpec]) -> bool:
    for inst in uniqInsts:
        iid, iname = inst.id.lower(), inst.name.lower()
        if "piano" in iid or "piano" in iname:
            return True
        if inst.family == "keyboard" and not any(k in iid or k in iname for k in ("organ", "harpsichord", "celesta")):
            return True
    return False


def _countLogicalPlayers(preset: InstrumentationPreset) -> tuple[int, bool, bool]:
    """Compute logical player count (collapsing multi-staff `_rh`/`_lh`/`_ped`), `hasPianoOrHarp`, and `isPureSoloPoly`."""
    uniq = _uniqueInstruments(preset)
    playerKeys = {_logicalPlayerKey(i.id.lower()) for i in uniq}
    logical = max(1, len(playerKeys))
    hasPianoOrHarp = any(
        i.family == "keyboard"
        or "piano" in i.id.lower()
        or "harp" in i.id.lower()
        or "pluck.harp" in i.musicxmlSound.lower()
        for i in uniq
    )
    hasPolySolo = hasPianoOrHarp or any(classifyInstrumentArchetype(i) == "hammered_plucked_poly" for i in uniq)
    return logical, hasPianoOrHarp, (logical == 1 and hasPolySolo)


def _toMonoAudio(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            return np.zeros(0, dtype=np.float64)
        arr = np.mean(arr, axis=0) if arr.shape[0] <= arr.shape[1] else np.mean(arr, axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite audio sample (NaN/Inf)")
    return arr


def _probeHfRolloffRatio(audio: np.ndarray | None, sampleRate: int) -> float:
    """Fast (< 20 ms) bandwidth-normalized spectral rolloff ratio `E(11..18 kHz) / E(1..8 kHz)`."""
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if audio is None:
        return 0.0
    mono = _toMonoAudio(audio)
    nFft = 4096
    if len(mono) < nFft or sampleRate < 32000:
        return 0.0
    stride = max(1, (len(mono) - nFft) // (16 * 2048))
    win = np.hanning(nFft).astype(np.float64)
    freqs = np.fft.rfftfreq(nFft, d=1.0 / float(sampleRate))
    hiTop = min(18000.0, 0.48 * float(sampleRate))
    midM = (freqs >= 1000.0) & (freqs <= 8000.0)
    hiM = (freqs >= 11000.0) & (freqs <= hiTop)
    eMid = eHi = 0.0
    nAvail = max(1, (len(mono) - nFft) // 2048)
    for idx in range(0, nAvail, stride):
        seg = mono[idx * 2048 : idx * 2048 + nFft]
        if float(np.sqrt(np.mean(seg * seg))) < 0.005:
            continue
        p = np.abs(np.fft.rfft(seg * win)) ** 2
        eMid += float(np.sum(p[midM]))
        eHi += float(np.sum(p[hiM]))
    if eMid <= 1e-12:
        return 0.0
    bwScale = 7000.0 / max(1000.0, hiTop - 11000.0)
    return round(float((eHi / eMid) * bwScale), 6)


def _determineEnsembleTier(logicalN: int, isPureSoloPoly: bool) -> EnsembleTier:
    if logicalN == 1:
        return "tier_1b_solo_polyphonic" if isPureSoloPoly else "tier_1a_solo_melodic"
    return "tier_2_chamber" if logicalN <= 5 else "tier_3_orchestra"


def _selectPrimaryArchetype(uniqInsts: list[InstrumentSpec], logicalN: int) -> tuple[list[InstrumentArchetype], InstrumentArchetype]:
    counts: dict[InstrumentArchetype, int] = {}
    ordered: list[InstrumentArchetype] = []
    for inst in uniqInsts:
        arch = classifyInstrumentArchetype(inst)
        if arch not in ordered:
            ordered.append(arch)
        counts[arch] = counts.get(arch, 0) + 1
    if logicalN == 1 or len(counts) == 1:
        return ordered, ordered[0]
    best = max(
        counts.keys(),
        key=lambda a: (counts[a], -_ARCH_TIE_ORDER.index(a)),
    )
    return ordered, best


def _ensembleTierSwitches(
    isChamber: bool,
    hasPiano: bool,
    hasPianoOrHarp: bool,
    hasPianoSplit: bool,
    hasBowOrWindOrBrass: bool,
    neuralOrchAvailable: bool,
    durationSec: float,
) -> dict[str, Any]:
    pitchFe: PitchFrontendMode = (
        ("dual_head_concerto" if hasPiano else "yourmt3_orchestra")
        if (neuralOrchAvailable and durationSec >= 15.0)
        else "nmf_spectral"
    )
    return dict(
        pitchFrontend=pitchFe,
        neuralBusFeedbackMode="standard" if isChamber else "full",
        enableBeamViterbiHandSplit=hasPianoSplit,
        enablePedalDemudder=hasPianoOrHarp,
        enableBowBreathVibratoGuard=hasBowOrWindOrBrass,
        enableLsqMultitrackMixer=True,
        enableRtreeCircle2FamilyPromotion=True,
        ropetreeMaxDepth=2 if isChamber else 3,
        eigenNewtonMode="medium" if isChamber else "full",
        urtextArbitratorMode="off",
    )


def _tierRoutingSwitches(
    tier: EnsembleTier,
    hasPiano: bool,
    hasPianoOrHarp: bool,
    hasPianoSplit: bool,
    hasBowOrWindOrBrass: bool,
    neuralOrchAvailable: bool,
    durationSec: float,
    enableUrtext: bool = False,
) -> dict[str, Any]:
    """Compute tier-specific feature switches using canonical `camelCase` field names."""
    soloUrtextMode = "single_instrument" if enableUrtext else "off"
    if tier == "tier_1a_solo_melodic":
        return dict(
            pitchFrontend="monophonic_f0" if durationSec >= 8.0 else "nmf_spectral",
            neuralBusFeedbackMode="off",
            enableBeamViterbiHandSplit=False,
            enablePedalDemudder=False,
            enableBowBreathVibratoGuard=hasBowOrWindOrBrass,
            enableLsqMultitrackMixer=False,
            enableRtreeCircle2FamilyPromotion=False,
            ropetreeMaxDepth=1,
            eigenNewtonMode="light",
            urtextArbitratorMode=soloUrtextMode,
        )
    if tier == "tier_1b_solo_polyphonic":
        return dict(
            pitchFrontend="transkun_piano" if hasPiano else "nmf_spectral",
            neuralBusFeedbackMode="light",
            enableBeamViterbiHandSplit=hasPianoSplit,
            enablePedalDemudder=hasPianoOrHarp,
            enableBowBreathVibratoGuard=False,
            enableLsqMultitrackMixer=False,
            enableRtreeCircle2FamilyPromotion=False,
            ropetreeMaxDepth=2,
            eigenNewtonMode="targeted_swap",
            urtextArbitratorMode=soloUrtextMode,
        )
    return _ensembleTierSwitches(
        tier == "tier_2_chamber", hasPiano, hasPianoOrHarp, hasPianoSplit,
        hasBowOrWindOrBrass, neuralOrchAvailable, durationSec,
    )


def _collectSleepingFeatures(
    enableTuning: bool,
    enableLossy: bool,
    enableLayer2: bool,
    switches: dict[str, Any],
) -> list[str]:
    pitchFe = switches["pitchFrontend"]
    checks = (
        (not enableTuning, "F04_tuning_shift"),
        (not enableLossy, "F02_lossy_codec_weights"),
        (not enableLayer2, "F32_layer2_acoustic_mixer"),
        (pitchFe not in ("transkun_piano", "dual_head_concerto"), "F05_transkun_piano"),
        (pitchFe not in ("yourmt3_orchestra", "dual_head_concerto"), "F05b_yourmt3_orchestra"),
        (not switches["enableBeamViterbiHandSplit"], "F15_beam_viterbi_hand_split"),
        (not switches["enablePedalDemudder"], "F21_pedal_cc64_demudder"),
        (not switches["enableBowBreathVibratoGuard"], "F21b_bow_breath_vibrato_guard"),
        (not switches["enableLsqMultitrackMixer"], "F22b_lsq_multitrack_mixer"),
        (not switches["enableRtreeCircle2FamilyPromotion"], "F23_rtree_circle2_family_promotion"),
        (switches["ropetreeMaxDepth"] < 3, "F27_ropetree_tutti_beam_depth3"),
        (switches["urtextArbitratorMode"] == "off", "F31_urtext_arbitrator"),
    )
    return [tag for sleeping, tag in checks if sleeping]


def _validateRoutingInputs(sampleRate: int, tuningCents: float, hallRt60Sec: float, durationSec: float) -> None:
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if not (math.isfinite(tuningCents) and math.isfinite(hallRt60Sec) and math.isfinite(durationSec)):
        raise ValueError("tuningCents, hallRt60Sec, and durationSec must be finite")
    if durationSec < 0.0:
        raise ValueError(f"durationSec must be >= 0, got {durationSec}")


def _resolveLossyFlag(cfg: "EngineConfig | None", monoAudio: np.ndarray | None, hfRatio: float) -> bool:
    codecCfg = cfg.calibration.youtubeCodec if cfg is not None else "youtube_opus128"
    if codecCfg == "none":
        return False
    if codecCfg == "auto":
        return bool(monoAudio is not None and 0.0 < hfRatio < 0.0005)
    return True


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
    _validateRoutingInputs(sampleRate, tuningCents, hallRt60Sec, durationSec)

    uniqInsts = _uniqueInstruments(preset)
    logicalN, hasPianoOrHarp, isPureSoloPoly = _countLogicalPlayers(preset)
    hasPiano = _hasPianoSoloist(uniqInsts)
    archetypesOrd, primaryArch = _selectPrimaryArchetype(uniqInsts, logicalN)
    tier = _determineEnsembleTier(logicalN, isPureSoloPoly)

    monoAudio = _toMonoAudio(audio) if audio is not None else None
    effDuration = float(durationSec)
    if effDuration <= 0.0 and monoAudio is not None and len(monoAudio) > 0:
        effDuration = float(len(monoAudio)) / float(sampleRate)

    hfRatio = _probeHfRolloffRatio(monoAudio, sampleRate)
    enableTuning = abs(float(tuningCents)) >= 4.0
    enableLossy = _resolveLossyFlag(cfg, monoAudio, hfRatio)
    enableLayer2 = bool(cfg.export.applyMusescoreMixerAdapter) if cfg is not None else False

    enableUrtext = bool(cfg.export.enableDualUrtextOutput) if cfg is not None else False
    lowerIds = {i.id.lower() for i in uniqInsts}
    switches = _tierRoutingSwitches(
        tier=tier,
        hasPiano=hasPiano,
        hasPianoOrHarp=hasPianoOrHarp,
        hasPianoSplit=("piano_rh" in lowerIds and "piano_lh" in lowerIds),
        hasBowOrWindOrBrass=any(a in ("bowed_strings", "woodwinds", "brass") for a in archetypesOrd),
        neuralOrchAvailable=neuralOrchAvailable,
        durationSec=effDuration,
        enableUrtext=enableUrtext,
    )
    sleeping = _collectSleepingFeatures(enableTuning, enableLossy, enableLayer2, switches)

    return FeatureRoutingPlan(
        ensembleTier=tier,
        presetName=preset.name,
        presetInstrumentCount=len(uniqInsts),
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


def validateRoutingPlanExecutable(
    plan: FeatureRoutingPlan,
    *,
    soloPianoMode: bool = False,
    neuralOrchAvailable: bool = False,
    durationSec: float = 0.0,
    nInstruments: int = 1,
) -> None:
    """Fail-loud guard verifying that the planned `pitchFrontend` has an executable handler (`PROD-44`)."""
    if plan.pitchFrontend == "monophonic_f0":
        raise NotImplementedError(
            "Routing mode 'monophonic_f0' has no registered pitch frontend handler; "
            "switch to 'nmf_spectral' or register a monophonic F0 backend."
        )
    if plan.pitchFrontend == "transkun_piano" and not soloPianoMode:
        raise ValueError("Routing mode 'transkun_piano' requires a solo piano preset.")
    if plan.pitchFrontend in ("yourmt3_orchestra", "dual_head_concerto"):
        if nInstruments < 2 or durationSec < 0.0:
            raise ValueError(f"Invalid ensemble parameters for {plan.pitchFrontend!r}: nInst={nInstruments}, dur={durationSec}")
        _ = neuralOrchAvailable
