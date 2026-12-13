from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from engine.Schema import (
    CamelModel,
    CandidateNoteGraph,
    ExpressionEvent,
    InstrumentationPreset,
    NoteEvent,
    ResidualBar,
)

if TYPE_CHECKING:
    from engine.dna.DNASolver import SongDNAProfile


class RangeFixPatch(CamelModel):
    noteIndex: int = Field(ge=0)
    instrumentId: str
    oldMidiPitch: int = Field(ge=21, le=108)
    newMidiPitch: int = Field(ge=21, le=108)
    reason: str = ""


class InpaintNotePatch(CamelModel):
    measureNumber: int = Field(ge=1)
    instrumentId: str
    midiPitch: int = Field(ge=21, le=108)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    dynamic: Literal["pp", "p", "mp", "mf", "f", "ff"] = "mf"
    reason: str = ""


class ExpressionTextPatch(CamelModel):
    measureNumber: int = Field(ge=1)
    instrumentId: str = "all"
    text: str = Field(min_length=1, max_length=48)
    reason: str = ""


class DeleteNotePatch(CamelModel):
    noteIndex: int = Field(ge=0)
    instrumentId: str
    midiPitch: int = Field(ge=21, le=108)
    reason: str = ""


class PairedSwapPatch(CamelModel):
    """Surgical +-1 semitone or +-12 octave pitch swap strictly from HotSpectralDB paired candidates."""

    noteIndex: int = Field(ge=0)
    instrumentId: str
    oldMidiPitch: int = Field(ge=21, le=108)
    newMidiPitch: int = Field(ge=21, le=108)
    swapKind: Literal["semitone", "octave"] = "semitone"
    reason: str = ""


class SymbolicPatchSet(CamelModel):
    """Strict Pydantic contract for symbolic-only BYOK orchestral refinements."""

    rangeFixes: list[RangeFixPatch] = Field(default_factory=list)
    pairedSwapFixes: list[PairedSwapPatch] = Field(default_factory=list)
    inpaintedNotes: list[InpaintNotePatch] = Field(default_factory=list)
    deleteSpuriousNotes: list[DeleteNotePatch] = Field(default_factory=list)
    expressions: list[ExpressionTextPatch] = Field(default_factory=list)
    musicologistNotes: str = ""


class RefinerApplyReport(CamelModel):
    rangeFixesApplied: int = 0
    pairedSwapsApplied: int = 0
    inpaintedNotesAdded: int = 0
    spuriousNotesDeleted: int = 0
    expressionsAdded: int = 0
    rejectedPatches: int = 0
    dnaOvercorrectionsBlocked: int = 0

    @property
    def totalApplied(self) -> int:
        return (
            self.rangeFixesApplied
            + self.pairedSwapsApplied
            + self.inpaintedNotesAdded
            + self.spuriousNotesDeleted
            + self.expressionsAdded
        )


SYSTEM_PROMPT = """You are an expert orchestral engraver and musicologist assisting SaveMyMusic, a local score recovery engine.
You receive ONLY compact symbolic JSON describing:
1. Score metadata (tempo, meter, key, instrument playable MIDI ranges).
2. Any out-of-range notes that violate instrument playable MIDI bounds.
3. Flagged high-residual bars where dense orchestral tutti or lossy compression may have masked quiet inner voices.
4. Optional `song_dna` stylistic profile (composer affinities, hybrid style transitions, per-bar idiom guidance, and `dissonance_protection_bars`).
5. Optional `eigen_anomalies` from local `float64` Reassigned-DFT + Gauss-Newton acoustic residual projection:
   - `paired_swap_candidates`: exact `note_index`, `from_pitch` -> `to_pitch` (`+-1 semitone` or `+-12 octave`) backed simultaneously by `-dB` deficit on `from_pitch` and `+dB` surplus on `to_pitch`.
   - `missing_note_candidates`: exact bar, pitch, onset, `+dB` surplus, harmonic comb & phase coherence where acoustic energy is missing from the score.
   - `spurious_note_candidates`: exact `note_index`, pitch, `-dB` deficit & near-zero `h1_support` where a ghost note lacks physical acoustic evidence.
6. Optional `dna_harmonic_judgments` & `motif_anchor_comparisons` from our local DNA Harmonic Judge + Populis Exposition-to-Reprise matcher (showing verified motif anchor bars and transposed pitch comparisons).

Your task is to return ONLY a valid JSON object matching this exact schema (no markdown commentary outside JSON):
{
  "range_fixes": [
    {"note_index": 0, "instrument_id": "violin", "old_midi_pitch": 50, "new_midi_pitch": 62, "reason": "Octave up into playable G3..A6 range"}
  ],
  "paired_swap_fixes": [
    {"note_index": 12, "instrument_id": "piano_rh", "old_midi_pitch": 78, "new_midi_pitch": 77, "swap_kind": "semitone", "reason": "Confirmed by Populis anchor Bar 11 and +6.8 dB / -8.2 dB eigenmode swap"}
  ],
  "inpainted_notes": [
    {"measure_number": 3, "instrument_id": "viola", "midi_pitch": 64, "onset_sec": 4.0, "offset_sec": 6.0, "dynamic": "mp", "reason": "Missing harmonic third confirmed by +5.2 dB eigenmode surplus"}
  ],
  "delete_spurious_notes": [
    {"note_index": 14, "instrument_id": "piano_rh", "midi_pitch": 91, "reason": "Verified -11 dB acoustic deficit & absent H1 overtone ghost"}
  ],
  "expressions": [
    {"measure_number": 1, "instrument_id": "violin", "text": "espressivo", "reason": "Cantabile upper melodic line"}
  ],
  "musicologist_notes": "Concise 1-sentence summary"
}

Strict rules:
- NEVER propose pitches outside an instrument's [midi_min, midi_max] range.
- ONLY propose `range_fixes` for notes listed in `out_of_range_notes`. NEVER alter an already-playable note's pitch via `range_fixes`.
- ONLY propose `paired_swap_fixes` for exact `(note_index, from_pitch, to_pitch)` entries explicitly listed in `eigen_anomalies.paired_swap_candidates` AND only when musically confirmed by `dna_harmonic_judgments` / `motif_anchor_comparisons` / local voice leading.
- ONLY propose `delete_spurious_notes` for exact `note_index` entries explicitly listed in `eigen_anomalies.spurious_note_candidates` AND only when musically inconsistent with the surrounding harmony/motif. NEVER invent arbitrary deletions!
- Prioritize `eigen_anomalies.missing_note_candidates` (especially those with `dna_harmonic_judgments` verdict `confirm_inpaint`) for `inpainted_notes` whenever they align musically with the local harmony, key, and motif.
- When `song_dna` is present, STRICTLY preserve intentional chromatic/extended-harmony tensions (minor 2nds, tritones, major 7ths, polychords) in `dissonance_protection_bars` and when `chromatic_tolerance >= 0.60`.
- Tailor `expressions` and `inpainted_notes` authentically to each measure's detected `song_dna` idiom (e.g. Baroque counterpoint vs Romantic virtuoso character like `Lento, mesto`, `Allegro con brio`, `con fuoco`, `espressivo`, `cantabile`, `poco ritenuto`, `appassionato` vs modern extended harmony).
- ANTI-SPAM EXPRESSION RULE: Emit at most 2 to 5 authentic expressions across the ENTIRE score, ONLY at major structural/tempo/character transitions (never on consecutive bars, NEVER repeat the same expression text within 8 measures!).
- ONLY propose inpainted_notes inside the listed `flagged_bars` time windows.
- Keep inpainting conservative and harmonically idiomatic to the score's key, DNA style, and surrounding voices (0-2 notes per flagged bar).
- If no fixes are needed for a category, return an empty list [].
"""

_FORBIDDEN_AUDIO_KEYS = {
    "audio",
    "pcm",
    "wav",
    "waveform",
    "samples",
    "audio_base64",
    "raw_audio",
    "spectrogram",
    "cqt_matrix",
}


def _walkAudioEgress(obj: Any, path: str) -> None:
    if isinstance(obj, (bytes, bytearray, memoryview)):
        raise ValueError(f"Zero-audio-egress violation: binary payload at '{path}'")
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in _FORBIDDEN_AUDIO_KEYS:
                raise ValueError(f"Zero-audio-egress violation: forbidden key '{k}' at '{path}'")
            _walkAudioEgress(v, f"{path}.{k}")
    elif isinstance(obj, list):
        if len(obj) > 2000 and all(isinstance(x, (int, float)) for x in obj[:32]):
            raise ValueError(f"Zero-audio-egress violation: large numeric waveform array at '{path}'")
        for i, v in enumerate(obj):
            _walkAudioEgress(v, f"{path}[{i}]")


def assertZeroAudioEgress(payload: dict[str, Any]) -> None:
    """Hard security guard ensuring zero raw audio, PCM, or spectrogram bytes ever leave localhost."""
    _walkAudioEgress(payload, "root")
    # Also enforce compact symbolic payload size (< 128 KB)
    encoded = json.dumps(payload, ensure_ascii=False)
    if len(encoded.encode("utf-8")) > 131_072:
        raise ValueError("Zero-audio-egress violation: symbolic payload exceeds 128 KB ceiling.")


def _collectOutOfRangeNotes(
    graph: CandidateNoteGraph,
    instMap: dict[str, Any],
) -> list[dict[str, Any]]:
    outOfRange: list[dict[str, Any]] = []
    for idx, n in enumerate(graph.notes):
        spec = instMap.get(n.instrumentId)
        if spec is not None and not (spec.midiMin <= n.midiPitch <= spec.midiMax):
            outOfRange.append(
                {
                    "note_index": idx,
                    "instrument_id": n.instrumentId,
                    "midi_pitch": n.midiPitch,
                    "allowed_min": spec.midiMin,
                    "allowed_max": spec.midiMax,
                    "onset_sec": round(n.onsetSec, 3),
                    "offset_sec": round(n.offsetSec, 3),
                }
            )
    return outOfRange


def _collectContextNotes(
    graph: CandidateNoteGraph,
    topFlagged: list[ResidualBar],
    hasOutOfRange: bool,
) -> list[dict[str, Any]]:
    secPerBeat = 60.0 / max(20.0, float(graph.tempoBpm))
    barSec = graph.timeSigNum * (4.0 / graph.timeSigDen) * secPerBeat
    contextWindows: list[tuple[float, float]] = [
        (max(0.0, b.startSec - barSec), b.endSec + barSec) for b in topFlagged
    ]
    if not contextWindows and hasOutOfRange:
        contextWindows = [(0.0, min(graph.durationSec, 4.0 * barSec))]

    contextNotes: list[dict[str, Any]] = []
    for idx, n in enumerate(graph.notes):
        if any(w0 <= n.onsetSec <= w1 for w0, w1 in contextWindows):
            contextNotes.append(
                {
                    "idx": idx,
                    "inst": n.instrumentId,
                    "midi": n.midiPitch,
                    "on": round(n.onsetSec, 3),
                    "off": round(n.offsetSec, 3),
                    "dyn": n.dynamic,
                    "art": n.articulation,
                    "v": n.voice,
                }
            )
        if len(contextNotes) >= 240:
            break
    return contextNotes


def _buildScoreMetadata(graph: CandidateNoteGraph, preset: InstrumentationPreset) -> dict[str, Any]:
    return {
        "preset": preset.name,
        "tempo_bpm": round(graph.tempoBpm, 2),
        "time_signature": f"{graph.timeSigNum}/{graph.timeSigDen}",
        "key_fifths": graph.keyFifths,
        "key_mode": graph.keyMode,
        "duration_sec": round(graph.durationSec, 3),
        "total_notes": len(graph.notes),
        "pedal_spans": len(graph.pedals),
        "tempo_changes": [
            {"measure": tc.measureNumber, "bpm": round(tc.tempoBpm, 1), "label": tc.label}
            for tc in graph.tempoChanges[:12]
        ],
        "form_markers": [
            {"measure": fm.measureNumber, "type": fm.markerType, "label": fm.label}
            for fm in graph.formMarkers[:12]
        ],
        "existing_expressions": [
            {"measure": ex.measureNumber, "text": ex.text}
            for ex in graph.expressions[:12]
        ],
    }


def _attachOptionalContext(
    payload: dict[str, Any],
    topFlagged: list[ResidualBar],
    songDna: SongDNAProfile | None,
    eigenAnomalies: dict[str, Any] | None,
    dnaHarmonicJudgments: list[dict[str, Any]] | None,
    motifAnchorComparisons: list[dict[str, Any]] | None,
) -> None:
    if songDna is not None:
        from engine.dna.DNABridge import buildDnaPromptContext

        payload["song_dna"] = buildDnaPromptContext(
            songDna,
            flaggedMeasures=[b.measureNumber for b in topFlagged],
        )
    if eigenAnomalies is not None:
        payload["eigen_anomalies"] = eigenAnomalies
    if dnaHarmonicJudgments:
        payload["dna_harmonic_judgments"] = dnaHarmonicJudgments[:24]
    if motifAnchorComparisons:
        payload["motif_anchor_comparisons"] = motifAnchorComparisons[:10]


def buildSymbolicRefinerPayload(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    flaggedBars: list[ResidualBar] | None = None,
    maxFlaggedBars: int = 8,
    songDna: SongDNAProfile | None = None,
    eigenAnomalies: dict[str, Any] | None = None,
    dnaHarmonicJudgments: list[dict[str, Any]] | None = None,
    motifAnchorComparisons: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Serialize ONLY compact symbolic score metadata, out-of-range notes, and flagged bars."""
    instMap = {i.id: i for i in preset.instruments}
    barsSource = flaggedBars if flaggedBars is not None else [b for b in graph.residualBars if b.flagged]
    topFlagged = sorted(barsSource, key=lambda b: -b.cqtResidual)[: max(1, maxFlaggedBars)]
    topFlagged.sort(key=lambda b: b.measureNumber)

    outOfRange = _collectOutOfRangeNotes(graph, instMap)
    # Collect compact symbolic note context ONLY around flagged bars (plus first 2 bars for expression context)
    contextNotes = _collectContextNotes(graph, topFlagged, bool(outOfRange))

    payload: dict[str, Any] = {
        "score": _buildScoreMetadata(graph, preset),
        "instruments": [
            {
                "id": i.id,
                "name": i.name,
                "family": i.family,
                "midi_min": i.midiMin,
                "midi_max": i.midiMax,
            }
            for i in preset.instruments
        ],
        "out_of_range_notes": outOfRange,
        "flagged_bars": [
            {
                "measure_number": b.measureNumber,
                "start_sec": round(b.startSec, 3),
                "end_sec": round(b.endSec, 3),
                "cqt_residual": round(b.cqtResidual, 4),
                "confidence": round(b.confidence, 4),
            }
            for b in topFlagged
        ],
        "context_notes": contextNotes,
    }
    _attachOptionalContext(
        payload,
        topFlagged,
        songDna,
        eigenAnomalies,
        dnaHarmonicJudgments,
        motifAnchorComparisons,
    )
    assertZeroAudioEgress(payload)
    return payload


from engine.refiner.PatchApplier import applySymbolicPatches as applySymbolicPatches  # noqa: E402, F401
