from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import httpx
import pytest

from engine.Config import RefinerConfig, loadPreset
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.refiner.LLMClient import (
    callByokSymbolicRefiner,
    listConfiguredByokProviders,
    refineGraphByok,
    resolveByokProviderAndKey,
)
from engine.refiner.Prompts import (
    ExpressionTextPatch,
    InpaintNotePatch,
    RangeFixPatch,
    SymbolicPatchSet,
    applySymbolicPatches,
    assertZeroAudioEgress,
    buildSymbolicRefinerPayload,
)
from engine.Schema import CandidateNoteGraph, NoteEvent, ResidualBar


def test_zero_audio_egress_security_guard() -> None:
    chamber = loadPreset("chamber_strings")
    graph = CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="violin", midiPitch=50, onsetSec=0.0, offsetSec=1.0)],
        residualBars=[
            ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.45, confidence=0.55, flagged=True)
        ],
    )
    payload = buildSymbolicRefinerPayload(graph, chamber)
    assertZeroAudioEgress(payload)
    assert len(payload["out_of_range_notes"]) == 1
    assert len(payload["flagged_bars"]) == 1

    # Forbidden audio fields, binary bytes, and large PCM arrays MUST raise ValueError
    with pytest.raises(ValueError, match="Zero-audio-egress"):
        assertZeroAudioEgress({"score": {}, "raw_audio": "base64..."})
    with pytest.raises(ValueError, match="Zero-audio-egress"):
        assertZeroAudioEgress({"score": {"blob": b"\x00\x01\x02"}})
    with pytest.raises(ValueError, match="Zero-audio-egress"):
        assertZeroAudioEgress({"data": [0.1] * 3000})


def test_symbolic_patch_validation_and_safe_rejection() -> None:
    chamber = loadPreset("chamber_strings")
    flagged = [
        ResidualBar(measureNumber=2, startSec=2.0, endSec=4.0, cqtResidual=0.52, confidence=0.48, flagged=True),
    ]
    graph = CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[
            # Index 0: Violin out of range (MIDI 50 < 55)
            NoteEvent(instrumentId="violin", midiPitch=50, onsetSec=0.0, offsetSec=1.9),
            # Index 1: Bar 2 Violin G5
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=2.0, offsetSec=3.9),
            # Index 2: Bar 2 Cello C3
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=2.0, offsetSec=3.9),
        ],
        residualBars=[
            ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.12, confidence=0.88, flagged=False),
            flagged[0],
        ],
    )

    patchSet = SymbolicPatchSet(
        rangeFixes=[
            # Valid fix: 50 -> 62 (D4, inside Violin 55..93)
            RangeFixPatch(noteIndex=0, instrumentId="violin", oldMidiPitch=50, newMidiPitch=62, reason="Octave up"),
            # Invalid fix: 40 still out of Violin range -> MUST be rejected
            RangeFixPatch(noteIndex=1, instrumentId="violin", oldMidiPitch=79, newMidiPitch=40, reason="Bad"),
        ],
        inpaintedNotes=[
            # Valid inpaint inside flagged bar 2: Viola E4 (64)
            InpaintNotePatch(measureNumber=2, instrumentId="viola", midiPitch=64, onsetSec=2.0, offsetSec=3.8, dynamic="mp"),
            # Invalid inpaint into clean UNFLAGGED bar 1 -> MUST be rejected
            InpaintNotePatch(measureNumber=1, instrumentId="viola", midiPitch=64, onsetSec=0.0, offsetSec=1.8, dynamic="mp"),
            # Invalid duplicate of existing Cello C3 in bar 2 -> MUST be rejected
            InpaintNotePatch(measureNumber=2, instrumentId="cello", midiPitch=48, onsetSec=2.0, offsetSec=3.8, dynamic="mf"),
        ],
        expressions=[
            ExpressionTextPatch(measureNumber=1, instrumentId="violin", text="espressivo"),
            ExpressionTextPatch(measureNumber=2, instrumentId="unknown_inst", text="dolce"),  # rejected
        ],
        musicologistNotes="Fixed Violin D3 range and restored masked Viola E4 in bar 2.",
    )

    updated, report = applySymbolicPatches(graph, chamber, patchSet)
    assert report.rangeFixesApplied == 1
    assert report.inpaintedNotesAdded == 1
    assert report.expressionsAdded == 1
    assert report.rejectedPatches == 4

    assert any(n.instrumentId == "violin" and n.midiPitch == 62 and n.source == "refiner" for n in updated.notes)
    assert any(n.instrumentId == "viola" and n.midiPitch == 64 and n.source == "refiner" for n in updated.notes)
    assert len(updated.expressions) == 1 and updated.expressions[0].text == "espressivo"


def test_byok_all_four_providers_mock_transport(tmp_path: Path) -> None:
    chamber = loadPreset("chamber_strings")
    envFile = tmp_path / ".env"
    envFile.write_text("DEEPSEEK_API_KEY=sk-test-dummy-not-real\n", encoding="utf-8")

    # Auto-resolution prioritizes DeepSeek when configured
    prov, key = resolveByokProviderAndKey("auto", envPath=envFile)
    assert prov == "deepseek" and key == "sk-test-dummy-not-real"
    assert listConfiguredByokProviders(envPath=envFile) == ["deepseek"]

    samplePatchJson = json.dumps(
        {
            "range_fixes": [
                {"note_index": 0, "instrument_id": "violin", "old_midi_pitch": 50, "new_midi_pitch": 62, "reason": "Playable"}
            ],
            "inpainted_notes": [],
            "expressions": [{"measure_number": 1, "instrument_id": "violin", "text": "dolce", "reason": "Lyrical"}],
            "musicologist_notes": "Clean fix.",
        }
    )

    seenUrls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seenUrls.append(str(request.url))
        body = json.loads(request.content.decode("utf-8"))
        # Verify zero raw audio bytes ever transmitted
        assert "raw_audio" not in request.content.decode("utf-8")
        if "deepseek.com" in str(request.url) or "openai.com" in str(request.url):
            assert request.headers["authorization"].startswith("Bearer ")
            return httpx.Response(200, json={"choices": [{"message": {"content": samplePatchJson}}]})
        if "generativelanguage.googleapis.com" in str(request.url):
            return httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": samplePatchJson}]}}]}
            )
        if "anthropic.com" in str(request.url):
            assert "x-api-key" in request.headers
            return httpx.Response(200, json={"content": [{"type": "text", "text": samplePatchJson}]})
        raise AssertionError(f"Unexpected URL: {request.url}")

    transport = httpx.MockTransport(handler)
    payload = {"score": {"preset": "chamber_strings"}, "out_of_range_notes": [], "flagged_bars": []}

    for pName in ("deepseek", "openai", "gemini", "anthropic"):
        ps = callByokSymbolicRefiner(
            payload=payload,
            provider=pName,  # type: ignore[arg-type]
            apiKey="dummy-key",
            transport=transport,
        )
        assert len(ps.rangeFixes) == 1 and ps.rangeFixes[0].newMidiPitch == 62
        assert ps.expressions[0].text == "dolce"

    assert any("api.deepseek.com/chat/completions" in u for u in seenUrls)
    assert any("api.openai.com/v1/chat/completions" in u for u in seenUrls)
    assert any("generativelanguage.googleapis.com" in u for u in seenUrls)
    assert any("api.anthropic.com/v1/messages" in u for u in seenUrls)


def test_live_deepseek_byok_symbolic_refinement_and_mscz(
    tmp_path: Path, musescore_bin: Path
) -> None:
    """
    LIVE DEEPSEEK API INTEGRATION TEST:
    Uses local `.env` DEEPSEEK_API_KEY (never logged) to verify real HTTPS symbolic-only
    refinement (fixing an out-of-range Violin D3=50 note + inspecting flagged bar 2)
    and exporting cleanly to MusicXML 4.0 + native `.mscz`.
    """
    if "deepseek" not in listConfiguredByokProviders():
        pytest.skip("DEEPSEEK_API_KEY not configured in local .env")

    chamber = loadPreset("chamber_strings")
    graph = CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=4.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=0,
        keyMode="major",
        notes=[
            # Deliberate out-of-range Violin note (MIDI 50 = D3, below Violin G3=55)
            NoteEvent(instrumentId="violin", midiPitch=50, onsetSec=0.0, offsetSec=1.9, dynamic="mf"),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=1.9, dynamic="mf"),
            # Flagged bar 2: C major outer voices (Violin G5=79, Cello C3=48), missing inner Viola third
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=2.0, offsetSec=3.9, dynamic="f"),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=2.0, offsetSec=3.9, dynamic="f"),
        ],
        residualBars=[
            ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.14, confidence=0.86, flagged=False),
            ResidualBar(measureNumber=2, startSec=2.0, endSec=4.0, cqtResidual=0.58, confidence=0.42, flagged=True),
        ],
    )

    rcfg = RefinerConfig(enabled=True, provider="deepseek", model="deepseek-chat", timeoutSec=45.0)
    updated, report, usedProvider = refineGraphByok(graph, chamber, refinerCfg=rcfg)

    print(
        f"\n[Live DeepSeek BYOK] provider={usedProvider}, range_fixes={report.rangeFixesApplied}, "
        f"inpainted={report.inpaintedNotesAdded}, expressions={report.expressionsAdded}, "
        f"rejected={report.rejectedPatches}, final_notes={[(n.instrumentId, n.midiPitch, n.source) for n in updated.notes]}"
    )

    assert usedProvider == "deepseek"
    # Out-of-range Violin MIDI 50 MUST be fixed into playable [55, 93] range by DeepSeek
    vlnSpec = chamber.byId("violin")
    vlnNotes = [n for n in updated.notes if n.instrumentId == "violin"]
    assert all(vlnSpec.midiMin <= n.midiPitch <= vlnSpec.midiMax for n in vlnNotes)
    assert report.rangeFixesApplied >= 1

    # Export refined score cleanly to MusicXML 4.0 and native MuseScore 4 .mscz
    xmlPath, msczPath = exportCandidateGraph(
        graph=updated,
        preset=chamber,
        outMusicxml=tmp_path / "deepseek_refined.musicxml",
        outMscz=tmp_path / "deepseek_refined.mscz",
        musescorePath=musescore_bin,
    )
    assert ET.parse(str(xmlPath)).getroot().attrib["version"] == "4.0"
    assert msczPath is not None and zipfile.is_zipfile(msczPath)
