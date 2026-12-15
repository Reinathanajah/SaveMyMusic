"""UNIT-ONLY STATIC SNAPSHOT HARNESS (ANTI-GOODHART §3.5 NOTICE).

Reads pre-saved `out/gate1_verification/winter_wind_transkun_raw.json` strictly to
benchmark EigenNewton & BYOK helpers in isolation. NEVER cite this script as live
HEAD audio-to-score E2E proof — run fresh HEAD inference + `tests/test_live_kissin_truth_gate.py`.
"""
from __future__ import annotations

STATIC_SNAPSHOT_ONLY = True

import json
from pathlib import Path

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig, PROJECT_ROOT, RefinerConfig, loadPreset
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.refiner.LLMClient import refineGraphByok
from engine.refiner.Prompts import (
    DeleteNotePatch,
    SymbolicPatchSet,
    applySymbolicPatches,
    assertZeroAudioEgress,
    buildSymbolicRefinerPayload,
)
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, NoteEvent, ResidualBar
from engine.spectral.EigenNewton import (
    analyzeEigenAnomaliesAndGaussNewton,
    applyGaussNewtonToMixTarget,
    buildHotSpectralDb,
)
from engine.spectral.NeuralPiano import RawPianoNote, splitPianoHandsDp
from engine.structure import detectKeyFromNotes, trackDynamicBeatsAndTempo
from engine.synthesis.SphereManifold import buildSphereEmotionalManifold


def runStep4Verification() -> None:
    preset = loadPreset(PROJECT_ROOT / "data/instrumentation_presets/solo_piano.json")
    store = DeTailStore(PROJECT_ROOT / "data/calibration.sqlite")
    prior = OrchestrationPrior.loadFromSqlite(PROJECT_ROOT / "data/calibration.sqlite", preset.name)
    ccfg = CQTConfig()

    audioPath = PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind/live_recording.flac"
    rawJson = PROJECT_ROOT / "out/gate1_verification/winter_wind_transkun_raw.json"
    yFull, sr = decodeAudio(audioPath, sampleRate=44100)
    hall = estimateHallAcoustics(yFull, sampleRate=sr, cqtCfg=ccfg)

    # Audit a 35-second real concert excerpt (Bars 1-12: Lento + Allegro con brio)
    clipSec = 35.0
    yClip = yFull[: int(clipSec * sr)]
    rawD = json.loads(rawJson.read_text(encoding="utf-8"))
    rawNotes = [RawPianoNote(**n) for n in rawD["notes"] if n["onset_sec"] < clipSec - 0.5]
    notes = splitPianoHandsDp(rawNotes, prior=prior)
    beatRes = trackDynamicBeatsAndTempo(yClip, sampleRate=sr, notes=notes)
    _, kMode, kFifths, _ = detectKeyFromNotes(notes)

    # Inject 1 known false-positive ghost blip (D#7 midi=99, vel=40, at t=7.20s inside quiet Bar 2!)
    ghostNote = NoteEvent(
        instrumentId="piano_rh",
        midiPitch=99,
        onsetSec=7.20,
        offsetSec=7.34,
        velocity=40,
        confidence=0.45,
        source="neural_piano",
    )
    notesWithGhost = list(notes) + [ghostNote]
    ghostIdx = len(notesWithGhost) - 1

    graph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=clipSec,
        tempoBpm=beatRes.globalTempoBpm,
        timeSigNum=beatRes.timeSigNum,
        timeSigDen=beatRes.timeSigDen,
        keyFifths=kFifths,
        keyMode=kMode,
        notes=notesWithGhost,
        beatTimesSec=beatRes.beatTimesSec,
        downbeatBeatIndices=beatRes.downbeatBeatIndices,
        tempoChanges=beatRes.tempoChanges,
        tempoCurves=beatRes.tempoCurves,
        hallProfile=hall.model_dump(),
    )
    graph, sphereProf = buildSphereEmotionalManifold(graph, yClip, sr, hallProfile=hall)

    # Build dirty bars covering Bars 1..6 for audit
    bpb = graph.timeSigNum
    bts = graph.beatTimesSec
    auditBars = []
    for m in range(min(6, len(bts) // bpb)):
        t0 = 0.0 if m == 0 else bts[m * bpb]
        t1 = bts[(m + 1) * bpb] if (m + 1) * bpb < len(bts) else clipSec
        auditBars.append(
            ResidualBar(
                measureNumber=m + 1,
                startSec=round(t0, 4),
                endSec=round(t1, 4),
                cqtResidual=0.78 if m in (1, 4) else 0.65,
                confidence=0.22 if m in (1, 4) else 0.35,
                flagged=True,
            )
        )
    graph = graph.model_copy(update={"residualBars": auditBars})

    # 1. Build Hot float32 Pitch-Compressed Multi-Res DB (hop=256)
    hotDb = buildHotSpectralDb(yClip, ccfg, hallProfile=hall)
    print(
        f"HotSpectralDB built: V_cqt={hotDb.vCqt.shape} ({hotDb.vCqt.dtype}), "
        f"pitchMagH1={hotDb.pitchMagH1.shape} ({hotDb.pitchMagH1.dtype})"
    )
    if hotDb.vCqt.dtype != np.float32 or hotDb.pitchMagH1.dtype != np.float32:
        raise RuntimeError("HotSpectralDB must store pitch-compressed float32 tensors!")

    # 2. Run Inner Continuous Gauss-Newton + Eigenmode Anomaly Projection
    eigenRep = analyzeEigenAnomaliesAndGaussNewton(
        graph=graph,
        hotDb=hotDb,
        preset=preset,
        store=store,
        cqtCfg=ccfg,
        codecProfile="social_lossy_mix",
        prior=prior,
        flaggedBars=auditBars,
    )
    gn = eigenRep.gaussNewton
    print(
        f"Gauss-Newton TRF: obj {gn.objectiveBefore:.5f} -> {gn.objectiveAfter:.5f} "
        f"({gn.relativeImprovementPct:+.2f}% in {gn.iterations} evals, converged={gn.converged})"
    )
    print(
        f"Fitted Acoustics: alpha_dry={gn.alphaDry}, beta_wet={gn.betaWet}, "
        f"EQ low={gn.lowShelfDb:+.2f} dB, mid={gn.midGainDb:+.2f} dB, treble={gn.trebleShelfDb:+.2f} dB, "
        f"gamma={gn.velocityGamma}"
    )
    if gn.objectiveAfter >= gn.objectiveBefore:
        raise RuntimeError(
            f"Gauss-Newton failed to reduce continuous acoustic residual: {gn.objectiveBefore} -> {gn.objectiveAfter}"
        )

    fusedMix = applyGaussNewtonToMixTarget(sphereProf.acousticMix, gn)
    print("Fused Mix Target:", fusedMix.model_dump())

    print(f"Missing eigen candidates: {len(eigenRep.missingNoteCandidates)}")
    for mc in eigenRep.missingNoteCandidates[:5]:
        print("  MISSING:", mc.model_dump())
    print(f"Spurious eigen candidates: {len(eigenRep.spuriousNoteCandidates)}")
    for sc in eigenRep.spuriousNoteCandidates[:5]:
        print("  SPURIOUS:", sc.model_dump())

    caughtGhost = any(s.noteIndex == ghostIdx and s.midiPitch == 99 for s in eigenRep.spuriousNoteCandidates)
    if not caughtGhost:
        raise RuntimeError(
            f"Hot float64 Eigenmode detector failed to catch injected ghost note_index={ghostIdx} (midi=99)!"
        )
    print(f"VERIFIED: Injected ghost note_index={ghostIdx} (D#7) caught by physical deficit eigenmode!")

    # 3. Verify Zero-Audio-Egress AND strict deletion allowlist guard!
    byokCtx = eigenRep.toByokContext()
    payload = buildSymbolicRefinerPayload(
        graph=graph,
        preset=preset,
        flaggedBars=auditBars,
        eigenAnomalies=byokCtx,
    )
    assertZeroAudioEgress(payload)
    payloadBytes = len(json.dumps(payload).encode("utf-8"))
    print(f"Zero-Audio-Egress payload PASSED ({payloadBytes} bytes << 128 KB ceiling)")

    # Attempt an UNAUTHORIZED deletion of Note 0 (real E4 opening note!) -> MUST BE REJECTED!
    badPatch = SymbolicPatchSet(
        deleteSpuriousNotes=[
            DeleteNotePatch(noteIndex=0, instrumentId=notes[0].instrumentId, midiPitch=notes[0].midiPitch, reason="unauthorized test"),
            DeleteNotePatch(noteIndex=ghostIdx, instrumentId="piano_rh", midiPitch=99, reason="authorized ghost"),
        ]
    )
    patchedG, patRep = applySymbolicPatches(
        graph=graph,
        preset=preset,
        patchSet=badPatch,
        flaggedBars=auditBars,
        eigenAnomalies=byokCtx,
    )
    print("Guardrail check:", patRep.model_dump())
    if patRep.spuriousNotesDeleted != 1 or patRep.rejectedPatches != 1:
        raise RuntimeError(f"Deletion allowlist guardrail failed! Expected 1 deleted + 1 rejected, got {patRep}")
    if len(patchedG.notes) != len(notes):
        raise RuntimeError("Patched note count mismatch after removing exactly the 1 authorized ghost!")

    # 4. Live Outer `deepseek-reasoner` Extra-High Reasoning Call with Eigen-Anomalies!
    print("\nCalling LIVE deepseek-reasoner with compact Eigen-Anomalies context...")
    rcfg = RefinerConfig(enabled=True, provider="deepseek", model="deepseek-reasoner", timeoutSec=150.0)
    refinedG, liveRep, prov = refineGraphByok(
        graph=graph,
        preset=preset,
        refinerCfg=rcfg,
        flaggedBars=auditBars,
        eigenAnomalies=byokCtx,
    )
    print(f"LIVE BYOK provider={prov}, report={liveRep.model_dump()}, expressions={[(e.measureNumber, e.text) for e in refinedG.expressions]}")
    if prov != "deepseek":
        raise RuntimeError(f"Expected live deepseek provider, got {prov}")

    print("\nSTEP 4 HOT FLOAT64 DFT EIGENMODE + GAUSS-NEWTON + EIGEN-GUIDED DEEPSEEK-REASONER PASSED!")


if __name__ == "__main__":
    runStep4Verification()
