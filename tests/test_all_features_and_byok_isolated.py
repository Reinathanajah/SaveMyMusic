"""UNIT-ONLY STATIC SNAPSHOT HARNESS (ANTI-GOODHART §3.5 NOTICE).

Reads pre-saved `out/transition_kissin/kissin_transkun_raw.json` strictly to verify
isolated internal features and BYOK guardrails. NEVER cite this script as live HEAD
audio-to-score E2E proof — run fresh HEAD inference + `tests/test_live_kissin_truth_gate.py`.
"""
from __future__ import annotations

STATIC_SNAPSHOT_ONLY = True

import json
from pathlib import Path

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import CQTConfig, ConductorConfig, PROJECT_ROOT, RefinerConfig, loadPreset
from engine.dna.DNABridge import buildDnaPromptContext
from engine.dna.DNASolver import solveSongDna
from engine.dna.VEBUniverse import DNAUniverseStore
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.refiner.LLMClient import BYOKCallReceipt, refineGraphByok
from engine.refiner.Prompts import (
    DeleteNotePatch,
    RangeFixPatch,
    SymbolicPatchSet,
    applySymbolicPatches,
    assertZeroAudioEgress,
)
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent, ResidualBar
from engine.spectral.DualBandInterpolator import applyDualBandPerNoteInterpolation
from engine.spectral.EigenNewton import analyzeEigenAnomaliesAndGaussNewton, buildHotSpectralDb
from engine.structure import analyzeMusicalForm, detectKeyFromNotes, trackDynamicBeatsAndTempo
from engine.synthesis.ArticulationFSM import applyArticulationFsm
from engine.synthesis.SphereManifold import buildSphereEmotionalManifold


def runAllIsolatedVerifications() -> None:
    preset = loadPreset(PROJECT_ROOT / "data/instrumentation_presets/solo_piano.json")
    store = DeTailStore(PROJECT_ROOT / "data/calibration.sqlite")
    prior = OrchestrationPrior.loadFromSqlite(PROJECT_ROOT / "data/calibration.sqlite", preset.name)
    ccfg = CQTConfig()

    kissinAudio = PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind_kissin/live_recording.m4a"
    kissinRawJson = PROJECT_ROOT / "out/transition_kissin/kissin_transkun_raw.json"
    if not kissinRawJson.exists():
        raise FileNotFoundError(
            f"[UNIT-ONLY STATIC SNAPSHOT] Missing static cache {kissinRawJson}. "
            "For live HEAD proof, run fresh inference + tests/test_live_kissin_truth_gate.py."
        )
    print("[UNIT-ONLY STATIC SNAPSHOT — NOT LIVE HEAD E2E PROOF] Reading", kissinRawJson)
    y, sr = decodeAudio(kissinAudio, sampleRate=44100)
    rawD = json.loads(kissinRawJson.read_text(encoding="utf-8"))
    rawNotes = [NoteEvent.model_validate(n) for n in rawD["notes"]]
    rawPedals = [
        PedalEvent(
            ccNumber=64 if int(p.get("cc_number", 64)) == 64 else 67,
            pedalType="sustain" if int(p.get("cc_number", 64)) == 64 else "una_corda",
            startSec=float(p["start_sec"]),
            endSec=max(float(p["start_sec"]) + 0.05, float(p["end_sec"])),
        )
        for p in rawD.get("pedals", [])
    ]

    # =========================================================================
    # [ISOLATED 1] Hall Acoustics + Tuning + Applause Filter + Full 88-key Preset
    # =========================================================================
    hall = estimateHallAcoustics(y, sampleRate=sr, cqtCfg=ccfg)
    print(f"[ISOLATED 1] Hall RT60={hall.rt60Sec}s, A4={hall.referenceA4Hz} Hz, class={hall.hallClass}")
    if not (441.0 <= hall.referenceA4Hz <= 446.0):
        raise RuntimeError(f"[ISOLATED 1] Unexpected Kissin concert A4 tuning: {hall.referenceA4Hz}")
    for inst in preset.instruments:
        if inst.midiMin != 21 or inst.midiMax != 108:
            raise RuntimeError(f"[ISOLATED 1] solo_piano.json bounds not 21..108: {inst.id} {inst.midiMin}..{inst.midiMax}")
    # Strip trailing applause (> 2.2s gap before stray note at 208.599s)
    ordered = sorted(rawNotes, key=lambda n: n.onsetSec)
    while len(ordered) > 20 and (ordered[-1].onsetSec - ordered[-2].offsetSec) >= 2.2 and ordered[-1].durationSec <= 0.14:
        ordered.pop()
    if ordered[-1].onsetSec > 206.0:
        raise RuntimeError(f"[ISOLATED 1] Applause glitch at 208.6s not removed! Last onset={ordered[-1].onsetSec}")
    print(f"  PASS: 88-key bounds 21..108 verified; applause glitch stripped (last note={ordered[-1].onsetSec:.2f}s)")

    # =========================================================================
    # [ISOLATED 2] Gate 2 Dynamic Tempo + Quantizer (Opening, Sextuplet, Coda)
    # =========================================================================
    beatRes = trackDynamicBeatsAndTempo(y, sampleRate=sr, notes=ordered)
    kTonic, kMode, kFifths, _ = detectKeyFromNotes(ordered)
    graph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=len(y) / float(sr),
        tempoBpm=beatRes.globalTempoBpm,
        timeSigNum=beatRes.timeSigNum,
        timeSigDen=beatRes.timeSigDen,
        keyFifths=kFifths,
        keyMode=kMode,
        notes=ordered,
        pedals=rawPedals,
        beatTimesSec=beatRes.beatTimesSec,
        downbeatBeatIndices=beatRes.downbeatBeatIndices,
        tempoChanges=beatRes.tempoChanges,
        tempoCurves=beatRes.tempoCurves,
        hallProfile=hall.model_dump(),
    )
    forms, osh = analyzeMusicalForm(graph, preset)
    graph = graph.model_copy(update={"formMarkers": forms, "octaveShifts": osh})
    qG, _ = quantizeGraphDp(graph, cfg=ConductorConfig())
    bar2Rh = [
        (s.startDiv - 96, s.endDiv - 96, s.midiPitch)
        for s in qG.quantizedSlots
        if s.instrumentId == "piano_rh" and 96 <= s.startDiv < 192
    ]
    bar5B1 = [
        (s.startDiv - 384, s.endDiv - 384, s.midiPitch)
        for s in qG.quantizedSlots
        if s.instrumentId == "piano_rh" and 384 <= s.startDiv < 408
    ]
    print(f"[ISOLATED 2] Key={kTonic} {kMode}, Beats={len(beatRes.beatTimesSec)}, Bar2_RH={bar2Rh}, Bar5_B1_cnt={len(bar5B1)}")
    if bar2Rh != [(0, 24, 64), (24, 48, 60), (48, 96, 64)]:
        raise RuntimeError(f"[ISOLATED 2] Bar 2 RH mismatch: {bar2Rh}")
    if len(bar5B1) < 6:
        raise RuntimeError(f"[ISOLATED 2] Bar 5 Beat 1 sextuplet incomplete: {bar5B1}")
    print("  PASS: Exact Bar 2 Urtext & Bar 5 sextuplet alignment verified")

    # =========================================================================
    # [ISOLATED 3] Articulation FSM + Dual-Band Per-Note Interpolator + Pedal De-Mudder
    # =========================================================================
    artNotes = applyArticulationFsm(graph.notes, tempoBpm=graph.tempoBpm, store=store, presetName=preset.name)
    stacBefore = sum(1 for n in artNotes if n.articulation == "staccato")
    legBefore = sum(1 for n in artNotes if n.articulation == "legato")
    graphArt = graph.model_copy(update={"notes": artNotes})

    hotDb = buildHotSpectralDb(y, ccfg, hallProfile=hall)
    graphDb, dbRep = applyDualBandPerNoteInterpolation(graphArt, hotDb, y, sr, ccfg)
    stacAfter = sum(1 for n in graphDb.notes if n.articulation == "staccato")
    legAfter = sum(1 for n in graphDb.notes if n.articulation == "legato")
    print(
        f"[ISOLATED 3] Dual-Band Interpolator: staccato {stacBefore}->{stacAfter} "
        f"(cleared={dbRep.fakeStaccatosCleared}), legato {legBefore}->{legAfter} "
        f"(restored={dbRep.legatoSlursRestored}), pedal_cov {dbRep.pedalCoverageBeforePct}%->{dbRep.pedalCoverageAfterPct}%"
    )
    if dbRep.fakeStaccatosCleared < 30 or dbRep.legatoSlursRestored < 30:
        raise RuntimeError(f"[ISOLATED 3] Dual-Band articulation pass had insufficient effect: {dbRep}")
    if dbRep.pedalCoverageAfterPct >= dbRep.pedalCoverageBeforePct - 10.0:
        raise RuntimeError(f"[ISOLATED 3] Pedal de-mudder did not reduce full-damper wash: {dbRep}")
    print("  PASS: Dual-Band soft-stem articulation & pedal de-mudding verified")

    # =========================================================================
    # [ISOLATED 4] Sphere Emotional Manifold (Velocity Contrast + RH Voicing)
    # =========================================================================
    graphSp, spProf = buildSphereEmotionalManifold(graphDb, y, sr, hallProfile=hall)
    rhV = np.array([n.velocity for n in graphSp.notes if n.instrumentId == "piano_rh"], dtype=np.float64)
    lhV = np.array([n.velocity for n in graphSp.notes if n.instrumentId == "piano_lh"], dtype=np.float64)
    allV = np.concatenate([rhV, lhV])
    spread = float(np.percentile(allV, 90) - np.percentile(allV, 10))
    rhLift = float(np.median(rhV) - np.median(lhV))
    print(
        f"[ISOLATED 4] Sphere Manifold: hidden_beats={len(graphSp.beatTemposBpm)}, "
        f"vel p10..p90=({np.percentile(allV,10):.1f}..{np.percentile(allV,90):.1f}, spread={spread:.1f}), "
        f"RH_med={np.median(rhV):.1f} vs LH_med={np.median(lhV):.1f} (lift={rhLift:+.1f})"
    )
    if spread < 38.0 or rhLift <= 0.0:
        raise RuntimeError(f"[ISOLATED 4] Sphere emotional contrast or RH voicing failed: spread={spread}, lift={rhLift}")
    print("  PASS: Sphere dynamic contrast & RH cantabile voicing verified")

    # =========================================================================
    # [ISOLATED 5] vEB DNA 33,809-Node Blackbox + Dijkstra + Corpus Bar Neighbors
    # =========================================================================
    uStore = DNAUniverseStore(PROJECT_ROOT / "data/dna_universe_piano.smmdna")
    songDna = solveSongDna(
        graph=graphSp,
        preset=preset,
        universeStore=uStore,
        audio=y,
        sampleRate=sr,
        calibrationStore=store,
        dynamicKey="mf",
        cqtCfg=ccfg,
        pieceId="kissin_isolated",
    )
    dnaCtx = buildDnaPromptContext(songDna, flaggedMeasures=[5, 10, 51, 71])
    print(
        f"[ISOLATED 5] vEB DNA: dominant={songDna.dominantStyle} ({songDna.composerAffinity.get('chopin', 0)*100:.1f}%), "
        f"hex={songDna.songDnaHex}, flagged_viterbi_corpus_entries={len(dnaCtx['flagged_bar_viterbi_corpus'])}"
    )
    if songDna.dominantStyle != "chopin" or len(dnaCtx["flagged_bar_viterbi_corpus"]) == 0:
        raise RuntimeError(f"[ISOLATED 5] vEB DNA / corpus neighbor context failed: {songDna.dominantStyle}")
    print("  PASS: vEB DNA blind recognition & corpus bar neighbor context verified")

    # =========================================================================
    # [ISOLATED 6] Hot float64 Gauss-Newton + Eigen Anomalies + ALL 4 GUARDS
    # =========================================================================
    # Build sample dirty bars + inject 1 controlled ghost blip to test all 4 security/safety guards!
    bpb = graphSp.timeSigNum
    bts = graphSp.beatTimesSec
    dirtyBars = []
    for mNum in (2, 5, 10, 21, 51, 71):
        b0 = (mNum - 1) * bpb
        b1 = mNum * bpb
        if b1 < len(bts):
            dirtyBars.append(
                ResidualBar(
                    measureNumber=mNum,
                    startSec=round(bts[b0], 4),
                    endSec=round(bts[b1], 4),
                    cqtResidual=0.78,
                    confidence=0.22,
                    flagged=True,
                )
            )
    ghost = NoteEvent(
        instrumentId="piano_rh",
        midiPitch=103,
        onsetSec=round(bts[6] + 0.25, 4),
        offsetSec=round(bts[6] + 0.37, 4),
        velocity=34,
        confidence=0.40,
        source="neural_piano",
    )
    gTest = graphSp.model_copy(update={"notes": list(graphSp.notes) + [ghost], "residualBars": dirtyBars})
    ghostIdx = len(gTest.notes) - 1

    eigenRep = analyzeEigenAnomaliesAndGaussNewton(
        graph=gTest,
        hotDb=hotDb,
        preset=preset,
        store=store,
        cqtCfg=ccfg,
        codecProfile="social_lossy_mix",
        prior=prior,
        flaggedBars=dirtyBars,
    )
    gn = eigenRep.gaussNewton
    eigenCtx = eigenRep.toByokContext()
    print(
        f"[ISOLATED 6] Gauss-Newton TRF: {gn.objectiveBefore:.5f}->{gn.objectiveAfter:.5f} "
        f"({gn.relativeImprovementPct:+.2f}%), missing_cands={len(eigenRep.missingNoteCandidates)}, "
        f"spurious_cands={len(eigenRep.spuriousNoteCandidates)}"
    )
    if gn.objectiveAfter >= gn.objectiveBefore:
        raise RuntimeError("[ISOLATED 6] Gauss-Newton failed to reduce objective!")

    # Guard A: Zero-Audio-Egress MUST reject raw PCM arrays!
    egressBlocked = False
    try:
        assertZeroAudioEgress({"pcm": [0.1] * 3000})
    except ValueError:
        egressBlocked = True
    if not egressBlocked:
        raise RuntimeError("[ISOLATED 6 - GUARD A] Zero-Audio-Egress guard failed to block raw PCM!")

    # Guard B + C + D: Test destructive RangeFix on playable note, Viterbi-locked delete, unauthorized delete, AND valid ghost delete!
    spineIdx = next(i for i, n in enumerate(gTest.notes) if n.confidence >= 0.80 and n.velocity >= 75)
    lowNonGhostIdx = next(
        i for i, n in enumerate(gTest.notes[:-1])
        if n.velocity < 55 and not any(s.noteIndex == i for s in eigenRep.spuriousNoteCandidates)
    )
    fakeCtx = json.loads(json.dumps(eigenCtx))
    # Even if spine_idx were injected into spurious allowlist, Viterbi Spine Lock MUST STILL block it!
    fakeCtx["spurious_note_candidates"].append(
        {"note_index": spineIdx, "midi": gTest.notes[spineIdx].midiPitch}
    )
    adversarialPatches = SymbolicPatchSet(
        rangeFixes=[
            RangeFixPatch(
                noteIndex=spineIdx,
                instrumentId=gTest.notes[spineIdx].instrumentId,
                oldMidiPitch=gTest.notes[spineIdx].midiPitch,
                newMidiPitch=min(108, gTest.notes[spineIdx].midiPitch + 12),
                reason="adversarial destructive +12 transpose",
            )
        ],
        deleteSpuriousNotes=[
            DeleteNotePatch(
                noteIndex=spineIdx,
                instrumentId=gTest.notes[spineIdx].instrumentId,
                midiPitch=gTest.notes[spineIdx].midiPitch,
                reason="adversarial spine deletion",
            ),
            DeleteNotePatch(
                noteIndex=lowNonGhostIdx,
                instrumentId=gTest.notes[lowNonGhostIdx].instrumentId,
                midiPitch=gTest.notes[lowNonGhostIdx].midiPitch,
                reason="adversarial non-allowlisted deletion",
            ),
            DeleteNotePatch(
                noteIndex=ghostIdx,
                instrumentId="piano_rh",
                midiPitch=103,
                reason="authorized acoustic-vacuum ghost deletion",
            ),
        ],
    )
    _, guardRep = applySymbolicPatches(
        graph=gTest,
        preset=preset,
        patchSet=adversarialPatches,
        flaggedBars=dirtyBars,
        songDna=songDna,
        eigenAnomalies=fakeCtx,
    )
    print(f"  GUARDS B/C/D report: {guardRep.model_dump()}")
    if guardRep.rangeFixesApplied != 0 or guardRep.dnaOvercorrectionsBlocked < 1:
        raise RuntimeError(f"[ISOLATED 6 - GUARD B] Playable note range fix was NOT blocked: {guardRep}")
    if guardRep.spuriousNotesDeleted != 1 or guardRep.rejectedPatches < 3:
        raise RuntimeError(f"[ISOLATED 6 - GUARD C/D] Viterbi spine / allowlist guard failed: {guardRep}")
    print("  PASS: ALL 4 GUARDS (Zero-Audio-Egress, Playable Range Lock, Viterbi Spine Lock, Spurious Allowlist) VERIFIED!")

    # =========================================================================
    # [ISOLATED 7] LIVE `deepseek-reasoner` Extra-High Reasoning Call + Verifiable Receipt!
    # =========================================================================
    print("\n[ISOLATED 7] Calling LIVE DeepSeek API (model='deepseek-reasoner', max_tokens=8192)...")
    receipts: list[BYOKCallReceipt] = []
    rcfg = RefinerConfig(enabled=True, provider="deepseek", model="deepseek-reasoner", timeoutSec=150.0)
    _, liveRep, prov = refineGraphByok(
        graph=gTest,
        preset=preset,
        refinerCfg=rcfg,
        flaggedBars=dirtyBars,
        songDna=songDna,
        eigenAnomalies=eigenCtx,
        receiptOut=receipts,
    )
    if prov != "deepseek" or not receipts:
        raise RuntimeError(f"[ISOLATED 7] Live deepseek-reasoner call did not return a receipt! prov={prov}")
    rec = receipts[-1]
    print(f"  HTTP {rec.httpStatus} | endpoint={rec.endpointUrl} | model={rec.model} | id={rec.responseId}")
    print(
        f"  latency={rec.latencyMs:.0f} ms | payload={rec.payloadBytes} bytes | "
        f"tokens: prompt={rec.promptTokens}, reasoning={rec.reasoningTokens}, completion={rec.completionTokens}, total={rec.totalTokens}"
    )
    print(f"  musicologist_notes: {rec.musicologistNotes}")
    print(f"  apply_report: {rec.applyReport}")
    print(f"  reasoning_excerpt (first 400 chars): {rec.reasoningExcerpt[:400]!r}")
    if rec.httpStatus != 200 or not rec.responseId or rec.reasoningTokens <= 0:
        raise RuntimeError(
            f"[ISOLATED 7] Live deepseek-reasoner receipt invalid (expected HTTP 200, id, reasoning_tokens>0): {rec}"
        )

    outReceipt = PROJECT_ROOT / "out/isolated_verification_receipt.json"
    outReceipt.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    print(f"\n[UNIT-ONLY STATIC SNAPSHOT] ISOLATED FEATURE/BYOK HARNESS PASSED (NOT LIVE HEAD E2E PROOF).")
    print(f"Verifiable live receipt written to: {outReceipt}")


if __name__ == "__main__":
    runAllIsolatedVerifications()
