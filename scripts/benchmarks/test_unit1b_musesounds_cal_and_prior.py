from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import calibratePresetMultiDynamic
from engine.Config import CalibrationConfig, CQTConfig, DATA_DIR, DEFAULT_CALIBRATION_DB, loadPreset
from engine.dna.ExternalFetcher import DEFAULT_SCALED_CORPUS_DIR
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import NoteEvent


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"UNIT 1B FAILURE: {msg}")


def _loadWinterWindGtSample(preset, maxNotes: int = 400) -> list[NoteEvent]:
    gtXml = DATA_DIR / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    _require(gtXml.exists(), f"Missing Winter Wind GT MusicXML: {gtXml}")
    tmpPrior = OrchestrationPrior("solo_piano")
    rawEvts = tmpPrior._extractEventsFromMusicxml(gtXml, preset)
    _require(len(rawEvts) >= maxNotes, f"Expected >= {maxNotes} GT events, got {len(rawEvts)}")
    notes: list[NoteEvent] = []
    for inst, pitch, onsetBeat in rawEvts[:maxNotes]:
        t0 = onsetBeat * 0.5
        notes.append(
            NoteEvent(
                instrumentId=inst,
                midiPitch=pitch,
                onsetSec=t0,
                offsetSec=t0 + 0.25,
                velocity=80,
                confidence=1.0,
            )
        )
    return notes


def runUnit1b(forceRebuild: bool = False) -> dict:
    tStart = time.perf_counter()
    cqtCfg = CQTConfig()
    pianoPreset = loadPreset("solo_piano")
    orchPreset = loadPreset("full_orchestra")
    store = DeTailStore(DEFAULT_CALIBRATION_DB)

    expectedPerDyn = sum((inst.midiMax - inst.midiMin + 1) for inst in pianoPreset.instruments)
    allKeysPresent = all(
        store.countTemplates("solo_piano", dynamic=(d if c == "none" else f"{d}@{c}")) == expectedPerDyn
        for c in ("none", "social_lossy_mix")
        for d in ("pp", "mf", "ff")
    )

    # 1. Multi-dynamic live MuseScore 4.7.8 (MuseSounds Core) calibration
    calT0 = time.perf_counter()
    if forceRebuild or not allKeysPresent:
        calCfg = CalibrationConfig(
            pitchStepSemitones=3,
            noteDurationBeats=2,
            tailRestBeats=2,
            probeBpm=60.0,
            youtubeCodec="social_lossy_mix",
            calibrationDbPath=DEFAULT_CALIBRATION_DB,
        )
        insertedCounts = calibratePresetMultiDynamic(
            preset=pianoPreset,
            store=store,
            dynamics=("pp", "mf", "ff"),
            codecProfiles=("none", "social_lossy_mix"),
            cqtCfg=cqtCfg,
            calCfg=calCfg,
        )
    else:
        insertedCounts = {"none": expectedPerDyn * 3, "social_lossy_mix": expectedPerDyn * 3}
    calSec = time.perf_counter() - calT0
    dynStats: dict[str, dict[str, float]] = {}

    for codec in ("none", "social_lossy_mix"):
        for dyn in ("pp", "mf", "ff"):
            key = dyn if codec == "none" else f"{dyn}@{codec}"
            cnt = store.countTemplates("solo_piano", dynamic=key)
            _require(
                cnt == expectedPerDyn,
                f"Expected {expectedPerDyn} templates for '{key}', got {cnt}",
            )
            wSus, keys, recs, wTail = store.loadBasisMatrix("solo_piano", dynamic=key)
            _require(wSus.shape == (cqtCfg.nBins, expectedPerDyn), f"Unexpected W_sus shape: {wSus.shape}")
            _require(wTail.shape == (cqtCfg.nBins, expectedPerDyn), f"Unexpected W_tail shape: {wTail.shape}")
            # Measure mid-register piano_rh (MIDI 60..84) for clean dynamic-layer comparison
            midRecs = [r for r in recs if r.instrumentId == "piano_rh" and 60 <= r.midiPitch <= 84]
            meanRms = float(np.mean([r.sustainRms for r in midRecs]))
            meanAtk = float(np.mean([r.attackRms for r in midRecs]))
            meanCent = float(np.mean([r.spectralCentroidHz for r in midRecs]))
            meanTail = float(np.mean([r.tailDecaySec for r in midRecs]))
            meanH2 = float(np.mean([r.harmonicRatios[1] for r in midRecs if len(r.harmonicRatios) >= 2]))
            dynStats[key] = {
                "count": cnt,
                "mid_sustain_rms": round(meanRms, 6),
                "mid_attack_rms": round(meanAtk, 6),
                "mid_centroid_hz": round(meanCent, 2),
                "mid_tail_decay_sec": round(meanTail, 4),
                "mid_h2_ratio": round(meanH2, 4),
            }

    # Verify MuseSounds Core genuine velocity layer progression: pp < mf < ff
    rmsPp = dynStats["pp"]["mid_sustain_rms"]
    rmsMf = dynStats["mf"]["mid_sustain_rms"]
    rmsFf = dynStats["ff"]["mid_sustain_rms"]
    _require(
        rmsPp < rmsMf < rmsFf,
        f"Expected monotonic MuseSounds RMS pp < mf < ff, got pp={rmsPp}, mf={rmsMf}, ff={rmsFf}",
    )
    atkPp = dynStats["pp"]["mid_attack_rms"]
    atkFf = dynStats["ff"]["mid_attack_rms"]
    _require(atkPp < atkFf, f"Expected MuseSounds attack RMS pp < ff, got {atkPp} vs {atkFf}")

    cwLoaded = store.loadCodecWeights("solo_piano", "social_lossy_mix")
    _require(cwLoaded is not None, "Expected social_lossy_mix codec_weights persisted in SQLite")
    wEmp, cwChannels = cwLoaded
    _require(len(wEmp) == cqtCfg.nBins, f"Expected {cqtCfg.nBins} codec weights, got {len(wEmp)}")
    _require(len(cwChannels) == 4, f"Expected 4 social codec channels, got {cwChannels}")

    # 2. Train OrchestrationPrior on ALL 399 non-held-out real scores
    priorT0 = time.perf_counter()
    existingPiano = OrchestrationPrior.loadFromSqlite(DEFAULT_CALIBRATION_DB, "solo_piano")
    existingOrch = OrchestrationPrior.loadFromSqlite(DEFAULT_CALIBRATION_DB, "full_orchestra")
    if forceRebuild or existingPiano.scoresParsed < 350:
        pianoPrior = OrchestrationPrior(presetName="solo_piano")
        pianoScoresParsed = pianoPrior.fitFromDirectory(
            DEFAULT_SCALED_CORPUS_DIR, pianoPreset, enforceHoldout=True
        )
        pianoPrior.saveToSqlite(DEFAULT_CALIBRATION_DB)
    else:
        pianoScoresParsed = existingPiano.scoresParsed

    if forceRebuild or existingOrch.scoresParsed < 350:
        orchPrior = OrchestrationPrior(presetName="full_orchestra")
        orchScoresParsed = orchPrior.fitFromDirectory(
            DEFAULT_SCALED_CORPUS_DIR, orchPreset, enforceHoldout=True
        )
        orchPrior.saveToSqlite(DEFAULT_CALIBRATION_DB)
    else:
        orchScoresParsed = existingOrch.scoresParsed
    priorSec = time.perf_counter() - priorT0

    _require(pianoScoresParsed >= 350, f"Expected >= 350 scores parsed for solo_piano, got {pianoScoresParsed}")
    _require(orchScoresParsed >= 350, f"Expected >= 350 scores parsed for full_orchestra, got {orchScoresParsed}")

    reloadedPianoPrior = OrchestrationPrior.loadFromSqlite(DEFAULT_CALIBRATION_DB, "solo_piano")
    _require(
        reloadedPianoPrior.scoresParsed == pianoScoresParsed,
        f"SQLite roundtrip mismatch: {reloadedPianoPrior.scoresParsed} vs {pianoScoresParsed}",
    )

    rhVlTotal = sum(reloadedPianoPrior.voiceLeading.get("piano_rh", {}).values())
    lhVlTotal = sum(reloadedPianoPrior.voiceLeading.get("piano_lh", {}).values())
    rhLhCoocTotal = sum(reloadedPianoPrior.cooccurrence.get("piano_lh|piano_rh", {}).values())
    _require(rhVlTotal > 50_000, f"Expected > 50k RH voice-leading transitions, got {rhVlTotal}")
    _require(lhVlTotal > 50_000, f"Expected > 50k LH voice-leading transitions, got {lhVlTotal}")
    _require(rhLhCoocTotal > 50_000, f"Expected > 50k RH|LH co-occurrence events, got {rhLhCoocTotal}")

    # 3. Ablation test on held-out Chopin Winter Wind GT notes
    wwNotes = _loadWinterWindGtSample(pianoPreset, maxNotes=500)
    rng = random.Random(42)
    corruptedNotes = [
        n.model_copy(
            update={
                "midiPitch": max(21, min(108, n.midiPitch + rng.choice([-11, -6, 6, 11]))),
                "instrumentId": "piano_lh" if n.instrumentId == "piano_rh" else "piano_rh",
            }
        )
        for n in wwNotes
    ]
    untrainedPrior = OrchestrationPrior(presetName="solo_piano")

    scoreGtUntrained = untrainedPrior.scoreNotes(wwNotes)
    scoreGtTrained = reloadedPianoPrior.scoreNotes(wwNotes)
    scoreCorruptTrained = reloadedPianoPrior.scoreNotes(corruptedNotes)
    margin = scoreGtTrained - scoreCorruptTrained
    _require(
        margin > 0.15,
        f"Trained 399-score prior failed to separate real Winter Wind from corrupted notes: "
        f"real={scoreGtTrained:.4f}, corrupt={scoreCorruptTrained:.4f}, margin={margin:.4f}",
    )

    report = {
        "unit": "1B_musesounds_calibration_and_399score_prior",
        "elapsed_sec": round(time.perf_counter() - tStart, 2),
        "calibration_elapsed_sec": round(calSec, 2),
        "prior_training_elapsed_sec": round(priorSec, 2),
        "inserted_counts_by_codec": insertedCounts,
        "dynamic_layer_stats": dynStats,
        "codec_weights": {
            "channels": cwChannels,
            "min": round(float(np.min(wEmp)), 4),
            "median": round(float(np.median(wEmp)), 4),
            "max": round(float(np.max(wEmp)), 4),
        },
        "orchestration_prior": {
            "solo_piano_scores_parsed": pianoScoresParsed,
            "full_orchestra_scores_parsed": orchScoresParsed,
            "piano_rh_vl_transitions": int(rhVlTotal),
            "piano_lh_vl_transitions": int(lhVlTotal),
            "piano_lh_rh_cooccurrences": int(rhLhCoocTotal),
            "winter_wind_ablation": {
                "notes_evaluated": len(wwNotes),
                "untrained_fallback_logprob": round(scoreGtUntrained, 4),
                "trained_399score_gt_logprob": round(scoreGtTrained, 4),
                "trained_399score_corrupted_logprob": round(scoreCorruptTrained, 4),
                "separation_margin": round(margin, 4),
            },
        },
        "status": "PASSED",
    }

    outDir = ROOT / "out" / "fase1_ablation"
    outDir.mkdir(parents=True, exist_ok=True)
    outPath = outDir / "unit1b_report.json"
    outPath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    runUnit1b()
