# 55. Anti-Goodhart Verification & Evaluation Suite (`engine/evaluation/`)

> Zero-mock real-oracle verification pyramid (`195` test files) governed by Priority #1A Visual PNG + `E0..E8` Forensic Gate (`EngravingForensicGate.py`, `ForensicPostAudit.py`, `ForensicVisualCropper.py`), Priority #1B Applause-Robust 4-Axis WAV-to-MP4 Flow (`AudioFlowPolarEvaluator.py`), and Priority #2 Symbolic Guardrails (`PolarEvaluator.py`).

## Five-Module Evaluation Engine (`engine/evaluation/`)

1. **`EngravingForensicGate.py` & `ForensicPostAudit.py`**: Piece-agnostic Gould-exact MusicXML audit across all `<part>` elements and meters `2/4..15/8` emitting `ForensicGateReport` (`E0:durErr`, `E1a/b` tuplets, `E2` Gould/choppy rests, `E3` `shatteredRolledChords`, `E4a/b` ledger5/spikes, `E5a/b`, `E6` tempo/fermata cliffs, `E7` slurs/octaves/pedals/echoes/dyn-wedge overlaps).
2. **`ForensicVisualCropper.py`**: Staff-space-normalized barline detector generating side-by-side `E8` PNG audit crops (`GT vs Baseline vs Candidate`) for mandatory manual high-res visual inspection.
3. **`AudioFlowPolarEvaluator.py`**: Applause-robust 4-axis WAV-to-MP4 evaluator (`Loudness`, `Hairpin Slope`, `88-Key CQT / 12-D Chroma`, `Tempo/Rubato`) after spectral-flatness + HPSS crowd/applause masking.
4. **`PolarEvaluator.py`**: Symbolic & acoustic residual guardrails (`dtw88KeyF1`, `mirOnF1`, `mirOffF1`, `BarF1`, `polarResidual`, strictly ZERO `pc_cosine`).

## Live Real-Oracle Commands

```powershell
# Live Kissin 96-bar truth gate (fresh HEAD output only; static caches forbidden!)
.venv\Scripts\python.exe -m pytest tests/test_live_kissin_truth_gate.py -q

# Real-oracle calibration, roundtrip, forensic gate & AudioFlow unit suites
.venv\Scripts\python.exe -m pytest tests/test_calibration.py tests/test_export_roundtrip.py tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py -q
```

## Mathematical Formulations & Two-Tier Anti-Goodhart Live Promotion Gate

SaveMyMusic strictly bans static pre-saved JSONs, validation loss alone, and `pc_cosine` as proof of pipeline or GPU progress. Every evaluation enforces the **Two-Tier Anti-Goodhart Benchmark Priority Law** across fresh live `HEAD` renders (`Volodos`, `Kissin`, `Yuja`, `Blind ASAP`, and `OOD`):

### Priority #1A — Visual Engraving Truth & Verbatim `E0..E8` Forensic Gate (`EngravingForensicGate.py`, `ForensicPostAudit.py`, `ForensicVisualCropper.py`, `P4D-24`)

Piece-agnostic Gould-exact XML audit across ALL `<part>` elements and meters `2/4..15/8` (`ForensicGateReport`):
- **`E0`**: `durErr` (bar duration conservation — MUST equal `0`);
- **`E1a / E1b`**: `totalMixedTups`, `uniformRawMixedTups`, `restInTuplets`;
- **`E2`**: `gouldIllegalRests`, `choppyMicroRests`, `adjacentUnconsolidatedRests`;
- **`E3`**: `shatteredRolledChords`;
- **`E4a / E4b`**: `ledger5PlusNotes`, `intraRunOutlierSpikes`;
- **`E5a / E5b`**: `barlineScaleOverflows`, `emptyRestSoundTempos`, `trailingRestTempos`, `beat0HiddenVisInversions`;
- **`E6`**: `tempoWordBpmContradictions`, `unmotivatedBpmPlunges` (2x fermata normalized + log-ratio BPM);
- **`E7`**: `tieSlurCollisions`, `unclosedSlurs`, `floatingCrossRestSlurs`, `phantomZeroDurOctShifts`, `octaveShiftPlacementErrors`, `octaveFlickers`, `simultaneousTupletCollisions`, `negativeOffsetPedals`, `stackedPedals`, `oneBarClefPingPongs`, `spuriousKeyChanges`, `samePitchEchoes` (`<= 55 ms`), `dynamicWedgeOverlaps`;
- **`E8`**: Staff-space-normalized side-by-side PNG visual crops (`ForensicVisualCropper.py`) for mandatory manual plate audit vs GT PNG!

### Priority #1B — Applause-Robust 4-Axis WAV-to-MP4 Flow Parity (`AudioFlowPolarEvaluator.py`, Wave `T1-04`)

Convolves rendered `Recovered.wav` via `HallReverb.applyHallConvolution`, masks out applause/crowd/speech beats via Wiener spectral flatness $S_{\text{flat}}(t) \ge 0.035$ and vectorized STFT HPSS harmonic ratio $\eta_H(t) \le 0.58$ (plus out-of-support rest noise), and scores 4 orthogonal unmasked axes (`Loudness`, `Hairpin Slope`, `88-Key CQT / 12-D Chroma`, and `Tempo/Rubato`):

$$
S_{\text{flat}}(t) = \frac{\exp\!\left(\frac{1}{F}\sum_f \ln(P[f,t] + \epsilon)\right)}{\frac{1}{F}\sum_f P[f,t] + \epsilon}, \qquad \eta_H(t) = \frac{\sum_f \frac{M_H^2}{M_H^2 + M_P^2 + \epsilon} P[f,t]}{\sum_f P[f,t] + \epsilon}
$$

$$
\text{polarAudioFlowScore} = 0.30\,S_{\text{loud}} + 0.25\,S_{\text{hairpin}} + 0.30\,S_{\text{pitch}} + 0.15\,S_{\text{tempo}}
$$

### Priority #2 — Regime-Stratified Symbolic Guardrails & Calibration (`PolarEvaluator.py`)

Evaluates precision `P`, recall `R`, `F1 = 2PR / (P+R)`, `mirOnF1`, `mirOffF1`, `dtw88KeyF1`, and `BarF1` stratified across virtuoso speed (`> 15 nps`), masked inner voices (`SNR < -3 dB`), rolled chords (`20-50 ms`), and pedaled releases, plus `ECE <= 0.05` calibration and `0%` holdout firewall verification.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 8: Polar Evaluation & Audits**
- **Owned Tree Nodes**: `6` module(s) (`AudioFlowPolarEvaluator.py, EngravingForensicGate.py, ForensicPostAudit.py, ForensicVisualCropper.py, PolarEvaluator.py, __init__.py`)
- **Graphify Community Membership**: `Community 32`, `Community 40`, `Community 93`, `Community 130`, `Community 139`, `Community 171`
- **Live AST Footprint**: `99` Graphify symbol nodes, `892` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna_Benchmark_py["Benchmark.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_evaluation_AudioFlowPolarEvaluator_py["AudioFlowPolarEvaluator.py"]
    OW_engine_evaluation_EngravingForensicGate_py["EngravingForensicGate.py"]
    OW_engine_evaluation_ForensicPostAudit_py["ForensicPostAudit.py"]
    OW_engine_evaluation_ForensicVisualCropper_py["ForensicVisualCropper.py"]
    OW_engine_evaluation_PolarEvaluator_py["PolarEvaluator.py"]
    OW_engine_evaluation___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (23)"]
    DN_engine_conductor_RmsEnvelopeMetrics_py["RmsEnvelopeMetrics.py (11)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (8)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (5)"]
    DN_engine_SchemaBase_py["SchemaBase.py (3)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (2)"]
  end
  OW_engine_evaluation_PolarEvaluator_py --> OW_engine_evaluation_AudioFlowPolarEvaluator_py
  OW_engine_evaluation___init___py --> OW_engine_evaluation_AudioFlowPolarEvaluator_py
  OW_engine_evaluation_AudioFlowPolarEvaluator_py --> DN_engine_conductor_RmsEnvelopeMetrics_py
  OW_engine_evaluation_AudioFlowPolarEvaluator_py --> DN_engine_ingress_HallReverb_py
  OW_engine_evaluation_AudioFlowPolarEvaluator_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_evaluation_AudioFlowPolarEvaluator_py --> DN_engine_Schema_py
  OW_engine_evaluation_AudioFlowPolarEvaluator_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_evaluation_AudioFlowPolarEvaluator_py --> DN_engine_SchemaBase_py
  OW_engine_evaluation___init___py --> OW_engine_evaluation_EngravingForensicGate_py
  OW_engine_evaluation_ForensicVisualCropper_py --> OW_engine_evaluation_EngravingForensicGate_py
  OW_engine_evaluation_EngravingForensicGate_py --> DN_engine_Schema_py
  OW_engine_evaluation_EngravingForensicGate_py --> OW_engine_evaluation_ForensicPostAudit_py
  OW_engine_evaluation_ForensicPostAudit_py --> DN_engine_Schema_py
  OW_engine_evaluation_ForensicPostAudit_py --> DN_engine_SchemaBase_py
  OW_engine_evaluation___init___py --> OW_engine_evaluation_ForensicVisualCropper_py
  OW_engine_evaluation___init___py --> OW_engine_evaluation_PolarEvaluator_py
  UP_engine_dna_Benchmark_py --> OW_engine_evaluation_PolarEvaluator_py
  OW_engine_evaluation_PolarEvaluator_py --> DN_engine_Schema_py
  OW_engine_evaluation_PolarEvaluator_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_evaluation_PolarEvaluator_py --> DN_engine_SchemaBase_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/Benchmark.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `23` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/RmsEnvelopeMetrics.py` | `11` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/spectral/HotSpectralDB.py` | `8` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/ingress/HallReverb.py` | `5` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/SchemaBase.py` | `3` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `2` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_polar_evaluator_unit.py` | `13` |
| `tests/test_engraving_forensic_gate_unit.py` | `12` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `6` |
| `tests/test_live_kissin_truth_gate.py` | `6` |
| `tests/test_s01_hygiene_bugs_polar.py` | `6` |
| `tests/test_t1_octave_urtext_and_audio_flow.py` | `6` |
| `tests/test_engraving_layout_pass_unit.py` | `5` |
| `tests/test_w1_foundation_and_physics_parity.py` | `5` |
| `tests/test_cp4d_6_5a_layout_accents_wiring.py` | `4` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `4` |
| `tests/test_w4d2_06_audioflow_oracle.py` | `4` |
| `tests/test_cp4d_w8_tuplet_unchord_and_acl_hairpin.py` | `3` |
| `tests/test_cp5_1_cpu_polish.py` | `3` |
| `tests/test_w3_pickup_cadenza_and_ornaments.py` | `3` |
| `tests/test_w4d2_03_bargrid_structure_and_frontend.py` | `3` |
| `tests/test_wave1_t1_t4_bugfixes.py` | `3` |
| `tests/test_wave3_risk_cleansing.py` | `3` |
| `tests/test_cp4d_w7b_dynamics_spelling_clefs_hand.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/evaluation/AudioFlowPolarEvaluator.py` | `engine.evaluation.AudioFlowPolarEvaluator` | `547` | `13` | `C139` | `172` | `11` | `1` | `1` / `20` |
| `engine/evaluation/EngravingForensicGate.py` | `engine.evaluation.EngravingForensicGate` | `538` | `15` | `C40` | `286` | `7` | `2` | `1` / `27` |
| `engine/evaluation/ForensicPostAudit.py` | `engine.evaluation.ForensicPostAudit` | `308` | `14` | `C93` | `189` | `2` | `3` | `6` / `9` |
| `engine/evaluation/ForensicVisualCropper.py` | `engine.evaluation.ForensicVisualCropper` | `286` | `13` | `C130` | `89` | `0` | `1` | `4` / `7` |
| `engine/evaluation/PolarEvaluator.py` | `engine.evaluation.PolarEvaluator` | `340` | `14` | `C32` | `137` | `0` | `1` | `5` / `5` |
| `engine/evaluation/__init__.py` | `engine.evaluation` | `41` | `0` | `C32` | `19` | `0` | `0` | `0` / `0` |

### `engine/evaluation/AudioFlowPolarEvaluator.py`

> Applause-robust 4-axis WAV-to-live-audio Polar Flow Evaluator (Priority #1B gate).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_STFT_N_FFT` | `L20` | `2048` |
| `_STFT_HOP` | `L21` | `512` |
| `_HPSS_KERNEL` | `L22` | `17` |
| `_BAND_MIN_HZ` | `L23` | `80.0` |
| `_BAND_MAX_HZ` | `L24` | `8000.0` |
| `_APPLAUSE_FLATNESS_MIN` | `L25` | `0.035` |
| `_APPLAUSE_HARMONIC_MAX` | `L26` | `0.58` |
| `_SILENCE_DBFS` | `L27` | `-58.0` |
| `_OUT_OF_SUPPORT_SYN_DBFS` | `L28` | `-55.0` |
| `_OUT_OF_SUPPORT_LIVE_DBFS` | `L29` | `-46.0` |
| `_ACTIVE_PHRASE_SLOPE_DB` | `L30` | `1.5` |

#### Classes & Complete Data Contracts

##### `AudioFlowPolarReport(CamelModel)` (`L33`) — Applause-robust 4-axis WAV-to-MP4/M4A musical flow parity report (Priority #1B).

| Field | Type | Default |
|---|---|---|
| `totalBeats` | `int` | `0` |
| `validMusicalBeats` | `int` | `0` |
| `contaminatedBeats` | `int` | `0` |
| `contaminatedBeatFrac` | `float` | `0.0` |
| `applauseMaskedSec` | `float` | `0.0` |
| `outsideMusicNoiseSec` | `float` | `0.0` |
| `hallMatched` | `bool` | `False` |
| `flowBeatDbCorr` | `float` | `0.0` |
| `flowBeatDbMae` | `float` | `99.0` |
| `flowBarDbCorr` | `float` | `0.0` |
| `flowBarDbMae` | `float` | `99.0` |
| `flowDynamicRangeRatio` | `float` | `0.0` |
| `hairpinSlopeCorr` | `float` | `0.0` |
| `hairpinSignAgreement` | `float` | `0.0` |
| `hairpinActiveMoveCount` | `int` | `0` |
| `p95CliffDiscrepancyDb` | `float` | `99.0` |
| `maxCliffDiscrepancyDb` | `float` | `99.0` |
| `flowOctaveCqtCosine` | `float` | `0.0` |
| `flowChromaCosine` | `float` | `0.0` |
| `tempoFlowCorr` | `float` | `0.0` |
| `tempoFlowLogMae` | `float` | `9.9` |
| `loudnessAxisScore` | `float` | `0.0` |
| `hairpinAxisScore` | `float` | `0.0` |
| `pitchAxisScore` | `float` | `0.0` |
| `tempoAxisScore` | `float` | `0.0` |
| `polarAudioFlowScore` | `float` | `0.0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_buildSpansFromTimes` | internal | `L64` | `4` | `(beatTimes, nBeats, fallbackDt) -> list[tuple[float, float]]` | - |
| `_resolveFlowBeatSpans` | internal | `L74` | `7` | `(beatTemposBpm, leadInSec, liveBeatTimesSec, synBeatTimesSec) -> tuple[list[tuple[float, flo...` | - |
| `_computeFrameFlatnessAndHarmonicRatio` | internal | `L99` | `5` | `(mono, sampleRate) -> tuple[np.ndarray, np.ndarray, float]` | - |
| `_measureOutsideNoiseSec` | internal | `L124` | `5` | `(liveMono, sampleRate, musicStartSec, musicEndSec) -> float` | - |
| `_isBeatContaminated` | internal | `L142` | `12` | `(t0, t1, lDb, sDb, sCalDb, flat, harm, hopSec) -> bool` | - |
| `_classifyMusicalBeats` | internal | `L157` | `6` | `(liveMono, synMono, liveSpans, synSpans, sampleRate) -> tuple[np.ndarray, np.ndarray, np.nda...` | - |
| `_computeLoudnessAxis` | internal | `L181` | `6` | `(liveDb, synDb, valid, beatsPerBar, downbeatBeatIndices) -> tuple[float, float, float, float...` | - |
| `_smoothContiguousValid` | internal | `L213` | `5` | `(vals, valid) -> np.ndarray` | - |
| `_computeHairpinSlopeAxis` | internal | `L222` | `13` | `(liveDb, synDb, valid) -> tuple[float, float, int, float, float]` | - |
| `_computeBeatCqtVectors` | internal | `L254` | `4` | `(mono, spans, valid, sampleRate) -> np.ndarray` | - |
| `_fold88ToChroma12` | internal | `L281` | `2` | `(vecs88) -> np.ndarray` | - |
| `_meanRowCosine` | internal | `L288` | `3` | `(a, b, valid) -> float` | - |
| `_computePitchSpectralAxis` | internal | `L302` | `1` | `(liveMono, synMono, liveSpans, synSpans, valid, sampleRate) -> tuple[float, float]` | - |
| `_packTempoDtwFeatures` | internal | `L317` | `2` | `(mono, sampleRate, hop) -> np.ndarray` | - |
| `_dtwWarpPathLiveOfSyn` | internal | `L331` | `4` | `(fL, fS) -> np.ndarray \| None` | - |
| `_resolveAcousticTempoBounds` | internal | `L352` | `10` | `(liveMonoLen, synMonoLen, liveSpans, synSpans, valid, sampleRate, liveDb, synDb, contam) ->...` | - |
| `_estimateAcousticTempoAxis` | internal | `L384` | `11` | `(liveMono, synMono, liveSpans, synSpans, valid, sampleRate, liveDb, synDb, contaminated) ->...` | - |
| `_validateNonIdenticalBeatLists` | internal | `L430` | `7` | `(liveBeatTimesSec, synBeatTimesSec) -> None` | - |
| `_computeTempoAxis` | internal | `L445` | `9` | `(liveSpans, synSpans, valid) -> tuple[float, float]` | - |
| `_validateFlowArgs` | internal | `L463` | `6` | `(sampleRate, beatsPerBar, leadInSec) -> tuple[int, int, float]` | - |
| `evaluateAudioFlowPolar` | **public** | `L473` | `9` | `(liveAudio, synAudio, beatTemposBpm, beatsPerBar, leadInSec, sampleRate, liveBeatTimesSec, h...` | Measure applause-robust 4-axis musical flow parity (`Recovered.wav` vs live `.mp4`/`.m4a`). |

### `engine/evaluation/EngravingForensicGate.py`

> Piece-agnostic anti-Goodhart MusicXML engraving forensic gate (`R-00`, `E1..E7`).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `STEP_PC` | `L22` | `{'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}` |
| `STEP_DIATONIC` | `L23` | `{'C': 0, 'D': 1, 'E': 2, 'F': 3, 'G': 4, 'A': 5, 'B': 6}` |
| `_DYN_RANK` | `L24` | `{'ppp': 1, 'pp': 2, 'p': 3, 'mp': 4, 'mf': 5, 'f': 6, 'ff': 7, 'fff': 8}` |
| `_REGIME_WORDS` | `L25` | `('lento', 'adagio', 'andante', 'moderato', 'allegro', 'vivace', 'presto', 'a tempo', 'tempo i')` |
| `_STD_REST_24` | `L26` | `frozenset({3, 6, 12, 24, 48, 96})` |
| `_CONSONANT_INTERVAL_PCS` | `L27` | `frozenset({0, 3, 4, 5, 7, 8, 9})` |
| `_CLEF_BASE_DIA` | `L55` | `{'G': 32, 'F': 24, 'C': 28}` |

#### Classes & Complete Data Contracts

##### `ForensicGateReport(_BaseForensicGateReport)` (`L30`) — Piece-agnostic `E1..E7` + `E3b` forensic audit report + `E8` target bars.

| Field | Type | Default |
|---|---|---|
| `brokenChordPairs` | `int` | `0` |

##### `_MeasureBuf` (`L37`)

| Field | Type | Default |
|---|---|---|
| `curDiv` | `int` | `0` |
| `lastOnsetDiv` | `int` | `0` |
| `maxDiv` | `int` | `0` |
| `barElapsedSec` | `float` | `0.0` |
| `vs` | `dict[str, int]` | `field(default_factory=lambda: defaultdict(int))` |
| `primaryByStaff` | `dict[int, str]` | `field(default_factory=dict)` |
| `nonCueVoices` | `set[str]` | `field(default_factory=set)` |
| `restsByVoice` | `dict[tuple[int, str], list[tuple[int, int]]]` | `field(default_factory=lambda: defaultdict(list))` |
| `attacksByVoice` | `dict[tuple[int, str], list[tuple[int, int]]]` | `field(default_factory=lambda: defaultdict(list))` |
| `pedAtDiv` | `dict[int, list[str]]` | `field(default_factory=lambda: defaultdict(list))` |
| `visDynAt0` | `list[str]` | `field(default_factory=list)` |
| `hidDynAt0` | `list[str]` | `field(default_factory=list)` |
| `tupletOpen` | `dict[tuple[int, str], tuple[int, list[int], bool]]` | `field(default_factory=dict)` |
| `tupletDone` | `list[tuple[int, list[int], bool]]` | `field(default_factory=list)` |
| `visTupByBeat` | `dict[int, dict[int, str]]` | `field(default_factory=lambda: defaultdict(dict))` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isFiveLedgerNote` | internal | `L58` | `3` | `(step, octave, clefSpec, octShift) -> bool` | - |
| `_crossesMetricUnit` | internal | `L68` | `3` | `(posDiv, durDiv, unit) -> bool` | - |
| `_isCompoundIllegalRest` | internal | `L72` | `9` | `(posDiv, durDiv, divPerQ, beats, beatType) -> bool` | - |
| `_isSimpleIllegalRest` | internal | `L84` | `9` | `(posDiv, durDiv, divPerQ, beats, beatType) -> bool` | - |
| `_isGouldIllegalRest` | internal | `L95` | `10` | `(posDiv, durDiv, divPerQ, beats, beatType) -> bool` | - |
| `_canMergeRestPair` | internal | `L109` | `14` | `(pos, dur, nPos, nDur, divPerQ, beats, beatType) -> bool` | - |
| `_auditMeasureRests` | internal | `L128` | `15` | `(buf, mNum, st, rep) -> None` | - |
| `_handleOctaveShift` | internal | `L152` | `10` | `(osh, placement, dirStaff, mNum, curDiv, st, rep) -> None` | - |
| `_auditWedgeAndDynOverlap` | internal | `L179` | `7` | `(dt, dirStaff, mNum, effDiv, st, rep) -> None` | - |
| `_auditDirectionType` | internal | `L196` | `13` | `(dt, placement, dirStaff, offsetDiv, mNum, buf, st, rep) -> None` | - |
| `_auditDirectionEl` | internal | `L221` | `9` | `(ch, mNum, buf, st, rep) -> None` | - |
| `_processMeasureAttributes` | internal | `L240` | `15` | `(ch, mNum, st) -> None` | - |
| `_updateTupletState` | internal | `L259` | `14` | `(nots, vKey, notePos, dur, isRest, divPerQ, buf) -> None` | - |
| `_updateSlurAndArp` | internal | `L275` | `6` | `(nots, vKey, st, rep) -> tuple[bool, bool, bool]` | - |
| `_tieFlags` | internal | `L293` | `2` | `(ch) -> tuple[bool, bool]` | - |
| `_recordPitchedAttack` | internal | `L298` | `6` | `(pEl, mNum, stInt, voice, notePos, dur, isChord, isGrace, hasArp, st, rep) -> None` | - |
| `_auditPitchedNote` | internal | `L316` | `12` | `(ch, nots, mNum, stInt, voice, notePos, dur, isChord, isGrace, buf, st, rep) -> None` | - |
| `_advanceCursor` | internal | `L336` | `2` | `(buf, voice, dur, st) -> None` | - |
| `_auditNoteEl` | internal | `L345` | `13` | `(ch, mNum, buf, st, rep) -> None` | - |
| `_finalizeMeasureChecks` | internal | `L373` | `11` | `(mNum, buf, st, rep, isImplicit) -> list[tuple[int, int]]` | - |
| `_finalizeTupletsAndRests` | internal | `L399` | `11` | `(mNum, buf, st, rep) -> list[tuple[int, int]]` | - |
| `_auditSingleMeasure` | internal | `L418` | `13` | `(mEl, mNum, st, rep) -> list[tuple[int, int]]` | - |
| `_isConsonantBrokenPair` | internal | `L448` | `9` | `(p1, p2) -> bool` | - |
| `_isUniformBeatRun` | internal | `L457` | `9` | `(clusters, sixteenth) -> bool` | - |
| `_countBeatBrokenChordPairs` | internal | `L468` | `9` | `(clusters, sixteenth) -> int` | - |
| `_auditBrokenChordPairs` | internal | `L482` | `10` | `(st, rep) -> None` | - |
| `_mergePartState` | internal | `L503` | `4` | `(agg, partSt) -> None` | - |
| `evaluateEngravingForensics` | **public** | `L512` | `9` | `(xmlPath, rawNotes) -> ForensicGateReport` | - |

### `engine/evaluation/ForensicPostAudit.py`

> Global post-measure forensic checks (`E1a`, `E3`, `E4b`, `E5a`, `E5b`, `E6`, `E7`, `E8` routing).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SLOW_WORDS` | `L11` | `('rit.', 'ritard', 'rall.', 'rallent', 'allarg', 'morendo', 'smorz', 'calando')` |
| `_FAST_WORDS` | `L12` | `('accel.', 'acceler', 'stringendo', 'stretto')` |

#### Classes & Complete Data Contracts

##### `ForensicGateReport(CamelModel)` (`L15`) — Piece-agnostic `E1..E7` forensic audit report + `E8` target bars.

| Field | Type | Default |
|---|---|---|
| `totalBars` | `int` | `0` |
| `totalAttacks` | `int` | `0` |
| `durErr` | `int` | `0` |
| `arpeggiateNoteheads` | `int` | `0` |
| `graceNotes` | `int` | `0` |
| `totalMixedTups` | `int` | `0` |
| `uniformRawMixedTups` | `int` | `0` |
| `restInTuplets` | `int` | `0` |
| `gouldIllegalRests` | `int` | `0` |
| `choppyMicroRests` | `int` | `0` |
| `adjacentUnconsolidatedRests` | `int` | `0` |
| `shatteredRolledChords` | `int` | `0` |
| `ledger5PlusNotes` | `int` | `0` |
| `intraRunOutlierSpikes` | `int` | `0` |
| `barlineScaleOverflows` | `int` | `0` |
| `emptyRestSoundTempos` | `int` | `0` |
| `trailingRestTempos` | `int` | `0` |
| `beat0HiddenVisInversions` | `int` | `0` |
| `tempoWordBpmContradictions` | `int` | `0` |
| `unmotivatedBpmPlunges` | `int` | `0` |
| `tieSlurCollisions` | `int` | `0` |
| `unclosedSlurs` | `int` | `0` |
| `floatingCrossRestSlurs` | `int` | `0` |
| `phantomZeroDurOctShifts` | `int` | `0` |
| `octaveShiftPlacementErrors` | `int` | `0` |
| `octaveFlickers` | `int` | `0` |
| `simultaneousTupletCollisions` | `int` | `0` |
| `negativeOffsetPedals` | `int` | `0` |
| `stackedPedals` | `int` | `0` |
| `oneBarClefPingPongs` | `int` | `0` |
| `spuriousKeyChanges` | `int` | `0` |
| `samePitchEchoes` | `int` | `0` |
| `dynamicWedgeOverlaps` | `int` | `0` |
| `perBarScore` | `dict[int, float]` | `{}` |
| `topWorstBars` | `list[int]` | `[]` |
| `anchorBars` | `list[int]` | `[]` |
| `barFindings` | `dict[int, list[str]]` | `{}` |

##### `AttackRec` (`L58`)

| Field | Type | Default |
|---|---|---|
| `bar` | `int` | `-` |
| `staff` | `int` | `-` |
| `voice` | `str` | `-` |
| `posDiv` | `int` | `-` |
| `durDiv` | `int` | `-` |
| `divPerQ` | `int` | `-` |
| `midi` | `int` | `-` |
| `isChord` | `bool` | `-` |
| `isGrace` | `bool` | `-` |
| `hasArp` | `bool` | `-` |

##### `ParseState` (`L72`)

| Field | Type | Default |
|---|---|---|
| `divPerQ` | `int` | `24` |
| `beats` | `int` | `4` |
| `beatType` | `int` | `4` |
| `clefByStaff` | `dict[int, tuple[str, int, int]]` | `field(default_factory=lambda: {1: ('G', 2, 0), 2: ('F', 4, 0)})` |
| `octShiftByStaff` | `dict[int, int]` | `field(default_factory=lambda: {1: 0, 2: 0})` |
| `octStartPos` | `dict[int, tuple[int, int]]` | `field(default_factory=dict)` |
| `octLastStop` | `dict[int, tuple[int, int, int]]` | `field(default_factory=dict)` |
| `activeWedges` | `dict[tuple[int, str], tuple[int, int, bool]]` | `field(default_factory=dict)` |
| `slurOpenCount` | `dict[tuple[int, str], int]` | `field(default_factory=lambda: defaultdict(int))` |
| `keyHistory` | `list[tuple[int, int]]` | `field(default_factory=list)` |
| `clefHistoryByStaff` | `dict[int, list[tuple[int, str]]]` | `field(default_factory=lambda: {1: [], 2: []})` |
| `barBpmStart` | `dict[int, float]` | `field(default_factory=dict)` |
| `barBpmEnd` | `dict[int, float]` | `field(default_factory=dict)` |
| `barBpmAll` | `dict[int, list[tuple[int, float, bool]]]` | `field(default_factory=lambda: defaultdict(list))` |
| `barWords` | `dict[int, list[str]]` | `field(default_factory=lambda: defaultdict(list))` |
| `barHasRegimeHeader` | `dict[int, bool]` | `field(default_factory=dict)` |
| `barHasFermata` | `dict[int, bool]` | `field(default_factory=dict)` |
| `barSoundingDivs` | `dict[int, set[int]]` | `field(default_factory=lambda: defaultdict(set))` |
| `barStartSec` | `dict[int, float]` | `field(default_factory=dict)` |
| `barEndSec` | `dict[int, float]` | `field(default_factory=dict)` |
| `curTempoBpm` | `float` | `120.0` |
| `curTimeSec` | `float` | `0.0` |
| `attacks` | `list[AttackRec]` | `field(default_factory=list)` |
| `barAttacks` | `dict[int, list[AttackRec]]` | `field(default_factory=lambda: defaultdict(list))` |
| `barExpectedDivs` | `dict[int, int]` | `field(default_factory=dict)` |
| `barDivPerQ` | `dict[int, int]` | `field(default_factory=dict)` |
| `findings` | `dict[int, list[str]]` | `field(default_factory=lambda: defaultdict(list))` |
| `scores` | `dict[int, float]` | `field(default_factory=lambda: defaultdict(float))` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `flagBar` | **public** | `L103` | `1` | `(st, bar, tag, weight) -> None` | - |
| `auditKeysAndClefs` | **public** | `L108` | `10` | `(st, rep) -> None` | - |
| `_isFermata2xTempoJump` | internal | `L127` | `4` | `(mNum, bpm, prevBpm, st) -> bool` | - |
| `_auditBarTempoEntries` | internal | `L134` | `11` | `(mNum, attDivs, lastAttDiv, prevBpm, st, rep) -> float \| None` | - |
| `_auditBarWordDirection` | internal | `L153` | `13` | `(mNum, st, rep) -> None` | - |
| `_auditBarScaleOverflow` | internal | `L169` | `12` | `(mNum, barAtt, lastAttDiv, st, rep) -> None` | - |
| `auditTemposAndOverflows` | **public** | `L183` | `4` | `(st, rep) -> None` | - |
| `_checkStaffBarSpikes` | internal | `L194` | `13` | `(mNum, lst, st, rep) -> None` | - |
| `_checkStaffBarEchoes` | internal | `L208` | `12` | `(mNum, lst, st, rep) -> None` | - |
| `auditSpikesAndEchoes` | **public** | `L227` | `3` | `(st, rep) -> None` | - |
| `_auditUniformRawMixedTups` | internal | `L237` | `11` | `(st, rep, mixedByBar, sortedRaw) -> None` | - |
| `_collectAscendingRoll` | internal | `L255` | `4` | `(sortedRaw, startIdx) -> tuple[list[NoteEvent], int]` | - |
| `_auditHandShatteredRolls` | internal | `L267` | `14` | `(handNotes, st, rep) -> None` | - |
| `auditRawDependentGates` | **public** | `L287` | `4` | `(st, rep, mixedByBar, rawNotes) -> None` | - |
| `selectE8Targets` | **public** | `L300` | `11` | `(st, rep) -> None` | - |

### `engine/evaluation/ForensicVisualCropper.py`

> Zero-bleed inter-system midpoint barline mapper & `E8` high-res visual cropper (`R-00`).

#### Classes & Complete Data Contracts

##### `BarBox` (`L17`)

| Field | Type | Default |
|---|---|---|
| `barNumber` | `int` | `-` |
| `pageIndex` | `int` | `-` |
| `systemIndex` | `int` | `-` |
| `x0` | `int` | `-` |
| `y0` | `int` | `-` |
| `x1` | `int` | `-` |
| `y1` | `int` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_inferXmlStavesPerSystem` | internal | `L27` | `6` | `(xmlPath) -> int` | - |
| `_clusterStaffLineCenters` | internal | `L38` | `4` | `(staffRows, lineMergePx) -> list[int]` | - |
| `_detectStavesAndSpacePx` | internal | `L53` | `12` | `(inkMask) -> tuple[list[tuple[int, int]], float]` | - |
| `_groupStavesIntoSystems` | internal | `L80` | `2` | `(staves, stavesPerSystem) -> list[tuple[int, int, list[tuple[int, int]]]]` | - |
| `_detectBarlineCols` | internal | `L91` | `6` | `(inkMask, sysTop, sysBot, sysStaves, staffSpacePx) -> list[int]` | - |
| `_findSystemGapSplitY` | internal | `L116` | `7` | `(inkMask, upperBot, lowerTop, staffSpacePx) -> int` | - |
| `mapScorePagesMidpoint` | **public** | `L138` | `11` | `(pngPaths, stavesPerSystem, xmlPath) -> dict[int, BarBox]` | - |
| `_groupContiguousBars` | internal | `L176` | `6` | `(barBoxes, bars) -> list[list[BarBox]]` | - |
| `renderBarsStrip` | **public** | `L189` | `11` | `(pngPaths, barBoxes, bars, maxWidth) -> Image.Image` | Stitch contiguous same-system bars horizontally and different systems vertically without bleed. |
| `stackGtVsRecImage` | **public** | `L222` | `1` | `(gtImg, recImg, gtLabel, recLabel) -> Image.Image` | Create a labeled top-vs-bottom `GT (green) vs REC (blue)` comparison image separated by a red bar. |
| `generateE8AuditCrops` | **public** | `L245` | `13` | `(recPngPaths, report, outDir, gtPngPaths, maxWidth, stavesPerSystem, xmlPath) -> list[Path]` | - |

### `engine/evaluation/PolarEvaluator.py`

#### Classes & Complete Data Contracts

##### `PolarEvaluationReport(CamelModel)` (`L14`) — Zero-illusion polar report (`dtw88KeyF1`, `mir_eval`, polar acoustic & MS4 residuals; NO `pc_cosine`).

| Field | Type | Default |
|---|---|---|
| `hasGroundTruth` | `bool` | `False` |
| `predNoteCount` | `int` | `0` |
| `gtNoteCount` | `int` | `0` |
| `noteDensityRatio` | `float \| None` | `None` |
| `dtw88KeyPrecision` | `float \| None` | `None` |
| `dtw88KeyRecall` | `float \| None` | `None` |
| `dtw88KeyF1` | `float \| None` | `None` |
| `mirEvalOnsetPrecision` | `float \| None` | `None` |
| `mirEvalOnsetRecall` | `float \| None` | `None` |
| `mirEvalOnsetF1` | `float \| None` | `None` |
| `mirEvalOffsetPrecision` | `float \| None` | `None` |
| `mirEvalOffsetRecall` | `float \| None` | `None` |
| `mirEvalOffsetF1` | `float \| None` | `None` |
| `matchedOnsetMaeMs` | `float \| None` | `None` |
| `dtwTimeAligned` | `bool` | `False` |
| `meanTonalSnrDb` | `float \| None` | `None` |
| `meanPhaseCoherence` | `float \| None` | `None` |
| `lowSnrNoteFraction` | `float \| None` | `None` |
| `meanAttackJumpDb` | `float \| None` | `None` |
| `tonalEnergyRecall` | `float \| None` | `None` |
| `polarResidualScore` | `float \| None` | `None` |
| `meanBarOuterResidual` | `float \| None` | `None` |
| `audioFlow` | `AudioFlowPolarReport \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `buildPianoRoll88` | **public** | `L42` | `13` | `(notes, frameSec, totalDurationSec) -> np.ndarray` | Rasterize valid `notes` onto an 88-key binary matrix `[88, T]` (`float32`, `MIDI 21..108`). |
| `_scoreUniqueDtwFrames` | internal | `L67` | `4` | `(rollP, rollG, wp) -> tuple[float, float, float]` | Compute conservation-bounded P/R/F1 over unique `(pitch, frame)` cells (eliminates wp duplication illusion). |
| `computeDtw88KeyMetrics` | **public** | `L87` | `11` | `(predNotes, gtNotes, frameSec, bandRad) -> tuple[float, float, float, np.ndarray \| None]` | Compute Sakoe-Chiba DTW-aligned 88-key unique-frame `(precision, recall, f1, warpingPath)`. |
| `_warpNotesByDtwPath` | internal | `L119` | `10` | `(notes, wp, frameSec) -> list[NoteEvent]` | Warp notes along strictly monotonic deduplicated `wp` (first-g for onsets, last-g for offsets, full tail). |
| `_notesToMirEvalArrays` | internal | `L149` | `9` | `(notes) -> tuple[np.ndarray, np.ndarray]` | Convert notes to validated `mir_eval` `(intervals, pitchesHz)`, filtering degenerate `offset <= onset`. |
| `computeMirEvalMetrics` | **public** | `L165` | `7` | `(predNotes, gtNotes, onsetToleranceSec, pitchToleranceCents, offsetRatio, offsetMinTolerance...` | Run exact `mir_eval.transcription` onset+pitch & offset evaluation (returns `None` MAE when 0 matches). |
| `_computeTonalEnergyRecall` | internal | `L204` | `13` | `(predNotes, hotDb, snrGateDb) -> float \| None` | Measure fraction of active high-SNR tonal energy in `hotDb` explained by `predNotes` (closes 1-note gaming). |
| `computePolarAcousticResidual` | **public** | `L234` | `14` | `(predNotes, hotDb, archetype) -> dict[str, float]` | Compute precision + tonal-recall acoustic residual from `HotSpectralDB` (per-note SNR clip & normalized weights). |
| `_computeOuterBarResidual` | internal | `L274` | `5` | `(residualBars) -> float \| None` | - |
| `evaluatePolarTranscription` | **public** | `L284` | `11` | `(predNotes, gtNotes, hotDb, residualBars, archetype, dtwAlignForMirEval, frameSec, bandRad,...` | Unified zero-illusion polar evaluator (`dtw88KeyF1`, `mir_eval`, polar acoustic & MS4 residuals). |

### `engine/evaluation/__init__.py`

**Package Re-Exports**:

- From `engine.evaluation.AudioFlowPolarEvaluator`: `AudioFlowPolarReport`, `evaluateAudioFlowPolar`
- From `engine.evaluation.EngravingForensicGate`: `ForensicGateReport`, `evaluateEngravingForensics`
- From `engine.evaluation.ForensicVisualCropper`: `BarBox`, `generateE8AuditCrops`, `mapScorePagesMidpoint`, `renderBarsStrip`, `stackGtVsRecImage`
- From `engine.evaluation.PolarEvaluator`: `PolarEvaluationReport`, `buildPianoRoll88`, `computeDtw88KeyMetrics`, `computeMirEvalMetrics`, `computePolarAcousticResidual`, `evaluatePolarTranscription`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [54. Naming Conventions & AST Complexity Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md) | Next: [56. Next-Phase Roadmap: 3-Way Transkun Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)
