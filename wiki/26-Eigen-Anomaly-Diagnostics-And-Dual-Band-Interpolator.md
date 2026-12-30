# 26. Eigen-Anomaly Diagnostics, Dual-Band Interpolation, Pedal & Damper Hygiene

> Five-module post-frontend spectral refinement stack: `EigenNewton.py`, `DualBandInterpolator.py`, `PedalCleaner.py`, `DamperOffsetRefiner.py`, and `AcousticBleedAndEchoSanitizer.py`.

## Five-Module Spectral Refinement Stack

1. **`engine/spectral/EigenNewton.py`**: Audits high-residual bars via signed residual spectrogram $R = V_{\text{obs}} - \hat{V}$ and pitch eigenmodes/harmonic combs (`_buildPitchEigenmodes`, `_isSympatheticOvertone`), emitting `MissingNoteEigenCandidate`, `SpuriousNoteEigenCandidate`, and `PairedSwapEigenCandidate`.
2. **`engine/spectral/DualBandInterpolator.py`**: Separates transient attack energy from hall/pedal sustain tails (`hallRt60Sec` overhang trim, `_demudPedalsHarmonicHalfpedal`, `skipOnsetShift = True` on solo piano).
3. **`engine/spectral/PedalCleaner.py`**: Merges tiny sustain fragments (`_mergeTinySustainFragments`) and inserts harmonic bass pedal cuts (`_harmonicBassCuts`) while preserving same-harmony arpeggios and stepwise scales.
4. **`engine/spectral/DamperOffsetRefiner.py`**: Collision-guarded multi-partial damper-kink offset refiner (`_uncollidedPartialMask`, RT60-scaled thresholds, `P4D-22`).
5. **`engine/spectral/AcousticBleedAndEchoSanitizer.py`**: Beat-relative (`localSpb`) disjoint-partial bleed and sympathetic echo sanitizer (`_countDisjointPartialHits`, `P4D-16`).

## Mathematical Formulations & Spectral Anomalies, Pedal Demudding, Damper-Kink & Bleed Sanitizing

`EigenNewton.py`, `DualBandInterpolator.py`, `PedalCleaner.py`, `DamperOffsetRefiner.py`, and `AcousticBleedAndEchoSanitizer.py` govern post-frontend spectral hygiene:

- **Residual Eigen-Mode Audit (`EigenNewton.py`)**: Inspects the local Gauss-Newton Hessian condition number `kappa(H_GN) = lambda_max / (lambda_min + eps)` and signed residual `R = V_obs - V_hat` to emit `MissingNoteEigenCandidate`, `SpuriousNoteEigenCandidate`, and `PairedSwapEigenCandidate` proposals.
- **Dual-Band Envelope Interpolation & `R8` RT60 Pedal Consolidation (`DualBandInterpolator.py`, `PedalCleaner.py`)**: Trims concert-hall sustain overhang `min(0.18, 0.08 * hallRt60Sec)` when `hallRt60Sec >= 1.0 s`, adds causal hall-decay compensation `hallBias = min(0.16, 0.08 * max(0, hallRt60Sec - 0.8))`, and preserves `skipOnsetShift = True` on solo piano so `T5` stays sole onset writer.
- **Multi-Partial Collision-Guarded Damper-Kink Refiner (`DamperOffsetRefiner.py`, `P4D-22`)**: Refines unpedaled key-release offsets only on **uncollided partials** `h in {1..H}` (masking partials colliding within `+-0.5 st` of concurrent sounding notes) when multi-partial dB decay slope exhibits a sharp damper-felt kink exceeding an `RT60`-scaled threshold:

$$
\text{damperKink}(p, t) \iff \frac{1}{|\mathcal{H}_{\text{free}}|} \sum_{h \in \mathcal{H}_{\text{free}}} \mathbb{1}\!\left[\frac{d E_{\text{dB}}(h f_0, t)}{dt} \le -\theta_{\text{kink}}(\text{RT}_{60})\right] \ge \rho_{\text{cons}}
$$

- **Beat-Relative Harmonic Bleed & Echo Sanitizer (`AcousticBleedAndEchoSanitizer.py`, `P4D-16`)**: Scales echo/bleed temporal windows strictly by `localSpb` and requires disjoint partial support (`_countDisjointPartialHits`) to separate genuine rapid re-strikes from reverberant sympathetic echoes.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `5` module(s) (`AcousticBleedAndEchoSanitizer.py, DamperOffsetRefiner.py, DualBandInterpolator.py, EigenNewton.py, PedalCleaner.py`)
- **Graphify Community Membership**: `Community 23`, `Community 39`, `Community 79`, `Community 143`, `Community 199`, `Community 200`, `Community 215`
- **Live AST Footprint**: `103` Graphify symbol nodes, `909` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (4)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (4)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (3)"]
    UP_engine_coupled_PosteriorAttributeFuser_py["PosteriorAttributeFuser.py (3)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_AcousticBleedAndEchoSanitizer_py["AcousticBleedAndEchoSanitizer.py"]
    OW_engine_spectral_DamperOffsetRefiner_py["DamperOffsetRefiner.py"]
    OW_engine_spectral_DualBandInterpolator_py["DualBandInterpolator.py"]
    OW_engine_spectral_EigenNewton_py["EigenNewton.py"]
    OW_engine_spectral_PedalCleaner_py["PedalCleaner.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (84)"]
    DN_engine_spectral_EigenModels_py["EigenModels.py (19)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (17)"]
    DN_engine_Config_py["Config.py (11)"]
    DN_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (8)"]
    DN_engine_spectral_GaussNewtonSolver_py["GaussNewtonSolver.py (8)"]
  end
  UP_engine_PipelineFrontend_py --> OW_engine_spectral_AcousticBleedAndEchoSanitizer_py
  OW_engine_spectral_AcousticBleedAndEchoSanitizer_py --> DN_engine_Schema_py
  UP_engine_coupled_PosteriorAttributeFuser_py --> OW_engine_spectral_DamperOffsetRefiner_py
  OW_engine_spectral_DamperOffsetRefiner_py --> DN_engine_spectral_HotSpectralDB_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_spectral_DualBandInterpolator_py
  OW_engine_spectral_DualBandInterpolator_py --> DN_engine_Schema_py
  OW_engine_spectral_DualBandInterpolator_py --> DN_engine_Config_py
  OW_engine_spectral_DualBandInterpolator_py --> DN_engine_spectral_HotSpectralDB_py
  UP_engine_PipelineRefinement_py --> OW_engine_spectral_EigenNewton_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_spectral_EigenNewton_py
  UP_engine_PipelineRMSExport_py --> OW_engine_spectral_EigenNewton_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_Schema_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_spectral_EigenModels_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_spectral_GaussNewtonSolver_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_Config_py
  OW_engine_spectral_DualBandInterpolator_py --> OW_engine_spectral_PedalCleaner_py
  OW_engine_spectral_PedalCleaner_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineRefinement.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `4` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineFrontend.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/PosteriorAttributeFuser.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineRMSExport.py` | `1` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `84` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/spectral/EigenModels.py` | `19` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/HotSpectralDB.py` | `17` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/Config.py` | `11` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ropetree/OrchestrationPrior.py` | `8` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/spectral/GaussNewtonSolver.py` | `8` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/calibration/DeTailStore.py` | `5` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/coupled/DomainFusionContract.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/structure/BarGridSSOT.py` | `3` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/synthesis/BusModels.py` | `3` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/conductor/ChordClusterSSOT.py` | `2` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/coupled/StateTensor.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_eigen_newton_unit.py` | `40` |
| `tests/test_pedal_cleaner_unit.py` | `20` |
| `tests/test_dual_band_interpolator_unit.py` | `9` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `7` |
| `tests/test_w4d2_11_monotonic_bus_and_dag.py` | `7` |
| `tests/test_s08_t5_stitching_r8.py` | `6` |
| `tests/test_acoustic_bleed_echo_sanitizer_unit.py` | `5` |
| `tests/test_w4d2_07_spectral_and_articulation.py` | `5` |
| `tests/test_sprint3_pedal_deinflation.py` | `4` |
| `tests/test_cp4d_w4_rhythm_quantization_flow.py` | `3` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `3` |
| `tests/test_cp4d_w8_tuplet_unchord_and_acl_hairpin.py` | `3` |
| `tests/test_pre_t5b_blok1_blok2.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_w2_chord_ssot_and_grid_cascade.py` | `3` |
| `tests/test_bar_grid_ssot.py` | `2` |
| `tests/test_cp4b_core_acoustics_unit.py` | `2` |
| `tests/test_sprint8_tuning_detail_codec.py` | `1` |
| `tests/test_wp3_dual_clock_bus.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/AcousticBleedAndEchoSanitizer.py` | `engine.spectral.AcousticBleedAndEchoSanitizer` | `467` | `15` | `C39` | `180` | `18` | `1` | `1` / `21` |
| `engine/spectral/DamperOffsetRefiner.py` | `engine.spectral.DamperOffsetRefiner` | `179` | `15` | `C199` | `51` | `6` | `0` | `2` / `5` |
| `engine/spectral/DualBandInterpolator.py` | `engine.spectral.DualBandInterpolator` | `493` | `15` | `C79` | `167` | `5` | `1` | `1` / `20` |
| `engine/spectral/EigenNewton.py` | `engine.spectral.EigenNewton` | `535` | `15` | `C215` | `349` | `1` | `1` | `1` / `24` |
| `engine/spectral/PedalCleaner.py` | `engine.spectral.PedalCleaner` | `373` | `14` | `C143` | `162` | `0` | `0` | `0` / `18` |

### `engine/spectral/AcousticBleedAndEchoSanitizer.py`

> Wave 2b physics-verified sanitizer for same-pitch echoes, post-chord sympathetic ghosts, and sub-contra bass bleeds.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_REFRACTORY_HARD_SEC` | `L13` | `0.045` |
| `_FRACTURE_MAX_GAP_SEC` | `L14` | `0.015` |
| `_FRACTURE_HF_DB_MAX` | `L15` | `4.5` |
| `_TREMOLO_RATIO_MAX` | `L16` | `1.85` |
| `_POST_CHORD_DT_MIN_SEC` | `L18` | `0.015` |
| `_POST_CHORD_ANCHOR_VEL_MIN` | `L19` | `72` |
| `_POST_CHORD_VEL_DROP_MIN` | `L20` | `25` |
| `_POST_CHORD_CHORD_SPREAD_SEC` | `L21` | `0.025` |
| `_POST_CHORD_CHORD_SPAN_ST` | `L22` | `14` |
| `_POST_CHORD_S0_MAX` | `L23` | `1.5` |
| `_POST_CHORD_CONF_MAX` | `L24` | `0.78` |
| `_POST_CHORD_HF_DB_MAX` | `L25` | `8.0` |
| `_SUB_CONTRA_MAX_MIDI` | `L27` | `35` |
| `_SUB_CONTRA_PEER_MAX_MIDI` | `L28` | `37` |
| `_SUB_CONTRA_DT_MAX_SEC` | `L29` | `0.018` |
| `_SUB_CONTRA_DUR_MAX_SEC` | `L30` | `0.065` |
| `_SUB_CONTRA_VEL_GAP_MIN` | `L31` | `5` |
| `_PARTIAL_SNR_DB_MIN` | `L33` | `5.0` |

#### Classes & Complete Data Contracts

##### `AcousticSanitizeReport` (`L37`)

| Field | Type | Default |
|---|---|---|
| `mergedEchoes` | `int` | `-` |
| `prunedPostChordGhosts` | `int` | `-` |
| `prunedSubContraBleeds` | `int` | `-` |
| `notesBefore` | `int` | `-` |
| `notesAfter` | `int` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_localSpbAt` | internal | `L45` | `3` | `(tSec, beatTimes, fallbackSpb) -> float` | - |
| `_toFiniteMono` | internal | `L53` | `6` | `(audio) -> np.ndarray` | Convert audio tensor `[N]` or `[C, N]` / `[N, C]` to finite float64 mono `[N]`. |
| `_noteRawVel` | internal | `L66` | `2` | `(n) -> int` | - |
| `_midiHz` | internal | `L70` | `1` | `(midiPitch, tuningCents) -> float` | - |
| `_bandRms` | internal | `L74` | `3` | `(mono, sr, ta, tb, fLo, fHi) -> float` | - |
| `_hfHammerTransientDb` | internal | `L89` | `4` | `(mono, sr, onsetSec) -> float` | Measure 2-8 kHz percussive felt-hammer transient surge (dB) across equal 30ms windows. |
| `_countDisjointPartialHits` | internal | `L101` | `14` | `(mono, sr, midiPitch, onsetSec, peerPitches, tuningCents, winLen, hMin, hMax) -> int` | Count harmonics `hMin..hMax` disjoint from all peer harmonics `H1..H15` with bilateral trough prominence >= 5 dB. |
| `_isPartOfRepeatedRun` | internal | `L144` | `9` | `(onsets, idx, spb) -> bool` | Protect genuine >=3-note rapid repeated-note runs / tremolos from refractory merging. |
| `_isUnderSustainPedal` | internal | `L159` | `3` | `(tSec, pedals) -> bool` | - |
| `_hasInterveningRegisterNote` | internal | `L166` | `4` | `(sortedOnsets, onsetTimes, pitch, tPrev, tCur) -> bool` | - |
| `_shouldMergeSamePitchNote` | internal | `L182` | `12` | `(pitch, prevN, curN, mono, sr, pedals, spb, hasIntervening) -> bool` | - |
| `_mergeRefractoryAndFractureEchoes` | internal | `L212` | `14` | `(notes, mono, sr, pedals, beatTimes, fallbackSpb) -> tuple[list[NoteEvent], list[tuple[int,...` | Pass 1: Merge tempo-scaled mechanical echoes and zero-gap sustained-tail fractures lacking hammer impact. |
| `_buildPosteriorLookup` | internal | `L261` | `6` | `(stateTensor) -> dict[int, list[tuple[float, float]]]` | - |
| `_lookupS0Nat` | internal | `L274` | `4` | `(note, lookup) -> float \| None` | - |
| `_anchorHasLocalChordPeer` | internal | `L287` | `4` | `(anchor, notes) -> bool` | - |
| `_simultaneousPeerPitches` | internal | `L297` | `5` | `(note, notes, windowSec) -> list[int]` | - |
| `_findPostChordGhostAnchors` | internal | `L307` | `7` | `(note, notes, dtMax) -> list[NoteEvent]` | - |
| `_isPostChordSympatheticGhost` | internal | `L319` | `9` | `(note, notes, mono, sr, tuningCents, s0Lookup, spb) -> bool` | Pass 2: Strict conjunction pruner for fleeting tempo-scaled post-chord +-1..2st sympathetic ghosts. |
| `_isSubContraBassBleed` | internal | `L349` | `9` | `(note, notes, mono, sr, tuningCents) -> bool` | Pass 3: Strict conjunction pruner for sub-contra (MIDI <= 35, f0 <= 61.7 Hz) +-1..2st bleed ghosts. |
| `_syncRemovedPosteriors` | internal | `L377` | `9` | `(stateTensor, removedKeys) -> None` | - |
| `_inferPreBeatFallbackSpb` | internal | `L395` | `8` | `(notes, defaultSpb) -> float` | Protect Prestissimo pieces when sanitizing before beat sync without altering normal-tempo thresholds. |
| `sanitizeAcousticBleedAndEchoes` | **public** | `L414` | `15` | `(graph, audio, sampleRate, tuningCents, stateTensor) -> tuple[CandidateNoteGraph, AcousticSa...` | Wave 2b physics-verified cleaner with `localSpb`-scaled echo, post-chord ghost, and sub-contra bleed passes. |

### `engine/spectral/DamperOffsetRefiner.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MAX_DAMPED_PIANO_MIDI` | `L9` | `89` |
| `_H3_SEMITONE_OFFSET` | `L10` | `19` |
| `_MIN_NOTE_DUR_FOR_KINK_SEC` | `L11` | `0.16` |
| `_MIN_KINK_WINDOW_SEC` | `L12` | `0.045` |
| `_REBOUND_GUARD_SEC` | `L13` | `0.085` |
| `_COLLISION_OFFSETS` | `L14` | `((0, -12), (0, -19), (0, -24), (1, 12), (1, 0), (2, 19), (2, 7))` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_uncollidedPartialMask` | internal | `L17` | `15` | `(midiPitch, activePitches, nPartials) -> tuple[bool, ...]` | - |
| `_extractMultiPartialEnvelopesDb` | internal | `L34` | `11` | `(midiPitch, hotDb, activePitches) -> tuple[np.ndarray, tuple[np.ndarray, ...]] \| None` | - |
| `_passesMultiPartialConsensus` | internal | `L64` | `5` | `(partialDbs, mStart, mEnd, atkDb, minPartialDropDb) -> bool` | - |
| `_isDamperKinkAtFrame` | internal | `L81` | `6` | `(l123Db, partialDbs, m, winFrames, mOff, reboundFrames, atkDb, minDropDb, minPartialDropDb)...` | - |
| `_damperScanParams` | internal | `L103` | `10` | `(midiPitch, onsetSec, offsetSec, hotDb, hallRt60Sec, underSustain, activePitches) -> tuple[f...` | - |
| `detectDamperDropKinkSec` | **public** | `L120` | `7` | `(midiPitch, onsetSec, offsetSec, hotDb, hallRt60Sec, underSustain, minDropDb, windowSec, act...` | - |
| `refineUnpedaledOffsetA7` | **public** | `L163` | `6` | `(midiPitch, onsetSec, notatedOff, hallTrimmed, hotDb, hallRt60Sec, activePitches) -> tuple[f...` | - |

### `engine/spectral/DualBandInterpolator.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BASS_INSTRUMENTS` | `L14` | `frozenset({'piano_lh', 'contrabass', 'cello', 'bassoon', 'tuba', 'timpani'})` |
| `_PEDALED_INST_TOKENS` | `L15` | `('piano', 'pno', 'keyboard', 'harp', 'celesta', 'harpsichord', 'organ')` |
| `_CHORD_CLUSTER_GAP_SEC` | `L16` | `0.042` |
| `_CHORD_CLUSTER_MAX_SPAN_SEC` | `L17` | `0.06` |
| `_MIN_CLUSTER_SEPARATION_SEC` | `L18` | `0.016` |

#### Classes & Complete Data Contracts

##### `DualBandInterpolationReport` (`L22`)

| Field | Type | Default |
|---|---|---|
| `notesInterpolated` | `int` | `-` |
| `fakeStaccatosCleared` | `int` | `-` |
| `legatoSlursRestored` | `int` | `-` |
| `softStemsClarified` | `int` | `-` |
| `pedalsBefore` | `int` | `-` |
| `pedalsAfter` | `int` | `-` |
| `pedalCoverageBeforePct` | `float` | `-` |
| `pedalCoverageAfterPct` | `float` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolveCqtGeom` | internal | `L33` | `1` | `(hotDb, cqtCfg) -> tuple[int, float]` | - |
| `_cqtH1WindowSec` | internal | `L39` | `1` | `(midiPitch, binsPerOctave) -> float` | - |
| `_hallReverbTailFloor` | internal | `L44` | `5` | `(ioi, hallRt60Sec) -> float` | Mean exponential concert-hall decay `10^(-3*t/RT60)` over `[0.72*ioi, ioi]`. |
| `_harmonicEnergyProfile` | internal | `L54` | `9` | `(vCqt, midiPitch, f0, f1, cqtCfg, fminMidi, binsPerOctave) -> np.ndarray` | Extract 1D frame-by-frame harmonic energy (`0.65*H1 + 0.35*H2`, renormalized if H2 > nBins). |
| `_clusterChordNotes` | internal | `L87` | `1` | `(seq) -> list[list[NoteEvent]]` | Group simultaneous/rolled chord notes via `ChordClusterSSOT`. |
| `_transientOnsetShift` | internal | `L96` | `9` | `(flux, fOn, nFrames, fluxP50, fsec) -> float` | Band 1 (Fast Transient): gentle sub-frame onset snap (+-0.65 frame) onto a crisp isolated peak. |
| `_gapBridgeRatio` | internal | `L110` | `6` | `(vCqt, lead, fOn, tOn, ioi, fsec, nFrames, cqtCfg, fminMidi, binsPerOctave) -> float` | Band 2 (CQT Harmonic Sustain): dual-band bridge ratio across `[n_i .. n_{i+1}]`. |
| `_isPedaledInstrument` | internal | `L136` | `2` | `(instrumentId) -> bool` | - |
| `_isUnderSustain` | internal | `L141` | `5` | `(tOn, durSec, sustainSpans) -> bool` | - |
| `_isTrueBassStaccato` | internal | `L153` | `4` | `(instId, midiPitch, dpNext, attackSharpness) -> bool` | - |
| `_refineStaccato` | internal | `L157` | `15` | `(lead, instId, ioi, dpNext, gapBridgeRatio, attackSharpness, hallBias, cqtWinSec, underSusta...` | Returns `(new_articulation, slur_restored, fake_staccato_cleared)`. |
| `_refineSoftConnection` | internal | `L183` | `13` | `(lead, ioi, dpNext, gapBridgeRatio, leadRawDur, hallBias, cqtWinSec, underSustain) -> bool` | Restore cantabile/melodic legato slurs where Band 2 harmonic energy bridges across the boundary. |
| `_refineClusterArticulation` | internal | `L210` | `7` | `(lead, instId, nxtLead, ioi, gapBridgeRatio, attackSharpness, hallBias, cqtWinSec, underSust...` | Dual-Band Articulation Refinement. Returns `(new_art, slurs_restored, fake_staccatos_cleared)`. |
| `_liftSoftVelocity` | internal | `L239` | `3` | `(vel, attackSharpness) -> int` | Monotonically non-decreasing soft-stem clarity floor (`1..43 -> 38..44`, zero inversion at 44). |
| `_shiftAndClampNoteTimes` | internal | `L247` | `9` | `(note, onsetShift, durationSec) -> tuple[float, float]` | - |
| `_emitClusterNotes` | internal | `L273` | `8` | `(grp, onsetShift, newArt, attackSharpness, leadIdx, durationSec) -> tuple[list[NoteEvent], int]` | Emit cluster notes preserving grace-note durations, durationSec bounds, non-lead accents & monotonic velocity. |
| `_sustainCoveragePct` | internal | `L303` | `10` | `(pedals, durationSec) -> float` | - |
| `_safeAttackSharpness` | internal | `L323` | `4` | `(flux, fOn, fluxP50) -> float` | - |
| `_computeClusterShift` | internal | `L330` | `7` | `(tOnRaw, prevEmittedOnset, flux, nFrames, fluxP50, fsec, skipOnsetShift) -> float` | - |
| `_interpolateStream` | internal | `L349` | `15` | `(instId, seq, hotDb, fluxP50, cqtCfg, counts, durationSec, hallRt60Sec, skipOnsetShift, sust...` | - |
| `applyDualBandPerNoteInterpolation` | **public** | `L411` | `14` | `(graph, hotDb, audio, sampleRate, cqtCfg, hallRt60Sec, enablePedalDemudder, skipOnsetShift)...` | Dual-Band Per-Note Interpolator (Fast Transient Band + CQT Harmonic Sustain Band): |

### `engine/spectral/EigenNewton.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BOWED_STRING_TOKENS` | `L170` | `('violin', 'viola', 'cello', 'contrabass', 'double_bass', 'strings')` |

#### Classes & Complete Data Contracts

##### `_EigenContext` (`L29`) — Shared read-only spectral state for one eigen-anomaly audit.

| Field | Type | Default |
|---|---|---|
| `hotDb` | `HotSpectralDB` | `-` |
| `Vo` | `np.ndarray` | `-` |
| `vPred` | `np.ndarray` | `-` |
| `rSigned` | `np.ndarray` | `-` |
| `nBins` | `int` | `-` |
| `T` | `int` | `-` |
| `wPitch` | `np.ndarray` | `-` |
| `pitchHasCol` | `np.ndarray` | `-` |
| `fsec` | `float` | `-` |
| `fluxMed` | `float` | `-` |
| `noiseFloor` | `float` | `-` |
| `bpo` | `float` | `-` |
| `fminHz` | `float` | `-` |
| `codecBandwidthHz` | `float` | `13500.0` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `midiBin` | **public** | `L47` | `1` | `(p) -> int` | - |
| `hzBin` | **public** | `L51` | `1` | `(fHz) -> int` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_buildPitchEigenmodes` | internal | `L55` | `7` | `(keys, wSustain, weights, nBins, recs) -> tuple[np.ndarray, np.ndarray]` | Composite unit-L2 pitch eigenmode matrix W_pitch (nBins x 88) without register bias or double weights^2. |
| `_stratifyBarBounds` | internal | `L82` | `5` | `(bounds, effMax) -> list[ResidualBar]` | - |
| `_selectAuditBars` | internal | `L87` | `13` | `(graph, flaggedBars, maxBarsToAudit) -> list[ResidualBar]` | Select top flagged dirty bars with proportional cap `ceil(0.25*totalBars)` clipped to `[12, 60]`. |
| `_missingAlreadyProposed` | internal | `L109` | `7` | `(candPitch, tOn, rb, barNotesIndexed, missingCands) -> bool` | Skip if this pitch already exists within +-0.12s OR was already proposed within +-0.14s in this bar. |
| `_isSympatheticOvertone` | internal | `L125` | `6` | `(barNotesIndexed, candPitch, tOn) -> bool` | Candidate sits +12/+19/+24/+28/+31 above a loud (vel>=48), still-sounding active note. |
| `_harmonicCombHits` | internal | `L140` | `5` | `(ctx, candPitch, absF0, absF1, barPeak) -> float` | Weighted in-band H1+H2+H3 harmonic comb support normalized by available in-band weights (opens MIDI 105..108). |
| `_onsetSurplusDb` | internal | `L155` | `4` | `(ctx, candPitch, absF0, absF1, barPeak) -> float \| None` | Fresh-attack surplus in dB over the prediction, or None when rejected by the onset/surplus guards. |
| `_isBowedStringInst` | internal | `L173` | `7` | `(instId, preset) -> bool` | - |
| `_queryPitchCoherence` | internal | `L182` | `2` | `(ctx, pitch, f0, f1, instId, preset) -> float` | - |
| `_suggestPianoHand` | internal | `L190` | `5` | `(candPitch, barNotesIndexed) -> str` | - |
| `_suggestInstrument` | internal | `L196` | `12` | `(preset, candPitch, barNotesIndexed) -> str` | Assign best playable preset instrument by register-adaptive split & tessitura (safe on empty presets). |
| `_missingPriorAdjust` | internal | `L210` | `5` | `(prior, suggInst, candPitch, tOn, barNotesIndexed) -> float` | R3: Mild bounded Bayesian voice-leading prior calibration for missing-note candidates. |
| `_evalMissingPitchCandidate` | internal | `L228` | `12` | `(ctx, rb, eProj, bestPi, relF, winF, bf0, barPeak, barNotesIndexed, preset, missingCands, pr...` | Evaluate one top-k pitch candidate inside `[relF, relF+winF)` aligned to its local attack onset. |
| `_evaluateMissingWindow` | internal | `L266` | `5` | `(ctx, rb, eProj, relF, winF, bf0, barPeak, barNotesIndexed, preset, missingCands, prior) ->...` | - |
| `_detectMissingInBar` | internal | `L285` | `4` | `(ctx, rb, bf0, bf1, barNotesIndexed, preset, missingCands, prior) -> None` | A. Positive eigenmode surplus via compact ~140ms multi-windows (no 320ms smearing or single-argmax blindspot). |
| `_observedNoteEnergy` | internal | `L307` | `3` | `(ctx, n, nf0, nf1) -> tuple[float, float, int, int]` | Fundamental H1 (and matching H2 for bass <= 48) observed & predicted energy in the identical harmonic domain. |
| `_spuriousRefPeak` | internal | `L323` | `3` | `(ctx, midiPitch, bf0, bf1, barPeakObs) -> float` | Register-aware reference peak: avoids comparing treble strings against +25 dB louder bass chords. |
| `_codecProtectedTreble` | internal | `L336` | `2` | `(midiPitch, codecProfile, codecBandwidthHz) -> bool` | - |
| `_evaluateSpuriousNote` | internal | `L344` | `14` | `(ctx, rb, nIdx, n, barPeakObs, codecProfile) -> SpuriousNoteEigenCandidate \| None` | - |
| `_dedupSpuriousCandidates` | internal | `L375` | `3` | `(cands) -> list[SpuriousNoteEigenCandidate]` | Deduplicate cross-bar `+-50ms` duplicate `noteIndex` hits keeping the strongest acoustic evidence. |
| `_detectSpuriousInBar` | internal | `L387` | `3` | `(ctx, rb, bf0, bf1, barNotesIndexed, codecProfile, spuriousCands) -> None` | B. Negative eigenmode deficit (likely false-positive ghost notes). |
| `_pairSwapCandidates` | internal | `L400` | `9` | `(spuriousCands, missingCands) -> list[PairedSwapEigenCandidate]` | C. Pair simultaneous (spurious, missing) candidates at +-1 semitone or +-12 octave (1-to-1 per noteIndex). |
| `_buildEigenContext` | internal | `L432` | `6` | `(hotDb, cqtCfg, gn, vObs, vDry, vWet, weights, keys, wSustain, recs, codecBandwidthHz) -> _E...` | Build EQ- and gain-aligned predicted spectrogram with NaN/T==0 guards & robust active noiseFloor. |
| `_captureEigenPitchEnergy` | internal | `L469` | `4` | `(ctx) -> np.ndarray` | H-08: Compress `[nBins, T_cqt]` Vo & vPred into finite float16-safe `[2, 88, T_cqt]` (~3.3 MB). |
| `analyzeEigenAnomaliesAndGaussNewton` | **public** | `L484` | `15` | `(graph, hotDb, preset, store, cqtCfg, codecProfile, prior, flaggedBars, maxBarsToAudit, vSyn...` | Unified Hot Spectral Eigenmode + Inner Gauss-Newton Acoustic Analyzer (Zero-Audio-Egress safe). |

### `engine/spectral/PedalCleaner.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_safeConf` | internal | `L10` | `2` | `(conf) -> float` | - |
| `_mergeTinySustainFragments` | internal | `L15` | `4` | `(rawSustain) -> list[list[object]]` | Coalesce ultra-tiny (< 0.04s) sustain fragments after sorting, preserving earliest start & provenance. |
| `_isSameHarmonyArpeggioNote` | internal | `L29` | `7` | `(bn, lastRootMidi, lastArpT, chordPcs, trackA) -> bool` | - |
| `_harmonicBassCuts` | internal | `L43` | `14` | `(notes) -> list[float]` | Harmonic bass change cuts (`midi <= 54`, `vel >= 32` incl. pp Nocturnes, skips same-harmony arpeggios). |
| `_streamIsStepwiseScale` | internal | `L66` | `6` | `(pSlice, rate) -> bool` | True only for genuine rapid multi-pitch scale runs (>=4 distinct pitches, >=4st range; excludes 2-note trills). |
| `_isRapidStepwiseRun` | internal | `L76` | `7` | `(allPitches, idxLo, idxHi, localRate, instIds, spanSec) -> bool` | Rapid stepwise scale detector evaluated per-staff when `instIds` provided (immune to LH interleaving & trills). |
| `_countUniqueOnsetClusters` | internal | `L96` | `4` | `(onsets, idxLo, idxHi, windowSec) -> int` | - |
| `_applyHalfPedalDuty` | internal | `L108` | `8` | `(a, segEnd, clusterRate, uniquePcs, hallRt60Sec, hasHarmonicChange) -> float` | Half-pedal clarity duty-cycle gated on reverberant halls (`RT60 >= 1.0s`) and harmonic change. |
| `_splitSustainSpan` | internal | `L126` | `12` | `(s0, e0, conf, harmCuts, allOnsets, allPitches, durationSec, flushGapSec, allInsts, source,...` | Split sustain span at harmonic cuts with strict post-clamp EOF guard (zero ValidationError). |
| `_audioToFiniteMono` | internal | `L177` | `6` | `(audio) -> np.ndarray` | - |
| `_trimHallOverhangSpan` | internal | `L189` | `12` | `(s0, e0, audio, sampleRate, hallRt60Sec, monoPrecomputed) -> float` | Smooth continuous RT60 overhang trim (no cliff at 1.0s) & local-RMS tail check safe on stereo/NaN. |
| `_isPianoNote` | internal | `L217` | `2` | `(n) -> bool` | - |
| `_unaCordaSpanVelocities` | internal | `L222` | `9` | `(sF, eF, notes) -> list[float]` | - |
| `_unaCordaSpanVelocityOk` | internal | `L233` | `8` | `(sF, eF, notes, maxMedianVel, durationSec) -> bool` | Reject loud una_corda spans using Track-A piano notes only (preserves soft full-piece Preludes). |
| `_debounceUnaCorda` | internal | `L256` | `9` | `(rawUna, durationSec, minGapSec, minSpanSec, notes, maxMedianVel) -> list[PedalEvent]` | FIX-03b + H-06: Merge CC67 gaps < 1.5s, drop micro-chatter < 1.5s, and reject loud spans. |
| `_cleanSostenutoSpans` | internal | `L295` | `3` | `(rawSost, durationSec) -> list[PedalEvent]` | Preserve CC66 sostenuto spans cleanly clamped to `[0, durationSec]` without merging into CC67. |
| `_partitionPedals` | internal | `L315` | `4` | `(pedals) -> tuple[list[PedalEvent], list[PedalEvent], list[PedalEvent]]` | - |
| `_demudPedalsHarmonicHalfpedal` | internal | `L329` | `11` | `(pedals, notes, audio, sampleRate, durationSec, hallRt60Sec) -> list[PedalEvent]` | RT60-aware Sustain (CC64), Una Corda (CC67), & Sostenuto (CC66) cleaner filtering Track-B red notes. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [25. Continuous Gauss-Newton Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) | Next: [27. Grid Viterbi DP Quantizer](27-Grid-Viterbi-DP-Quantizer.md)
