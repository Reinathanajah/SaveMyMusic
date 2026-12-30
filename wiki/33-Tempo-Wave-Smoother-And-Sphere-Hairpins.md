# 33. Excitation Curve, Tempo Wave Smoother & 3-Law Gradual Sphere Hairpins

> Unified Plane-1 excitation & 7-symbol transients (`ExcitationCurve.py`), connected tempo & unified dynamics (`TempoWaveSmoother.py`), exact 3-Law PAVA/BIC hairpin solver (`HairpinPlaSolver.py`), and Gould sub-wedge builder (`SphereHairpinBuilder.py`).

## Four-Module Unified Dynamics & Hairpin Architecture (`CP4D-3`)

1. **`engine/conductor/ExcitationCurve.py`**: Computes physical pitch-dependent string-decay polyphony `N_phys(b)`, Plane-1 deconfounded excitation `L_dyn(b)`, and beat-relative local-MAD 7-symbol transient spikes (`{sf, sfz, sffz, fz, fp, sfp, rfz}`, `P4D-09`).
2. **`engine/conductor/TempoWaveSmoother.py`**: Smooths beat tempo waves preserving form/regime/cliff breakpoints and derives **BOTH printed and hidden beat dynamics** from Plane-1 `L_dyn(b)` with peak-referenced hot-master protection and Print–Hidden Coherence (`|r_hid - r_vis| <= 1` outside *subito* breaks, `P4D-10`).
3. **`engine/conductor/HairpinPlaSolver.py`**: Implements the **3 Laws of Gradual Hairpins (`P4D-11`)** — phrase cutting (`B_sudden | B_rest | B_inflection`), exact Isotonic/Unimodal PAVA + topological persistence (`>= max(2*sigma, 1.8 dB)`), and noise-adaptive BIC over half-open `[s, e)` prefix-sum SSE (`0` alternating `< > < >` zigzags!).
4. **`engine/conductor/SphereHairpinBuilder.py`**: Decomposes long structural ramps via **Gould `<= 10`-beat sub-wedges**, emits both visible (`hidden=False`) and continuous hidden (`hidden=True`, `<wedge print-object="no"/>`) hairpins anchored monotonically, and applies Baroque DNA terraced weighting (`P4D-21`).

## Mathematical Formulations & Physical Excitation Curve, Unified Plane-1 Dynamics & 3-Law Gradual Hairpins

`ExcitationCurve.py`, `TempoWaveSmoother.py`, `HairpinPlaSolver.py`, and `SphereHairpinBuilder.py` form SaveMyMusic's **unified physics-to-expression dynamics engine** (`CP4D-3`, `P4D-09..P4D-11`):

### 1. Plane-1 Physical De-Confounded Excitation Curve (`ExcitationCurve.py`, `P4D-09`)

Replaces hardcoded `_ART_ENERGY_WEIGHT` and fixed `2.0 s` tau with **pitch-dependent string decay** `tau(p)` (`2.6 s` at `A0` down to `0.65 s` at `C8`, bounded below by `0.35 * RT60`), dual-exponential prompt (`80%`) + sustain (`20%`) mean decay integral, and velocity power `_VELOCITY_POWER_EXP = 1.30`:

$$
\tau(p) = \max\!\left(0.35,\; 2.6 - 1.95\,\frac{p - 21}{87},\; 0.35\,\text{RT}_{60}\right), \qquad w_{\text{reg}}(p) = \left(\frac{\tau(p)}{\tau(60)}\right)^{0.95}, \qquad \tau_{\text{prompt}}(p) = \max\!\left(0.14,\; 0.25\,\frac{\tau(p)}{\tau(60)}\right)
$$

$$
\bar{D}_{\tau}(t_A, t_B; t_{\text{on}}) = \frac{\tau}{t_B - t_A}\Big(e^{-(t_A - t_{\text{on}})/\tau} - e^{-(t_B - t_{\text{on}})/\tau}\Big)
$$

$$
N_{\text{phys}}(b) = \sum_{n \in b} \text{effOv}_{n,b} \cdot w_{\text{reg}}(p_n) \cdot \left(\frac{v_n}{v_{\max,b}}\right)^{1.30} \cdot \Big(0.80\,\bar{D}_{\tau_{\text{prompt}}}(n, b) + 0.20\,\bar{D}_{\tau}(n, b)\Big)
$$

$$
L_{\text{dyn}}(b) = E_{\text{audio}}(b) - \mathcal{G}_{\sigma/2}\!\Big(10 \log_{10} \max\big(n_{\text{floor}}(b),\, N_{\text{phys}}(b)\big)\Big), \qquad n_{\text{floor}}(b) = \begin{cases} 0.42 & \text{beat } b \text{ has onset} \\ 0.15 & \text{sustain-only beat} \end{cases}
$$

- **7-Symbol Beat-Relative Local-MAD Transient Detector (`detectTransientSpikes`, `P4D-09`)**: Evaluates per-chord-cluster impulses over beat-relative attack/pre windows (`wAtk = min(0.08, 0.25 * spb)`, `wPre = 0.35 * spb`, `t1 > t0 + 0.015` guard eliminating Presto `-100 dB` false `fp`) normalized by robust global MAD to classify all **7 MusicXML 4.0 transients `{sf, sfz, sffz, fz, fp, sfp, rfz}`**:

$$
z_{\text{imp}}(k) = \frac{\Delta_{\text{imp}}(k) - \operatorname{median}(\Delta_{\text{imp}})}{\max\big(1.0,\; 1.4826 \cdot \operatorname{MAD}(\Delta_{\text{imp}})\big)}
$$

### 2. Unified Plane-1 Dynamics & Print–Hidden Coherence Law (`TempoWaveSmoother.py`, `P4D-10`)

Derives **BOTH visible printed dynamics and hidden playback dynamics** from the single calibrated Plane-1 curve `L_dyn(b)` (purging the legacy `0.45*mf + 0.55*f` climax cap and magic spline `(0, 0.06, 0.50, 0.90, 1.0)`), enforcing smooth tempo curves broken cleanly at regime/form cliffs and **strict Print–Hidden Coherence** outside true *subito* `suddenBeats`:

$$
\mathbf{b}^* = \arg\min_{\mathbf{b}} \left\{ \|\mathbf{b} - \mathbf{b}_{\text{raw}}\|_2^2 + \lambda_{\text{curv}} \|D_2 \mathbf{b}\|_2^2 \right\}, \qquad \forall b \notin \mathcal{B}_{\text{sudden}} : \big| r_{\text{hid}}(b) - r_{\text{vis}}(b) \big| \le 1
$$

- **Peak-Referenced Rung Scaling (Hot-Master Protection)**: Prevents hot-mastered concert audio (`p95 ~ -6.5 dBFS`, narrow `8-9 dB` span) from collapsing into monotone `{f, ff, fff}` by anchoring top rung to velocity/RMS peak (`v_norm = (v - 34) / 72`, `fullDbRange = 2.1 * maxRank`, blending `0.55 * velTopN + 0.45 * absTopN` when `rmsP95 >= -28 dBFS` and `min(velTopN, absTopN)` on quiet `pp` recordings).

### 3. The 3 Mathematical Laws of Gradual Hairpins (`HairpinPlaSolver.py` + `SphereHairpinBuilder.py`, `P4D-11`)

1. **Law 1 — Phrase Segmentation & Half-Open `[s, e)` SSE**: Cuts `L_dyn(b)` at `B_sudden U B_rest U B_inflection` using real `hasNotes` weights (`1.0` active, `0.05` rest) and half-open `[s, e)` prefix-sum SSE (`0` knot double-counting).
2. **Law 2 — Exact Isotonic/Unimodal PAVA + Topological Persistence + Noise-Adaptive BIC**: Estimates 1st-difference robust noise `sigma_eps`, detects persistent inflections (`>= Delta_prom`), applies exact Pool-Adjacent-Violators isotonic regression on every sub-phrase (`0` alternating `< > < >` zigzags!), and scores plateau vs ramp transitions via noise-adaptive BIC:

$$
\sigma_\varepsilon = \max\!\left(0.35,\; \frac{1.4826 \cdot \operatorname{median}_{k}(|L_{k+1} - L_k|)}{\sqrt{2}}\right), \qquad \Delta_{\text{prom}} = \max(2.0\,\sigma_\varepsilon,\; 1.8\,\text{dB})
$$

$$
\lambda_P = \max\big(2.0,\; 2\sigma_\varepsilon^2 \ln N_{\text{act}}\big), \qquad \lambda_R = \max\big(\lambda_P + 1.5,\; 3\sigma_\varepsilon^2 \ln N_{\text{act}}\big)
$$

3. **Law 3 — Gould `<= 10`-Beat Sub-Wedge Decomposition & Baroque Terraced DNA Coupling (`P4D-21`)**: Limits printed `<wedge>` spans to `_MAX_VISIBLE_WEDGE_BEATS = 10` beats (splitting structural ramps `> 10` beats cleanly at intermediate dynamic anchors or `cresc.`/`dim.` text while hidden `<wedge print-object="no"/>` sub-wedges track continuous sub-phrase slopes), weighted by Baroque DNA terraced affinity `w_baroque = 1[alphaBar >= 0.15] * min(1, alphaBar) * sum_{k in Baroque} a_k`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `4` module(s) (`ExcitationCurve.py, HairpinPlaSolver.py, SphereHairpinBuilder.py, TempoWaveSmoother.py`)
- **Graphify Community Membership**: `Community 24`, `Community 30`, `Community 114`, `Community 119`, `Community 172`
- **Live AST Footprint**: `100` Graphify symbol nodes, `831` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (24)"]
    UP_engine_conductor_RMSGainCalibrator_py["RMSGainCalibrator.py (12)"]
    UP_engine_conductor_PopulisConsensus_py["PopulisConsensus.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_ExcitationCurve_py["ExcitationCurve.py"]
    OW_engine_conductor_HairpinPlaSolver_py["HairpinPlaSolver.py"]
    OW_engine_conductor_SphereHairpinBuilder_py["SphereHairpinBuilder.py"]
    OW_engine_conductor_TempoWaveSmoother_py["TempoWaveSmoother.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (40)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (27)"]
    DN_engine_conductor_RoutingPolicy_py["RoutingPolicy.py (4)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (4)"]
    DN_engine_conductor_SymbolicLexicon_py["SymbolicLexicon.py (3)"]
    DN_engine_SchemaBase_py["SchemaBase.py (2)"]
  end
  OW_engine_conductor_TempoWaveSmoother_py --> OW_engine_conductor_ExcitationCurve_py
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_ExcitationCurve_py
  OW_engine_conductor_SphereHairpinBuilder_py --> OW_engine_conductor_ExcitationCurve_py
  UP_engine_conductor_RMSGainCalibrator_py --> OW_engine_conductor_ExcitationCurve_py
  OW_engine_conductor_ExcitationCurve_py --> DN_engine_Schema_py
  OW_engine_conductor_ExcitationCurve_py --> DN_engine_SchemaBase_py
  OW_engine_conductor_SphereHairpinBuilder_py --> OW_engine_conductor_HairpinPlaSolver_py
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_SphereHairpinBuilder_py
  OW_engine_conductor_SphereHairpinBuilder_py --> DN_engine_Schema_py
  OW_engine_conductor_SphereHairpinBuilder_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_conductor_SphereHairpinBuilder_py --> DN_engine_conductor_RoutingPolicy_py
  OW_engine_conductor_SphereHairpinBuilder_py --> DN_engine_conductor_SymbolicLexicon_py
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_TempoWaveSmoother_py
  UP_engine_conductor_RMSGainCalibrator_py --> OW_engine_conductor_TempoWaveSmoother_py
  OW_engine_conductor_SphereHairpinBuilder_py --> OW_engine_conductor_TempoWaveSmoother_py
  UP_engine_conductor_PopulisConsensus_py --> OW_engine_conductor_TempoWaveSmoother_py
  OW_engine_conductor_TempoWaveSmoother_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_conductor_TempoWaveSmoother_py --> DN_engine_Schema_py
  OW_engine_conductor_TempoWaveSmoother_py --> DN_engine_structure_BeatTracker_py
  OW_engine_conductor_TempoWaveSmoother_py --> DN_engine_conductor_RoutingPolicy_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/GlobalController.py` | `24` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/RMSGainCalibrator.py` | `12` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/PopulisConsensus.py` | `3` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `40` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `27` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/conductor/RoutingPolicy.py` | `4` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/structure/BeatTracker.py` | `4` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/conductor/SymbolicLexicon.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/SchemaBase.py` | `2` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/ChordClusterSSOT.py` | `2` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_sphere_hairpin_builder_unit.py` | `23` |
| `tests/test_cp4d_w3_dynamics_hairpins_lexicon.py` | `18` |
| `tests/test_tempo_wave_smoother_unit.py` | `18` |
| `tests/test_hairpin_pla_and_excitation_unit.py` | `11` |
| `tests/test_w4d2_03_bargrid_structure_and_frontend.py` | `9` |
| `tests/test_cp4d_w7b_dynamics_spelling_clefs_hand.py` | `6` |
| `tests/test_cp4d_w8_tuplet_unchord_and_acl_hairpin.py` | `6` |
| `tests/test_w4d2_05_dynamics_mscx_and_ms4.py` | `6` |
| `tests/test_cp4d_w2_rhythm_structure.py` | `3` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `3` |
| `tests/test_cp5_1_cpu_polish.py` | `3` |
| `tests/test_pre_t5b_blok1_blok2.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s12_coupled_graph_runner.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_w1_foundation_and_physics_parity.py` | `3` |
| `tests/test_w4d_core_remediation.py` | `3` |
| `tests/test_wave3_risk_cleansing.py` | `3` |
| `tests/test_cpu_trainer_bugfixes.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/ExcitationCurve.py` | `engine.conductor.ExcitationCurve` | `444` | `15` | `C30` | `185` | `2` | `0` | `2` / `19` |
| `engine/conductor/HairpinPlaSolver.py` | `engine.conductor.HairpinPlaSolver` | `518` | `14` | `C24` | `152` | `0` | `1` | `5` / `16` |
| `engine/conductor/SphereHairpinBuilder.py` | `engine.conductor.SphereHairpinBuilder` | `546` | `15` | `C24` | `253` | `2` | `0` | `3` / `27` |
| `engine/conductor/TempoWaveSmoother.py` | `engine.conductor.TempoWaveSmoother` | `497` | `15` | `C114` | `241` | `0` | `0` | `1` / `22` |

### `engine/conductor/ExcitationCurve.py`

> Plane-1 beat acoustic RMS, physical string-decay polyphony, and 7-symbol transient detector.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_VELOCITY_POWER_EXP` | `L11` | `1.3` |
| `_CHORD_CLUSTER_TOL_SEC` | `L12` | `0.035` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_extractSustainSpans` | internal | `L15` | `11` | `(pedals) -> tuple[np.ndarray, np.ndarray]` | - |
| `_validateBeatSpans` | internal | `L34` | `7` | `(beatSpans) -> tuple[np.ndarray, np.ndarray]` | - |
| `_extendOffsetBySustain` | internal | `L44` | `4` | `(onT, offT, pedStarts, pedEnds) -> float` | - |
| `_estimateBeatEffectivePolyphony` | internal | `L53` | `11` | `(notes, pedals, beatSpans) -> tuple[np.ndarray, np.ndarray]` | - |
| `_smoothSegmentArray` | internal | `L89` | `12` | `(arr, cuts, sigma) -> np.ndarray` | - |
| `_toMonoAudio` | internal | `L105` | `8` | `(audio) -> np.ndarray` | - |
| `_measureBeatSpansAndRms` | internal | `L118` | `14` | `(audio, sampleRate, bts, durationSec, tempoBpm, nBeats) -> tuple[list[tuple[float, float]],...` | - |
| `_pitchDecayTauSec` | internal | `L155` | `4` | `(midiPitch, hallRt60Sec) -> float` | - |
| `_meanDecayIntegral` | internal | `L163` | `2` | `(tA, tB, onT, tau) -> float` | - |
| `_computePhysicalPolyphony` | internal | `L170` | `11` | `(notes, pedals, beatSpans, hallRt60Sec) -> tuple[np.ndarray, np.ndarray]` | - |
| `_beatOnsetMask` | internal | `L220` | `10` | `(notes, beatSpans) -> np.ndarray` | - |
| `computeDeconfoundedExcitationCurve` | **public** | `L237` | `5` | `(notes, pedals, beatSpans, smoothBeatRmsDb, breakBeats, sigmaBeats, hallRt60Sec) -> tuple[np...` | Plane-1 continuous de-confounded excitation curve `L_dyn(b) = E_audio(b) - 10 log10(max(floor, N_phys(b)))`. |
| `_segmentRmsDb` | internal | `L262` | `4` | `(mono, sr, t0, t1) -> float` | - |
| `_collectBeatChordClusters` | internal | `L273` | `13` | `(notes, beatSpans) -> tuple[list[tuple[float, int, int, float] \| None], list[list[int]]]` | - |
| `_measureClusterImpulse` | internal | `L304` | `4` | `(k, cluster, mono, sampleRate, beatSpans, beatRms) -> tuple[float, float, float, float]` | - |
| `_classifyDropTransient` | internal | `L326` | `5` | `(impDb, zImp, isOffBeat) -> str` | - |
| `_classifyTransientMark` | internal | `L332` | `15` | `(impDb, zImp, maxVelK, isDrop, isOffBeat, chordSize, maxDurSec, spb) -> str` | - |
| `_measureAllBeatImpulses` | internal | `L355` | `5` | `(clusters, mono, sampleRate, beatSpans, beatRms) -> tuple[dict[int, tuple[float, float, floa...` | - |
| `_evaluateTransientCandidate` | internal | `L375` | `13` | `(k, cl, stat, beatStartSec, beatVels, medImp, madImp, velP85, globalMedVel, leadInstrumentId...` | - |
| `_validateTransientInputs` | internal | `L402` | `6` | `(notes, audio, sampleRate, beatSpans, leadInstrumentId) -> np.ndarray \| None` | - |
| `detectTransientSpikes` | **public** | `L411` | `12` | `(notes, audio, sampleRate, beatSpans, leadInstrumentId, cooldownBeats) -> list[TransientDyna...` | Per-chord-cluster beat-relative local-MAD 7-symbol transient impulse detector. |

### `engine/conductor/HairpinPlaSolver.py`

> Plane-2 3-Law Gradual Hairpin Solver: Phrase Cutting, Exact PAVA, Persistence & Half-Open PLA DP.

#### Classes & Complete Data Contracts

##### `PlaSegment` (`L12`)

| Field | Type | Default |
|---|---|---|
| `startBeat` | `int` | `-` |
| `endBeat` | `int` | `-` |
| `regime` | `Literal['P', 'R']` | `-` |
| `startRank` | `int` | `-` |
| `endRank` | `int` | `-` |
| `deltaDb` | `float` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_estimateNoiseSigma` | internal | `L21` | `5` | `(arr, act) -> float` | - |
| `_pavaIsotonic` | internal | `L29` | `7` | `(y, w, increasing) -> np.ndarray` | - |
| `_stepUndecidedTrend` | internal | `L53` | `7` | `(i, v, m, deltaProm, minIdx, minVal, maxIdx, maxVal, inflections) -> tuple[int, int, float,...` | - |
| `_findPersistentInflections` | internal | `L79` | `13` | `(ySeg, deltaProm) -> list[int]` | - |
| `_collectActivePhraseSpans` | internal | `L110` | `11` | `(n, act, breakBeats) -> list[tuple[int, int]]` | - |
| `_buildMonotoneSubPhrases` | internal | `L132` | `4` | `(arr, act, wAll, breakBeats, sigmaEps) -> list[tuple[int, int, np.ndarray, np.ndarray]]` | - |
| `_buildPrefixSums` | internal | `L158` | `1` | `(y, w) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]` | - |
| `_linearSseO1` | internal | `L170` | `6` | `(s, e, y0, y1, prefixes, includeEnd) -> float` | - |
| `_tryRampTransitions` | internal | `L205` | `6` | `(s, e, m, r0, baseCost, rawDelta, levelDbs, prefixes, lambdaRamp, minSlopeDbPerBeat, dp, bac...` | - |
| `_reconstructPlaSegments` | internal | `L234` | `3` | `(ySeg, segOffset, endR, back) -> list[PlaSegment]` | - |
| `_solveSingleSegmentPla` | internal | `L259` | `10` | `(ySeg, wSeg, levelDbs, segOffset, maxSpan, lambdaPlateau, lambdaRamp, minSlopeDbPerBeat, min...` | - |
| `solvePlane2HairpinPlaDp` | **public** | `L302` | `8` | `(lDyn, hasNotes, levelDbs, breakBeats, maxSpan, lambdaPlateau, lambdaRamp, minSlopeDbPerBeat...` | 3-Law Gradual PLA DP: phrase cut (`B_sudden\\|B_rest\\|B_inflection`), PAVA, noise-adaptive BIC, half-open SSE. |
| `extractContinuousPavaRamps` | **public** | `L338` | `14` | `(lDyn, hasNotes, breakBeats, minDeltaDb, minSpan) -> list[tuple[int, int, int, float]]` | Extract all monotonic continuous ramps `(startBeat, endBeat, sgn, signedDeltaDb)` via PAVA + persistence. |
| `_canExtendStartToKnot` | internal | `L376` | `9` | `(cand, k0, k1, sgn, prevEnd, idxs, hasNotes, breakBeats, maxBeats) -> bool` | - |
| `_canExtendEndToKnot` | internal | `L389` | `6` | `(k0, k1, candEnd, sgn, nextStart, idxs, hasNotes, breakBeats, maxBeats) -> bool` | - |
| `snapRampStartsToDynamicKnots` | **public** | `L400` | `12` | `(ramps, idxs, hasNotes, breakBeats, knotBeats, printedChangeBeats, maxExtendBeats, maxVisibl...` | Snap ramp starts/ends cleanly onto adjacent dynamic knots so hairpins form an ACL network. |
| `_isSubitoCliffTransition` | internal | `L429` | `6` | `(k, sgn, curveDb, hasNotes, breakBeats) -> bool` | - |
| `_findAclBridgeStart` | internal | `L441` | `9` | `(k, sgn, idxs, hasNotes, breakBeats, knotBeats, occFloor, maxBridgeBeats) -> int` | - |
| `_tryBuildAclBridgeAtBeat` | internal | `L460` | `12` | `(k, idxs, curveDb, hasNotes, breakBeats, printedChangeBeats, knotBeats, existing) -> tuple[i...` | - |
| `bridgeDynamicTransitionsAcl` | **public** | `L480` | `6` | `(ramps, idxs, curveDb, hasNotes, breakBeats, printedChangeBeats, knotBeats, baroqueW) -> tup...` | Ensure every non-subito dynamic rung transition is bridged by a monotonic hairpin into target beat `k`. |
| `applyAclRampCoupling` | **public** | `L504` | `4` | `(ramps, idxs, curveDb, hasNotes, breakBeats, printedChangeBeats, baroqueW, maxVisibleBeats,...` | Snap extracted ramps onto dynamic knots and insert hidden ACL bridges for unbridged gradual transitions. |

### `engine/conductor/SphereHairpinBuilder.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MAX_VISIBLE_WEDGE_BEATS` | `L22` | `10` |
| `_BAROQUE_DNA_KEYS` | `L23` | `('bach', 'baroque', 'handel', 'scarlatti', 'vivaldi')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_baroqueDnaWeight` | internal | `L26` | `6` | `(softDnaSummary) -> float` | - |
| `_buildRampSubSegments` | internal | `L37` | `10` | `(nBeats, breakBeats, printedChangeBeats) -> list[tuple[int, int]]` | - |
| `_extendMonotonicRamp` | internal | `L55` | `7` | `(idxs, kChg, p, bIncl, sgn, maxSpan, maxLookahead) -> int` | - |
| `_pickFohRampStart` | internal | `L78` | `9` | `(kChg, kEnd, loBound, sgn, eDb) -> int` | - |
| `_extractRawRamps` | internal | `L92` | `11` | `(idxs, eDb, subSegments, printedChangeBeats) -> list[tuple[int, int, int, float, bool]]` | - |
| `_chooseGouldSplitBeat` | internal | `L117` | `15` | `(cur, k1, sgn, idxs, printedChangeBeats, bpb, maxBeats, barStartSet) -> int` | - |
| `_decomposeGouldLongRamps` | internal | `L134` | `9` | `(ramps, idxs, curveDb, printedChangeBeats, bpb, maxBeats, barStartSet) -> list[tuple[int, in...` | - |
| `_isVisibleRampEligible` | internal | `L158` | `10` | `(dRungs, spanB, dRms, endsPrinted, baroqueW) -> bool` | - |
| `_conflictsWithVisible` | internal | `L169` | `11` | `(k0, k1, sgn, chosenSpans) -> bool` | - |
| `_selectVisiblePrintRamps` | internal | `L181` | `8` | `(rawRamps, idxs, nBeats, bpb, baroqueW, hiddenOnlyKeys) -> set[int]` | - |
| `_materializeSphereHairpins` | internal | `L202` | `10` | `(rawRamps, chosenVis, beatPlaybackDynamics, beatSpans, leadInstrumentId, nBeats) -> tuple[li...` | - |
| `_pruneOscillatingRamps` | internal | `L239` | `9` | `(ramps) -> list[tuple[int, int, int, float, bool]]` | - |
| `_mergePlaAndPavaRamps` | internal | `L257` | `13` | `(plaSegs, pavaRamps, idxs, printedChangeBeats, minDeltaDb) -> list[tuple[int, int, int, floa...` | - |
| `_extractPlaRawRamps` | internal | `L279` | `6` | `(excCurveLDyn, hasNotes, idxs, breakBeats, printedChangeBeats, bpb, baroqueW, barStartSet, p...` | - |
| `_trimSilentRampEdges` | internal | `L302` | `9` | `(ramps, hasNotes, printedChangeBeats) -> list[tuple[int, int, int, float, bool]]` | - |
| `_barStartBeatsForIndices` | internal | `L322` | `3` | `(barIndices, downbeatBeatIndices, bpb, nBeats) -> set[int]` | - |
| `buildDualEntitySphereHairpins` | **public** | `L333` | `11` | `(beatPlaybackDynamics, beatSpans, smoothBeatRmsDb, printedBarDyns, suddenBeats, suddenBars,...` | Dual-Entity 3-Law Gradual Hairpin Synthesizer (`Sphere_Print <= 10 beats` + `Sphere_Perform` hidden). |
| `_updateEarliestBarDyn` | internal | `L372` | `3` | `(slots, mI, onsetSec, dynamic) -> None` | - |
| `_extractPrintedBarDyns` | internal | `L378` | `13` | `(graph, preset, leadId, nBars, beatsPerBar) -> list[str]` | - |
| `_extractSyncBreakpoints` | internal | `L404` | `9` | `(gcRep, nBeats) -> tuple[set[int], set[int]]` | - |
| `_updateSyncReportCounts` | internal | `L410` | `7` | `(gcRep, nPrint, nPerf, nKnots) -> None` | - |
| `_twoStaffPair` | internal | `L423` | `5` | `(ids) -> tuple[str, str] \| None` | - |
| `_selectSyncLeadInstrument` | internal | `L433` | `10` | `(preset, graph) -> str \| None` | - |
| `syncDualEntitySphereHairpins` | **public** | `L449` | `14` | `(graph, audio, preset, sampleRate) -> CandidateNoteGraph` | Re-synchronize `Sphere_Print` + `Sphere_Perform` hairpins & multi-bar `cresc.`/`dim.` after RMS calibration. |
| `_mapSecToBeatIdx` | internal | `L484` | `2` | `(sec, btsArr, tempoBpm, nB) -> int` | - |
| `_isHairpinMonotonic` | internal | `L490` | `10` | `(wedgeType, ranks, allowFlat) -> bool` | - |
| `_windowPrintedRanks` | internal | `L501` | `3` | `(notes, tLo, tHi, lvlRank, mfIdx) -> list[int]` | - |
| `_isVisiblePrintedConsistent` | internal | `L505` | `11` | `(hp, graph, lvlRank, mfIdx) -> bool` | - |
| `_applyReconciledHairpins` | internal | `L517` | `8` | `(graph, reconciled) -> CandidateNoteGraph` | - |
| `reconcileHairpinsToCalibratedDynamics` | **public** | `L530` | `9` | `(graph) -> CandidateNoteGraph` | Drop hairpins contradicting calibrated knot/printed dynamics while preserving sub-rung hidden ramps. |

### `engine/conductor/TempoWaveSmoother.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_noteBarIndex` | internal | `L26` | `4` | `(onsetSec, beatTimesSec, tempoBpm, beatsPerBar, downbeatBeatIndices) -> int` | Return 1-based measure number for `onsetSec`, pickup-safe via `BarGridSSOT`. |
| `_addBarCut` | internal | `L38` | `3` | `(barIdx, bpb, nBeats, nBars, suddenBeats, suddenBars, downbeatBeatIndices) -> None` | - |
| `_addFormMarkerBreakpoints` | internal | `L49` | `9` | `(formMarkers, beatsPerBar, nBeats, nBars, suddenBeats, suddenBars, downbeatBeatIndices) -> None` | - |
| `_addTempoCliffBreakpoints` | internal | `L70` | `11` | `(beatBpms, beatsPerBar, nBars, suddenBeats, suddenBars, downbeatBeatIndices) -> None` | - |
| `_addRegimeBoundaryBreakpoints` | internal | `L95` | `8` | `(regimeBoundariesSec, beatTimesSec, tempoBpm, beatsPerBar, nBeats, nBars, suddenBeats, sudde...` | R14: Honor BeatTracker macro regime boundaries so tempo smoothing never blurs rubato transitions. |
| `_detectIntentionalBreakpoints` | internal | `L117` | `10` | `(beatBpms, barRmsDb, barPeakVel, beatsPerBar, formMarkers, regimeBoundariesSec, beatTimesSec...` | Identify genuine performer-intended sudden discontinuities (never blurred by Sphere wave). |
| `_meanNonBreakTempoJitter` | internal | `L147` | `6` | `(arr, suddenBeats, fermataBeatIndices) -> float` | - |
| `_conserveSegmentTempoDuration` | internal | `L160` | `5` | `(segRaw, segSm) -> np.ndarray` | - |
| `_smoothConnectedTempoWave` | internal | `L171` | `15` | `(rawBpms, suddenBeats, fermataBeatIndices, sigmaBeats) -> tuple[list[float], float, float, f...` | Smooth per-beat tempo trajectory per segment while conserving segment wall-clock duration in [15, 240] BPM. |
| `_smoothConnectedEnergyWave` | internal | `L214` | `13` | `(beatRmsDb, suddenBeats, suddenBars, beatsPerBar, sigmaBeats, downbeatBeatIndices) -> np.nda...` | Piecewise-C^1 connected loudness wave across beats, preserving sharp subito contrasts. |
| `_printedRankBoundsForBeat` | internal | `L242` | `4` | `(beatIdx, beatsPerBar, printedBarDyns, levels, maxDelta, downbeatBeatIndices) -> tuple[int,...` | Symmetric timbral ceiling guard clamping hidden rank to `[printedBarRank - maxDelta, printedBarRank + maxDelta]`. |
| `_isPrintedBarTransition` | internal | `L258` | `5` | `(k, bpb, printedBarDyns, downbeatBeatIndices) -> bool` | - |
| `_stepSingleInverseBeat` | internal | `L270` | `7` | `(k, curIdx, bestIdx, req1noteDb, levelDbs, loB, hiB, isBreak, seenActive, lastChgBeat, effHy...` | - |
| `_printedBarAnchorIdx` | internal | `L294` | `6` | `(k, bpb, printedBarDyns, levels, downbeatBeatIndices) -> int \| None` | - |
| `_stepInverseBeatDynamics` | internal | `L308` | `12` | `(hasNotes, smoothBeatRmsDb, boostDb, breakBeats, levelDbs, climaxTotalSynDb, liveP95Db, hyst...` | - |
| `_resolveUnifiedClimaxAnchorDb` | internal | `L352` | `3` | `(liveP95Db, table, printedBarDyns) -> float` | - |
| `solveMusesoundsInverseBeatDynamics` | **public** | `L362` | `10` | `(notes, pedals, beatSpans, smoothBeatRmsDb, suddenBeats, suddenBars, beatsPerBar, primaryArc...` | Unified Plane-1 MuseSounds Inverse Transfer Solver (`<dynamics print-object="no">`). |
| `_barCombinedRank` | internal | `L394` | `6` | `(rmsN, velN, noteCount, mI, nBars, maxRank) -> float` | - |
| `_smoothBarRankTrajectory` | internal | `L400` | `9` | `(rawRanks, activeMask, suddenBars, nBars) -> np.ndarray` | - |
| `_computeRawPrintedRanks` | internal | `L411` | `11` | `(nBars, barRmsDb, barPeakVel, barNoteCounts, suddenBars) -> tuple[np.ndarray, np.ndarray]` | - |
| `_shouldStepPrintedDynamic` | internal | `L451` | `9` | `(mI, curRank, tgt, barsSince, isSudden, nxtConfirms, minHoldBars) -> bool` | - |
| `_roundRank` | internal | `L463` | `1` | `(val, maxRank) -> int` | - |
| `_solveGlobalPrintedDynamics` | internal | `L467` | `10` | `(nBars, barRmsDb, barPeakVel, barNoteCounts, suddenBars, minHoldBars) -> tuple[list[str], int]` | Generalized Urtext Global Printed Dynamics Solver (8-level ppp..fff + subito + last-bar support). |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [32. GlobalController Routing Policy](32-GlobalController-Routing-Policy.md) | Next: [34. Populis Consensus & RMS Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md)
