# 56. Coupled 12-Wave Engine (`engine/coupled/`) & 3-Domain Bidirectional GPU Architecture

> Complete 15-module coupled infrastructure (`CoupledGraphRunner`, `StateTensor`, `TranskunCacheBridge`, `YourMT3CacheBridge`, `YourMT3LogitController`, `PosteriorAttributeFuser`, `ScoreMotifGraph`, `DampedBeliefReinforcement`, `AcousticGrayZoneOracle`, `GapMotifWitness`, `RedNoteSlotOverlay`, `UrtextArbitrator`, `UrtextIdiomPriors`, `UrtextTrackBuilder`, `UrtextDiffIO`) and the unified 3-Domain Bidirectional GPU Blueprint ([PRE_GPU_B.md](../PRE_GPU_B.md)).

## Active Coupled Modules (`engine/coupled/`, `6,848 LOC`)

- **SSA Scheduling & Caching**: `CoupledGraphRunner.py` (12-Wave DAG, `0` RAW/WAR/WAW), `StateTensor.py` (memmap-backed single-writer SSA ledger), `TranskunCacheBridge.py` (`< 1e-5` parity, calibrated `P_onset(+-1)`, `reconstructScoresFromPreUp`), `YourMT3CacheBridge.py` (`fp16` `enc_raw`, `50%` stride, MoE entropy), `YourMT3LogitController.py` (per-`(b, c)` Token Grammar FSM).
- **Bayesian Fusion & Motif Graph**: `PosteriorAttributeFuser.py` (entropy-gated `T5` velocity/onset/dual-offset fusion), `ScoreMotifGraph.py` (`O(1)` SoA + Factor Oracle + CSR hubs), `AcousticGrayZoneOracle.py` (`s0` + steady bass comb verification), `GapMotifWitness.py`, `DampedBeliefReinforcement.py` (KM-damped Banach-contractive CSR SpMM BP, `BETA_SUM = 0.80 < 1`).
- **Optional Editorial Track B (Disabled on Track A Recovered-Only)**: `UrtextArbitrator.py`, `UrtextIdiomPriors.py`, `UrtextTrackBuilder.py`, `UrtextDiffIO.py`, `RedNoteSlotOverlay.py`.

## Ending the 1-Way "Pipeline Semu": The 3-Domain Bidirectional Blueprint (`PRE_GPU_B.md`)

Empirically audited across all `213` modules (`HEAD 7134099`), SaveMyMusic transitions from a 1-way waterfall into **3 mutually constrained domains** executable within `38-75 / 200` monthly Google AI Pro Colab compute units (`L4` + `G4 RTX PRO 6000`):

```mermaid
flowchart TD
  D1["Domain 1: Transkun V2 LoRA+Skip / YourMT3+ + Selective Dirty-Bar Bus & 4-Gate ROB"]
  D2["Domain 2: 4 GPU Heads B-H1..B-H4 + 6 CPU Edge Heads E-H1..E-H6 -> Exact DP & Engraving"]
  D3["Domain 3: Dedicated DNA Switchbar (CompiledUniverseV2) + Rooted Multi-Scale Bar-Node Matrix (L0 2^k x 2^k, L1 N x N) & KM-GAT"]
  D1 -->|"Calibrated Posteriors & Pass-1 Bus"| D3
  D1 -->|"Backbone Context ctx"| D2
  D2 -->|"Joint Multi-Task GPU Gradients (B-H1..B-H3)"| D1
  D3 -->|"Bounded Soft Priors (Grid, Chord, Hand, Ornament)"| D2
  D3 -->|"Targeted Sibling-Bar Conflict Probes (Gated Stage-3 A/B)"| D1
```

## Mathematical Formulations & Coupled Core (`S02..S14`) + Track-1/2 Edge Heads + 3-Domain Bidirectional GPU Architecture (`PRE_GPU_B`)

### 1. S02 Gate-0 Empirical Law (`WP-N1b`: Linear $\Delta S$ on Frozen `2.0.pt` = `NO-GO`)

Testing bounded nat-scale LLR injection directly on frozen `2.0.pt` `NeuralSemiCRFInterval.score` (`maxDiff = 0.00e+00` at $\Delta S = 0$) across 4 real benchmarks x 12 configs proved `0/4` clips beat `+0.01` F1 (combined `C8/C9` regressed Yuja `-0.0080` & Chopin `-0.0151`) because `90%` of high-speed missed notes (`> 20 nps`) are crushed upstream by `Backbone.downConv` (`8x` stride = `185.76 ms`/token) to $S_0 \le -6.97$ nats. Conversely, frozen-nuisance `BusPhysics` residual strongly validated the **4-Gate ROB**:

$$
\rho_{\text{Spearman}}(\Delta r_{\text{CQT}}^{\text{frozen}},\, \Delta \text{dtw88KeyF1}) = -0.8167 \;\; (p < 10^{-6},\, n = 36), \qquad \rho_{\text{Spearman}}(\Delta r_{\text{CQT}}^{\text{frozen}},\, \Delta \text{mirOnF1}) = -0.5859 \;\; (p = 0.0106,\, n = 18)
$$

### 2. Active Coupled Infrastructure (`S04..S14` — `engine/coupled/`)

- **Calibrated Transkun `P_onset(+-1)` (`TranskunCacheBridge.py`, `StateTensor.py`)**:

$$
P_{\text{onset}}(\pm 1) = \operatorname{clip}\!\left(\sum_{|b' - b| \le 1,\; e' \ge b'} \frac{\partial \log Z}{\partial S[e', b', k]},\; 0,\; 1\right)
$$

- **YourMT3+ Calibrated `512**-0.5` Logits, Token Grammar FSM & MoE Routing Entropy (`YourMT3LogitController.py`, `YourMT3CacheBridge.py`)**:

$$
H_{b, t} = -\frac{1}{K} \sum_{k=1}^{K} \sum_{e=1}^{8} p_{b, k, t, e} \log\!\big(p_{b, k, t, e} + \epsilon\big) \in \mathbb{R}^{B \times 110}
$$

- **O(1) `ScoreMotifGraph` Flat SoA Lattice & Bijective Motif Hashes (`ScoreMotifGraph.py`, `0.058 us/query` on 25-stave symphony)**:

$$
u = (m - 1) I + i, \qquad K_{\text{exact}}^{(4)} = \big|_{j=0}^{3} \big((\Delta p_j + 15) \ll 3 \mid r_j\big) \in \mathbb{Z}_{2^{32}}, \qquad K_{\text{contour}}^{(5)} = \sum_{j=0}^{4} (3 c_j + t_j)\, 27^{4-j} < 27^5 < 2^{24}
$$

- **Entropy-Gated `T5` Velocity Fusion (`PosteriorAttributeFuser.py`)**:

$$
w_{A20}(i) = \operatorname{clip}\!\big(0.22 + 0.30\, u_{\text{vel}}(i),\; 0.22,\; 0.52\big), \qquad v_{\text{fused}}(i) = \operatorname{clip}\!\Big(\operatorname{round}\big((1 - w_{A20})\,\mu_{\text{vel}, A9} + w_{A20}\,v_{A20} + \Delta_\phi + \Delta_{\text{voice}}\big),\; 42,\; 116\Big)
$$

- **12-Wave Zero-Hazard SSA DAG (`CoupledGraphRunner.py`, `15 Global / 9 Per-Line / 8 Hybrid`, `0` RAW/WAR/WAW)**:

$$
\forall s \in \mathcal{S}_{\text{SSA}},\; \exists!\, w_s \in \{1,\dots,12\} : s \in W(w_s) \quad \land \quad \forall w' \text{ with } s \in R(w'),\; w_s < w'
$$

- **6-Gate Bayesian Urtext Arbitrator (`UrtextArbitrator.py`) & KM-Damped Banach-Contractive BP (`DampedBeliefReinforcement.py`, `BETA_SUM = 0.80 < 1`, `KM_LAMBDA = 0.5`, `K <= 3`)**:

$$
\Lambda_{\text{del}}(p_{\text{drop}}) = -6.50 + \min(N_{\text{wit}}, 4)\cdot 3.48 + \phi_{\text{phys}}^{\text{sym}}(\Delta t_{\text{on}}, \Delta t_{\text{off}}, |\Delta p|) + \min\!\left(2.5,\; \ln\frac{1 - \rho_{\text{vert}}}{\rho_{\text{vert}}}\right) - 4.5\,\rho_{\text{imp}} \ge +3.89
$$

$$
q_{u \to f}^{(k)} = \phi_{\text{ac}}(u) + \operatorname{clip}_{[-2.5,\, +2.5]}\!\left(\sum_{g \in \{\text{temp, vert, mot}\}} \beta_g \,\bar{\mu}_{g \to u \setminus \{f\}}^{(k)}\right), \qquad \mu_{f \to u}^{(k+1)} = 0.5\,\mu_{f \to u}^{(k)} + 0.5\,\tilde{\mu}_{f \to u}^{(k+1)}
$$

### 3. Unified 3-Domain Bidirectional GPU Architecture (`PRE_GPU_B.md`, Google AI Pro `~200 Units/Mo`)

Ends the current 1-way "pipeline semu" (`2,004 LOC` of `DualClockBus` idle, `243 MB` unused `hPreUp`, `0`-caller `deltaScoreBySeg` / `acousticBias` / `BusFeatureExtract` / `compileUniverseV2`) by uniting **3 Domains**:

1. **Domain 1 + Domain 2 Joint Multi-Task Bidirectional GPU Objective (`Stage 2`, `25-55` Colab L4/G4 units)**: Co-trains `Transkun V2` `downConvSkip (9,5)` + `encoder[4..5]` LoRA (`2,000,769` trainable params) jointly with audio-coupled **`B-H1` (ChordAtomicity — replaces 20 divergent heuristic clusterers!)**, **`B-H2` (Beat/Downbeat/Pickup/Cadenza)**, **`B-H3` (Articulation/Transient/Pedal)** (`+130K` params), and **`BusPhysics` self-supervised loss**, anchored by exact Single-DP Forward KL (`0.35`):

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Semi-CRF}} + 0.35\, D_{\text{KL}}\!\big(P_{\text{ref}} \,\|\, P_{\text{cur}}\big) + \lambda_1 \mathcal{L}_{\text{B-H1}} + \lambda_2 \mathcal{L}_{\text{B-H2}} + \lambda_3 \mathcal{L}_{\text{B-H3}} + \lambda_{\text{bus}} \mathcal{L}_{\text{BusPhys}}
$$

2. **Stage-3 Gated Selective Dirty-Bar Pass-2 (`B-H4`, `10-15` L4 units, S02 Kill Switch)**: Tested ONLY post-`downConvSkip` on `<= 12-15%` dirty/DNA-conflicted bars inside the calibrated gray zone ($S_0 \in [-3.0, +1.0]$ nats), verified by 4-Gate Frozen-Nuisance ROB (`BUG-1` fixed first); cleanly cut (`0 MB` `hPreUp`) if Stage-3 fails to beat Stage-2 1-Pass on Tier 1A/1B/2!
3. **Domain 3 Dedicated DNA & Rooted Bar-Node Structural Reconstruction (`DNA-H1..H4`, `3-5` L4 units)**: Multi-shelf Switchbar `CompiledUniverseV2` + Level-0 $2^k \times 2^k$ & Level-1 $N \times N$ ($N=\lceil M/2\rceil$) rooted Bar-1 vEB matrix + Canonical Exemplar Anchor $w_{\text{anchor}}(m)$ + Spectral-Normed KM-GAT ($L \le 0.75$) feeding Domain 2 soft priors and Domain 1 targeted dirty-bar probes (`total Piano 3-Domain spend = 38-75 / 200 monthly Colab Pro units`).

### 4. Canonical 3-Domain Fusion Mathematical Contract (`DomainFusionContract.py`)

Enforces calibrated nats-scale dominance (`DOMAIN_BUDGETS`: $B_2 + B_3 < B_1$), smooth $C^1$ Cubic Hermite OOD neutrality (`computeDnaTrustWeight`), bounded hyperbolic-tangent LLR (`smoothBoundLlr`), temperature-calibrated Bayes LLR (`calibrateLogitToLlr`), acoustic harmonicity gating (`computeHarmonicityGate`), precision-weighted internal D1 fusion (`fuseInternalD1PrecisionWeighted`), strict `OR` delete veto (`shouldVetoDeleteD1`), 3-tier circuit breaker (`evaluate3TierCircuitBreaker`), and SHA-256 + ECE checkpoint provenance (`verifyModelManifestEntry`):

$$
t = \operatorname{clip}\!\left(\frac{\bar{\alpha} - 0.15}{0.45},\; 0,\; 1\right), \qquad w_3 = \big(3t^2 - 2t^3\big)\,\min\!\left(1, \sqrt{\frac{n_{\text{bars}}}{16}}\right)\,\operatorname{clip}(f_{\text{match}}, 0, 1)\,\operatorname{clip}(m_{\text{style}}, 0, 1)
$$

$$
\Delta_{\text{eff}} = B \cdot \tanh\!\left(\frac{\Delta}{B}\right), \qquad \operatorname{LLR} = \frac{z_c - z_0}{T} - (\log \pi_c - \log \pi_0), \qquad B_2(\tau) + B_3(\tau) < B_1(\tau)
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2.5: Coupled 3-Way Bus**
- **Owned Tree Nodes**: `17` module(s) (`AcousticGrayZoneOracle.py, CoupledGraphRunner.py, DampedBeliefReinforcement.py, DomainFusionContract.py, GapMotifWitness.py, PosteriorAttributeFuser.py, RedNoteSlotOverlay.py, ScoreMotifGraph.py, StateTensor.py, TranskunCacheBridge.py, UrtextArbitrator.py, UrtextDiffIO.py, UrtextIdiomPriors.py, UrtextTrackBuilder.py, YourMT3CacheBridge.py, YourMT3LogitController.py, __init__.py`)
- **Graphify Community Membership**: `Community 7`, `Community 11`, `Community 21`, `Community 34`, `Community 35`, `Community 40`, `Community 54`, `Community 67`, `Community 74`, `Community 84`, `Community 88`, `Community 97`, `Community 110`, `Community 119`, `Community 121`, `Community 131`, `Community 135`, `Community 149`, `Community 151`, `Community 159`, `Community 164`, `Community 166`, `Community 167`, `Community 169`, `Community 171`, `Community 174`
- **Live AST Footprint**: `419` Graphify symbol nodes, `4221` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_VoicingVelocityShaper_py["VoicingVelocityShaper.py (13)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (11)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (9)"]
    UP_engine_conductor_PopulisConsensus_py["PopulisConsensus.py (9)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (8)"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (8)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_coupled_AcousticGrayZoneOracle_py["AcousticGrayZoneOracle.py"]
    OW_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py"]
    OW_engine_coupled_DampedBeliefReinforcement_py["DampedBeliefReinforcement.py"]
    OW_engine_coupled_DomainFusionContract_py["DomainFusionContract.py"]
    OW_engine_coupled_GapMotifWitness_py["GapMotifWitness.py"]
    OW_engine_coupled_PosteriorAttributeFuser_py["PosteriorAttributeFuser.py"]
    OW_engine_coupled_RedNoteSlotOverlay_py["RedNoteSlotOverlay.py"]
    OW_engine_coupled_ScoreMotifGraph_py["ScoreMotifGraph.py"]
    OW_engine_coupled_StateTensor_py["StateTensor.py"]
    OW_engine_coupled_TranskunCacheBridge_py["TranskunCacheBridge.py"]
    OW_engine_coupled_UrtextArbitrator_py["UrtextArbitrator.py"]
    OW_engine_coupled_UrtextDiffIO_py["UrtextDiffIO.py"]
    OW_engine_coupled_UrtextIdiomPriors_py["UrtextIdiomPriors.py"]
    OW_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py"]
    OW_engine_coupled_YourMT3CacheBridge_py["YourMT3CacheBridge.py"]
    OW_engine_coupled_YourMT3LogitController_py["YourMT3LogitController.py"]
    OW_engine_coupled___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (190)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (64)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (31)"]
    DN_engine_Config_py["Config.py (18)"]
    DN_engine_neural_yourmt3_YourMT3Runner_py["YourMT3Runner.py (17)"]
    DN_engine_SchemaBase_py["SchemaBase.py (16)"]
  end
  OW_engine_coupled_DampedBeliefReinforcement_py --> OW_engine_coupled_AcousticGrayZoneOracle_py
  OW_engine_coupled_UrtextArbitrator_py --> OW_engine_coupled_AcousticGrayZoneOracle_py
  OW_engine_coupled_AcousticGrayZoneOracle_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_coupled_CoupledGraphRunner_py --> DN_engine_Schema_py
  OW_engine_coupled_CoupledGraphRunner_py --> DN_engine_Config_py
  OW_engine_coupled_CoupledGraphRunner_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_coupled_CoupledGraphRunner_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_coupled_RedNoteSlotOverlay_py --> OW_engine_coupled_DampedBeliefReinforcement_py
  OW_engine_coupled_UrtextTrackBuilder_py --> OW_engine_coupled_DampedBeliefReinforcement_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> DN_engine_Schema_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> DN_engine_SchemaBase_py
  OW_engine_coupled_UrtextArbitrator_py --> OW_engine_coupled_DomainFusionContract_py
  UP_engine_PipelineFrontend_py --> OW_engine_coupled_DomainFusionContract_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> OW_engine_coupled_GapMotifWitness_py
  OW_engine_coupled_GapMotifWitness_py --> DN_engine_Schema_py
  OW_engine_coupled_GapMotifWitness_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_coupled_GapMotifWitness_py --> DN_engine_Config_py
  UP_engine_conductor_VoicingVelocityShaper_py --> OW_engine_coupled_PosteriorAttributeFuser_py
  OW_engine_coupled___init___py --> OW_engine_coupled_PosteriorAttributeFuser_py
  UP_engine_PipelineFrontend_py --> OW_engine_coupled_PosteriorAttributeFuser_py
  OW_engine_coupled_PosteriorAttributeFuser_py --> DN_engine_Schema_py
  OW_engine_coupled_PosteriorAttributeFuser_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_coupled_UrtextTrackBuilder_py --> OW_engine_coupled_RedNoteSlotOverlay_py
  OW_engine_coupled_RedNoteSlotOverlay_py --> DN_engine_Schema_py
  OW_engine_coupled_RedNoteSlotOverlay_py --> DN_engine_structure_BarGridSSOT_py
  UP_engine_conductor_PopulisConsensus_py --> OW_engine_coupled_ScoreMotifGraph_py
  OW_engine_coupled_UrtextArbitrator_py --> OW_engine_coupled_ScoreMotifGraph_py
  OW_engine_coupled_UrtextIdiomPriors_py --> OW_engine_coupled_ScoreMotifGraph_py
  UP_engine_PipelineRefinement_py --> OW_engine_coupled_ScoreMotifGraph_py
  OW_engine_coupled___init___py --> OW_engine_coupled_ScoreMotifGraph_py
  UP_engine_PipelineRMSExport_py --> OW_engine_coupled_ScoreMotifGraph_py
  UP_engine_conductor_GlobalController_py --> OW_engine_coupled_ScoreMotifGraph_py
  OW_engine_coupled_UrtextTrackBuilder_py --> OW_engine_coupled_ScoreMotifGraph_py
  OW_engine_coupled_ScoreMotifGraph_py --> DN_engine_Schema_py
  OW_engine_coupled_ScoreMotifGraph_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_coupled_CoupledGraphRunner_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_PosteriorAttributeFuser_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_YourMT3CacheBridge_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_AcousticGrayZoneOracle_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_TranskunCacheBridge_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled___init___py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> OW_engine_coupled_StateTensor_py
  UP_engine_conductor_GlobalController_py --> OW_engine_coupled_StateTensor_py
  UP_engine_conductor_VoicingVelocityShaper_py --> OW_engine_coupled_StateTensor_py
  UP_engine_PipelineRMSExport_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_UrtextArbitrator_py --> OW_engine_coupled_StateTensor_py
  UP_engine_PipelineRefinement_py --> OW_engine_coupled_StateTensor_py
  UP_engine_PipelineFrontend_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_StateTensor_py --> DN_engine_SchemaBase_py
  OW_engine_coupled___init___py --> OW_engine_coupled_TranskunCacheBridge_py
  OW_engine_coupled_UrtextTrackBuilder_py --> OW_engine_coupled_UrtextArbitrator_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> OW_engine_coupled_UrtextArbitrator_py
  OW_engine_coupled_UrtextArbitrator_py --> DN_engine_Schema_py
  OW_engine_coupled_UrtextTrackBuilder_py --> OW_engine_coupled_UrtextDiffIO_py
  UP_engine_PipelineRMSExport_py --> OW_engine_coupled_UrtextDiffIO_py
  OW_engine_coupled_UrtextDiffIO_py --> DN_engine_Schema_py
  OW_engine_coupled_UrtextDiffIO_py --> DN_engine_SchemaBase_py
  OW_engine_coupled_UrtextDiffIO_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_coupled_UrtextArbitrator_py --> OW_engine_coupled_UrtextIdiomPriors_py
  OW_engine_coupled_UrtextDiffIO_py --> OW_engine_coupled_UrtextIdiomPriors_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> OW_engine_coupled_UrtextIdiomPriors_py
  OW_engine_coupled_UrtextTrackBuilder_py --> OW_engine_coupled_UrtextIdiomPriors_py
  OW_engine_coupled_UrtextIdiomPriors_py --> DN_engine_Schema_py
  OW_engine_coupled_UrtextIdiomPriors_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_coupled_UrtextIdiomPriors_py --> DN_engine_SchemaBase_py
  UP_engine_PipelineRMSExport_py --> OW_engine_coupled_UrtextTrackBuilder_py
  OW_engine_coupled_UrtextTrackBuilder_py --> DN_engine_Schema_py
  OW_engine_coupled_UrtextTrackBuilder_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_coupled_UrtextTrackBuilder_py --> DN_engine_Config_py
  OW_engine_coupled___init___py --> OW_engine_coupled_YourMT3CacheBridge_py
  OW_engine_coupled_YourMT3CacheBridge_py --> DN_engine_neural_yourmt3_YourMT3Runner_py
  OW_engine_coupled_YourMT3CacheBridge_py --> DN_engine_Schema_py
  OW_engine_coupled_YourMT3CacheBridge_py --> OW_engine_coupled_YourMT3LogitController_py
  OW_engine_coupled___init___py --> OW_engine_coupled_YourMT3LogitController_py
  OW_engine_coupled_YourMT3LogitController_py --> DN_engine_Schema_py
  OW_engine_coupled_YourMT3LogitController_py --> DN_engine_SchemaBase_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/VoicingVelocityShaper.py` | `13` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/PipelineRMSExport.py` | `11` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `9` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/conductor/PopulisConsensus.py` | `9` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/PipelineFrontend.py` | `8` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/conductor/GlobalController.py` | `8` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/spectral/NeuralPiano.py` | `8` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/spectral/NeuralOrchestra.py` | `7` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/structure/FormAnalyzer.py` | `6` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/synthesis/BusOuterLoop.py` | `6` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusModels.py` | `5` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/dna/BarNodeMatrix.py` | `4` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/synthesis/BusRobGate.py` | `4` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/calibration/NeuralVoicePrior.py` | `3` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/conductor/NeuralOrnamentPrior.py` | `3` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/OrnamentPromoter.py` | `3` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/RhythmQuantizer.py` | `3` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/dna/DNABridge.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/export/EngravingLayoutPass.py` | `3` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/HarmonicPitchSpeller.py` | `3` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/spectral/EigenNewton.py` | `3` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/synthesis/BusMissingNoteRecovery.py` | `3` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/spectral/AcousticBleedAndEchoSanitizer.py` | `2` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `2` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/conductor/GridViterbiDP.py` | `1` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/conductor/NeuralGridPrior.py` | `1` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/dna/DNASolver.py` | `1` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/spectral/PianoHandSplitter.py` | `1` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `190` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `64` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/spectral/HotSpectralDB.py` | `31` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/Config.py` | `18` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/neural/yourmt3/YourMT3Runner.py` | `17` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/SchemaBase.py` | `16` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/neural/transkun/Data.py` | `15` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/structure/BeatTracker.py` | `14` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/PipelineRefinement.py` | `11` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/calibration/DeTailStore.py` | `11` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/PipelineFrontend.py` | `9` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/structure/FormAnalyzer.py` | `9` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/ropetree/OrchestrationPrior.py` | `8` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/PipelineRMSExport.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/conductor/RhythmQuantizer.py` | `7` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/synthesis/ArticulationFSM.py` | `7` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/dna/DNASolver.py` | `6` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py` | `6` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/spectral/PianoHandSplitter.py` | `6` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/dna/BarNodeMatrix.py` | `5` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/ingress/HallReverb.py` | `5` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/conductor/RoutingPolicy.py` | `4` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/calibration/VoiceAllocator.py` | `3` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/conductor/OrnamentPromoter.py` | `3` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/PopulisConsensus.py` | `3` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/SymbolicLexicon.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/export/ScoreXMLAssembler.py` | `3` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/ingress/FFmpegLoader.py` | `3` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/neural/transkun/Util.py` | `3` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/spectral/DamperOffsetRefiner.py` | `3` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/DualBandInterpolator.py` | `3` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/MIDISeed.py` | `3` | [23-MIDI-Seed-Fusion](23-MIDI-Seed-Fusion.md) |
| `engine/spectral/NeuralPiano.py` | `3` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/structure/__init__.py` | `3` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `3` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/neural/yourmt3/model/ff_layer.py` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/conductor/GlobalController.py` | `1` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/GridViterbiDP.py` | `1` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_damped_bp_unit.py` | `72` |
| `tests/test_acoustic_gray_zone_unit.py` | `50` |
| `tests/test_posterior_fuser_unit.py` | `48` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `31` |
| `tests/test_coupled_runner_coherence.py` | `30` |
| `tests/test_gap_motif_witness_unit.py` | `29` |
| `tests/test_w4d2_01_fusion_contract_and_ssa.py` | `27` |
| `tests/test_s05_yourmt3_wpn4.py` | `24` |
| `tests/test_yourmt3_cache_bridge_unit.py` | `24` |
| `tests/test_state_tensor_hardening.py` | `23` |
| `tests/test_yourmt3_logit_controller_unit.py` | `23` |
| `tests/test_urtext_track_builder_unit.py` | `22` |
| `tests/test_red_note_slot_overlay_unit.py` | `21` |
| `tests/test_score_motif_graph_unit.py` | `21` |
| `tests/test_w4d2_10_domain3_and_urtext.py` | `21` |
| `tests/test_transkun_cache_bridge_unit.py` | `20` |
| `tests/test_w4d2_07_spectral_and_articulation.py` | `20` |
| `tests/test_s08_t5_stitching_r8.py` | `18` |
| `tests/test_urtext_arbitrator_unit.py` | `18` |
| `tests/test_s04_statetensor_transkun_rob.py` | `17` |
| `tests/test_s12_coupled_graph_runner.py` | `15` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `15` |
| `tests/test_s07_taxonomy_motif_graph_populis.py` | `11` |
| `tests/test_s09_urtext_dual_output.py` | `10` |
| `tests/test_neural_piano_unit.py` | `9` |
| `tests/test_pipeline_frontend_contracts.py` | `9` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `9` |
| `tests/test_global_controller_unit.py` | `8` |
| `tests/test_bar_grid_ssot.py` | `7` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `7` |
| `tests/test_hairpin_pla_and_excitation_unit.py` | `6` |
| `tests/test_pipeline_refinement_contracts.py` | `6` |
| `tests/test_symbolic_lexicon_unit.py` | `6` |
| `tests/test_w1_foundation_and_physics_parity.py` | `5` |
| `tests/test_w4b_domain3_dna_matrix_and_kmgat.py` | `5` |
| `tests/test_w4d2_11_monotonic_bus_and_dag.py` | `5` |
| `tests/test_acoustic_bleed_echo_sanitizer_unit.py` | `4` |
| `tests/test_w4d_core_remediation.py` | `4` |
| `tests/test_yourmt3_runner_unit.py` | `4` |
| `tests/test_ornament_promoter_unit.py` | `3` |
| `tests/test_populis_consensus_unit.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_w4d2_03_bargrid_structure_and_frontend.py` | `3` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `3` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/coupled/AcousticGrayZoneOracle.py` | `engine.coupled.AcousticGrayZoneOracle` | `349` | `15` | `C149` | `189` | `13` | `1` | `1` / `17` |
| `engine/coupled/CoupledGraphRunner.py` | `engine.coupled.CoupledGraphRunner` | `542` | `12` | `C131` | `348` | `5` | `2` | `2` / `16` |
| `engine/coupled/DampedBeliefReinforcement.py` | `engine.coupled.DampedBeliefReinforcement` | `530` | `15` | `C67` | `318` | `6` | `2` | `5` / `21` |
| `engine/coupled/DomainFusionContract.py` | `engine.coupled.DomainFusionContract` | `236` | `14` | `C7` | `142` | `6` | `0` | `11` / `3` |
| `engine/coupled/GapMotifWitness.py` | `engine.coupled.GapMotifWitness` | `540` | `15` | `C21` | `333` | `9` | `3` | `1` / `31` |
| `engine/coupled/PosteriorAttributeFuser.py` | `engine.coupled.PosteriorAttributeFuser` | `526` | `15` | `C54` | `243` | `5` | `1` | `6` / `17` |
| `engine/coupled/RedNoteSlotOverlay.py` | `engine.coupled.RedNoteSlotOverlay` | `525` | `15` | `C88` | `271` | `5` | `3` | `2` / `26` |
| `engine/coupled/ScoreMotifGraph.py` | `engine.coupled.ScoreMotifGraph` | `547` | `12` | `C151` | `277` | `1` | `1` | `4` / `20` |
| `engine/coupled/StateTensor.py` | `engine.coupled.StateTensor` | `480` | `13` | `C164` | `509` | `3` | `7` | `1` / `4` |
| `engine/coupled/TranskunCacheBridge.py` | `engine.coupled.TranskunCacheBridge` | `549` | `13` | `C74` | `243` | `3` | `1` | `4` / `21` |
| `engine/coupled/UrtextArbitrator.py` | `engine.coupled.UrtextArbitrator` | `353` | `13` | `C97` | `193` | `0` | `0` | `1` / `17` |
| `engine/coupled/UrtextDiffIO.py` | `engine.coupled.UrtextDiffIO` | `143` | `9` | `C166` | `88` | `3` | `1` | `2` / `7` |
| `engine/coupled/UrtextIdiomPriors.py` | `engine.coupled.UrtextIdiomPriors` | `247` | `13` | `C97` | `153` | `3` | `3` | `3` / `9` |
| `engine/coupled/UrtextTrackBuilder.py` | `engine.coupled.UrtextTrackBuilder` | `504` | `12` | `C166` | `329` | `5` | `0` | `1` / `32` |
| `engine/coupled/YourMT3CacheBridge.py` | `engine.coupled.YourMT3CacheBridge` | `545` | `13` | `C35` | `277` | `7` | `1` | `6` / `21` |
| `engine/coupled/YourMT3LogitController.py` | `engine.coupled.YourMT3LogitController` | `497` | `13` | `C135` | `267` | `5` | `4` | `4` / `17` |
| `engine/coupled/__init__.py` | `engine.coupled` | `65` | `0` | `C74` | `41` | `0` | `0` | `0` / `0` |

### `engine/coupled/AcousticGrayZoneOracle.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `V1_SILENCE_REL_DB` | `L15` | `-18.0` |
| `V1_SILENCE_ABS_DB` | `L16` | `-55.0` |
| `A1_MARGIN_S0_FLOOR` | `L17` | `-3.5` |
| `A1_NO_HOTDB_STRONG_S0` | `L18` | `-1.5` |
| `A2_BMR_MIN_DB` | `L19` | `10.0` |
| `A2_EIGEN_DEFICIT_FLOOR_DB` | `L20` | `-2.5` |
| `A2_MARGIN_S0_HARD_FLOOR` | `L21` | `-14.0` |
| `VACUUM_S0_FLOOR` | `L22` | `-14.0` |
| `VACUUM_EIGEN_DB` | `L23` | `-12.0` |
| `_EIGEN_FP16_FLOOR` | `L24` | `0.0001` |
| `_S0_PRE_WIN_SEC` | `L25` | `0.02` |
| `_S0_POST_MIN_SEC` | `L26` | `0.025` |
| `_S0_POST_MAX_SEC` | `L27` | `0.045` |

#### Classes & Complete Data Contracts

##### `AcousticGrayZoneResult` (`L31`) — Calibrated Channel A1 OR A2 acoustic verdict + V1 hard silence veto for WP-E2 red-note imputation.

| Field | Type | Default |
|---|---|---|
| `midiPitch` | `int` | `-` |
| `tSec` | `float` | `-` |
| `durSec` | `float` | `-` |
| `channel` | `AcousticChannel` | `-` |
| `passesAcoustic` | `bool` | `-` |
| `zScore` | `float` | `-` |
| `marginS0` | `float \| None` | `-` |
| `bmrDb` | `float` | `-` |
| `cohS4` | `float` | `-` |
| `medSnrDb` | `float` | `-` |
| `atkJumpDb` | `float` | `-` |
| `eigenDeltaDb` | `float` | `-` |
| `frameRmsRelDb` | `float` | `-` |
| `reason` | `str` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_tuningTimeScale` | internal | `L50` | `3` | `(tuningCents) -> float` | Exact time-stretch scale matching `NeuralPiano` and `HotSpectralDB.transkunFrameToWallSec`. |
| `_resolveTranskunTimeScale` | internal | `L60` | `8` | `(stateTensor) -> float` | Resolve authoritative Transkun frame-clock timeScale from `StateTensor` (with legacy tuning fallback). |
| `_finiteOrZero` | internal | `L73` | `2` | `(val) -> float` | - |
| `_validateQueryInputs` | internal | `L78` | `14` | `(midiPitch, tSec, durSec, codecBandwidthHz) -> tuple[int, float, float]` | - |
| `_queryTranskunMarginS0` | internal | `L95` | `8` | `(stateTensor, midiPitch, tSec, durSec) -> float \| None` | Query narrow onset-focused Transkun S0 margin with tuningCents time-stretch compensation (anti-trill steal). |
| `_queryEigenDeltaDb` | internal | `L117` | `13` | `(stateTensor, midiPitch, tSec, durSec) -> float \| None` | Compute observed-vs-predicted CQT magnitude residual in dB (`20*log10` for `\\|CQT\\|` amplitude). |
| `_bassSteadyBank` | internal | `L145` | `4` | `(hotDb, midiPitch) -> np.ndarray \| None` | - |
| `_queryTargetMagnitude` | internal | `L152` | `9` | `(hotDb, midiPitch, t0, t1) -> tuple[float \| None, float]` | - |
| `_bassSteadySnrAndBmr` | internal | `L175` | `12` | `(hotDb, midiPitch, t0, t1) -> tuple[float \| None, float \| None]` | - |
| `_scoreChannelA1` | internal | `L195` | `4` | `(marginS0, eigenDeltaDb, cohS4, medSnrDb, atkJumpDb, isBowed) -> float` | - |
| `_scoreChannelA2` | internal | `L209` | `3` | `(marginS0, bmrDb, cohS4, medSnrDb, eigenDeltaDb, isBowed) -> float` | - |
| `_isVacuumVeto` | internal | `L221` | `9` | `(marginS0, eigOpt, cohS4, medSnrDb, isBowed, bmrDb) -> bool` | - |
| `_passesA1` | internal | `L233` | `14` | `(marginS0, eigOpt, cohS4, medSnrDb, atkJumpDb, isBowed) -> bool` | - |
| `_passesA2` | internal | `L247` | `15` | `(midiPitch, effBw, bmrDb, eigOpt, marginS0, *, targetMag, zeroMagFloor, cohS4, medSnrDb, tun...` | - |
| `_fmtS0` | internal | `L266` | `2` | `(marginS0) -> str` | - |
| `_classifyOracleChannel` | internal | `L270` | `12` | `(p, effBw, locRmsDb, relRmsDb, marginS0, eigOpt, eigenDeltaDb, cohS4, medSnrDb, atkJumpDb, b...` | - |
| `_resolveRmsWithConservativeFallback` | internal | `L292` | `12` | `(hotDb, t0, t1, marginS0, eigOpt) -> tuple[float, float]` | - |
| `queryAcousticGrayZone` | **public** | `L307` | `13` | `(midiPitch, tSec, durSec, hotDb, stateTensor, codecBandwidthHz) -> AcousticGrayZoneResult` | H-08 Calibrated Acoustic Gray-Zone Oracle: Channel A1 OR A2 gated by V1 hard silence veto. |

### `engine/coupled/CoupledGraphRunner.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L52` | `logging.getLogger(__name__)` |
| `PURE_GLOBAL_FEATURES` | `L66` | `('A1', 'A2', 'A5', 'A6', 'A11', 'A12', 'A13', 'A15', 'A17', 'A21', 'A22', 'A23', 'A24', 'A25', 'A31')` |
| `PURE_PER_LINE_FEATURES` | `L70` | `('A3', 'A7', 'A8', 'A10', 'A14', 'A18', 'A19', 'A27', 'A29')` |
| `HYBRID_FEATURES` | `L73` | `('A4', 'A9', 'A16', 'A20', 'A26', 'A28', 'A30', 'A32')` |
| `TWELVE_WAVE_SPECS` | `L102` | `(WaveSpec(1, 'ingress_acoustics', ('A1', 'A2', 'A21', 'A22', 'A23'), (), ('audioMeta', 'hotSpectralDb', 'structurePre', 'routingPlan'), ('R15',)), WaveSpec(2, 'frontend_decode_and_cache', ('A3', 'A4', 'A8', 'A14', 'A1...` |

#### Classes & Complete Data Contracts

##### `WaveSpec` (`L79`) — Static SSA contract for one wave of the 12-Wave Hazard-Free Coupled DAG.

| Field | Type | Default |
|---|---|---|
| `waveId` | `int` | `-` |
| `name` | `str` | `-` |
| `features` | `tuple[str, ...]` | `-` |
| `readsSlots` | `tuple[str, ...]` | `-` |
| `writesSlots` | `tuple[str, ...]` | `-` |
| `channels` | `tuple[str, ...]` | `()` |

##### `DagAuditSummary` (`L91`)

| Field | Type | Default |
|---|---|---|
| `waves` | `int` | `-` |
| `globalCount` | `int` | `-` |
| `perLineCount` | `int` | `-` |
| `hybridCount` | `int` | `-` |
| `slotsVerified` | `int` | `-` |
| `rawHazards` | `int` | `-` |
| `warHazards` | `int` | `-` |
| `wawHazards` | `int` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_managedStore` | internal | `L56` | `2` | `(store) -> Iterator[_TStore]` | Close SQLite-backed stores deterministically on exit (prevents Windows file locks). |
| `_validateFeaturePartition` | internal | `L117` | `10` | `(specs) -> tuple[int, int, int]` | - |
| `validateTwelveWaveDag` | **public** | `L128` | `12` | `(specs) -> DagAuditSummary` | Statically verify the coupled wave DAG for exact 15/9/8 partition and 0 RAW/WAR/WAW hazards. |
| `_buildBarBoundsForBus` | internal | `L154` | `2` | `(structure, durationSec) -> list[tuple[int, float, float]]` | Derive measure `(measureNumber, startSec, endSec)` spans via `BarGridSSOT.buildCanonicalBarWindows`. |
| `_commitSlotIfUnwritten` | internal | `L168` | `2` | `(stateTensor, slot, writer, value) -> None` | - |
| `_capturePipelineBusBaseline` | internal | `L173` | `12` | `(stateTensor, graph, structure, hotDb, preset, store, hallProf, cfg, codecProfile) -> None` | Wave 3 `R1` Pass-1 DualClockBus baseline: snapshots frozen `(alpha0, beta0, gamma0, eq0, diag_0)`. |
| `_runWave4ArticulationMixerForm` | internal | `L216` | `12` | `(stateTensor, graph, fe, structure, hotDb, audio, preset, store, hallProf, routingPlan, cfg,...` | - |
| `_runWave6DualBandAndController` | internal | `L261` | `3` | `(stateTensor, graph, fe, structure, hotDb, audio, sr, preset, hallProf, routingPlan, cfg, mi...` | - |
| `_runWave7HybridRopetree` | internal | `L285` | `3` | `(stateTensor, graph, isNeuralMode, audio, sr, preset, store, prior, hallProf, cfg, effective...` | - |
| `_resolveCodecBandwidthHz` | internal | `L310` | `2` | `(sr, codecProfile) -> float` | - |
| `_syncCodecConfig` | internal | `L318` | `1` | `(cfg, codecProfile) -> EngineConfig` | - |
| `_refreshPostRefinementArtifacts` | internal | `L325` | `8` | `(graph, preset, stateTensor, residualBars) -> tuple[CandidateNoteGraph, Any]` | Recompute formMarkers, octaveShifts, notesPerInstrument, barFeats16/ssm, and SSOT motifGraph after Wave 7/8. |
| `_patchScopedBarHands` | internal | `L349` | `10` | `(notes, reSplit, barBounds, activeBars) -> list[Any]` | - |
| `_applyWave5BarNodeDnaPriors` | internal | `L368` | `10` | `(graph, preset, prior, songDna, stateTensor, soloPianoMode) -> CandidateNoteGraph` | - |
| `_applyWave9FinalArticulationAndCommit` | internal | `L386` | `11` | `(graph, preset, store, hallProf, cfg, stateTensor) -> CandidateNoteGraph` | - |
| `_validateRunInputs` | internal | `L404` | `4` | `(inputAudio, seedMidi) -> Path` | - |
| `_analyzeWave1Structure` | internal | `L413` | `3` | `(audio, sr, src, syncedCfg, preset) -> StructureMap` | - |
| `runCoupled12WaveGraph` | **public** | `L421` | `11` | `(inputAudio, outDir, cfg, seedMidi, exportMscz, autoCalibrate, title, runId) -> RecoveryResult` | Execute the 12-Wave Hazard-Free Coupled DAG over a run-local `StateTensor Z`. |

### `engine/coupled/DampedBeliefReinforcement.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `BETA_BY_TYPE` | `L22` | `(BETA_TEMP, BETA_VERT, BETA_MOT)` |
| `BETA_SUM` | `L23` | `BETA_TEMP + BETA_VERT + BETA_MOT` |
| `TYPE_INDEX` | `L24` | `{'temp': 0, 'vert': 1, 'mot': 2}` |
| `TAU_RED_PROB` | `L26` | `0.8` |
| `TAU_RED_LOG_ODDS` | `L27` | `math.log(0.8 / 0.2)` |
| `_TUPLET_KINDS` | `L33` | `frozenset({'S1_subset4', 'S2A_alternating_pivot', 'S2B_cyclic_ostinato', 'S2C_octave_cell'})` |

#### Classes & Complete Data Contracts

##### `RedNoteDecision` (`L37`) — Verified WP-E2 advisory red-note decision passing Dual-Evidence Law + KM-damped BP + fatigue caps.

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `-` |
| `beatInBar` | `int` | `-` |
| `slotIndex` | `int` | `-` |
| `instrumentId` | `str` | `-` |
| `midiPitch` | `int` | `-` |
| `onsetSec` | `float` | `-` |
| `expectedDurSec` | `float` | `-` |
| `sourceKind` | `str` | `-` |
| `witnessCount` | `int` | `-` |
| `contraCount` | `int` | `-` |
| `witnessBars` | `tuple[int, ...]` | `-` |
| `acousticChannel` | `str` | `-` |
| `acousticZScore` | `float` | `-` |
| `bpDeltaNats` | `float` | `-` |
| `finalLogOdds` | `float` | `-` |
| `posteriorProb` | `float` | `-` |
| `reason` | `str` | `-` |

##### `BeliefReinforcementOutput` (`L60`) — Deterministic run-local output of `runDampedBeliefReinforcement` (ZERO `.smmdna` mutation).

| Field | Type | Default |
|---|---|---|
| `decisions` | `list[RedNoteDecision]` | `-` |
| `ledger` | `dict[str, Any]` | `-` |
| `circuitBreakerTripped` | `bool` | `-` |
| `rawProposalCount` | `int` | `-` |
| `bpIterations` | `int` | `-` |
| `maxContractionRatio` | `float` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateProposal` | internal | `L71` | `7` | `(prop) -> None` | - |
| `_dedupProposals` | internal | `L82` | `5` | `(proposals) -> list[GapWitnessProposal]` | Validate every proposal and deduplicate identical (measure, beat, slot, inst, pitch) hypotheses. |
| `_buildBpOperators` | internal | `L101` | `8` | `(nNodes, factorGroups) -> tuple` | - |
| `bpOneStepOperator` | **public** | `L149` | `2` | `(mu, phiAc, cMats, fMat, eF, eU, eT, eW, degNodeType, fDeg) -> tuple[np.ndarray, np.ndarray]` | Single double-normalized cavity-excluded BP operator T(mu) via SciPy CSR SpMM (L_T <= 0.80). |
| `runDampedFactorBp` | **public** | `L168` | `12` | `(phiAc, factorGroups, *, nIters, dampingLambda) -> tuple[np.ndarray, np.ndarray, float]` | Run KM-damped cavity-excluded CSR SpMM BP; returns (finalQ, bpDelta, maxContractionRatio). |
| `_resolveMeterBeatStep` | internal | `L198` | `4` | `(graph) -> tuple[int, float, float]` | - |
| `_activeBeatsByInst` | internal | `L209` | `3` | `(graph) -> dict[str, set[int]]` | - |
| `_isReverbTacetCarryover` | internal | `L220` | `10` | `(prop, ac, stateTensor) -> bool` | - |
| `_restVetoReason` | internal | `L236` | `12` | `(prop, ac, bpb, phraseFinalBars, activeBeats, downbeatBeatIndices, stateTensor) -> str \| None` | Enforce Dual-Evidence Law (zScore > 0), V1 reverb-tacet carryover, V2 phrase-final drop, and V3 active-beat window. |
| `acousticUncertaintyBell` | **public** | `L261` | `10` | `(ac) -> float` | Separate A1_signal uncertainty bell from A2_masked masking-depth gain (`clip((bmrDb-6)/18, 0.40, 1.0)`). |
| `computeBoundedDnaBias` | **public** | `L278` | `3` | `(ac, barAlpha, rawDnaLogOdds) -> float` | - |
| `_computeCandidatePhi` | internal | `L285` | `9` | `(proposals, acResults, vetoes, nAnchors, dnaAlphaBar, dnaBarAlphas, dnaPitchLogPriors) -> np...` | - |
| `_bestInstVertGroup` | internal | `L305` | `9` | `(proposals, gIdxs, phi) -> list[int]` | - |
| `_selectVerticalFactorMembers` | internal | `L322` | `5` | `(proposals, idxs, phi) -> list[int]` | - |
| `_buildCandidateFactorGraph` | internal | `L332` | `12` | `(proposals, acResults, vetoes, cleanedAnchorBars, dnaAlphaBar, dnaBarAlphas, dnaPitchLogPrio...` | Build peer-only cavity-excluded factor graph without motif double-counting or vetoed-node dilution. |
| `_isUnanimousTupletBar` | internal | `L365` | `6` | `(ds) -> bool` | - |
| `_computeUnanimousSets` | internal | `L373` | `5` | `(ranked) -> tuple[set[tuple[str, int]], set[int]]` | - |
| `_applyFatigueCaps` | internal | `L381` | `11` | `(accepted, nBlack, nBars, isTutti) -> list[RedNoteDecision]` | - |
| `_buildLedgerDict` | internal | `L406` | `3` | `(status, cleanedAnchors, rawCount, postBp, chosen, bpIters, maxContraction, vetoCounts) -> d...` | - |
| `_collectAcceptedDecisions` | internal | `L428` | `8` | `(proposals, acResults, vetoes, finalQ, bpDelta) -> list[RedNoteDecision]` | - |
| `_resolveInputs` | internal | `L449` | `6` | `(graphCleaned, arb, hotDb, stateTensor, proposalsOverride) -> tuple[HotSpectralDB \| None, l...` | - |
| `_evaluateAllCandidates` | internal | `L462` | `6` | `(graphCleaned, proposals, bpb, effHotDb, stateTensor, codecBandwidthHz) -> tuple[list[Acoust...` | - |
| `_resolveTotalBars` | internal | `L476` | `2` | `(graph, totalMeasures) -> int` | - |
| `_earlyOutput` | internal | `L486` | `1` | `(status, tripped, cleanedAnchors, rawCount, vetoCounts) -> BeliefReinforcementOutput` | - |
| `_shouldTripPostOracleBreaker` | internal | `L492` | `6` | `(nBlack, proposals, vetoes, cbLimit) -> bool` | - |
| `runDampedBeliefReinforcement` | **public** | `L497` | `15` | `(graphCleaned, arb, *, hotDb, stateTensor, totalMeasures, isTutti, codecBandwidthHz, proposa...` | Run WP-E2 Dual-Evidence KM-damped CSR SpMM BP (zero `.smmdna` mutation, deterministic ledger). |

### `engine/coupled/DomainFusionContract.py`

> Canonical 3-Domain Fusion Mathematical Contract SSOT (calibrated nats LLR, C^1 OOD ramp, dominance & breakers).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `OOD_ALPHA_FLOOR` | `L12` | `0.15` |
| `OOD_ALPHA_FULL` | `L13` | `0.55` |
| `OOD_ALPHA_SPAN` | `L14` | `OOD_ALPHA_FULL - OOD_ALPHA_FLOOR` |
| `_SMOOTH_TIE_EPS` | `L15` | `1e-05` |
| `_MIN_TEMPERATURE` | `L16` | `0.25` |
| `DOMAIN_BUDGETS` | `L18` | `MappingProxyType({'note_existence': MappingProxyType({'B1': 6.0, 'B2': 1.0, 'B3': 1.8, 'tauGray': 1.5, 'tauHard': 3.5}), 'grid': MappingProxyType({'B2': 0.026, 'B3': 0.02, 'maxTotal': 0.048}), 'hand_split': MappingPro...` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_requireFinite` | internal | `L37` | `3` | `(name, val) -> float` | - |
| `verifyDomainBudgetInvariants` | **public** | `L43` | `6` | `() -> None` | Fail-loud startup verification of asymmetric anti-conspiracy dominance margins. |
| `computeDnaTrustWeight` | **public** | `L60` | `4` | `(alphaBar, nBars, familyMatch, styleMargin) -> float` | C^1-smoothstep external DNA trust weight with Empirical-Bayes bar shrinkage, family & style-margin gates. |
| `smoothBoundLlr` | **public** | `L83` | `2` | `(llr, bound) -> float` | Strictly monotonic smooth saturation B * tanh(llr / B) preserving ranking resolution under extremes. |
| `calibrateLogitToLlr` | **public** | `L92` | `1` | `(zClass, zNull, temp, logPriorClass, logPriorNull) -> float` | Convert raw logits into a pure Bayes factor LLR in nats by removing training class log-prior odds. |
| `_sigmoid` | internal | `L108` | `1` | `(x) -> float` | - |
| `computeHarmonicityGate` | **public** | `L113` | `2` | `(snrWeight, hRatio, sfm, cohS4) -> float` | Attenuate Domain-1 confidence to 0 during non-musical bursts (applause, coughs, pedal thumps). |
| `shouldVetoDeleteD1` | **public** | `L129` | `2` | `(s0Veto, hotVeto) -> bool` | Canonical disjunctive (OR) internal Domain-1 delete veto: either strong sensor protects a genuine note. |
| `fuseInternalD1PrecisionWeighted` | **public** | `L134` | `4` | `(s0Llr, hotLlr, bmrDb, f0Hz, codecBwHz) -> float` | Precision-weighted internal D1 fusion discounting HotSpectralDB when physically masked or band-limited. |
| `_estimateNotesSplitMidpoint` | internal | `L155` | `9` | `(notes) -> float \| None` | - |
| `resolveLocalSplitPitch` | **public** | `L167` | `14` | `(barNum, graph, barNodePriors) -> float` | Resolve tempo/register-adaptive RH/LH split pitch for `barNum` without a hardcoded C4 (60) cliff. |
| `evaluate3TierCircuitBreaker` | **public** | `L185` | `9` | `(*, barEdits, barGraceFrac, barFlipFrac, d3OverrideBarFrac, outerRollbackFrac, alphaBar, sfm...` | Deterministic 3-tier circuit breaker (per-bar, per-piece, OOD) returning `(tripped, reason)`. |
| `verifyModelManifestEntry` | **public** | `L205` | `11` | `(artifactPath, metaDict, activeD1Sha256, maxEce) -> None` | Fail-loud model provenance and calibration contract check against manifest metadata. |
| `resolveInferenceDevice` | **public** | `L228` | `5` | `(requested) -> str` | Resolve inference device deterministically (`auto` -> `cuda` if available else `cpu`). |

### `engine/coupled/GapMotifWitness.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `MAX_POSTING_CAP` | `L20` | `64` |
| `MIN_BEAT_ACC_CHROMA_COS` | `L21` | `0.72` |
| `MIN_GAP_IOI_RATIO` | `L22` | `1.55` |
| `MIN_LEAD_GAP_IOI_RATIO` | `L23` | `0.75` |
| `MIN_WITNESS_COUNT` | `L24` | `2` |
| `SLOT_CLUSTER_SEC` | `L25` | `0.024` |
| `DEFAULT_PITCH_RANGE` | `L26` | `(21, 108)` |
| `_SUBSET4_IDX6` | `L27` | `tuple(combinations(range(6), 4))` |
| `_SUBSET4_IDX5` | `L28` | `tuple(combinations(range(5), 4))` |

#### Classes & Complete Data Contracts

##### `GapWitnessProposal` (`L32`) — Gap-tolerant symbolic witness proposal (Channel S) for a missing attack or vertical chord partner.

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `-` |
| `beatInBar` | `int` | `-` |
| `slotIndex` | `int` | `-` |
| `instrumentId` | `str` | `-` |
| `midiPitch` | `int` | `-` |
| `onsetSec` | `float` | `-` |
| `expectedDurSec` | `float` | `-` |
| `sourceKind` | `WitnessSourceKind` | `-` |
| `witnessCount` | `int` | `-` |
| `contraCount` | `int` | `-` |
| `witnessBars` | `tuple[int, ...]` | `-` |
| `transpositionSemitones` | `int` | `-` |
| `structuralConfidence` | `float` | `-` |
| `reason` | `str` | `-` |

##### `_BeatSlot` (`L51`)

| Field | Type | Default |
|---|---|---|
| `onsetSec` | `float` | `-` |
| `pitches` | `tuple[int, ...]` | `-` |
| `leadPitch` | `int` | `-` |
| `durSec` | `float` | `0.08` |

##### `_BeatRec` (`L59`)

| Field | Type | Default |
|---|---|---|
| `mNum` | `int` | `-` |
| `beatInBar` | `int` | `-` |
| `instId` | `str` | `-` |
| `startSec` | `float` | `-` |
| `endSec` | `float` | `-` |
| `slots` | `list[_BeatSlot]` | `-` |
| `slotIoi` | `float` | `-` |
| `accChroma` | `np.ndarray` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolvePitchRanges` | internal | `L70` | `5` | `(graph, preset) -> dict[str, tuple[int, int]]` | - |
| `_clusterBeatNotes` | internal | `L75` | `8` | `(beatNotes) -> list[_BeatSlot]` | - |
| `_beatAccChroma` | internal | `L95` | `6` | `(allNotes, instId, t0, t1) -> np.ndarray` | - |
| `_chromaOk` | internal | `L104` | `4` | `(cA, cB, deltaP) -> bool` | Verify accompaniment chroma alignment where `deltaP = pTarget - pPeer` (roll target `cA` by `-deltaP`). |
| `_packOneBeatInst` | internal | `L114` | `4` | `(mNum, beatInBar, instId, t0, t1, instNotes, barPool) -> _BeatRec` | - |
| `_mapBeatToCanonicalBar` | internal | `L121` | `2` | `(bAbs, t0, t1, winStarts, winStartBeats, bpb) -> tuple[int, int]` | - |
| `_collectBeatBuckets` | internal | `L131` | `8` | `(graph, bts, useDyn, beatSec, nTotal, winStarts, winStartBeats, bpb) -> tuple[dict[int, list...` | - |
| `_buildBeatRecords` | internal | `L153` | `9` | `(graph) -> tuple[list[_BeatRec], dict[tuple[int, int, str], _BeatRec], int]` | - |
| `_detectLeadingGaps` | internal | `L179` | `4` | `(rec, need, refIoi) -> list[tuple[int, float]]` | - |
| `_detectTrailingGaps` | internal | `L188` | `5` | `(rec, targetN, rem, refIoi) -> list[tuple[int, float]]` | - |
| `_detectGapSlots` | internal | `L202` | `11` | `(rec, targetN, refIoi) -> list[tuple[int, float]]` | - |
| `_buildSubset4Index` | internal | `L221` | `7` | `(recs) -> dict[tuple, list[_BeatRec]]` | - |
| `_voteSubsetPeers` | internal | `L234` | `9` | `(rec, peers, obsPos, obsP, sub0, mSlot, pitchRange) -> tuple[int, set[int], int] \| None` | - |
| `_refIoiForRec` | internal | `L256` | `5` | `(r, recMap) -> float` | - |
| `_proposeSource1ForRec` | internal | `L261` | `12` | `(r, recMap, sIdx, pitchRange) -> list[GapWitnessProposal]` | - |
| `_evalPivot` | internal | `L284` | `10` | `(r, mSlot, estOn, barIoi, slotP, recMap, pitchRange) -> GapWitnessProposal \| None` | - |
| `_octaveCellNeighbor` | internal | `L300` | `11` | `(mSlot, slotP, nAdjOct) -> int \| None` | - |
| `_evalOctaveCell` | internal | `L312` | `13` | `(r, mSlot, estOn, barIoi, slotP, pitchRange) -> GapWitnessProposal \| None` | Recover missing pitch in a +-12 octave oscillation cell using exact parity-mate sign (no self-witness). |
| `_isPeriodOstinatoConsistent` | internal | `L332` | `7` | `(flat, period, tgtOff) -> bool` | - |
| `_flattenBarOstinato` | internal | `L345` | `7` | `(r, mSlot, slotP, recMap, bpb) -> tuple[list[int \| None], int]` | - |
| `_evalCyclicOstinato` | internal | `L360` | `10` | `(r, mSlot, estOn, barIoi, slotP, recMap, bpb, pitchRange) -> GapWitnessProposal \| None` | Recover missing slot in a verified cyclic ostinato across all beats of the bar (safe for bpb > 4). |
| `_evalSource2Rec` | internal | `L380` | `11` | `(r, barIoi, recMap, bpb, pitchRange) -> list[GapWitnessProposal]` | - |
| `_proposeSource2Bar` | internal | `L393` | `6` | `(bRecs, recMap, bpb, pitchRange) -> list[GapWitnessProposal]` | - |
| `_rhythmicGridSlotIndex` | internal | `L401` | `5` | `(r, sl) -> int` | Map an observed slot onset into the same rhythmic beat-grid index coordinate as S1/S2. |
| `_peerVoicingMatches` | internal | `L414` | `5` | `(r, peer, skipIdx, dp) -> bool` | - |
| `_voteVerticalSlot` | internal | `L424` | `15` | `(r, sIdx, peers, voiceEnd, pitchRange) -> GapWitnessProposal \| None` | - |
| `_buildVerticalSigIndex` | internal | `L455` | `8` | `(recs) -> dict[tuple, list[_BeatRec]]` | - |
| `_proposeSource3Rec` | internal | `L467` | `12` | `(r, sigIdx, pitchRange) -> list[GapWitnessProposal]` | - |
| `_proposeSource3` | internal | `L483` | `10` | `(recs, byBar, pitchRanges) -> list[GapWitnessProposal]` | - |
| `_buildExistingOnsetIndex` | internal | `L496` | `4` | `(notes) -> dict[tuple[str, int], list[float]]` | - |
| `_hasExistingCollision` | internal | `L506` | `5` | `(prop, existingIndex) -> bool` | - |
| `findGapMotifWitnesses` | **public** | `L515` | `15` | `(graph, *, rhoImp, rhoOdd, preset) -> list[GapWitnessProposal]` | H-07 Gap-Tolerant Motif Witness Engine (Sources 1, 2A/2B/2C, 3; sibling to untouched ScoreMotifGraph). |

### `engine/coupled/PosteriorAttributeFuser.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MIN_NOTE_DUR_SEC` | `L16` | `0.02` |
| `_MAX_ONSET_SHIFT_SEC` | `L17` | `0.011` |
| `_POSTERIOR_MATCH_TOL_SEC` | `L18` | `0.055` |
| `_VEL_MIN_DEFAULT` | `L19` | `28` |
| `_VEL_MAX_DEFAULT` | `L20` | `122` |

#### Classes & Complete Data Contracts

##### `T5FusionReport` (`L24`) — Telemetry and SSA payload from single canonical `T5` posterior fusion (`A9+A3`, `A7`, `A9+A20`).

| Field | Type | Default |
|---|---|---|
| `notesProcessed` | `int` | `0` |
| `onsetsRefined` | `int` | `0` |
| `meanAbsOnsetShiftMs` | `float` | `0.0` |
| `dualOffsetsSplit` | `int` | `0` |
| `hallTailsTrimmed` | `int` | `0` |
| `velocitiesFused` | `int` | `0` |
| `fusedPosteriors` | `tuple[NotePosteriorRecord, ...]` | `()` |
| `acousticOffsetsSec` | `tuple[float, ...]` | `()` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `indexPosteriorsByPitch` | **public** | `L37` | `5` | `(posteriors) -> dict[int, tuple[list[float], list[NotePosteriorRecord]]]` | - |
| `matchPosteriorRecord` | **public** | `L51` | `6` | `(midiPitch, onsetSec, indexed) -> NotePosteriorRecord \| None` | - |
| `_indexPosteriorsWithIds` | internal | `L68` | `6` | `(posteriors) -> dict[int, tuple[list[float], list[tuple[int, NotePosteriorRecord]]]]` | - |
| `_matchPosteriorUnique` | internal | `L82` | `7` | `(midiPitch, onsetSec, indexed, usedIds) -> tuple[int \| None, NotePosteriorRecord \| None]` | 1-to-1 nearest posterior match within tolerance, preventing multi-note aliasing. |
| `_parabolicPeakOffset` | internal | `L105` | `4` | `(fluxRow, mPk, lo, hi, pkVal) -> float` | - |
| `_estimateSubFrameRiseSec` | internal | `L115` | `12` | `(fluxRow, microSec, tOn) -> tuple[float \| None, float]` | Locate sub-frame attack peak for symmetric `center=True` STFT flux with attack-excluded context median. |
| `_posteriorUncertainty` | internal | `L148` | `4` | `(posterior) -> float` | - |
| `refineOnsetA9A3` | **public** | `L158` | `14` | `(midiPitch, onsetSec, offsetSec, posterior, hotDb, archetype) -> float` | Entropy-gated `A9 + A3` sub-frame onset refinement bounded to `+-11 ms`. |
| `_mergeSustainSpans` | internal | `L182` | `8` | `(sustainSpans) -> list[tuple[float, float]]` | Sort and coalesce overlapping/touching finite `CC64` sustain spans. |
| `_findActiveSustainEnd` | internal | `L194` | `9` | `(onsetSec, offsetSec, sustainSpans, alreadyMerged) -> float \| None` | - |
| `_estimateAcousticDecayStopSec` | internal | `L212` | `12` | `(magRow, microSec, onsetSec, startCheckSec, maxEndSec, decayRatioFloor, globalNoiseFloor) ->...` | Track when `pitchMagH1` decays below `decayRatioFloor * attackPeak` under active sustain. |
| `_isHallTrimEligible` | internal | `L239` | `10` | `(nMicro, microSec, onsetSec, notatedOff, hallRt60Sec) -> bool` | - |
| `_trimUnpedaledHallTail` | internal | `L247` | `9` | `(magRow, snrRow, microSec, onsetSec, notatedOff, hallRt60Sec, midiPitch, globalNoiseFloor) -...` | Trim verified dead diffuse hall overhang on unpedaled notes (`hallRt60Sec >= 0.8s`), protecting sustained treble. |
| `_capNotatedByNextOnset` | internal | `L275` | `5` | `(onsetSec, notatedOff, nextSamePitchOnset) -> float` | - |
| `computeDualOffsetsA7` | **public** | `L284` | `14` | `(midiPitch, onsetSec, offsetSec, sustainSpans, nextSamePitchOnset, hotDb, hallRt60Sec, activ...` | Compute `A7` dual `(notatedOffsetSec, acousticOffsetSec, hallTrimmed)` with collision-aware damper check. |
| `fuseVelocityA9A20` | **public** | `L335` | `7` | `(rawVelocity, acousticTarget, phiDelta, voicingDelta, posterior, velMin, velMax) -> int` | Single canonical `T5` entropy-gated Bayesian `A9 + A20` velocity fusion (`[28..122]` default). |
| `_buildNextOnsetLookup` | internal | `L365` | `3` | `(notes) -> dict[tuple[str, int], list[float]]` | Build per-`(instrumentId, midiPitch)` sorted onset lookup so instruments never cross-truncate. |
| `_buildPostShiftOnsetLookup` | internal | `L375` | `3` | `(entries) -> dict[tuple[str, int], list[float]]` | - |
| `_buildActivePitchesPerEntry` | internal | `L386` | `7` | `(entries) -> list[set[int]]` | O(N log N) sweep-line map of concurrently sounding pitches per entry for partial-collision masking. |
| `_fuseNoteOffsetsT5` | internal | `L408` | `4` | `(note, rec, newOn, sustainSpans, nextSamePitchOnset, hotDb, hallRt60Sec, s0Temp, s0Bias, act...` | - |
| `_runOnsetRefinementPass` | internal | `L440` | `2` | `(notes, origPosteriors, hotDb, archetype) -> list[tuple[NoteEvent, int \| None, NotePosterio...` | - |
| `_runDualOffsetPass` | internal | `L453` | `7` | `(entries, sustainSpans, hotDb, hallRt60Sec, s0Temp, s0Bias) -> tuple[list[tuple[NoteEvent, f...` | - |
| `applyT5OnsetAndDualOffsetFusion` | **public** | `L484` | `15` | `(graph, hotDb, stateTensor, hallRt60Sec) -> tuple[CandidateNoteGraph, T5FusionReport]` | Execute `T5` sub-frame onset refinement (`A9+A3`) and `A7` dual offsets keeping raw `s0Nat` separate from `s0Cal`. |

### `engine/coupled/RedNoteSlotOverlay.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `MAX_OVERLAY_VOICES` | `L15` | `4` |
| `_STRETCHED_DURS` | `L16` | `{3: (6, 9, 12), 4: (8, 12, 16), 6: (12, 18), 8: (16,), 12: (24,)}` |
| `_STEP_TO_GRID` | `L23` | `{3: '1/32', 4: '1/24', 6: '1/16', 8: '1/12', 12: '1/16', 24: '1/16'}` |
| `_ENGRAVABLE_DURS_BY_STEP` | `L24` | `{3: (3, 6, 9, 12, 18, 24), 4: (4, 8, 12, 16, 24), 6: (3, 6, 9, 12, 18, 24, 36, 48), 8: (4, 8, 16, 24), 12: (3, 6, 9, 12, 18, 24, 36, 48)}` |
| `_ALL_ENGRAVABLE_DIVS` | `L31` | `frozenset({3, 4, 6, 8, 9, 12, 16, 18, 24, 36, 48, 72, 96})` |

#### Classes & Complete Data Contracts

##### `OverlaidRedNoteRecord` (`L35`) — Single post-quantization Stage 3.3b red-note placement record on Track B.

| Field | Type | Default |
|---|---|---|
| `decision` | `RedNoteDecision` | `-` |
| `overlayMode` | `OverlayMode` | `-` |
| `voice` | `int` | `-` |
| `startDiv` | `int` | `-` |
| `endDiv` | `int` | `-` |
| `gridName` | `GridName` | `-` |
| `dynamic` | `str` | `'mf'` |
| `velocity` | `int` | `76` |

##### `RedNoteOverlayResult` (`L49`) — Result of Dual-Mode Stage 3.3b post-quantization slot overlay on Track B.

| Field | Type | Default |
|---|---|---|
| `graphB` | `CandidateNoteGraph` | `-` |
| `records` | `list[OverlaidRedNoteRecord]` | `-` |
| `modeCounts` | `dict[str, int]` | `-` |
| `trimmedBlackSlots` | `tuple[tuple[str, int, int, int, int, int], ...]` | `()` |
| `droppedReasons` | `dict[str, int]` | `field(default_factory=dict)` |

##### `_OverlayState` (`L60`) — Mutable working state for one `applyRedNoteSlotOverlay` execution.

| Field | Type | Default |
|---|---|---|
| `slots` | `list[QuantizedSlot]` | `-` |
| `measureDivs` | `int` | `-` |
| `maxTotalDivs` | `int` | `-` |
| `baseBeatDivs` | `int` | `-` |
| `trimmedBlacks` | `list[tuple[str, int, int, int, int, int]]` | `field(default_factory=list)` |
| `splitCovers` | `dict[tuple[str, int], list[tuple[int, int, GridName, str, int]]]` | `field(default_factory=dict)` |
| `droppedReasons` | `dict[str, int]` | `field(default_factory=dict)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_recordDrop` | internal | `L72` | `1` | `(state, reason) -> None` | - |
| `_is32ndSlot` | internal | `L76` | `3` | `(sl) -> bool` | - |
| `_isSextupletSlot` | internal | `L80` | `5` | `(sl) -> bool` | - |
| `_isTripletSlot` | internal | `L85` | `3` | `(sl) -> bool` | - |
| `_inferBeatGridStep` | internal | `L90` | `11` | `(beatSlots, sourceKind) -> int` | Classify local beat subdivision step cleanly across 1/32 (3), 1/24 (4), 1/12 (8), and 1/16 (6). |
| `_snapEngravableDur` | internal | `L103` | `4` | `(maxAvail, targetDur, stepDiv) -> int` | Return the largest cleanly engravable division duration <= min(maxAvail, targetDur), or 0 if none fits. |
| `_gridNameForDur` | internal | `L116` | `6` | `(dur, stepDiv, explicitGrid) -> GridName` | - |
| `_computeMeterContext` | internal | `L128` | `5` | `(graphB) -> tuple[int, int, float]` | - |
| `_resolveBeatWindow` | internal | `L143` | `4` | `(dec, graphB, measureDivs, baseBeatDivs) -> tuple[int, int, int, int]` | - |
| `_estDivFromOnsetSec` | internal | `L155` | `2` | `(onsetSec, graphB, baseBeatDivs) -> int` | - |
| `_divToSec` | internal | `L163` | `2` | `(divVal, graphB, baseBeatDivs) -> float` | - |
| `_isQuintupletDecision` | internal | `L171` | `5` | `(dec, beatSec, beatSlots) -> bool` | - |
| `_selectPrimaryVoice` | internal | `L180` | `9` | `(barSlots, bBase, beatEnd) -> int` | - |
| `_resolveS3Target` | internal | `L188` | `5` | `(dec, barSlots, beatSlotsAll, graphB, mBase, mEnd, beatDivs, baseBeatDivs) -> tuple[int, int...` | - |
| `_resolveTargetDivAndStep` | internal | `L205` | `13` | `(dec, barSlots, graphB, measureDivs, maxTotalDivs, baseBeatDivs) -> tuple[int, int, int, Gri...` | - |
| `_isEligibleStretchedCover` | internal | `L232` | `15` | `(covSlots, absStart, stepDiv, mBase, mEnd, gName) -> bool` | - |
| `_tryMode1RestSplit` | internal | `L252` | `9` | `(dec, state, voice, absStart, stepDiv, mBase, mEnd, dynRef, velRef, explicitGrid) -> Overlai...` | - |
| `_tryMode4VoiceFallback` | internal | `L277` | `13` | `(dec, state, primaryVoice, absStart, stepDiv, mEnd, dynRef, velRef, explicitGrid) -> Overlai...` | - |
| `_localDynVelRef` | internal | `L309` | `8` | `(barSlots, absStart, bBase, beatEnd) -> tuple[str, int]` | - |
| `_findSameAndCovering` | internal | `L320` | `9` | `(slots, instId, voice, absStart, pitch) -> tuple[bool, list[QuantizedSlot], list[int]]` | - |
| `_tryPriorSplitCover` | internal | `L336` | `10` | `(dec, state, voice, absStart, stepDiv, gName) -> OverlaidRedNoteRecord \| None` | - |
| `_tryMode2StretchedSplit` | internal | `L357` | `5` | `(dec, state, voice, covIdx, absStart, stepDiv, mBase, mEnd, velRef, explicitGrid) -> Overlai...` | - |
| `_placeRedSlotOne` | internal | `L381` | `15` | `(dec, state, graphB) -> OverlaidRedNoteRecord \| None` | - |
| `_syncTrimmedBlackNotes` | internal | `L426` | `10` | `(notesB, trimmedBlacks, graphB, baseBeatDivs) -> None` | - |
| `_assertTrackAFirewallZeroRed` | internal | `L448` | `5` | `(trackA) -> None` | - |
| `_assertStreamBarZeroOverlap` | internal | `L453` | `8` | `(streamKey, spans, measureDivs) -> None` | - |
| `verifyOverlayInvariants` | **public** | `L470` | `6` | `(trackA, slotsB, measureDivs, totalMeasuresA) -> None` | Fail-loud post-overlay assertions: 0 Track-A red notes, 0 duplicates, exact durErr == 0 per bar/voice. |
| `applyRedNoteSlotOverlay` | **public** | `L489` | `8` | `(trackA, graphB, decisions, totalMeasuresA) -> RedNoteOverlayResult` | Apply Dual-Mode Stage 3.3b post-quantization overlay strictly onto Track B's copied slots. |

### `engine/coupled/ScoreMotifGraph.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_CONTOUR9_LUT` | `L16` | `np.array([0] * 8 + [1] * 3 + [2] * 2 + [3] * 2 + [4] + [5] * 2 + [6] * 2 + [7] * 3 + [8] * 9, dtype=np.uint32)` |

#### Classes & Complete Data Contracts

##### `ScoreMotifGraph` (`L52`) — Flat SoA motif lattice u=(m-1)*I+i with O(1) dual hashes, per-inst CSR hubs, and verified Factor Oracle.

| Field | Type | Default |
|---|---|---|
| `nMeasures` | `int` | `-` |
| `nInsts` | `int` | `-` |
| `instNames` | `tuple[str, ...]` | `-` |
| `instToIdx` | `dict[str, int]` | `-` |
| `barActiveInstMask` | `tuple[int, ...]` | `-` |
| `prevActive` | `np.ndarray` | `-` |
| `nextActive` | `np.ndarray` | `-` |
| `nodeNoteCount` | `np.ndarray` | `-` |
| `nodeChroma` | `np.ndarray` | `-` |
| `barChroma` | `np.ndarray` | `-` |
| `exactKeyToHub` | `dict[int, int]` | `-` |
| `contourKeyToHub` | `dict[int, int]` | `-` |
| `nExactHubs` | `int` | `-` |
| `hubIndptr` | `np.ndarray` | `-` |
| `hubNodes` | `np.ndarray` | `-` |
| `nodeHubIndptr` | `np.ndarray` | `-` |
| `nodeHubs` | `np.ndarray` | `-` |
| `foSrcNode` | `np.ndarray` | `-` |
| `foDstNode` | `np.ndarray` | `-` |
| `foLen` | `np.ndarray` | `-` |
| `foDeltaPitch` | `np.ndarray` | `-` |
| `foChromaCos` | `np.ndarray` | `-` |
| `barFoIndptr` | `np.ndarray` | `-` |
| `barFoPeers` | `np.ndarray` | `-` |
| `nSelectiveHubs` | `int` | `0` |
| `ostinatoExactKeyToHub` | `dict[int, int]` | `field(default_factory=dict)` |
| `ostinatoContourKeyToHub` | `dict[int, int]` | `field(default_factory=dict)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `nNodes` | **public** | `L84` | `1` | `() -> int` | - |
| `nHubs` | **public** | `L87` | `1` | `() -> int` | - |
| `nodeId` | **public** | `L89` | `1` | `(measureNumber, instIdx) -> int` | - |
| `measureOf` | **public** | `L91` | `2` | `(u) -> int` | - |
| `instOf` | **public** | `L94` | `2` | `(u) -> int` | - |
| `temporalPrev` | **public** | `L98` | `2` | `(u) -> int` | - |
| `temporalNext` | **public** | `L99` | `2` | `(u) -> int` | - |
| `verticalSlice` | **public** | `L100` | `1` | `(measureNumber) -> slice` | - |
| `lookupExactHub` | **public** | `L104` | `3` | `(key, *, includeOstinato) -> int` | - |
| `lookupContourHub` | **public** | `L107` | `3` | `(key, *, includeOstinato) -> int` | - |
| `hubMembers` | **public** | `L110` | `1` | `(hubIdx) -> np.ndarray` | - |
| `nodeHubSlice` | **public** | `L111` | `1` | `(u) -> np.ndarray` | - |
| `ramBytes` | **public** | `L113` | `2` | `() -> int` | - |
| `_accumulateHubVotes` | internal | `L118` | `7` | `(measureNumber, minSeparation, earlierOnly, votes, *, ostinatoOnly) -> None` | - |
| `candidateBarsForMeasure` | **public** | `L134` | `10` | `(measureNumber, minSeparation, earlierOnly, maxCandidates) -> list[int]` | O(1) bounded motif witness bars: Factor Oracle + selective hubs first, subsampled ostinato fallback. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `encodeExactQ4Key` | **public** | `L22` | `5` | `(pitches5, iois4) -> int` | Encode q=4 chromatic (5b) + relative log2-IOI (3b) key with canonical leading rBin=3. |
| `encodeContourQ5Key` | **public** | `L36` | `7` | `(pitches6, iois5) -> int` | Encode q=5 9-class contour x 3-class coarse rhythm base-27 key with canonical leading r3=1. |
| `_passesSeparation` | internal | `L152` | `3` | `(candM, curM, minSep, earlierOnly) -> bool` | - |
| `_computeActiveLinks` | internal | `L156` | `3` | `(activeMask, nMeasures, nInsts) -> tuple[np.ndarray, np.ndarray]` | - |
| `_buildBarActiveInstMask` | internal | `L173` | `6` | `(active, nMeasures, nInsts) -> tuple[int, ...]` | - |
| `_buildLatticeFeatures` | internal | `L189` | `2` | `(instIdx, measureIdx, pitches, weights, nMeasures, nInsts) -> tuple[tuple[int, ...], np.ndar...` | - |
| `_selectTopVoiceInCloseClusters` | internal | `L207` | `10` | `(sStream, sOn, sPit) -> np.ndarray` | Anchor-based onset-cluster top-voice selector: keeps highest pitch per <=20ms chord, never chain-collapses runs. |
| `_resolveStreamIds` | internal | `L232` | `4` | `(instIdx, nInsts, voices) -> tuple[np.ndarray, int]` | - |
| `_extractAttackStreams` | internal | `L241` | `3` | `(instIdx, onsetSec, pitches, measureIdx, nInsts, voices) -> tuple[np.ndarray, np.ndarray, np...` | Vectorized per-(instrument, voice) top-voice extraction with strict stream-isolated `prevIois`. |
| `_collectWindowHashes` | internal | `L273` | `8` | `(aNode, exactSym, contourSym, streamIndptr) -> tuple[np.ndarray, np.ndarray, np.ndarray, np....` | Extract q=4 & q=5 window keys 100% aligned with `encodeExactQ4Key` (rBin0=3) and `encodeContourQ5Key` (r3_0=1). |
| `_packCappedHubs` | internal | `L299` | `12` | `(keys, nodes, nInsts) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, n...` | Deduplicate per-inst `(instIdx, key, node)`, keep selective hubs 2<=df<=32, and stride-subsample df>32 hubs. |
| `_concatNonEmpty` | internal | `L342` | `4` | `(parts, dtype) -> np.ndarray` | - |
| `_keyMap` | internal | `L347` | `2` | `(keys, offset) -> dict[int, int]` | - |
| `_buildUnifiedHubCsr` | internal | `L351` | `3` | `(eKeys, eNodes, cKeys, cNodes, nNodes, nInsts) -> tuple[dict[int, int], dict[int, int], dict...` | - |
| `_buildFactorOracleArrays` | internal | `L379` | `8` | `(symList) -> tuple[list[int], list[int]]` | Online Factor Oracle returning exact `(sfx, lrs)` without first-repeat collapse. |
| `_commonSuffixLen` | internal | `L406` | `3` | `(symList, i, s) -> int` | - |
| `_isVerifiedOraclePeak` | internal | `L413` | `7` | `(i, nT, lrs, sfx, dpArr) -> tuple[int, int] \| None` | Verify Factor Oracle peak allowing genuine periodic ostinatos (`i - s >= FO_MIN_LRS`) on unclipped intervals. |
| `_runStreamFactorOracle` | internal | `L423` | `7` | `(symList, dpArr, pitArr, nodeArr, nodeChroma32, outSrc, outDst, outLen, outDp, outCos) -> None` | - |
| `_extractVerifiedFactorOracles` | internal | `L444` | `5` | `(aPit, aNode, dpUnclipped, exactSym, streamIndptr, nodeChroma, nMeasures, nInsts) -> tuple[n...` | - |
| `_validateBuildArrays` | internal | `L472` | `7` | `(instIdx, measureIdx, onsetSec, pitches, weights) -> None` | - |
| `buildScoreMotifGraphFromArrays` | **public** | `L482` | `2` | `(instIdx, measureIdx, onsetSec, pitches, weights, nMeasures, instNames, *, voices) -> ScoreM...` | Build flat SoA ScoreMotifGraph directly from contiguous NumPy arrays (<0.5s on 150k-note symphony). |
| `_noteWeight` | internal | `L506` | `5` | `(nt) -> float` | - |
| `_mapOnsetsToMeasures` | internal | `L512` | `6` | `(onsetSec, nMeasures, beatTimesSec, tempoBpm, beatsPerBar, *, downbeatBeatIndices, timeSigNu...` | Map note onsets to 0-based measure indices via `BarGridSSOT` (handles odd meters, downbeats, and tail). |
| `buildScoreMotifGraph` | **public** | `L529` | `9` | `(notes, nBars, beatTimesSec, tempoBpm, beatsPerBar, *, downbeatBeatIndices, timeSigNum, time...` | Build ScoreMotifGraph from NoteEvent list using O(log B) `BarGridSSOT` bar mapping & voice isolation. |

### `engine/coupled/StateTensor.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `SINGLE_WRITER_OWNERS` | `L21` | `{'audioMeta': 'Pipeline.ingress', 'structurePre': 'StructureAnalyzer', 'hotSpectralDb': 'HotSpectralDB', 'routingPlan': 'RoutingPolicy', 'transkunCache': 'TranskunCacheBridge', 'yourmt3Cache': 'YourMT3CacheBridge', 'p...` |
| `DEFAULT_SCRATCH_DIR` | `L43` | `Path(tempfile.gettempdir()) / 'savemymusic_state_tensor'` |
| `_FP16_MAX_FINITE` | `L44` | `float(np.finfo(np.float16).max)` |

#### Classes & Complete Data Contracts

##### `TranskunSegmentCacheEntry` (`L48`)

| Field | Type | Default |
|---|---|---|
| `segIdx` | `int` | `-` |
| `memmapKey` | `str` | `-` |
| `shape` | `tuple[int, int, int, int]` | `-` |
| `nFrames` | `int` | `-` |
| `beginTimeSec` | `float` | `-` |
| `forcedStartPos` | `tuple[int, ...]` | `-` |

##### `NotePosteriorRecord` (`L58`)

| Field | Type | Default |
|---|---|---|
| `midiPitch` | `int` | `-` |
| `onsetSec` | `float` | `-` |
| `offsetSec` | `float` | `-` |
| `acousticOffsetSec` | `float` | `-` |
| `notatedOffsetSec` | `float` | `-` |
| `pOnset` | `float` | `-` |
| `pActive` | `float` | `-` |
| `hBound` | `float` | `-` |
| `s0Nat` | `float` | `-` |
| `velocityMean` | `float` | `-` |
| `velocityEntropy` | `float` | `0.0` |
| `s0Cal` | `float \| None` | `None` |

##### `T5FusionSummary` (`L74`)

| Field | Type | Default |
|---|---|---|
| `applied` | `bool` | `False` |
| `soloPianoMode` | `bool` | `False` |
| `notesProcessed` | `int` | `0` |
| `onsetsRefined` | `int` | `0` |
| `meanAbsOnsetShiftMs` | `float` | `0.0` |
| `dualOffsetsSplit` | `int` | `0` |
| `hallTailsTrimmed` | `int` | `0` |
| `velocitiesFused` | `int` | `0` |
| `fusedPosteriors` | `tuple[NotePosteriorRecord, ...]` | `()` |
| `acousticOffsetsSec` | `tuple[float, ...]` | `()` |

##### `FrozenBarNuisance` (`L129`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `-` |
| `startSec` | `float` | `-` |
| `endSec` | `float` | `-` |
| `alphaDry` | `float` | `-` |
| `betaHall` | `float` | `-` |
| `betaCarry` | `float` | `-` |
| `eqTiltDb` | `float` | `-` |
| `baselineResidual` | `float` | `-` |
| `carryIn` | `np.ndarray` | `-` |
| `carryOut` | `np.ndarray` | `-` |
| `diag0` | `np.ndarray \| None` | `None` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__post_init__` | **public** | `L142` | `8` | `() -> None` | - |

##### `BeatClockLedger` (`L162`)

| Field | Type | Default |
|---|---|---|
| `barBounds` | `list[tuple[int, float, float]]` | `field(default_factory=list)` |
| `beatTimesSec` | `list[float]` | `field(default_factory=list)` |
| `downbeatBeatIndices` | `list[int]` | `field(default_factory=list)` |
| `totalMeasuresA` | `int \| None` | `None` |

##### `MotifLedger` (`L170`)

| Field | Type | Default |
|---|---|---|
| `barFeats16` | `np.ndarray \| None` | `None` |
| `ssm` | `np.ndarray \| None` | `None` |
| `motifGraph` | `Any \| None` | `None` |

##### `StateTensor` (`L207`) — Lean run-local channel carrier (`StateTensor Z`) with auto-cleaned `np.memmap` scratch.

| Field | Type | Default |
|---|---|---|
| `runId` | `str` | `-` |
| `sampleRate` | `int` | `44100` |
| `durationSec` | `float` | `0.0` |
| `leadInSec` | `float` | `0.0` |
| `tuningCents` | `float` | `0.0` |
| `codecBandwidthHz` | `float \| None` | `None` |
| `primaryArchetype` | `str` | `'hammered_plucked_poly'` |
| `tempDir` | `Path \| None` | `None` |
| `transkunSegments` | `dict[int, TranskunSegmentCacheEntry]` | `field(default_factory=dict)` |
| `yourmt3Segments` | `dict[int, str]` | `field(default_factory=dict)` |
| `posteriors` | `list[NotePosteriorRecord]` | `field(default_factory=list)` |
| `beatClock` | `BeatClockLedger \| None` | `None` |
| `motifLedger` | `MotifLedger \| None` | `None` |
| `busBaseline` | `dict[int, FrozenBarNuisance]` | `field(default_factory=dict)` |
| `transkunFrameS0` | `np.ndarray \| None` | `None` |
| `transkunHopSamples` | `int` | `1024` |
| `transkunHopSec` | `float` | `0.0` |
| `transkunTimeScale` | `float` | `1.0` |
| `s0Temperature` | `float` | `1.0` |
| `s0Bias` | `float` | `0.0` |
| `yourmt3CodecMeta` | `CodecMetadataVersion \| None` | `None` |
| `eigenPitchEnergy` | `np.ndarray \| None` | `None` |
| `cqtHopLength` | `int` | `512` |
| `eigenFrameSec` | `float` | `0.0` |
| `dnaSiblingConflictProbes` | `list[dict[str, Any]]` | `field(default_factory=list)` |
| `dereverbedProfile` | `Any` | `None` |
| `activeD1Backends` | `tuple[str, ...]` | `()` |
| `s0ConditionedParams` | `dict[str, float]` | `field(default_factory=dict)` |
| `enablePreUpCache` | `bool` | `True` |
| `slots` | `dict[str, Any]` | `field(default_factory=dict)` |
| `_transkunTimeScaleExplicit` | `bool` | `field(default=False, repr=False)` |
| `_writtenSlots` | `dict[str, str]` | `field(default_factory=dict, repr=False)` |
| `_readSlots` | `dict[str, set[str]]` | `field(default_factory=dict, repr=False)` |
| `_slotReadCounts` | `dict[str, int]` | `field(default_factory=dict, repr=False)` |
| `_memmaps` | `dict[str, np.memmap]` | `field(default_factory=dict, repr=False)` |
| `_memmapOriginals` | `dict[str, str]` | `field(default_factory=dict, repr=False)` |
| `_tmpHandle` | `tempfile.TemporaryDirectory[str] \| None` | `field(default=None, repr=False)` |
| `_closed` | `bool` | `field(default=False, repr=False)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__setattr__` | **public** | `L249` | `10` | `(name, value) -> None` | - |
| `_validateFloatFields` | internal | `L272` | `3` | `() -> None` | - |
| `__post_init__` | **public** | `L283` | `11` | `() -> None` | - |
| `_ensureOpen` | internal | `L303` | `2` | `() -> None` | - |
| `openRun` | **public** | `L309` | `4` | `(runId, sampleRate, durationSec, leadInSec, tuningCents, codecBandwidthHz, primaryArche...` | Open run-local StateTensor backed by an auto-cleaned portable memmap directory. |
| `commitSlot` | **public** | `L348` | `5` | `(slot, writer, value) -> None` | Enforce single-writer SSA ownership on canonical StateTensor slots (fail-loud on WAW). |
| `readSlot` | **public** | `L363` | `3` | `(slot, reader) -> Any` | Enforce RAW ownership guard when reading a canonical StateTensor slot. |
| `slotAuditReport` | **public** | `L374` | `2` | `() -> dict[str, int]` | Return per-committed-slot read counts for SSA write-only slot auditing. |
| `allocateMemmap` | **public** | `L378` | `10` | `(name, shape, dtype) -> np.memmap` | - |
| `storeTranskunPreUp` | **public** | `L401` | `13` | `(segIdx, hPreUp, nFrames, beginTimeSec, forcedStartPos) -> TranskunSegmentCacheEntry` | Store `hTarget_pre_up` strictly in `float32` (`[1, nSym, D, T_down]`, ~8.11 MB/seg). |
| `loadTranskunPreUp` | **public** | `L431` | `1` | `(segIdx) -> np.ndarray` | - |
| `storeYourmt3EncRaw` | **public** | `L435` | `8` | `(segIdx, encRaw) -> str` | Store pre-`pre_decoder` YourMT3+ active latent pairs strictly in `float16` (finite & range-checked). |
| `loadYourmt3EncRaw` | **public** | `L458` | `1` | `(segIdx) -> np.ndarray` | - |
| `close` | **public** | `L462` | `6` | `() -> None` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_coerceT5FusionSummary` | internal | `L87` | `8` | `(value) -> T5FusionSummary` | - |
| `normalizeCalibratedS0` | **public** | `L106` | `6` | `(rawS0, stateTensor, *, s0Temperature, s0Bias) -> float` | - |
| `_freezeFiniteArray` | internal | `L120` | `2` | `(arr, name) -> np.ndarray` | - |
| `_resolveScratchBase` | internal | `L176` | `4` | `(scratchRoot) -> Path` | - |
| `_closeMemmapHandle` | internal | `L198` | `3` | `(mm, *, flush) -> None` | - |

### `engine/coupled/TranskunCacheBridge.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_POSTERIOR_ATTRS` | `L17` | `('pOnset', 'pActive', 'hBound', 's0Nat', 'velocityMean', 'velocityEntropy')` |
| `_MASK_NEG_SCORE` | `L18` | `-10000.0` |
| `_VEL_NUM_BINS` | `L19` | `128` |

#### Classes & Complete Data Contracts

##### `SegmentDecodeBundle` (`L23`) — Single-segment First-End-Read output: decoded notes, `hPreUp` (fp32), posteriors, and `frameS0`.

| Field | Type | Default |
|---|---|---|
| `notes` | `list[Note]` | `-` |
| `lastPos` | `list[int]` | `-` |
| `hPreUp` | `np.ndarray` | `-` |
| `nFrames` | `int` | `-` |
| `posteriorsByNoteId` | `dict[int, tuple[float, float, float, float, float]]` | `-` |
| `frameS0` | `np.ndarray \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_zeroUpperTriangle` | internal | `L34` | `1` | `(score) -> torch.Tensor` | Ensure upper triangle `e < b` is strictly `0.0` (never `-inf`, avoiding `(-inf)*0 = NaN`). |
| `_applyBoundedDeltaScore` | internal | `L41` | `6` | `(score, deltaScore) -> torch.Tensor` | Apply optional `Delta S` strictly on `e >= b + 1` after validating shape and finiteness. |
| `_modelDevice` | internal | `L57` | `3` | `(model) -> torch.device` | - |
| `_validateDirtySyms` | internal | `L62` | `7` | `(dirtySyms, nSym) -> list[int]` | - |
| `_resolveUpSkipModule` | internal | `L71` | `1` | `(model) -> Any` | - |
| `reconstructScoresFromPreUp` | **public** | `L75` | `13` | `(model, hPreUp, nFrames, dirtySyms, deltaScore) -> tuple[torch.Tensor, torch.Tensor, torch.T...` | Reconstruct `(sSub, sSkipSub, ctxSub)` from cached `float32` `hPreUp` (`< 1e-5` parity when `deltaScore=0`). |
| `_intervalBoundaryEntropy` | internal | `L109` | `6` | `(gradTrack, bLoc, eLoc, relStart, tEff) -> float` | Compute local boundary entropy strictly over valid lower-triangle cells; returns 1.0 on zero/NaN. |
| `_collectTrackPosteriors` | internal | `L128` | `6` | `(scoreClean, gradTrack, gradNoiseTrack, symK, intervals, fMin, relStart, tEff, out) -> None` | - |
| `_prepareBatchedFbInputs` | internal | `L149` | `3` | `(scoreClean, noiseScore, activeSyms, clampedStarts, fMin) -> tuple[torch.Tensor, torch.Tensor]` | - |
| `computeCalibratedIntervalPosteriors` | **public** | `L164` | `12` | `(score, noiseScore, intervalsByTrack, forcedStartPos) -> dict[tuple[int, int, int], tuple[fl...` | Compute exact calibrated `(pOnset, pActive, hBound, s0Nat)` using a single batched `forward_backwardOld`. |
| `_predictValidatedVelAndOffsets` | internal | `L201` | `7` | `(model, attrIn, velocityCriterion) -> tuple[list[Any], list[float], list[float], list[list[f...` | - |
| `_decodeAttributesAndBuildNotes` | internal | `L225` | `10` | `(model, ctxBatch, path, lastFrameIdx, posteriors, velocityCriterion) -> tuple[list[Note], li...` | Decode Transkun velocity & continuous sub-frame offset attributes and attach calibrated posteriors. |
| `_extractSegmentFrameMarginS0` | internal | `L266` | `11` | `(model, scoreEff, noiseScore, maxDurFrames) -> np.ndarray` | H-08: Compute full-duration `[88, T]` Semi-CRF onset margin `max_L (S[b+L, b] - sum noise)` using `p2sym`. |
| `_mergeSegmentFrameS0` | internal | `L298` | `4` | `(fullS0, segS0, beginTimeSec, hopSec) -> None` | - |
| `extractSegmentWithPreUpCache` | **public** | `L308` | `6` | `(model, framesBatch, forcedStartPos, lastFrameIdx, computeMarginals, deltaScore, velocityCri...` | Execute 1x Transkun forward pass capturing `hPreUp` (fp32) via `try...finally` hook and scoring on `scoreEff`. |
| `_mergePedalSegmentEvent` | internal | `L346` | `8` | `(track, ev) -> None` | Coalesce continuous CC64/CC67 pedal spans across 8s seams without stub force-close. |
| `_insertNoteChronological` | internal | `L364` | `12` | `(track, ev) -> None` | Insert an out-of-order earlier note while keeping `track` strictly chronological and non-overlapping. |
| `_mergeContinuationAttrs` | internal | `L388` | `3` | `(dstEv, srcEv) -> None` | - |
| `_mergePitchedSegmentEvent` | internal | `L399` | `13` | `(track, ev) -> None` | - |
| `_mergeSegmentNotes` | internal | `L430` | `3` | `(eventsByType, segNotes, beginTime) -> None` | Shift segment notes by `beginTime` and stitch 8s boundaries preserving chronology and sustained spans. |
| `_resolveOverlappingPreservingPosteriors` | internal | `L441` | `10` | `(rawEvents) -> list[Note]` | Run `resolveOverlapping` while guaranteeing dynamic posterior attributes survive note cloning. |
| `_eventsToPosteriorRecords` | internal | `L460` | `6` | `(eventsAll) -> list[NotePosteriorRecord]` | - |
| `_closeAndClampTrackEvents` | internal | `L478` | `7` | `(eventsByType, audioDurationSec) -> list[Note]` | - |
| `_recordSegmentState` | internal | `L491` | `3` | `(stateTensor, fullFrameS0, segIdx, bundle, beginTime, startPos, hopSec) -> None` | - |
| `transcribeWithCacheAndPosteriors` | **public** | `L501` | `11` | `(model, x, stateTensor, computeMarginals, deltaScoreBySeg, velocityCriterion, timeScale) ->...` | First-End-Read Transkun V2 transcription with `< 1e-5` parity, `hPreUp` caching, and calibrated posteriors. |

### `engine/coupled/UrtextArbitrator.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_accompanimentMatches` | internal | `L48` | `4` | `(accM, accPeer, deltaP) -> bool` | - |
| `_backtrackSlotMapping` | internal | `L57` | `7` | `(choice, lSrc, lDst, candIdx) -> tuple[list[tuple[int, int]], int] \| None` | - |
| `_dpNearestTimeMapping` | internal | `L75` | `8` | `(srcRel, dstRel, candIdx, maxTol) -> tuple[list[tuple[int, int]], int] \| None` | - |
| `_buildSlotMapping` | internal | `L95` | `13` | `(lSrc, lDst, candIdx, srcRelTimes, dstRelTimes) -> tuple[list[tuple[int, int]], int] \| None` | - |
| `_slotRelTimes` | internal | `L111` | `3` | `(slots, notes, barSpan) -> list[float] \| None` | - |
| `_alignPeerSlots` | internal | `L118` | `11` | `(srcSlots, dstSlots, candIdx, notes, srcBarSpan, dstBarSpan) -> tuple[int, int] \| None` | - |
| `_candidatePeersFromMotifGraph` | internal | `L140` | `11` | `(motifGraph, measureNum) -> list[int]` | - |
| `_collectPeerVotes` | internal | `L163` | `11` | `(mNum, slotIdx, handId, pA, pB, peerBars, handSlotsByBar, accByBarHand, notes, boundsByBar)...` | - |
| `_queryFrameS0AtPitch` | internal | `L192` | `11` | `(stateTensor, midiPitch, onsetSec) -> float \| None` | - |
| `_passesHotDbGuard` | internal | `L207` | `13` | `(nDrop, nKeep, hotDb) -> bool` | - |
| `_isStronglyConfirmedDropNote` | internal | `L224` | `5` | `(nDrop, nKeep) -> bool` | - |
| `_passesAcousticDeleteGuard` | internal | `L230` | `7` | `(nDrop, nKeep, stateTensor, hotDb) -> bool` | Veto deletion of acoustically prominent/confirmed notes via canonical disjunctive OR guard. |
| `_idiomAllowsSplitKeyDelete` | internal | `L241` | `3` | `(priors) -> bool` | - |
| `_computeSplitKeyLogOdds` | internal | `L245` | `2` | `(witnessCount, absDp, dtOn, dtOff, priors) -> float` | - |
| `_passesSplitKeyPairTiming` | internal | `L253` | `5` | `(absDp, dtOn, dtOff, localIoi) -> bool` | - |
| `_evaluateCandidateSlot` | internal | `L259` | `10` | `(mNum, slotIdx, handId, pairIdxs, monoFrac, localIoi, handSlotsByBar, accByBarHand, peerBars...` | - |
| `_scanCandidateEdits` | internal | `L296` | `13` | `(barIndex, mGraph, notes, priors, pieceRate, boundsByBar, stateTensor, hotDb) -> list[tuple[...` | - |
| `arbitrateUrtextGraph` | **public** | `L326` | `12` | `(graph, routingPlan, songDna, motifGraph, styleOverride, *, stateTensor, hotDb) -> UrtextArb...` | Run Stage-1A 6-Gate Hard Abstention Urtext Arbitrator (strictly dispatched on `primaryArchetype`). |

### `engine/coupled/UrtextDiffIO.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_FORK_LIST_FIELDS` | `L16` | `('notes', 'quantizedSlots', 'octaveShifts', 'residualBars', 'hairpins', 'tempoCurves', 'tempoChanges', 'beatTimesSec', 'downbeatBeatIndices', 'regimeBoundariesSec', 'expressions', 'pedals', 'formMarkers', 'beatTemposB...` |
| `_FORK_DICT_FIELDS` | `L21` | `('notesPerInstrument', 'instrumentGains', 'populisPreferredGrids', 'populisMotifAnchors', 'barLocalKeys')` |
| `_FORK_DEEP_FIELDS` | `L22` | `('hallProfile', 'sphereProfile', 'globalControllerReport', 'featureRoutingPlan')` |

#### Classes & Complete Data Contracts

##### `UrtextTrackBuildOutput` (`L37`) — Result of building Track B (`Urtext`) from frozen pre-quantization Track A.

| Field | Type | Default |
|---|---|---|
| `graphB` | `CandidateNoteGraph` | `-` |
| `arbitration` | `'UrtextArbitrationResult'` | `-` |
| `diffPayload` | `dict[str, Any]` | `-` |
| `totalMeasuresA` | `int` | `-` |
| `elapsedMs` | `float` | `-` |
| `tailElapsedMs` | `float` | `0.0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_shallowForkGraph` | internal | `L25` | `8` | `(src, **overrides) -> CandidateNoteGraph` | Copy-on-Write Track-B fork with zero mutable container aliasing against Track A. |
| `_canonicalizeJson` | internal | `L47` | `5` | `(obj) -> Any` | - |
| `_canonicalizeBeliefLedger` | internal | `L53` | `3` | `(beliefLedger) -> dict[str, Any]` | - |
| `buildDeterministicUrtextDiff` | **public** | `L64` | `4` | `(stem, trackANoteCount, trackBNoteCount, totalMeasuresA, arb, *, beliefLedger, redNotes) ->...` | Build byte-deterministic `<PascalStem>UrtextDiff.json` payload (ZERO UUID or timestamps). |
| `writeUrtextDiffJson` | **public** | `L98` | `1` | `(outPath, payload) -> Path` | Persist deterministic Urtext diff JSON with stable key ordering and trailing newline. |
| `_countNotesByInstrument` | internal | `L107` | `3` | `(finalNotes, preset) -> dict[str, int]` | - |
| `_overlapsAnySpan` | internal | `L114` | `3` | `(startSec, endSec, spans) -> bool` | - |
| `_overlapsSameShift` | internal | `L118` | `5` | `(shift, others) -> bool` | - |
| `_mergeDirtyOctaveShifts` | internal | `L128` | `9` | `(origShifts, freshShifts, windows, dirtyMeasures) -> list[OctaveShiftEvent]` | - |

### `engine/coupled/UrtextIdiomPriors.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BARLINE_ANTICIPATION_SEC` | `L21` | `0.025` |
| `_RAW_PRIORS` | `L32` | `{'bach': (0.04, 0.18, 0.02, 0.02), 'mozart': (0.03, 0.15, 0.02, 0.02), 'chopin': (0.06, 0.45, 0.04, 0.04), 'liszt': (0.08, 0.55, 0.05, 0.05), 'mahler': (0.12, 0.58, 0.05, 0.08), 'extended_modern': (0.38, 0.72, 0.15, 0...` |
| `IDIOM_PRIOR_TABLE` | `L39` | `{k: IdiomPriorTuple(rhoVert=v[0], rhoMel=v[1], rhoImp=v[2], rhoOdd=v[3]) for k, v in _RAW_PRIORS.items()}` |

#### Classes & Complete Data Contracts

##### `IdiomPriorTuple(FrozenCamelModel)` (`L24`) — 4 decoupled idiomatic priors (`rhoVert`, `rhoMel`, `rhoImp`, `rhoOdd`) in `[0, 1]^4`.

| Field | Type | Default |
|---|---|---|
| `rhoVert` | `float` | `Field(ge=0.0, le=1.0)` |
| `rhoMel` | `float` | `Field(ge=0.0, le=1.0)` |
| `rhoImp` | `float` | `Field(ge=0.0, le=1.0)` |
| `rhoOdd` | `float` | `Field(ge=0.0, le=1.0)` |

##### `UrtextEditRecord(CamelModel)` (`L44`) — Single verified Stage-1A Urtext edit emitted into deterministic `UrtextDiff.json`.

| Field | Type | Default |
|---|---|---|
| `measure` | `int` | `Field(ge=1)` |
| `slotIndex` | `int` | `Field(ge=0)` |
| `instrumentId` | `str` | `-` |
| `action` | `Literal['delete_split_key']` | `'delete_split_key'` |
| `droppedPitch` | `int` | `Field(ge=21, le=108)` |
| `keptPitch` | `int` | `Field(ge=21, le=108)` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `dtOnMs` | `float` | `Field(ge=0.0)` |
| `dtOffMs` | `float` | `Field(ge=0.0)` |
| `localMonophony` | `float` | `Field(ge=0.0, le=1.0)` |
| `witnessCount` | `int` | `Field(ge=0)` |
| `witnessBars` | `list[int]` | `Field(default_factory=list)` |
| `contraCount` | `int` | `Field(default=0, ge=0)` |
| `pieceClusterRate` | `float` | `Field(ge=0.0, le=1.0)` |
| `logOddsNats` | `float` | `-` |
| `posteriorProb` | `float` | `Field(ge=0.0, le=1.0)` |

##### `UrtextArbitrationResult(CamelModel)` (`L65`) — Complete Stage-1A 6-Gate Urtext Arbitration decision ledger.

| Field | Type | Default |
|---|---|---|
| `applied` | `bool` | `False` |
| `archetype` | `str` | `'hammered_plucked_poly'` |
| `mode` | `str` | `'off'` |
| `idiomPriors` | `IdiomPriorTuple` | `Field(default_factory=lambda: IDIOM_PRIOR_TABLE['unknown'])` |
| `pieceClusterRate` | `float` | `0.0` |
| `edits` | `list[UrtextEditRecord]` | `Field(default_factory=list)` |
| `removedNoteIndices` | `list[int]` | `Field(default_factory=list)` |
| `keptNoteIndices` | `list[int]` | `Field(default_factory=list)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isOddMeter` | internal | `L80` | `1` | `(timeSigNum, timeSigDen) -> bool` | Delegate to canonical `BarGridSSOT.isOddAsymmetricMeter` SSOT. |
| `_resolveMotifBeatsPerBar` | internal | `L85` | `1` | `(graph) -> int` | - |
| `computeBarBounds` | **public** | `L91` | `3` | `(graph) -> list[tuple[int, float, float]]` | Compute exact 1-based `(measureNumber, startSec, endSec)` spans via `BarGridSSOT`. |
| `_clusterBarHandSlots` | internal | `L97` | `7` | `(noteIndices, notes) -> tuple[list[list[int]], float]` | - |
| `_accompanimentChroma` | internal | `L121` | `4` | `(barIndices, handId, notes) -> np.ndarray` | - |
| `_groupValidNotesByBar` | internal | `L130` | `10` | `(notes, bounds) -> dict[int, list[int]]` | - |
| `_indexBarHands` | internal | `L144` | `7` | `(notes, bounds) -> _BarIndex` | - |
| `_computeSequentialityWithCache` | internal | `L160` | `10` | `(graph, motifGraph, bounds, barIndex) -> dict[str, float]` | - |
| `computeSequentialityPrior` | **public** | `L190` | `1` | `(graph, motifGraph) -> dict[str, float]` | H-05: Zero-shot sequentiality features separating sequential classical from Jazz/Prog/Modern. |
| `_blendSequentialityIntoPriors` | internal | `L195` | `6` | `(base, graph, motifGraph, bounds, barIndex) -> IdiomPriorTuple` | - |
| `_resolveBaseIdiomPrior` | internal | `L215` | `13` | `(songDna, styleOverride) -> IdiomPriorTuple` | - |
| `resolveIdiomPriors` | **public** | `L239` | `2` | `(songDna, styleOverride, graph, motifGraph) -> IdiomPriorTuple` | Resolve 4 decoupled idiomatic priors (`rhoVert`, `rhoMel`, `rhoImp`, `rhoOdd`) from DNA + sequentiality. |

### `engine/coupled/UrtextTrackBuilder.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BARLINE_ANTICIPATION_BEATS` | `L48` | `0.045` |
| `_EDIT_ARTICULATION_RADIUS_SEC` | `L49` | `0.05` |
| `_SLOT_MATCH_TOL_BEATS` | `L50` | `0.25` |
| `_TAIL_OVERSHOOT_SNAP_DIVS` | `L51` | `6` |
| `_PIANO_HAND_IDS` | `L52` | `frozenset({'piano_rh', 'piano_lh'})` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_buildCanonicalWindowsForGraph` | internal | `L55` | `2` | `(graph) -> list[CanonicalBarWindow]` | - |
| `_vectorizedMeasures` | internal | `L60` | `5` | `(notes, starts, nBars, barSpbs) -> np.ndarray` | Map notes to 1-based canonical bars using tempo-relative BarGridSSOT anticipation (+0.045 beats). |
| `_normalizeQuarterBeats` | internal | `L69` | `7` | `(graph, beatsPerMeasure) -> tuple[list[float], list[int], float]` | - |
| `_buildSpanBeatTimes` | internal | `L81` | `7` | `(quarterBts, bStart, targetEnd, spb) -> list[float]` | - |
| `_touchedNoteSlotBars` | internal | `L90` | `6` | `(nt, quarterBts, spb, tempoBpm, slots, beatsPerMeasure, measureDivs, totalMeasuresA) -> set[...` | - |
| `_expandBoundaryEditedMeasures` | internal | `L105` | `4` | `(editedMeasures, touchedNotes, trackAPostRms, beatsPerMeasure, measureDivs, totalMeasuresA)...` | - |
| `_windowsOverlappingSlotBars` | internal | `L116` | `6` | `(windows, slotBars, graph, beatsPerMeasure) -> set[int]` | - |
| `_mergeHaloSpans` | internal | `L124` | `5` | `(editedMeasures, nBars) -> list[tuple[int, int]]` | - |
| `_applyHaloVoicing` | internal | `L134` | `11` | `(haloNotes, haloMeas, editedMeasures, isGrandPiano, bothHandsEdited, repairedKeys) -> list[N...` | - |
| `_buildOrigArtMaps` | internal | `L152` | `5` | `(touched) -> tuple[dict[tuple[str, int, int, float], str], dict[tuple[int, int, float], str]]` | - |
| `_lookupOrigArt` | internal | `L167` | `3` | `(nt, exact, swap, useSwap) -> str \| None` | - |
| `_restoreUntouchedArticulations` | internal | `L173` | `12` | `(refinedNotes, origArtExact, origArtSwap, editedOnsetsByStream, bothHandsEdited) -> list[Not...` | - |
| `_splitSpanNotes` | internal | `L190` | `4` | `(spanNotes, isPianoSpan, editedStreams) -> tuple[list[NoteEvent], list[NoteEvent]]` | - |
| `_refineSingleHaloSpan` | internal | `L197` | `9` | `(spanNotes, editedMeasures, starts, nBars, barSpbs, trackAPostRms, preset, cfg, store, prior...` | - |
| `_refineDirtyWindowNotes` | internal | `L219` | `7` | `(editedNotes, editedMeasures, starts, nBars, trackAPostRms, preset, cfg, store, prior, rt60S...` | - |
| `_countUniqueAttackClusters` | internal | `L238` | `5` | `(notes, windowSec) -> int` | - |
| `_refreshEditedBarPopulisGrids` | internal | `L249` | `10` | `(graphB, editedMeasures, starts, nBars, windows) -> dict[int, str]` | Refresh Populis preferred grids on edited bars from unique rhythmic attack clusters (not raw chord notes). |
| `_spanBeatBounds` | internal | `L267` | `5` | `(spanNotes, quarterBts, spb, tempoBpm, lo, hi, beatsPerMeasure) -> tuple[int, int]` | - |
| `_sliceWindowEvents` | internal | `L275` | `4` | `(items, tWinLo, tWinHi) -> list[Any]` | - |
| `_buildDirtySubGraph` | internal | `L279` | `7` | `(graphB, spanNotes, spanBts, scaledDbs, bStart, targetEnd, beatsPerMeasure) -> CandidateNote...` | - |
| `_shiftDirtySlots` | internal | `L299` | `5` | `(slots, shiftDiv, measureDivs, editedMeasures, maxTotalDivs) -> list[QuantizedSlot]` | - |
| `_quantizeDirtySpanSlots` | internal | `L312` | `4` | `(graphB, spanNotes, lo, hi, editedMeasures, beatsPerMeasure, measureDivs, cfg, maxTotalDivs,...` | Quantize a dirty bar halo using BarGridSSOT extrapolated quarter beats (never drops when bEnd-bStart < 2). |
| `_clampAndSortLockedSlots` | internal | `L329` | `5` | `(merged, maxTotalDivs) -> list[QuantizedSlot]` | - |
| `_slotMatchesDirtyTarget` | internal | `L338` | `3` | `(sl, editedInsts, editedStreams, bothHandsEdited) -> bool` | - |
| `_requantizeEditedBarsLocked` | internal | `L344` | `12` | `(graphB, trackAPostRms, haloBySpan, editedMeasures, editedInsts, beatsPerMeasure, measureDiv...` | - |
| `_resolveAlignedPostRms` | internal | `L370` | `7` | `(preNotes, postNotes) -> tuple[list[NoteEvent] \| None, dict[tuple[str, int, int, float], No...` | - |
| `_applyPostRmsCalibration` | internal | `L376` | `6` | `(nt, idx, alignedNotes, calLookup) -> NoteEvent` | - |
| `_partitionArbitratedNotes` | internal | `L383` | `6` | `(trackAPreQuant, trackAPostRms, arb) -> tuple[list[NoteEvent], set[tuple[str, int, float]],...` | - |
| `_applyWpE2RedNoteOverlay` | internal | `L405` | `4` | `(trackAPostRms, graphB, arb, cfg, routingPlan, totalMeasuresA, stateTensor) -> tuple[Candida...` | - |
| `_scopeNotesToDirtyHalos` | internal | `L427` | `11` | `(notes, windows, dirtyMeasures, clearRed) -> list[NoteEvent]` | - |
| `_syncPostOverlayAttributes` | internal | `L441` | `8` | `(graphB, trackAPostRms, preset, windows, editedMeasures, redPayload) -> CandidateNoteGraph` | - |
| `_extractHotSpectralDb` | internal | `L459` | `2` | `(stateTensor) -> Any` | - |
| `buildUrtextTrackB` | **public** | `L464` | `11` | `(trackAPreQuant, trackAPostRms, preset, cfg, routingPlan, stem, store, prior, hallProf, song...` | Build Track B (`Urtext`) via unidirectional post-freeze fork + Minimal Phase-3 Tail + WP-E2 Stage 3.3b. |

### `engine/coupled/YourMT3CacheBridge.py`

> YourMT3+ fp16 `enc_raw` cache bridge, MoE entropy hook `H[B, T]`, 50% solo stride & FSM decode.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SHA256_LOCK` | `L25` | `threading.Lock()` |
| `_SHA256_STAT_CACHE` | `L26` | `{}` |
| `_SHA256_CACHE_MAX` | `L27` | `256` |
| `_LOG_EPS` | `L28` | `1e-12` |
| `_FP16_SAFE_MAX` | `L29` | `float(np.finfo(np.float16).max)` |
| `_SEG_INPUT_FRAMES` | `L30` | `32767` |
| `_TICKS_PER_SEC` | `L31` | `100` |

#### Classes & Complete Data Contracts

##### `YourMT3DecodeResult` (`L35`) — Full WP-N4 YourMT3+ decode output: 35-trained direct notes, FSM errors, MoE entropy `H[N, T]`.

| Field | Type | Default |
|---|---|---|
| `notes` | `list[DecodedMT3Note]` | `-` |
| `errCounter` | `Counter[str]` | `-` |
| `activeChannels` | `list[int]` | `-` |
| `startSecs` | `list[float]` | `-` |
| `hopFraction` | `float` | `-` |
| `moeEntropy` | `np.ndarray` | `-` |
| `encRawBySeg` | `list[np.ndarray]` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `computeFileSha256` | **public** | `L47` | `7` | `(path) -> str` | Compute streamed SHA-256 digest cached safely by `(resolvedPath, size, mtime_ns)`. |
| `buildYourmt3CacheKey` | **public** | `L74` | `3` | `(ckptPath, device, adapterPath) -> tuple[str, str, str]` | Immutable `(ckptSha256, adapterSha256, normalizedDevice)` cache key preventing stale collisions. |
| `_resolveMoeBlockClass` | internal | `L85` | `2` | `() -> type \| None` | - |
| `_findTemporalMoeBlocks` | internal | `L93` | `8` | `(model) -> list[Any]` | - |
| `_computeSafeMoeEntropyFrame` | internal | `L106` | `8` | `(routerLogits, hiddenIn, numLatents) -> np.ndarray \| None` | - |
| `captureTemporalMoeEntropy` | **public** | `L131` | `9` | `(model) -> Iterator[list[np.ndarray]]` | Attach read-only MoE entropy hooks on temporal blocks, guarding NaN/layout and always removing hooks. |
| `_sliceActiveEncRawLatents` | internal | `L157` | `7` | `(encRaw, activeChannels, groupSize) -> torch.FloatTensor` | Slice pre-`pre_decoder` `[B, T, K, D]` to `[B, T, groupSize*C_active, D]` with strict bounds validation. |
| `_groupSizeForModel` | internal | `L171` | `3` | `(model) -> int` | - |
| `_encodeBatchWithMoeEntropyPair` | internal | `L178` | `2` | `(model, batchAudio, activeChannels) -> tuple[np.ndarray, np.ndarray, np.ndarray]` | - |
| `encodeBatchWithMoeEntropy` | **public** | `L197` | `1` | `(model, batchAudio, activeChannels) -> tuple[np.ndarray, np.ndarray]` | Encode one batch `[B, 1, inputFrames]` -> `(encRawActiveFp16 [B, T, 2*C_act, 128], H [B, T])`. |
| `_reindexEncHsToSlots` | internal | `L205` | `7` | `(encHs, activeChannels, slotConstraints, device) -> torch.Tensor` | Align 4D `[B, C_act, T, D]` encoder hidden states to `slotConstraints` order/fan-out; no-op on 3D `t5`. |
| `_mergeSlotConstraintsFor3d` | internal | `L226` | `6` | `(slots) -> list[SlotConstraint]` | - |
| `_audioSampleLength` | internal | `L240` | `6` | `(audio) -> int` | - |
| `_resolveSegDurSec` | internal | `L251` | `4` | `(model) -> float` | - |
| `decodeFromCachedEncRaw` | **public** | `L261` | `5` | `(runner, encRawActiveFp16, activeChannels, slotConstraints, useFsm, applyTiedScaling, acoust...` | Reconstruct `encHs` from cached active `encRaw`, align channel->slot order, and decode with optional FSM. |
| `_pickConfidenceWinner` | internal | `L301` | `11` | `(a, b) -> tuple[DecodedMT3Note, float \| None]` | - |
| `_tryMergeStrideNotePair` | internal | `L313` | `9` | `(prev, cur, mergeWindowSec) -> DecodedMT3Note \| None` | - |
| `_mergeOverlappingStrideNotes` | internal | `L328` | `9` | `(notes, mergeWindowSec) -> list[DecodedMT3Note]` | Merge duplicate cross-window hits per `(isDrum, gmProgram, midiPitch)`, preserving unisons, trills, and ties. |
| `_recordYourmt3Posteriors` | internal | `L345` | `9` | `(stateTensor, notes) -> None` | - |
| `_padAndConcatTokenBatches` | internal | `L361` | `7` | `(predTokenBatches, predLpBatches, padId) -> tuple[np.ndarray, np.ndarray]` | Pad variable-length EOS-stopped token/logprob batches along axis 2 to `maxL` before concatenation. |
| `_decodeEvenOddOverlapGrids` | internal | `L383` | `4` | `(runner, predTokenBatches, predLpBatches, startSecs, slotChannelIds, audioEndSec, hopFractio...` | Decode overlapping stride as continuous non-overlapping parity grids after padding variable-L batches. |
| `_isSoloPreset` | internal | `L410` | `12` | `(preset) -> bool` | - |
| `_sliceAcousticBiasForSegment` | internal | `L421` | `7` | `(acousticBias, segIdx, startSec, segDurSec) -> dict[tuple[int, int, int], float] \| None` | Slice global `(ch, globalTick, pitch)` or segment-keyed `acousticBias` into 2.048s segment-local ticks. |
| `_decodeBatchSegments` | internal | `L441` | `3` | `(runner, encFp32, activeChannels, slotConstraints, startIdx, startSecs, segDurSec, useFsm, a...` | - |
| `_commitYourmt3State` | internal | `L470` | `4` | `(stateTensor, decodedNotes, activeChannels, startSecs, hopFraction, moeEntropy) -> None` | - |
| `_syncAndValidateCodecMeta` | internal | `L482` | `4` | `(model, stateTensor) -> None` | - |
| `transcribeYourmt3WithCache` | **public** | `L494` | `13` | `(runner, audio16k, sr, preset, stateTensor, useFsm, soloOverlapStride, activeChannelsOverrid...` | Full WP-N4 YourMT3+ transcription with solo stride, fp16 `encRaw` cache, MoE entropy, and FSM decoding. |

### `engine/coupled/YourMT3LogitController.py`

> Per-(b, c) YourMT3+ Token Grammar FSM, preset constraints, and safe `gm_plus` channel selection.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_FALLBACK_TRAINED_MT3_PROGRAMS` | `L14` | `(0, 2, 8, 16, 24, 26, 29, 32, 33, 40, 41, 42, 43, 46, 47, 48, 50, 52, 55, 56, 57, 58, 60, 61, 64, 66, 67, 68, 69, 70, 71, 73, 80, 88, 100)` |
| `TRAINED_MT3_FULL_PLUS_PROGRAMS` | `L29` | `_loadTrainedMt3Programs()` |
| `_SOLO_CHANNELS_BY_FAMILY` | `L31` | `{'strings': (0, 4, 5, 7, 8, 11, 12), 'woodwinds': (0, 5, 7, 8, 11), 'brass': (0, 2, 5, 6, 9, 11), 'keyboard': (0, 1, 2, 5)}` |
| `_ENSEMBLE_CHANNELS_BY_FAMILY` | `L38` | `{'keyboard': (0,), 'strings': (5,), 'brass': (6,), 'woodwinds': (7, 8), 'percussion': (5,)}` |
| `_FAMILY_GM_RANGES` | `L46` | `{'keyboard': frozenset({0, 2, 8, 16}), 'strings': frozenset({40, 41, 42, 43, 48, 50}), 'brass': frozenset({56, 57, 58, 60, 61}), 'woodwinds': frozenset({64, 66, 67, 68, 69, 70, 71, 73}), 'percussion': frozenset({47})}` |

#### Classes & Complete Data Contracts

##### `CodecTokenLayout` (`L63`) — Resolved `FastCodec` token ID spans read dynamically from `TaskManager`.

| Field | Type | Default |
|---|---|---|
| `vocabSize` | `int` | `-` |
| `padId` | `int` | `-` |
| `eosId` | `int` | `-` |
| `unkId` | `int` | `-` |
| `shiftStart` | `int` | `-` |
| `shiftEnd` | `int` | `-` |
| `pitchStart` | `int` | `-` |
| `pitchEnd` | `int` | `-` |
| `velOffId` | `int` | `-` |
| `velOnId` | `int` | `-` |
| `tieId` | `int` | `-` |
| `progStart` | `int` | `-` |
| `progEnd` | `int` | `-` |
| `drumStart` | `int` | `-` |
| `drumEnd` | `int` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `fromTaskManager` | **public** | `L83` | `7` | `(taskManager) -> CodecTokenLayout` | - |

##### `SlotConstraint` (`L163`) — Hard decoding constraints for one active Multi-T5 channel slot (supports `ch 5` fan-out).

| Field | Type | Default |
|---|---|---|
| `channelId` | `int` | `-` |
| `allowedPrograms` | `frozenset[int]` | `-` |
| `pitchMin` | `int` | `-` |
| `pitchMax` | `int` | `-` |
| `allowDrum` | `bool` | `False` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__post_init__` | **public** | `L172` | `5` | `() -> None` | - |

##### `_SeqFsmState` (`L183`)

| Field | Type | Default |
|---|---|---|
| `inTie` | `bool` | `True` |
| `shiftTick` | `int` | `0` |
| `prog` | `int \| None` | `None` |
| `vel` | `int \| None` | `None` |
| `activePairs` | `set[tuple[int, int]]` | `field(default_factory=set)` |
| `usedProgsAtTick` | `set[int]` | `field(default_factory=set)` |
| `usedVelsAtTick` | `set[int]` | `field(default_factory=set)` |
| `finished` | `bool` | `False` |

##### `YourMT3GrammarFsmController` (`L409`) — Stateful per-`(b, slot)` Token Grammar & Preset Constraint Controller hooked at BOTH Step 0 (`t5mod_helper:L113`) and Step `t > 0` (`t5mod_helper:L144`).

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L415` | `7` | `(layout, slotConstraints, batchSize, maxLength, acousticBias, logitTemp) -> None` | - |
| `reset` | **public** | `L442` | `3` | `() -> None` | Reset all per-`(b, slot)` FSM states for safe reuse across decoding calls. |
| `_allowedTokenIdsForState` | internal | `L446` | `6` | `(st, slot, stepIdx) -> list[int]` | - |
| `processLogits` | **public** | `L457` | `13` | `(logits, stepIdx) -> torch.FloatTensor` | Apply strict per-`(b, slot)` grammar + preset range mask (supports `prefix_ids` with `tStep >= 1`). |
| `updateState` | **public** | `L485` | `9` | `(selectedIds, _logits, _stepIdx) -> None` | Advance per-`(b, slot)` FSM state after token selection at Step 0 or Step `t > 0`. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_loadTrainedMt3Programs` | internal | `L20` | `4` | `() -> frozenset[int]` | Lazily load `MT3_FULL_PLUS` canonical programs so lightweight environments without `vocabulary.py` stay importable. |
| `_dtypeSafeNegInf` | internal | `L55` | `2` | `(dtype) -> float` | Return dtype-safe negative mask value (never overflows float16 at +-65504). |
| `_programVocabDigest` | internal | `L112` | `6` | `(taskManager) -> tuple[str, int]` | - |
| `buildCodecMetadataVersion` | **public** | `L123` | `3` | `(taskManager, *, taskName, logitTemp, metadataVersion) -> CodecMetadataVersion` | Build deterministic `CodecMetadataVersion` from a loaded YourMT3+ `TaskManager`. |
| `validateCodecMetadataVersion` | **public** | `L145` | `5` | `(actual, expected) -> CodecMetadataVersion` | Fail-loud version & program-vocab hash check against expected checkpoint/adapter metadata. |
| `_isSoloPreset` | internal | `L194` | `10` | `(preset) -> bool` | - |
| `_soloChannelsForPreset` | internal | `L203` | `4` | `(preset) -> set[int]` | - |
| `_ensembleChannelsForPreset` | internal | `L211` | `11` | `(preset) -> set[int]` | - |
| `selectActiveChannelsForPreset` | **public** | `L227` | `8` | `(preset, numChannels) -> list[int]` | Select safe `gm_plus` channel indices for `preset` without allocating dead `ch 12` slots. |
| `_programsInChannel` | internal | `L238` | `4` | `(channelId, program2channelVocab) -> frozenset[int]` | - |
| `_presetAllowedPrograms` | internal | `L246` | `5` | `(preset) -> frozenset[int]` | - |
| `_presetRangeAndDrumFlag` | internal | `L259` | `11` | `(preset) -> tuple[int, int, bool]` | - |
| `buildPresetSlotConstraints` | **public** | `L271` | `9` | `(preset, taskManager, activeChannels, customSlots) -> list[SlotConstraint]` | Build per-slot `(channelId, allowedPrograms, [pitchMin, pitchMax], allowDrum)` constraints. |
| `_allowedTieTokenIds` | internal | `L301` | `7` | `(st, slot, lay) -> list[int]` | - |
| `_allowedMelodicPitchIds` | internal | `L313` | `8` | `(st, slot, lay) -> list[int]` | - |
| `_allowedMelodicBodyIds` | internal | `L327` | `12` | `(st, slot, lay) -> list[int]` | - |
| `_allowedBodyTokenIds` | internal | `L341` | `3` | `(st, slot, lay) -> list[int]` | - |
| `_resetTickProgress` | internal | `L353` | `1` | `(st) -> None` | - |
| `_applyPitchToken` | internal | `L358` | `5` | `(st, pitch) -> None` | - |
| `_advanceSingleState` | internal | `L368` | `12` | `(st, tok, lay) -> None` | - |
| `_applyAcousticBiasRow` | internal | `L395` | `10` | `(biasTensor, b, s, st, slot, lay, acousticBias, stepIdx, maxLength) -> None` | - |

### `engine/coupled/__init__.py`

> Coupled 3-Way Bus shared state, neural cache bridges, and verification utilities.

**Package Re-Exports**:

- From `engine.coupled.PosteriorAttributeFuser`: `T5FusionReport`, `applyT5OnsetAndDualOffsetFusion`, `computeDualOffsetsA7`, `fuseVelocityA9A20`, `indexPosteriorsByPitch`, `matchPosteriorRecord`, `refineOnsetA9A3`
- From `engine.coupled.ScoreMotifGraph`: `FO_MIN_CHROMA_COS`, `FO_MIN_LRS`, `HUB_MAX_DF`, `HUB_MIN_DF`, `ScoreMotifGraph`, `buildScoreMotifGraph`, `buildScoreMotifGraphFromArrays`, `encodeContourQ5Key`, `encodeExactQ4Key`
- From `engine.coupled.StateTensor`: `SINGLE_WRITER_OWNERS`, `BeatClockLedger`, `FrozenBarNuisance`, `MotifLedger`, `NotePosteriorRecord`, `StateTensor`, `TranskunSegmentCacheEntry`
- From `engine.coupled.TranskunCacheBridge`: `SegmentDecodeBundle`, `computeCalibratedIntervalPosteriors`, `extractSegmentWithPreUpCache`, `reconstructScoresFromPreUp`, `transcribeWithCacheAndPosteriors`
- From `engine.coupled.YourMT3CacheBridge`: `YourMT3DecodeResult`, `buildYourmt3CacheKey`, `captureTemporalMoeEntropy`, `decodeFromCachedEncRaw`, `encodeBatchWithMoeEntropy`, `transcribeYourmt3WithCache`
- From `engine.coupled.YourMT3LogitController`: `TRAINED_MT3_FULL_PLUS_PROGRAMS`, `CodecTokenLayout`, `SlotConstraint`, `YourMT3GrammarFsmController`, `buildPresetSlotConstraints`, `selectActiveChannelsForPreset`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) | Next: [57. Vendored Transkun V2 Architecture & Semi-CRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md)
