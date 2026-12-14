# 56. Next-Phase Roadmap: 3-Way Fused Transkun Neural Bus

> Architectural lessons from purged post-hoc components and the next-phase 3-way fused SaveMyMusic <-> Transkun Semi-CRF feedback bus.

## Why Post-Hoc Wrappers Were Purged

Before entering the next development phase, empirical evaluation across blind virtuoso benchmarks (Chopin *Winter Wind* by Kissin, Volodos *Turkish March*, Yuja Wang *Flight of the Bumblebee*) exposed two dead-end patterns that have now been **cleanly purged from the repository**:

1. **Removed: Standalone Post-Hoc `MusicAIAdapter` (`engine/ml/`, `engine/training/`)**: Training an isolated 56-shard classifier after transcription suffered majority-class collapse (`0.7358` static accuracy), remained blind to audio spectra and Transkun's internal logits, and yielded `0%` improvement on real concert recordings.
2. **Removed: Post-Transkun `catch_and_grab.py` / `hybrid_merger.py`**: Crudely pasting NMF-detected peaks onto Transkun's finished output lacked neural onset/offset/velocity calibration and introduced persistent ghost notes (such as doubled right-hand notes on Bar 5 of *Winter Wind*).

## Next-Phase Architecture: 3-Way Fused Von Neumann Bus

Instead of a one-way `Transkun -> SaveMyMusic` waterfall, the next development phase fuses SaveMyMusic's physical, structural, and musical-DNA signals **directly back into Transkun's internal Semi-CRF scoring and decoding path** (excluding BYOK, which retains its independent symbolic musicologist role):

```mermaid
flowchart TB
  Audio["Audio PCM + Hall RT60 + Unwrapped Tuning"] --> TK["Transkun V2 Feature Extractor & Transformer Context"]
  TK --> CRF["Neural Semi-CRF Interval Scorer & Viterbi Decoder"]
  CRF --> SMM["SaveMyMusic Physical & Structural Bus"]
  SMM --> B1["Branch 1: HotSpectralDB + MultiDynamicBasis Hall Residual & Phase Coherence"]
  SMM --> B2["Branch 2: Beat/Meter Phase, Hand Ergonomics & Populis Anchor Priors"]
  SMM --> B3["Branch 3: Stage 3++ vEB Song DNA Harmonic/Chromatic Manifold"]
  B1 -- "Score bias delta_S(pitch, t0, t1)" --> CRF
  B2 -- "Transition & onset-phase bias" --> CRF
  B3 -- "Harmonic plausibility prior" --> CRF
  CRF --> Out["Fused Note & Pedal Posterior -> Engraving & Optional BYOK"]
```

### Key Research & Engineering Milestones

1. **Direct Semi-CRF Logit Injection (`ModelTransformer` / `NeuralSemiCRFInterval`)**: Map SaveMyMusic's physical residual surplus/deficit (`HotSpectralDB`), carry-in reverb suppression (`BusPhysics`), and Populis motif corroboration directly onto Transkun's internal interval score matrix **prior** to Viterbi decoding — eliminating ghost-note doubling at the source rather than patching notes afterwards.
2. **Head-to-Head Subsystem Mapping**: Pair individual SaveMyMusic features with their corresponding neural internal layers (e.g., `HallReverb` & tuning alignment before framewise Mel/CQT extraction; `DualClockBus` residual gradients guiding Semi-CRF span pruning; `PianoHandSplitter` & `VoiceAllocator` coupling with interval offsets).
3. **Orchestral Generalization**: Apply the exact same bidirectional bus coupling pattern to multi-instrument `YourMT3+` MoE decoding for full-orchestra concert recordings.

## Mathematical Formulations & Gate-0 Empirical Truth Audit (`WP-N1b / S02`: Pass-2 Linear $\Delta S$ = `NO-GO`)

Before building production Pass-2 Semi-CRF logit-injection loops, **Gate 0 (`S02`)** tested bounded length-invariant nat-scale LLR injection directly on `NeuralSemiCRFInterval.score` (zero weight edits to `2.0.pt`, **bit-exact parity** `maxDiff = 0.00e+00` vs `TransKun.transcribe()` at $\Delta S = 0$, with `backbone.useGradientCheckpoint = False` and `HotSpectralDB` `hop=256` features) across **4 real piano benchmarks** (`30s` Kissin *Winter Wind* Bar 5, `30s` Yuja Wang *Bumblebee*, `ASAP` Chopin Op. 10 No. 1, `ASAP` Bach BWV 866) and **12 configurations** ($\Psi_{A3}, \Psi_{\text{ovt}}, \Psi_{\text{tail}} \in [-4.0, +3.0]$ nats strictly on $e \ge b + 1$):

| Benchmark Clip | Baseline `mirOnF1` | Baseline `mirOffF1` | Baseline `dtw88KeyF1` | Best $\Delta S$ `dOnF1` | Best $\Delta S$ `dDtw88` | Combined `C8/C9` `dOnF1` | Gate-0 Outcome (`>+0.01`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Kissin 30s** (*Bar 5 `D7`*) | `0.8399` | `0.6042` | `0.7635` | `+0.0077` *(`-0.0093` bag88)* | `+0.0032` | `-0.0010` / `+0.0041` | **FAIL** (`0/9` `D7` suppressed) |
| **Yuja Wang 30s** (*24.3 nps*) | `0.6004` | `0.5303` | `0.5214` | `+0.0010` *(`F2`: `-0.0022`)* | `+0.0052` | `-0.0078` / `-0.0080` | **FAIL** (`90%` $S_0 \le -6.97$) |
| **ASAP Chopin Op. 10 No. 1** | `0.9870` | `0.9125` | `0.7510` | `+0.0018` *(`+1` TP, `0` FP)* | `+0.0022` | `-0.0096` / `-0.0151` | **FAIL** (`0` FP base, `7` FN) |
| **ASAP Bach Fugue BWV 866** | `0.9927` | `0.6960` | `0.8268` | `0.0000` | `0.0000` | `0.0000` / `-0.0019` | **FAIL** (`0` FP base, `4` FN) |

- **Physical & Architectural Proofs Locked by Gate 0**:
  - **Kissin Bar 5 `D7(98)` is Physically Struck**: Measured `S_0_max = +4.798 nats`, `SNR_local = +17.88 dB`, `atkJumpDb = +25.98 dB`. Track A (`KissinRecovered.mscz`) MUST keep it; Track B (`KissinUrtext.mscz`, 6-Gate Arbitrator in `WP-U1`) removes verified lockstep split-key slips.
  - **Yuja `>22 nps` Bottleneck is Upstream `Backbone.downConv` (`8x` Stride = `185.76 ms`/token)**: `90%` of high-flux short intervals ($L \in \{1, 2, 3\}$) sit at $S_0 \le -6.97$ nats (median `-19.7`); aggressive positive boosts drop `mirEvalOnsetF1` by `-0.0022..-0.0107`. Only `Gate P-ESC -> WP-FT-A1` (`PixelUnshuffle` skip + LoRA) can fix `8x` compression if later needed.
  - **Frozen-Nuisance `r_CQT_frozen` ROB Validated**: `BusPhysics` frozen-nuisance residual strongly tracks transcription quality:

$$
\rho_{\text{Spearman}}(\Delta r_{\text{CQT}}^{\text{frozen}},\; \Delta \text{dtw88KeyF1}) = -0.8167 \;\; (p < 10^{-6},\; n = 36), \qquad \rho_{\text{Spearman}}(\Delta r_{\text{CQT}}^{\text{frozen}},\; \Delta \text{mirOnF1}) = -0.5859 \;\; (p = 0.0106,\; n = 18)
$$

- **Locked Architectural Pivot (`Gate 0 = NO-GO`)**: Cancel Pass-2 `TranskunSemiCRFController` $\Delta S$ loops in `WP-N2`; **merge `WP-N3` into `WP-N2` (`First End Read`)** focusing on calibrated `P_onset(±1)` (`forward_backwardOld`), `T5` posterior fusion (`pVelocity` `"mse"`, `ofValue` + `5.8ms` onset, dual `acousticOffsetSec`/`notatedOffsetSec` targeting the `mirOffF1` gap), `8s` stitching fixes (`ModelTransformer.py:781,813`), and the validated **4-Gate Frozen-Nuisance ROB** (`BusPhysics`/`BusInnerSolver`), while **YourMT3+ FSM decoding (`WP-N4`)**, **Fast DNA (`WP-U2`)**, and **Solo Cello (`WP-C1`)** proceed in parallel.

## Graphify Tree Observability

This engineering reference page governs the **global SaveMyMusic codebase tree** tracked by **Graphify** (`3009` AST nodes, `11445` directed edges, `114` Leiden communities, **`0` circular imports**).

### Top-10 Architectural God Nodes (Live Graphify Centrality)

| Rank | Symbol | Owning Module | Community | Edges | Owning Wiki Page |
|---:|---|---|---|---:|---|
| `1` | `NoteEvent` | `engine/Schema.py` (`L146`) | `Community 90` | `365` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L273`) | `Community 34` | `248` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `InstrumentationPreset` | `engine/Schema.py` (`L66`) | `Community 28` | `197` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `4` | `CQTConfig` | `engine/Config.py` (`L115`) | `Community 9` | `186` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `5` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 53` | `149` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `6` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L229`) | `Community 15` | `130` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `7` | `Config.py` | `engine/Config.py` (`L1`) | `Community 34` | `116` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `8` | `loadPreset()` | `engine/Config.py` (`L99`) | `Community 34` | `104` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `9` | `CamelModel` | `engine/Schema.py` (`L25`) | `Community 53` | `99` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `10` | `decodeAudio()` | `engine/ingress/FFmpegLoader.py` (`L192`) | `Community 9` | `97` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) | Next: [57. Vendored Transkun V2 Architecture & Semi-CRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md)
