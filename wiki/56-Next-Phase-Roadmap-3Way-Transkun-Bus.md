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

## Mathematical Formulations & 3-Way Fused SaveMyMusic <-> Transkun Semi-CRF Bus

Instead of a one-way black-box pipeline (`Audio -> Transkun -> Post-Hoc Patch`), the next architectural phase **fuses SaveMyMusic directly into Transkun's internal Semi-CRF decoding** as a **3-Way Von Neumann Bus** (excluding optional BYOK, which stays purely symbolic):

$$
\Phi_{\text{fused}}(y \mid x) = \Phi_{\text{Transkun}}(y \mid x) + \alpha_{\text{bus}} \Psi_{\text{BusPhysics}}(y, V_{\text{obs}}) + \alpha_{\text{hall}} \Psi_{\text{HallDecay}}(y, \texttt{rt60Sec}) + \alpha_{\text{ovt}} \Psi_{\text{Overtone}}(y, W_{\text{fixed}}) + \alpha_{\text{dna}} \Psi_{\text{DNA}}(y)
$$

- **Head-to-Head Feature Mapping (No Global Bottleneck)**:
  - `HallReverb.py` (`rt60Sec`, `carryInByBar`) modulates Transkun's **offset & frame sustain potentials** directly (curing Winter Wind Bar 5 persist tails at the source!).
  - `CQTNMF.py` (`_peelHarmonicOvertones`, `estimateAudioTuningBins`) modulates Transkun's **onset & octave/twelfth emission logits** (curing Bar 5 spurious right-hand doubling!).
  - `BeatDPTracker.py` & `PianoHandSplitter.py` constrain Transkun's **Semi-CRF segment transition grammar** in real time.
  - `MuseScoreOracle.py` (`BusOuterLoop.py`) serves as **Branch 2 Ground-Truth Calibration**, closing the loop across all three branches!

## Gate-0 Empirical Truth Audit (`WP-N1b / S02`): Pass-2 Linear $\Delta S$ = `NO-GO`

Before writing production Pass-2 Semi-CRF logit-injection loops, **Gate 0** executed a bare-metal $\Delta S$ injection spike directly on `NeuralSemiCRFInterval.score` (zero weight edits to `2.0.pt`, **bit-exact parity** `maxDiff = 0.00e+00` verified against `model.transcribe()` at $\Delta S = 0$, with `backbone.useGradientCheckpoint = False` and `HotSpectralDB` `hop=256` features) across **4 real piano benchmarks** (`30s` Kissin *Winter Wind* Bar 5, `30s` Yuja Wang *Bumblebee*, `ASAP` Chopin Op. 10 No. 1, `ASAP` Bach BWV 866) and **12 bounded nat-scale LLR configurations** ($\Psi_{A3}, \Psi_{\text{ovt}}, \Psi_{\text{tail}} \in [-4.0, +3.0]$ nats on strictly lower-triangle intervals $e \ge b + 1$):

| Benchmark Clip | Baseline `mirOnF1` | Baseline `mirOffF1` | Baseline `dtw88KeyF1` | Best $\Delta S$ `dOnF1` | Best $\Delta S$ `dDtw88` | Combined `C8/C9` `dOnF1` | Gate-0 Outcome (`> +0.01`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Kissin 30s** (*Bar 5 `D7`*) | `0.8399` | `0.6042` | `0.7635` | `+0.0077` *(`-0.0093` bag88)* | `+0.0032` | `-0.0010` / `+0.0041` | **FAIL** (`0/9` `D7` suppressed) |
| **Yuja Wang 30s** (*24.3 nps*) | `0.6004` | `0.5303` | `0.5214` | `+0.0010` *(`F2`: `-0.0022`)* | `+0.0052` | `-0.0078` / `-0.0080` | **FAIL** (`90%` $S_0 \le -6.97$) |
| **ASAP Chopin Op. 10 No. 1** | `0.9870` | `0.9125` | `0.7510` | `+0.0018` *(`+1` TP, `0` FP)* | `+0.0022` | `-0.0096` / `-0.0151` | **FAIL** (`0` FP base, `7` FN) |
| **ASAP Bach Fugue BWV 866** | `0.9927` | `0.6960` | `0.8268` | `0.0000` | `0.0000` | `0.0000` / `-0.0019` | **FAIL** (`0` FP base, `4` FN) |

- **Physical & Architectural Root Causes Proven**:
  1. **Kissin Bar 5 `D7(98)` is Physically Struck**: Measured `S_0_max = +4.798 nats`, `SNR_local = +17.88 dB`, `atkJumpDb = +25.98 dB`. Acoustic Track A (`KissinRecovered.mscz`) MUST preserve it while Track B (`KissinUrtext.mscz`, 6-Gate Arbitrator in `WP-U1`) removes verified lockstep split-key slips.
  2. **Yuja `>22 nps` Bottleneck is Upstream `Backbone.downConv` (`8x` Stride = `185.76 ms`/token)**: Even with `n_fft=1024` (`5.8 ms`) flux, `90%` of high-flux short intervals ($L \in \{1, 2, 3\}$) sit at $S_0 \le -6.97$ nats (median `-19.7` nats); aggressive positive boosts (`+3..+5` nats) drop `mirEvalOnsetF1` by `-0.0022..-0.0107`. Only `Gate P-ESC -> WP-FT-A1` (`PixelUnshuffle` skip + LoRA) can overcome `8x` temporal compression if later needed.
  3. **Frozen-Nuisance `r_CQT_frozen` ROB Validated**: Across all evaluated deltas, `BusPhysics` frozen-nuisance residual strongly tracks real transcription fidelity:

$$
\rho_{\text{Spearman}}(\Delta r_{\text{CQT}}^{\text{frozen}},\; \Delta \text{dtw88KeyF1}) = -0.8167 \;\; (p < 10^{-6},\; n = 36), \qquad \rho_{\text{Spearman}}(\Delta r_{\text{CQT}}^{\text{frozen}},\; \Delta \text{mirOnF1}) = -0.5859 \;\; (p = 0.0106,\; n = 18)
$$

- **Locked Pivot (`Gate 0 = NO-GO`)**: Cancel Pass-2 `TranskunSemiCRFController` $\Delta S$ loops in `WP-N2`; **merge `WP-N3` into `WP-N2` (`First End Read`)** focusing on calibrated `P_onset(±1)` (`forward_backwardOld`), `T5` posterior attribute fusion (`pVelocity` `"mse"`, `ofValue` + `5.8ms` attack timing, dual `acousticOffsetSec`/`notatedOffsetSec` targeting the measured `mirOffF1` gap), `8s` boundary stitching fixes (`ModelTransformer.py:781,813`), and the validated **4-Gate Frozen-Nuisance ROB** (`BusPhysics`/`BusInnerSolver`), while **YourMT3+ FSM decoding (`WP-N4`)**, **Fast DNA (`WP-U2`)**, and **Solo Cello (`WP-C1`)** proceed cleanly in parallel.

## Graphify Tree Observability

This engineering reference page governs the **global SaveMyMusic codebase tree** tracked by **Graphify** (`2964` AST nodes, `11281` directed edges, `110` Leiden communities, **`0` circular imports**).

### Top-10 Architectural God Nodes (Live Graphify Centrality)

| Rank | Symbol | Owning Module | Community | Edges | Owning Wiki Page |
|---:|---|---|---|---:|---|
| `1` | `NoteEvent` | `engine/Schema.py` (`L146`) | `Community 22` | `359` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L273`) | `Community 40` | `251` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `InstrumentationPreset` | `engine/Schema.py` (`L66`) | `Community 28` | `197` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `4` | `CQTConfig` | `engine/Config.py` (`L115`) | `Community 26` | `175` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `5` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 6` | `148` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `6` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L205`) | `Community 7` | `127` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `7` | `Config.py` | `engine/Config.py` (`L1`) | `Community 65` | `113` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `8` | `loadPreset()` | `engine/Config.py` (`L99`) | `Community 45` | `104` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `9` | `decodeAudio()` | `engine/ingress/FFmpegLoader.py` (`L192`) | `Community 9` | `97` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `10` | `CamelModel` | `engine/Schema.py` (`L25`) | `Community 5` | `97` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) | Next: [57. Vendored Transkun V2 Architecture & Semi-CRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md)
