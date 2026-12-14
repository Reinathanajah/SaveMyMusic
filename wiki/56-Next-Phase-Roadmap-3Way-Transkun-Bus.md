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

## Graphify Tree Observability

This engineering reference page governs the **global SaveMyMusic codebase tree** tracked by **Graphify** (`3010` AST nodes, `11442` directed edges, `105` Leiden communities, **`0` circular imports**).

### Top-10 Architectural God Nodes (Live Graphify Centrality)

| Rank | Symbol | Owning Module | Community | Edges | Owning Wiki Page |
|---:|---|---|---|---:|---|
| `1` | `NoteEvent` | `engine/Schema.py` (`L146`) | `Community 90` | `365` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L273`) | `Community 83` | `248` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `InstrumentationPreset` | `engine/Schema.py` (`L66`) | `Community 28` | `197` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `4` | `CQTConfig` | `engine/Config.py` (`L115`) | `Community 74` | `182` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `5` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 34` | `149` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `6` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L240`) | `Community 15` | `129` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `7` | `Config.py` | `engine/Config.py` (`L1`) | `Community 34` | `115` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `8` | `loadPreset()` | `engine/Config.py` (`L99`) | `Community 45` | `104` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `9` | `CamelModel` | `engine/Schema.py` (`L25`) | `Community 35` | `99` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `10` | `decodeAudio()` | `engine/ingress/FFmpegLoader.py` (`L192`) | `Community 34` | `97` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) | Next: [57. Vendored Transkun V2 Architecture & Semi-CRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md)
