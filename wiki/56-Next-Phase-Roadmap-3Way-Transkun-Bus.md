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
- **S04 (`WP-N2`) Live Coupled Core (`StateTensor.py` + `TranskunCacheBridge.py`)**:
  - **`StateTensor.openRun(...)` (`engine/coupled/StateTensor.py`)**: Run-local channel carrier backed by auto-cleaned `np.memmap` scratch on `D:\` (`0` temp leak, preserving `WP1-1` cross-run byte-determinism) with **Single-Writer SSA slot ownership** (`SINGLE_WRITER_OWNERS`) and `float32` `hTarget_pre_up` (`[1, 90, 256, T_down]`, `~8.11 MB/seg`) / `float16` YourMT3+ `enc_raw` storage.
  - **`TranskunCacheBridge.py` (`0.00e+00` Score Parity & Calibrated `P_onset(±1)`)**: Captures `hTarget_pre_up` (`fp32`) via `model.backbone.upConv1dSkip.register_forward_pre_hook` strictly inside `try...finally: hook.remove()`, disables `backbone.useGradientCheckpoint = False` in eval, keys `_CACHED_TRANSKUN` by `(ckpt_sha256, adapter_sha256, device)`, and computes calibrated `P_onset(±1)` on active tracks grouped by `forcedStartPos` via zero-NaN `forward_backwardOld`:

$$
P_{\text{onset}}(\pm 1) = \operatorname{clip}\!\left(\sum_{|b' - b| \le 1,\; e' \ge b'} \frac{\partial \log Z}{\partial S[e', b', k]},\; 0,\; 1\right)
$$

  - **Bug `B2` Fixed & Channel `R3` Resurrected**: Static `0.92/0.88` confidences removed from `NeuralPiano.py` and `PianoHandSplitter.py` in favor of calibrated `P_onset(±1)`; `OrchestrationPrior` (`R3`) is wired from `PipelineFrontend.py` -> `NeuralPiano.transcribeSoloPianoNeural` -> `splitPianoHandsDp`.
- **S05 (`WP-N4`) YourMT3+ Core (`YourMT3LogitController.py` + `YourMT3CacheBridge.py`)**:
  - **Calibrated `512**-0.5` Logit Scale (`t5mod_helper.py:85,108`)**: Inference multiplies `dec_hs` by `d_model**-0.5` prior to `lm_head` when `tie_word_embeddings = True`, matching `YourMT3.forward()` within **`maxAbsDiff = 2.00e-05 < 1e-4`** (eliminating the `22.63x` inference overheating bug) and yielding finite calibrated onset `tokenLogProb`.
  - **Per-`(b, c)` Token Grammar FSM (`YourMT3LogitController.py`)**: Hooked at BOTH Step 0 (`L86`) and Step `t > 0` (`L109`) preserving YourMT3+'s `program -> velocity -> pitch` ordering, guaranteeing `0` `Err/Note off without note on`, `0` `Err/Missing tie`, `0` `Err/Shift out of range`, and `0` out-of-preset ghosts while restricting `gm_plus` active channels safely (`{0,4,5,7,8,11,12}` solo strings preserving `ch 11` vibrato + `ch 12` snap; `{0,4,5,11}` chamber strings; `{0,2,4,5,6,7,8,9}` full orchestra).
  - **Pre-`pre_decoder` `fp16` Cache, `50%` Solo Stride & MoE Entropy Hook (`YourMT3CacheBridge.py`)**: Caches active-channel latent pairs `[1, 110, 2*C_active, 128]` in `float16` inside `StateTensor.storeYourmt3EncRaw`, decodes `50%` overlapping solo stride (`1.024s` hop) via tie-preserving Even/Odd grids, and taps all `6` temporal `MixtralSparseMoeBlock` layers strictly inside `try...finally: hook.remove()` to compute per-frame routing entropy:

$$
H_{b, t} = -rac{1}{K} \sum_{k=1}^{K} \sum_{e=1}^{8} p_{b, k, t, e} \log\!ig(p_{b, k, t, e} + \epsilonig) \in \mathbb{R}^{B 	imes 110}
$$

- **S07 (`WP-E1`) `O(1)` `ScoreMotifGraph` (`engine/coupled/ScoreMotifGraph.py`)**: Flat SoA lattice (`u = (m - 1)I + i`, `O(1)` temporal `u +- I`, vertical `barActiveInstMask: uint32[M]`, and `prevActive`/`nextActive` multi-bar rest skipping) paired with bijective `uint32` `q=4` exact chromatic + `log2-IOI` and `q=5` 9-class contour + coarse-rhythm hashes, IDF-capped CSR motif hubs (`2 <= B <= 32`), and verified per-stream **Factor Oracle** (`lrs >= 5` + exact `Delta-p` + transposition-aligned `chroma >= 0.85` -> `0%` FO FP):

$$
u = (m - 1) I + i, \qquad K_{\text{exact}}^{(4)} = \big|_{j=0}^{3} \big((\Delta p_j + 15) \ll 3 \mid r_j\big) \in \mathbb{Z}_{2^{32}}, \qquad K_{\text{contour}}^{(5)} = \sum_{j=0}^{4} (3 c_j + t_j)\, 27^{4-j} < 27^5 < 2^{24}
$$

  - **Verified 40-Min 25-Stave Symphony Benchmark (`M=1,200, I=25, N=149,985`)**: `build = 0.329 s (< 0.5 s)`, `RAM = 4.23 MB (<= 12 MB)`, `lookup = 0.058 us/query (< 1 us)`, `CSR hop = 153.8 ns/hop (< 1 us)`, `32,441` hubs, `116` verified FO matches.
- **S08 (`WP-N3`) Single Canonical `T5` Posterior Fusion (`PosteriorAttributeFuser.py`), `8s` Stitching & `Gate P-ESC` Verdict**:
  - **Entropy-Gated `A9 + A20` Velocity Fusion (`fuseVelocityA9A20`)**: Fuses Transkun's `"mse"` posterior expectation `velocityMean` (skipping `pitch < 0` pedals) with `GlobalController` `A20` RMS target `v_A20` weighted by normalized softmax entropy `u_vel = H(p_vel) / ln(128) in [0, 1]`:

$$
w_{A20}(i) = \operatorname{clip}\!\big(0.22 + 0.30\, u_{\text{vel}}(i),\; 0.22,\; 0.52\big), \qquad v_{\text{fused}}(i) = \operatorname{clip}\!\Big(\operatorname{round}\big((1 - w_{A20})\,\mu_{\text{vel}, A9} + w_{A20}\,v_{A20} + \Delta_\phi + \Delta_{\text{voice}}\big),\; 42,\; 116\Big)
$$

  - **Entropy-Gated `A9 + A3` Sub-Frame Onset Refinement (`refineOnsetA9A3`)**: Preserves Transkun's `4.4–7.5 ms` `ofValue` accuracy when boundary uncertainty is low (`hBound <= 0.35`, `pOnset >= 0.90`), and refines uncertain attacks toward the `hop = 256` (`5.805 ms`) early-rise `35%` flux inflection point bounded to `+-14 ms` (`atkJumpDb >= 8 dB`, `gTonal > 0`).
  - **`A7` Dual `notatedOffsetSec` / `acousticOffsetSec` (`computeDualOffsetsA7`)**: Keeps `NoteEvent.offsetSec = notatedOffsetSec` (key-release score duration with dead unpedaled hall-tail trim when `hallRt60Sec >= 0.8 s`, preserving clean `<pedal>` notation) while storing physical pedaled string sustain `acousticOffsetSec` in `StateTensor.posteriors` (`137/164` Kissin notes & `516/726` Yuja notes cleanly split; `mirOffF1` stays `0.6103` notated vs `0.3142` if pedal were baked into notes).
  - **`8s` Window Stitching (`ModelTransformer.py:781,813` + `TranskunCacheBridge._mergeSegmentNotes`)**: Fixed `discardSecondHalf` unit bug (`stepSize // hopSize`) and destructive `L813` overwrite (distinct overlapping re-strikes truncate `lastEv.end` instead of deleting `lastEv`; continuation tails tolerate `<= 50 ms` sub-frame jitter; unclosed earlier notes close cleanly instead of being silently dropped).
  - **S08 `PolarEvaluator` Piano Benchmark & `Gate P-ESC` Verdict**: `asap_bach_bwv866` `mirOnF1 = 0.9927`, `mirOffF1 = 0.6960`, `dtw88 = 0.8276` (`mae = 4.7 ms`); `asap_chopin_op10_1` `mirOnF1 = 0.9870`, `mirOffF1 = 0.9125`, `mae = 7.7 ms`; `kissin_30s` `mirOnF1 = 0.8399`, `mirOffF1 = 0.6103` (`+0.0061` vs S02), `polarRes = 0.1852`; `yuja_30s` (`24.20 nps`) `mirOnF1 = 0.6035` (`+0.0031`), `mirOffF1 = 0.5333` (`+0.0030`), `polarRes = 0.2418`; `volodos_30s` (`18.90 nps`) `polarRes = 0.2661`. **`Gate P-ESC = TRIGGERED` (non-blocking eligible for optional `S11b / WP-FT-A1` GPU `PixelUnshuffle` skip + LoRA)** because `yuja_30s` (`0.6035 < 0.88`, `90%` missed short intervals at `S_0 <= -6.97` nats) and `kissin_30s` (`0.8399 < 0.92`, `liveDrop = 0.1500 > 0.04`) meet Blueprint 04 §3.1 Criteria 1 & 2, without blocking `S09 (WP-U1)` or higher-ROI `WP-FT-B1`.
- **S09 (`WP-U1`) Stage-1A Dual-Output `Recovered` + `Urtext` (`UrtextArbitrator.py` + `UrtextTrackBuilder.py`)**:
  - **6-Gate Hard Abstention Bayesian Arbitrator (`UrtextArbitrator.py`, strictly dispatched on `routingPlan.primaryArchetype == "hammered_plucked_poly"` & `urtextArbitratorMode == "single_instrument"`)**: Enforces `G1` strict `1 -> 2` cardinality inside local monophony (`f_mono >= 0.88`), `G2` strictly permutation-symmetric IOI-adaptive lockstep strike (`|dt_on| <= min(12 ms, 0.22 * IOI)`) and lockstep release (`|dt_off| <= 25 ms`, `|dp| in {1, 2}`), `G3` bidirectional multi-witness unanimous slot consensus (`N_wit >= 2`, `Sim_seq >= 0.90`, accompaniment chroma lock `>= 0.75`) queried via `ScoreMotifGraph`, `G4` zero-recurrence intent shield (`N_contra == 0`), `G5` zero-shot piece-wide cluster self-calibration (`hat_pi_m2 <= 0.015`), and `G6` calibrated log-odds threshold (`Lambda_del >= +3.89` nats `<=> P >= 0.980`, global piece cap `<= 2%`) parameterized by **4 decoupled idiom priors** `theta(G) = (rho_vert, rho_mel, rho_imp, rho_odd)`:

$$
\Lambda_{\text{del}}(p_{\text{drop}}) = -6.50 + \min(N_{\text{wit}}, 4)\cdot 3.48 + \phi_{\text{phys}}^{\text{sym}}(\Delta t_{\text{on}}, \Delta t_{\text{off}}, |\Delta p|) + \min\!\left(2.5,\; \ln\frac{1 - \rho_{\text{vert}}}{\rho_{\text{vert}}}\right) - 4.5\,\rho_{\text{imp}} \ge +3.89
$$

  - **Minimal Track-B Phase-3 Tail (`UrtextTrackBuilder.py`, `49.59 ms < 80 ms` on full 96-bar 3,069-note Kissin)**: Unidirectional Copy-on-Write fork of `trackAPreQuant` (`quantizedSlots=[]`, `octaveShifts=[]`, zero mutation to Track A) with dirty `+-1`-bar halo metadata-preserving hand split (`reassignPianoHandsOnNotes`, never wiping `P_onset`), `applyArticulationFsm`, top-voice lift + Track A printed bar dynamics, `detectOctaveShifts`, Populis edited-bar grid refresh, Track-A post-RMS `(beatPlaybackDynamics, hairpins)` copy + `reconcileHairpinsToCalibratedDynamics`, and beat-sliced `quantizeGraphDp` locked strictly to `totalMeasuresA`.
  - **Single-Process `1x MuseScore4.exe -j` Batched `PascalCase` Export (`exportCandidateGraphBatch`, `--no-urtext`)**: Emits `<PascalStem>Recovered.{musicxml,mscz}`, `<PascalStem>Urtext.{musicxml,mscz}`, and byte-deterministic `<PascalStem>UrtextDiff.json` (zero UUID/timestamps); verified on real Kissin *Winter Wind* (`Bar 5 D7` & `Bar 69 G7` cleanly deleted in `KissinUrtext.mscz` & preserved in `KissinRecovered.mscz`), **`0 / 810` (`0.00%`) FP** across 7 real classical scores, and **`0` FP** on Jazz & Dream Theater suites.
- **S12 (`WP-N5a`) 12-Wave Hazard-Free Coupled DAG (`CoupledGraphRunner.py`, `405/420 LOC`, `max_CC=10/12`, `0` cycles)**:
  - **Exact `15 / 9 / 8` 32-Feature Partition & Zero-Hazard SSA Invariant (`TWELVE_WAVE_SPECS`, `validateTwelveWaveDag`)**: Partitioned all `32` musical features `A1..A32` into **`15` Pure Global** (`PURE_GLOBAL_FEATURES`), **`9` Pure Per-Line** (`PURE_PER_LINE_FEATURES`), and **`8` Hybrid** (`HYBRID_FEATURES`) scheduled across `12` sequential waves over `StateTensor Z` (`16` single-writer slots in `SINGLE_WRITER_OWNERS`) proving **`0` RAW, `0` WAR, and `0` WAW** hazards:

$$
\forall s \in \mathcal{S}_{\text{SSA}},\; \exists!\, w_s \in \{1,\dots,12\} : s \in W(w_s) \quad \land \quad \forall w' \text{ with } s \in R(w'),\; w_s < w'
$$

  - **Active Cross-Layer Channels Wired (`R1..R16`)**: Wired `R4` (DTW-warped MS4 spectrograms `vSynDry`/`vSynWet` -> `EigenNewton` + removed destructive `missing_note_candidates` wipe), `R10` (S09.5B bounded legato slurs + hard rest-barrier preserved 100%), `R11` (`MixerSolution.instrumentDynamics` -> `GlobalController` on multi-instrument ensembles), `R12` (`keyConfidence` -> `globalKeyPrior` in `detectLocalBarKeysViterbi`), `R14` (`regimeBoundariesSec` -> `TempoWaveSmoother` breakpoints), `R15` (1x tuning-aligned `HotSpectralDB.vCqt` reuse with tuning-safety gating for uncalibrated synthetic NMF templates), and `R16` (`applyForwardCodecArray` on outer residual paths).
- **S14a & S14b (`WP-E2`) Advisory Red-Note `#CC0000`, Constructive KM-Damped BP & Dual-Mode `Stage 3.3b` (`AcousticGrayZoneOracle.py`, `GapMotifWitness.py`, `DampedBeliefReinforcement.py`, `RedNoteSlotOverlay.py`)**:
  - **Double-Normalized Cavity-Excluded KM-Damped BP (`DampedBeliefReinforcement.py`, SciPy CSR SpMM, `K <= 3`, `lambda = 0.5`, `beta_sum = 0.80 < 1`)**:

$$
q_{u \to f}^{(k)} = \phi_{\text{ac}}(u) + \operatorname{clip}_{[-2.5,\, +2.5]}\!\left(\sum_{g \in \{\text{temp, vert, mot}\}} \beta_g \,\bar{\mu}_{g \to u \setminus \{f\}}^{(k)}\right), \qquad \beta_{\text{sum}} = 0.20 + 0.25 + 0.35 = 0.80 < 1
$$

$$
\tilde{\mu}_{f \to u}^{(k+1)} = \operatorname{clip}_{[-1.5,\, +1.5]}\!\left(\frac{1}{d_f - 1}\sum_{v \in \partial f \setminus \{u\}} w_f(u, v)\,\tanh\!\left(\frac{q_{v \to f}^{(k)}}{2}\right)\right), \qquad \mu_{f \to u}^{(k+1)} = 0.5\,\mu_{f \to u}^{(k)} + 0.5\,\tilde{\mu}_{f \to u}^{(k+1)}
$$

  - **Dual-Evidence Law, 4 Stability Theorems & Hard Track-A Firewall**: Every advisory `#CC0000` note requires **BOTH** Channel S (`GapMotifWitness` Sources `1/2A/2B/2C/3`, `N_contra == 0`, passing V1/V2/V3 rest vetoes) **AND** Channel A (`AcousticGrayZoneOracle` `A1_signal OR A2_masked`, `zScore >= -2.5`; else `phi_ac = -inf` hard abstain), strictly satisfying T1 Banach contraction (`<= 0.80`), T2 KM 4-cycle collapse, T3 silence veto & Gray-Zone confinement, and T4 deterministic `PersistentScoreBeliefLedger` in `<PascalStem>UrtextDiff.json` (`0` `.smmdna` mutation).
  - **Dual-Mode `Stage 3.3b` Post-Quantization Overlay (`RedNoteSlotOverlay.py`) & `<play>0</play>` Mute**: Runs strictly AFTER Track B's black `quantizeGraphDp` (locked `totalMeasuresA`, zero `Q1..Q4` hazards) across Mode 3 (mixed black-first chord), Mode 1 (rest split), **Mode 2 (stretched-note split `dur=8 -> 4+4`, `12 -> 4+4+4` with `0` Voice-2 collisions)**, and Mode 4 (Voice-2 fallback), with `applyRedNotePlaybackPolicyToMscz` injecting `<play>0</play>` (`default: --red-note-playback off`, `> 20 dB` mute drop & `<= 0.5 dB` WAV RMS parity) and fail-loud Track-A Firewall assert (`0` red notes on Track A).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2.5: Coupled 3-Way Bus**
- **Owned Tree Nodes**: `16` module(s) (`AcousticGrayZoneOracle.py, CoupledGraphRunner.py, DampedBeliefReinforcement.py, GapMotifWitness.py, PosteriorAttributeFuser.py, RedNoteSlotOverlay.py, ScoreMotifGraph.py, StateTensor.py, TranskunCacheBridge.py, UrtextArbitrator.py, UrtextDiffIO.py, UrtextIdiomPriors.py, UrtextTrackBuilder.py, YourMT3CacheBridge.py, YourMT3LogitController.py, __init__.py`)
- **Graphify Community Membership**: `Community 0`, `Community 7`, `Community 11`, `Community 21`, `Community 35`, `Community 47`, `Community 51`, `Community 54`, `Community 67`, `Community 68`, `Community 74`, `Community 78`, `Community 95`, `Community 97`, `Community 98`, `Community 119`, `Community 122`, `Community 134`, `Community 149`, `Community 151`, `Community 165`, `Community 166`, `Community 167`, `Community 174`, `Community 176`, `Community 180`
- **Live AST Footprint**: `392` Graphify symbol nodes, `3873` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_VoicingVelocityShaper_py["VoicingVelocityShaper.py (13)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (11)"]
    UP_engine_conductor_PopulisConsensus_py["PopulisConsensus.py (9)"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (8)"]
    UP_engine_spectral_NeuralOrchestra_py["NeuralOrchestra.py (7)"]
    UP_engine_structure_FormAnalyzer_py["FormAnalyzer.py (6)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_coupled_AcousticGrayZoneOracle_py["AcousticGrayZoneOracle.py"]
    OW_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py"]
    OW_engine_coupled_DampedBeliefReinforcement_py["DampedBeliefReinforcement.py"]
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
    DN_engine_Schema_py["Schema.py (180)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (60)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (30)"]
    DN_engine_neural_yourmt3_YourMT3Runner_py["YourMT3Runner.py (17)"]
    DN_engine_SchemaBase_py["SchemaBase.py (16)"]
    DN_engine_Config_py["Config.py (15)"]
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
  OW_engine_coupled_DampedBeliefReinforcement_py --> DN_engine_Schema_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> DN_engine_SchemaBase_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> OW_engine_coupled_GapMotifWitness_py
  OW_engine_coupled_GapMotifWitness_py --> DN_engine_Schema_py
  OW_engine_coupled_GapMotifWitness_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_coupled_GapMotifWitness_py --> DN_engine_Config_py
  UP_engine_conductor_VoicingVelocityShaper_py --> OW_engine_coupled_PosteriorAttributeFuser_py
  OW_engine_coupled___init___py --> OW_engine_coupled_PosteriorAttributeFuser_py
  OW_engine_coupled_PosteriorAttributeFuser_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_coupled_PosteriorAttributeFuser_py --> DN_engine_Schema_py
  OW_engine_coupled_UrtextTrackBuilder_py --> OW_engine_coupled_RedNoteSlotOverlay_py
  OW_engine_coupled_RedNoteSlotOverlay_py --> DN_engine_Schema_py
  OW_engine_coupled_RedNoteSlotOverlay_py --> DN_engine_structure_BarGridSSOT_py
  UP_engine_conductor_PopulisConsensus_py --> OW_engine_coupled_ScoreMotifGraph_py
  OW_engine_coupled_UrtextArbitrator_py --> OW_engine_coupled_ScoreMotifGraph_py
  OW_engine_coupled_UrtextIdiomPriors_py --> OW_engine_coupled_ScoreMotifGraph_py
  OW_engine_coupled_CoupledGraphRunner_py --> OW_engine_coupled_ScoreMotifGraph_py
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
  UP_engine_structure_FormAnalyzer_py --> OW_engine_coupled_StateTensor_py
  UP_engine_conductor_GlobalController_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> OW_engine_coupled_StateTensor_py
  UP_engine_conductor_VoicingVelocityShaper_py --> OW_engine_coupled_StateTensor_py
  UP_engine_PipelineRMSExport_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_UrtextArbitrator_py --> OW_engine_coupled_StateTensor_py
  UP_engine_spectral_NeuralOrchestra_py --> OW_engine_coupled_StateTensor_py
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
  UP_engine_spectral_NeuralOrchestra_py --> OW_engine_coupled_YourMT3CacheBridge_py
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
| `engine/conductor/PopulisConsensus.py` | `9` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/GlobalController.py` | `8` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/spectral/NeuralOrchestra.py` | `7` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/structure/FormAnalyzer.py` | `6` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/PipelineFrontend.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/spectral/NeuralPiano.py` | `5` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/synthesis/BusModels.py` | `5` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusRobGate.py` | `4` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `180` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `60` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/spectral/HotSpectralDB.py` | `30` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/neural/yourmt3/YourMT3Runner.py` | `17` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/SchemaBase.py` | `16` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `15` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/neural/transkun/Data.py` | `15` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/structure/BeatTracker.py` | `14` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/calibration/DeTailStore.py` | `10` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/conductor/RhythmQuantizer.py` | `10` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/PipelineFrontend.py` | `9` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/structure/FormAnalyzer.py` | `9` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/PipelineRMSExport.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/OrchestrationPrior.py` | `7` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/dna/DNASolver.py` | `6` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py` | `6` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/synthesis/ArticulationFSM.py` | `6` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/ingress/HallReverb.py` | `5` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/conductor/GlobalController.py` | `4` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/RoutingPolicy.py` | `4` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/PipelineRefinement.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/conductor/ConductorPass.py` | `3` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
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
| `engine/spectral/PianoHandSplitter.py` | `3` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/structure/__init__.py` | `3` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `3` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/neural/yourmt3/model/ff_layer.py` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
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
| `tests/test_s05_yourmt3_wpn4.py` | `24` |
| `tests/test_yourmt3_cache_bridge_unit.py` | `24` |
| `tests/test_state_tensor_hardening.py` | `23` |
| `tests/test_yourmt3_logit_controller_unit.py` | `23` |
| `tests/test_urtext_track_builder_unit.py` | `22` |
| `tests/test_red_note_slot_overlay_unit.py` | `21` |
| `tests/test_score_motif_graph_unit.py` | `21` |
| `tests/test_transkun_cache_bridge_unit.py` | `20` |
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
| `tests/test_ornament_promoter_unit.py` | `6` |
| `tests/test_pipeline_refinement_contracts.py` | `6` |
| `tests/test_symbolic_lexicon_unit.py` | `6` |
| `tests/test_acoustic_bleed_echo_sanitizer_unit.py` | `4` |
| `tests/test_yourmt3_runner_unit.py` | `4` |
| `tests/test_bus_outer_loop_unit.py` | `3` |
| `tests/test_cp4d_w3_dynamics_hairpins_lexicon.py` | `3` |
| `tests/test_cpu_trainer_bugfixes.py` | `3` |
| `tests/test_populis_consensus_unit.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `3` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/coupled/AcousticGrayZoneOracle.py` | `engine.coupled.AcousticGrayZoneOracle` | `354` | `15` | `C149` | `180` | `13` | `1` | `1` / `17` |
| `engine/coupled/CoupledGraphRunner.py` | `engine.coupled.CoupledGraphRunner` | `521` | `12` | `C78` | `272` | `5` | `2` | `2` / `11` |
| `engine/coupled/DampedBeliefReinforcement.py` | `engine.coupled.DampedBeliefReinforcement` | `502` | `15` | `C67` | `296` | `6` | `2` | `5` / `20` |
| `engine/coupled/GapMotifWitness.py` | `engine.coupled.GapMotifWitness` | `540` | `15` | `C21` | `329` | `9` | `3` | `1` / `31` |
| `engine/coupled/PosteriorAttributeFuser.py` | `engine.coupled.PosteriorAttributeFuser` | `540` | `14` | `C54` | `231` | `5` | `1` | `6` / `16` |
| `engine/coupled/RedNoteSlotOverlay.py` | `engine.coupled.RedNoteSlotOverlay` | `525` | `15` | `C180` | `271` | `5` | `3` | `2` / `26` |
| `engine/coupled/ScoreMotifGraph.py` | `engine.coupled.ScoreMotifGraph` | `547` | `12` | `C151` | `277` | `1` | `1` | `4` / `20` |
| `engine/coupled/StateTensor.py` | `engine.coupled.StateTensor` | `460` | `11` | `C78` | `459` | `3` | `7` | `1` / `4` |
| `engine/coupled/TranskunCacheBridge.py` | `engine.coupled.TranskunCacheBridge` | `549` | `13` | `C74` | `243` | `3` | `1` | `4` / `21` |
| `engine/coupled/UrtextArbitrator.py` | `engine.coupled.UrtextArbitrator` | `355` | `13` | `C97` | `187` | `0` | `0` | `1` / `17` |
| `engine/coupled/UrtextDiffIO.py` | `engine.coupled.UrtextDiffIO` | `143` | `9` | `C7` | `88` | `3` | `1` | `2` / `7` |
| `engine/coupled/UrtextIdiomPriors.py` | `engine.coupled.UrtextIdiomPriors` | `247` | `13` | `C97` | `153` | `3` | `3` | `3` / `9` |
| `engine/coupled/UrtextTrackBuilder.py` | `engine.coupled.UrtextTrackBuilder` | `458` | `12` | `C7` | `302` | `5` | `0` | `1` / `28` |
| `engine/coupled/YourMT3CacheBridge.py` | `engine.coupled.YourMT3CacheBridge` | `545` | `13` | `C11` | `277` | `7` | `1` | `6` / `21` |
| `engine/coupled/YourMT3LogitController.py` | `engine.coupled.YourMT3LogitController` | `497` | `13` | `C35` | `267` | `5` | `4` | `4` / `17` |
| `engine/coupled/__init__.py` | `engine.coupled` | `65` | `0` | `C54` | `41` | `0` | `0` | `0` / `0` |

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
| `_tuningTimeScale` | internal | `L50` | `4` | `(tuningCents) -> float` | C1 smooth time-stretch scale matching `HotSpectralDB.transkunFrameToWallSec` over 25..35 cents. |
| `_resolveTranskunTimeScale` | internal | `L65` | `8` | `(stateTensor) -> float` | Resolve authoritative Transkun frame-clock timeScale from `StateTensor` (with legacy tuning fallback). |
| `_finiteOrZero` | internal | `L78` | `2` | `(val) -> float` | - |
| `_validateQueryInputs` | internal | `L83` | `14` | `(midiPitch, tSec, durSec, codecBandwidthHz) -> tuple[int, float, float]` | - |
| `_queryTranskunMarginS0` | internal | `L100` | `8` | `(stateTensor, midiPitch, tSec, durSec) -> float \| None` | Query narrow onset-focused Transkun S0 margin with tuningCents time-stretch compensation (anti-trill steal). |
| `_queryEigenDeltaDb` | internal | `L122` | `13` | `(stateTensor, midiPitch, tSec, durSec) -> float \| None` | Compute observed-vs-predicted CQT magnitude residual in dB (`20*log10` for `\\|CQT\\|` amplitude). |
| `_bassSteadyBank` | internal | `L150` | `4` | `(hotDb, midiPitch) -> np.ndarray \| None` | - |
| `_queryTargetMagnitude` | internal | `L157` | `9` | `(hotDb, midiPitch, t0, t1) -> tuple[float \| None, float]` | - |
| `_bassSteadySnrAndBmr` | internal | `L180` | `12` | `(hotDb, midiPitch, t0, t1) -> tuple[float \| None, float \| None]` | - |
| `_scoreChannelA1` | internal | `L200` | `4` | `(marginS0, eigenDeltaDb, cohS4, medSnrDb, atkJumpDb, isBowed) -> float` | - |
| `_scoreChannelA2` | internal | `L214` | `3` | `(marginS0, bmrDb, cohS4, medSnrDb, eigenDeltaDb, isBowed) -> float` | - |
| `_isVacuumVeto` | internal | `L226` | `9` | `(marginS0, eigOpt, cohS4, medSnrDb, isBowed, bmrDb) -> bool` | - |
| `_passesA1` | internal | `L238` | `14` | `(marginS0, eigOpt, cohS4, medSnrDb, atkJumpDb, isBowed) -> bool` | - |
| `_passesA2` | internal | `L252` | `15` | `(midiPitch, effBw, bmrDb, eigOpt, marginS0, *, targetMag, zeroMagFloor, cohS4, medSnrDb, tun...` | - |
| `_fmtS0` | internal | `L271` | `2` | `(marginS0) -> str` | - |
| `_classifyOracleChannel` | internal | `L275` | `12` | `(p, effBw, locRmsDb, relRmsDb, marginS0, eigOpt, eigenDeltaDb, cohS4, medSnrDb, atkJumpDb, b...` | - |
| `_resolveRmsWithConservativeFallback` | internal | `L297` | `12` | `(hotDb, t0, t1, marginS0, eigOpt) -> tuple[float, float]` | - |
| `queryAcousticGrayZone` | **public** | `L312` | `13` | `(midiPitch, tSec, durSec, hotDb, stateTensor, codecBandwidthHz) -> AcousticGrayZoneResult` | H-08 Calibrated Acoustic Gray-Zone Oracle: Channel A1 OR A2 gated by V1 hard silence veto. |

### `engine/coupled/CoupledGraphRunner.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L53` | `logging.getLogger(__name__)` |
| `PURE_GLOBAL_FEATURES` | `L67` | `('A1', 'A2', 'A5', 'A6', 'A11', 'A12', 'A13', 'A15', 'A17', 'A21', 'A22', 'A23', 'A24', 'A25', 'A31')` |
| `PURE_PER_LINE_FEATURES` | `L71` | `('A3', 'A7', 'A8', 'A10', 'A14', 'A18', 'A19', 'A27', 'A29')` |
| `HYBRID_FEATURES` | `L74` | `('A4', 'A9', 'A16', 'A20', 'A26', 'A28', 'A30', 'A32')` |
| `TWELVE_WAVE_SPECS` | `L103` | `(WaveSpec(1, 'ingress_acoustics', ('A1', 'A2', 'A21', 'A22', 'A23'), (), ('audioMeta', 'hotSpectralDb', 'structurePre', 'routingPlan'), ('R15',)), WaveSpec(2, 'frontend_decode_and_cache', ('A3', 'A4', 'A8', 'A14', 'A1...` |

#### Classes & Complete Data Contracts

##### `WaveSpec` (`L80`) — Static SSA contract for one wave of the 12-Wave Hazard-Free Coupled DAG.

| Field | Type | Default |
|---|---|---|
| `waveId` | `int` | `-` |
| `name` | `str` | `-` |
| `features` | `tuple[str, ...]` | `-` |
| `readsSlots` | `tuple[str, ...]` | `-` |
| `writesSlots` | `tuple[str, ...]` | `-` |
| `channels` | `tuple[str, ...]` | `()` |

##### `DagAuditSummary` (`L92`)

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
| `_managedStore` | internal | `L57` | `2` | `(store) -> Iterator[_TStore]` | Close SQLite-backed stores deterministically on exit (prevents Windows file locks). |
| `_validateFeaturePartition` | internal | `L119` | `10` | `(specs) -> tuple[int, int, int]` | - |
| `validateTwelveWaveDag` | **public** | `L130` | `12` | `(specs) -> DagAuditSummary` | Statically verify the 12-Wave DAG for exact 15/9/8 partition and 0 RAW/WAR/WAW hazards. |
| `_buildBarBoundsForBus` | internal | `L156` | `2` | `(structure, durationSec) -> list[tuple[int, float, float]]` | Derive measure `(measureNumber, startSec, endSec)` spans via `BarGridSSOT.buildCanonicalBarWindows`. |
| `_commitSlotIfUnwritten` | internal | `L170` | `2` | `(stateTensor, slot, writer, value) -> None` | - |
| `_capturePipelineBusBaseline` | internal | `L175` | `12` | `(stateTensor, graph, structure, hotDb, preset, store, hallProf, cfg, codecProfile) -> None` | Wave 3 `R1` Pass-1 DualClockBus baseline: snapshots frozen `(alpha0, beta0, gamma0, eq0, diag_0)`. |
| `_runWave4And5` | internal | `L226` | `12` | `(stateTensor, graph, fe, structure, hotDb, audio, sr, preset, store, hallProf, routingPlan,...` | - |
| `_runWave7HybridRopetree` | internal | `L279` | `5` | `(stateTensor, graph, isNeuralMode, audio, sr, preset, store, prior, hallProf, cfg, effective...` | - |
| `_resolveCodecBandwidthHz` | internal | `L305` | `2` | `(sr, codecProfile) -> float` | - |
| `_syncCodecConfig` | internal | `L313` | `1` | `(cfg, codecProfile) -> EngineConfig` | - |
| `_buildMotifGraphWithBarBounds` | internal | `L322` | `11` | `(graph, barBounds, nBars, beatsPerBar) -> Any` | - |
| `_refreshPostRefinementArtifacts` | internal | `L345` | `7` | `(graph, preset, stateTensor, residualBars) -> tuple[CandidateNoteGraph, Any]` | Recompute formMarkers, octaveShifts, notesPerInstrument, barFeats16/ssm, and SSOT motifGraph after Wave 7/8. |
| `runCoupled12WaveGraph` | **public** | `L376` | `11` | `(inputAudio, outDir, cfg, seedMidi, exportMscz, autoCalibrate, title, runId) -> RecoveryResult` | Execute the 12-Wave Hazard-Free Coupled DAG over a run-local `StateTensor Z`. |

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
| `_restVetoReason` | internal | `L220` | `11` | `(prop, ac, bpb, phraseFinalBars, activeBeats) -> str \| None` | Enforce Dual-Evidence Law (zScore > 0), V2 phrase-final drop (NaN-safe), and V3 active-beat window. |
| `acousticUncertaintyBell` | **public** | `L240` | `7` | `(ac) -> float` | - |
| `computeBoundedDnaBias` | **public** | `L253` | `3` | `(ac, barAlpha, rawDnaLogOdds) -> float` | - |
| `_computeCandidatePhi` | internal | `L260` | `9` | `(proposals, acResults, vetoes, nAnchors, dnaAlphaBar, dnaBarAlphas, dnaPitchLogPriors) -> np...` | - |
| `_bestInstVertGroup` | internal | `L280` | `9` | `(proposals, gIdxs, phi) -> list[int]` | - |
| `_selectVerticalFactorMembers` | internal | `L297` | `5` | `(proposals, idxs, phi) -> list[int]` | - |
| `_buildCandidateFactorGraph` | internal | `L307` | `12` | `(proposals, acResults, vetoes, cleanedAnchorBars, dnaAlphaBar, dnaBarAlphas, dnaPitchLogPrio...` | Build peer-only cavity-excluded factor graph without motif double-counting or vetoed-node dilution. |
| `_isUnanimousTupletBar` | internal | `L340` | `6` | `(ds) -> bool` | - |
| `_computeUnanimousSets` | internal | `L348` | `5` | `(ranked) -> tuple[set[tuple[str, int]], set[int]]` | - |
| `_applyFatigueCaps` | internal | `L356` | `11` | `(accepted, nBlack, nBars, isTutti) -> list[RedNoteDecision]` | - |
| `_buildLedgerDict` | internal | `L381` | `3` | `(status, cleanedAnchors, rawCount, postBp, chosen, bpIters, maxContraction, vetoCounts) -> d...` | - |
| `_collectAcceptedDecisions` | internal | `L403` | `8` | `(proposals, acResults, vetoes, finalQ, bpDelta) -> list[RedNoteDecision]` | - |
| `_resolveInputs` | internal | `L424` | `6` | `(graphCleaned, arb, hotDb, stateTensor, proposalsOverride) -> tuple[HotSpectralDB \| None, l...` | - |
| `_evaluateAllCandidates` | internal | `L437` | `5` | `(graphCleaned, proposals, bpb, effHotDb, stateTensor, codecBandwidthHz) -> tuple[list[Acoust...` | - |
| `_resolveTotalBars` | internal | `L448` | `2` | `(graph, totalMeasures) -> int` | - |
| `_earlyOutput` | internal | `L458` | `1` | `(status, tripped, cleanedAnchors, rawCount, vetoCounts) -> BeliefReinforcementOutput` | - |
| `_shouldTripPostOracleBreaker` | internal | `L464` | `6` | `(nBlack, proposals, vetoes, cbLimit) -> bool` | - |
| `runDampedBeliefReinforcement` | **public** | `L469` | `15` | `(graphCleaned, arb, *, hotDb, stateTensor, totalMeasures, isTutti, codecBandwidthHz, proposa...` | Run WP-E2 Dual-Evidence KM-damped CSR SpMM BP (zero `.smmdna` mutation, deterministic ledger). |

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
| `_MIN_NOTE_DUR_SEC` | `L15` | `0.02` |
| `_MAX_ONSET_SHIFT_SEC` | `L16` | `0.011` |
| `_POSTERIOR_MATCH_TOL_SEC` | `L17` | `0.055` |
| `_VEL_MIN_DEFAULT` | `L18` | `28` |
| `_VEL_MAX_DEFAULT` | `L19` | `122` |

#### Classes & Complete Data Contracts

##### `T5FusionReport` (`L23`) — Telemetry and SSA payload from single canonical `T5` posterior fusion (`A9+A3`, `A7`, `A9+A20`).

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
| `indexPosteriorsByPitch` | **public** | `L36` | `5` | `(posteriors) -> dict[int, tuple[list[float], list[NotePosteriorRecord]]]` | - |
| `matchPosteriorRecord` | **public** | `L50` | `6` | `(midiPitch, onsetSec, indexed) -> NotePosteriorRecord \| None` | - |
| `_indexPosteriorsWithIds` | internal | `L70` | `6` | `(posteriors) -> dict[int, tuple[list[float], list[tuple[int, NotePosteriorRecord]]]]` | - |
| `_matchPosteriorUnique` | internal | `L84` | `7` | `(midiPitch, onsetSec, indexed, usedIds) -> tuple[int \| None, NotePosteriorRecord \| None]` | 1-to-1 nearest posterior match within tolerance, preventing multi-note aliasing. |
| `_parabolicPeakOffset` | internal | `L110` | `4` | `(fluxRow, mPk, lo, hi, pkVal) -> float` | - |
| `_estimateSubFrameRiseSec` | internal | `L120` | `12` | `(fluxRow, microSec, tOn) -> tuple[float \| None, float]` | Locate sub-frame attack peak for symmetric `center=True` STFT flux with attack-excluded context median. |
| `_posteriorUncertainty` | internal | `L153` | `4` | `(posterior) -> float` | - |
| `refineOnsetA9A3` | **public** | `L163` | `14` | `(midiPitch, onsetSec, offsetSec, posterior, hotDb, archetype) -> float` | Entropy-gated `A9 + A3` sub-frame onset refinement: |
| `_mergeSustainSpans` | internal | `L199` | `8` | `(sustainSpans) -> list[tuple[float, float]]` | Sort and coalesce overlapping/touching finite `CC64` sustain spans. |
| `_findActiveSustainEnd` | internal | `L216` | `8` | `(onsetSec, offsetSec, sustainSpans) -> float \| None` | - |
| `_estimateAcousticDecayStopSec` | internal | `L228` | `12` | `(magRow, microSec, onsetSec, startCheckSec, maxEndSec, decayRatioFloor, globalNoiseFloor) ->...` | Track when `pitchMagH1` decays below `decayRatioFloor * attackPeak` under active sustain. |
| `_isHallTrimEligible` | internal | `L265` | `11` | `(nMicro, microSec, onsetSec, notatedOff, hallRt60Sec) -> bool` | - |
| `_trimUnpedaledHallTail` | internal | `L281` | `9` | `(magRow, snrRow, microSec, onsetSec, notatedOff, hallRt60Sec, midiPitch, globalNoiseFloor) -...` | Trim verified dead diffuse hall overhang on unpedaled notes (`hallRt60Sec >= 0.8s`), protecting sustained treble. |
| `_capNotatedByNextOnset` | internal | `L317` | `5` | `(onsetSec, notatedOff, nextSamePitchOnset) -> float` | - |
| `computeDualOffsetsA7` | **public** | `L326` | `14` | `(midiPitch, onsetSec, offsetSec, sustainSpans, nextSamePitchOnset, hotDb, hallRt60Sec) -> tu...` | Compute `A7` dual `(notatedOffsetSec, acousticOffsetSec, hallTrimmed)` without corrupting pedal notation: |
| `fuseVelocityA9A20` | **public** | `L379` | `7` | `(rawVelocity, acousticTarget, phiDelta, voicingDelta, posterior, velMin, velMax) -> int` | Single canonical `T5` entropy-gated Bayesian `A9 + A20` velocity fusion (`[28..122]` default). |
| `_buildNextOnsetLookup` | internal | `L409` | `3` | `(notes) -> dict[tuple[str, int], list[float]]` | Build per-`(instrumentId, midiPitch)` sorted onset lookup so instruments never cross-truncate. |
| `_buildPostShiftOnsetLookup` | internal | `L419` | `3` | `(entries) -> dict[tuple[str, int], list[float]]` | - |
| `_fuseNoteOffsetsT5` | internal | `L430` | `4` | `(note, rec, newOn, sustainSpans, nextSamePitchOnset, hotDb, hallRt60Sec, s0Temp, s0Bias) ->...` | - |
| `_runOnsetRefinementPass` | internal | `L459` | `2` | `(notes, origPosteriors, hotDb, archetype) -> list[tuple[NoteEvent, int \| None, NotePosterio...` | - |
| `_runDualOffsetPass` | internal | `L472` | `6` | `(entries, sustainSpans, hotDb, hallRt60Sec, s0Temp, s0Bias) -> tuple[list[tuple[NoteEvent, f...` | - |
| `applyT5OnsetAndDualOffsetFusion` | **public** | `L500` | `14` | `(graph, hotDb, stateTensor, hallRt60Sec) -> tuple[CandidateNoteGraph, T5FusionReport]` | Execute `T5` sub-frame onset refinement (`A9+A3`) and `A7` dual offsets with calibrated `s0Nat`. |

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

##### `T5FusionSummary` (`L73`)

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

##### `FrozenBarNuisance` (`L128`)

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
| `__post_init__` | **public** | `L141` | `8` | `() -> None` | - |

##### `BeatClockLedger` (`L161`)

| Field | Type | Default |
|---|---|---|
| `barBounds` | `list[tuple[int, float, float]]` | `field(default_factory=list)` |
| `beatTimesSec` | `list[float]` | `field(default_factory=list)` |
| `downbeatBeatIndices` | `list[int]` | `field(default_factory=list)` |
| `totalMeasuresA` | `int \| None` | `None` |

##### `MotifLedger` (`L169`)

| Field | Type | Default |
|---|---|---|
| `barFeats16` | `np.ndarray \| None` | `None` |
| `ssm` | `np.ndarray \| None` | `None` |
| `motifGraph` | `Any \| None` | `None` |

##### `StateTensor` (`L206`) — Lean run-local channel carrier (`StateTensor Z`) with auto-cleaned `np.memmap` scratch.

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
| `slots` | `dict[str, Any]` | `field(default_factory=dict)` |
| `_transkunTimeScaleExplicit` | `bool` | `field(default=False, repr=False)` |
| `_writtenSlots` | `dict[str, str]` | `field(default_factory=dict, repr=False)` |
| `_readSlots` | `dict[str, set[str]]` | `field(default_factory=dict, repr=False)` |
| `_memmaps` | `dict[str, np.memmap]` | `field(default_factory=dict, repr=False)` |
| `_memmapOriginals` | `dict[str, str]` | `field(default_factory=dict, repr=False)` |
| `_tmpHandle` | `tempfile.TemporaryDirectory[str] \| None` | `field(default=None, repr=False)` |
| `_closed` | `bool` | `field(default=False, repr=False)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__setattr__` | **public** | `L242` | `10` | `(name, value) -> None` | - |
| `_validateFloatFields` | internal | `L265` | `3` | `() -> None` | - |
| `__post_init__` | **public** | `L276` | `11` | `() -> None` | - |
| `_ensureOpen` | internal | `L296` | `2` | `() -> None` | - |
| `openRun` | **public** | `L302` | `4` | `(runId, sampleRate, durationSec, leadInSec, tuningCents, codecBandwidthHz, primaryArche...` | Open run-local StateTensor backed by an auto-cleaned portable memmap directory. |
| `commitSlot` | **public** | `L339` | `5` | `(slot, writer, value) -> None` | Enforce single-writer SSA ownership on canonical StateTensor slots (fail-loud on WAW). |
| `readSlot` | **public** | `L354` | `3` | `(slot, reader) -> Any` | Enforce RAW ownership guard when reading a canonical StateTensor slot. |
| `allocateMemmap` | **public** | `L364` | `10` | `(name, shape, dtype) -> np.memmap` | - |
| `storeTranskunPreUp` | **public** | `L387` | `11` | `(segIdx, hPreUp, nFrames, beginTimeSec, forcedStartPos) -> TranskunSegmentCacheEntry` | Store `hTarget_pre_up` strictly in `float32` (`[1, nSym, D, T_down]`, ~8.11 MB/seg). |
| `loadTranskunPreUp` | **public** | `L411` | `1` | `(segIdx) -> np.ndarray` | - |
| `storeYourmt3EncRaw` | **public** | `L415` | `8` | `(segIdx, encRaw) -> str` | Store pre-`pre_decoder` YourMT3+ active latent pairs strictly in `float16` (finite & range-checked). |
| `loadYourmt3EncRaw` | **public** | `L438` | `1` | `(segIdx) -> np.ndarray` | - |
| `close` | **public** | `L442` | `6` | `() -> None` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_coerceT5FusionSummary` | internal | `L86` | `8` | `(value) -> T5FusionSummary` | - |
| `normalizeCalibratedS0` | **public** | `L105` | `6` | `(rawS0, stateTensor, *, s0Temperature, s0Bias) -> float` | - |
| `_freezeFiniteArray` | internal | `L119` | `2` | `(arr, name) -> np.ndarray` | - |
| `_resolveScratchBase` | internal | `L175` | `4` | `(scratchRoot) -> Path` | - |
| `_closeMemmapHandle` | internal | `L197` | `3` | `(mm, *, flush) -> None` | - |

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
| `_accompanimentMatches` | internal | `L47` | `4` | `(accM, accPeer, deltaP) -> bool` | - |
| `_backtrackSlotMapping` | internal | `L56` | `7` | `(choice, lSrc, lDst, candIdx) -> tuple[list[tuple[int, int]], int] \| None` | - |
| `_dpNearestTimeMapping` | internal | `L74` | `8` | `(srcRel, dstRel, candIdx, maxTol) -> tuple[list[tuple[int, int]], int] \| None` | - |
| `_buildSlotMapping` | internal | `L94` | `13` | `(lSrc, lDst, candIdx, srcRelTimes, dstRelTimes) -> tuple[list[tuple[int, int]], int] \| None` | - |
| `_slotRelTimes` | internal | `L110` | `3` | `(slots, notes, barSpan) -> list[float] \| None` | - |
| `_alignPeerSlots` | internal | `L117` | `11` | `(srcSlots, dstSlots, candIdx, notes, srcBarSpan, dstBarSpan) -> tuple[int, int] \| None` | - |
| `_candidatePeersFromMotifGraph` | internal | `L139` | `11` | `(motifGraph, measureNum) -> list[int]` | - |
| `_collectPeerVotes` | internal | `L162` | `11` | `(mNum, slotIdx, handId, pA, pB, peerBars, handSlotsByBar, accByBarHand, notes, boundsByBar)...` | - |
| `_queryFrameS0AtPitch` | internal | `L191` | `11` | `(stateTensor, midiPitch, onsetSec) -> float \| None` | - |
| `_passesHotDbGuard` | internal | `L206` | `13` | `(nDrop, nKeep, hotDb) -> bool` | - |
| `_isStronglyConfirmedDropNote` | internal | `L223` | `5` | `(nDrop, nKeep) -> bool` | - |
| `_passesAcousticDeleteGuard` | internal | `L229` | `11` | `(nDrop, nKeep, stateTensor, hotDb) -> bool` | Veto deletion of acoustically prominent/confirmed notes (Dual-Evidence protection). |
| `_idiomAllowsSplitKeyDelete` | internal | `L243` | `3` | `(priors) -> bool` | - |
| `_computeSplitKeyLogOdds` | internal | `L247` | `2` | `(witnessCount, absDp, dtOn, dtOff, priors) -> float` | - |
| `_passesSplitKeyPairTiming` | internal | `L255` | `5` | `(absDp, dtOn, dtOff, localIoi) -> bool` | - |
| `_evaluateCandidateSlot` | internal | `L261` | `10` | `(mNum, slotIdx, handId, pairIdxs, monoFrac, localIoi, handSlotsByBar, accByBarHand, peerBars...` | - |
| `_scanCandidateEdits` | internal | `L298` | `13` | `(barIndex, mGraph, notes, priors, pieceRate, boundsByBar, stateTensor, hotDb) -> list[tuple[...` | - |
| `arbitrateUrtextGraph` | **public** | `L328` | `12` | `(graph, routingPlan, songDna, motifGraph, styleOverride, *, stateTensor, hotDb) -> UrtextArb...` | Run Stage-1A 6-Gate Hard Abstention Urtext Arbitrator (strictly dispatched on `primaryArchetype`). |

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
| `_quantizeDirtySpanSlots` | internal | `L275` | `12` | `(graphB, spanNotes, lo, hi, editedMeasures, beatsPerMeasure, measureDivs, cfg, maxTotalDivs)...` | Quantize a dirty bar halo using BarGridSSOT extrapolated quarter beats (never drops when bEnd-bStart < 2). |
| `_clampAndSortLockedSlots` | internal | `L304` | `5` | `(merged, maxTotalDivs) -> list[QuantizedSlot]` | - |
| `_slotMatchesDirtyTarget` | internal | `L313` | `3` | `(sl, editedInsts, editedStreams, bothHandsEdited) -> bool` | - |
| `_requantizeEditedBarsLocked` | internal | `L319` | `11` | `(graphB, trackAPostRms, haloBySpan, editedMeasures, editedInsts, beatsPerMeasure, measureDiv...` | - |
| `_resolveAlignedPostRms` | internal | `L340` | `7` | `(preNotes, postNotes) -> tuple[list[NoteEvent] \| None, dict[tuple[str, int, int, float], No...` | - |
| `_applyPostRmsCalibration` | internal | `L346` | `6` | `(nt, idx, alignedNotes, calLookup) -> NoteEvent` | - |
| `_partitionArbitratedNotes` | internal | `L353` | `6` | `(trackAPreQuant, trackAPostRms, arb) -> tuple[list[NoteEvent], set[tuple[str, int, float]],...` | - |
| `_applyWpE2RedNoteOverlay` | internal | `L375` | `4` | `(trackAPostRms, graphB, arb, cfg, routingPlan, totalMeasuresA, stateTensor) -> tuple[Candida...` | - |
| `_syncPostOverlayAttributes` | internal | `L397` | `10` | `(graphB, trackAPostRms, preset, windows, editedMeasures, redPayload) -> CandidateNoteGraph` | - |
| `_extractHotSpectralDb` | internal | `L413` | `2` | `(stateTensor) -> Any` | - |
| `buildUrtextTrackB` | **public** | `L418` | `11` | `(trackAPreQuant, trackAPostRms, preset, cfg, routingPlan, stem, store, prior, hallProf, song...` | Build Track B (`Urtext`) via unidirectional post-freeze fork + Minimal Phase-3 Tail + WP-E2 Stage 3.3b. |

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
