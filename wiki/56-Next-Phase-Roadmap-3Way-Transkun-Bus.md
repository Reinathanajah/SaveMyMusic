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
- **Owned Tree Nodes**: `14` module(s) (`AcousticGrayZoneOracle.py, CoupledGraphRunner.py, DampedBeliefReinforcement.py, GapMotifWitness.py, PosteriorAttributeFuser.py, RedNoteSlotOverlay.py, ScoreMotifGraph.py, StateTensor.py, TranskunCacheBridge.py, UrtextArbitrator.py, UrtextTrackBuilder.py, YourMT3CacheBridge.py, YourMT3LogitController.py, __init__.py`)
- **Graphify Community Membership**: `Community 6`, `Community 18`, `Community 24`, `Community 31`, `Community 34`, `Community 37`, `Community 39`, `Community 47`, `Community 51`, `Community 54`, `Community 73`, `Community 74`, `Community 92`, `Community 110`
- **Live AST Footprint**: `236` Graphify symbol nodes, `2153` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (14)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (10)"]
    UP_engine_conductor_PopulisConsensus_py["PopulisConsensus.py (7)"]
    UP_engine_spectral_NeuralOrchestra_py["NeuralOrchestra.py (7)"]
    UP_engine_Pipeline_py["Pipeline.py (6)"]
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
    OW_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py"]
    OW_engine_coupled_YourMT3CacheBridge_py["YourMT3CacheBridge.py"]
    OW_engine_coupled_YourMT3LogitController_py["YourMT3LogitController.py"]
    OW_engine_coupled___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (118)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (24)"]
    DN_engine_neural_yourmt3_YourMT3Runner_py["YourMT3Runner.py (13)"]
    DN_engine_Config_py["Config.py (10)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (10)"]
    DN_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py (10)"]
  end
  OW_engine_coupled_DampedBeliefReinforcement_py --> OW_engine_coupled_AcousticGrayZoneOracle_py
  OW_engine_coupled_AcousticGrayZoneOracle_py --> DN_engine_spectral_HotSpectralDB_py
  UP_engine_Pipeline_py --> OW_engine_coupled_CoupledGraphRunner_py
  OW_engine_coupled_CoupledGraphRunner_py --> DN_engine_Schema_py
  OW_engine_coupled_CoupledGraphRunner_py --> DN_engine_Config_py
  OW_engine_coupled_CoupledGraphRunner_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_coupled_CoupledGraphRunner_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_coupled_CoupledGraphRunner_py --> DN_engine_conductor_RhythmQuantizer_py
  OW_engine_coupled_RedNoteSlotOverlay_py --> OW_engine_coupled_DampedBeliefReinforcement_py
  OW_engine_coupled_UrtextTrackBuilder_py --> OW_engine_coupled_DampedBeliefReinforcement_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> DN_engine_Schema_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> OW_engine_coupled_GapMotifWitness_py
  OW_engine_coupled_GapMotifWitness_py --> DN_engine_Schema_py
  OW_engine_coupled___init___py --> OW_engine_coupled_PosteriorAttributeFuser_py
  UP_engine_conductor_GlobalController_py --> OW_engine_coupled_PosteriorAttributeFuser_py
  OW_engine_coupled_PosteriorAttributeFuser_py --> DN_engine_Schema_py
  OW_engine_coupled_PosteriorAttributeFuser_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_coupled_UrtextTrackBuilder_py --> OW_engine_coupled_RedNoteSlotOverlay_py
  OW_engine_coupled_RedNoteSlotOverlay_py --> DN_engine_Schema_py
  OW_engine_coupled_RedNoteSlotOverlay_py --> DN_engine_conductor_RhythmQuantizer_py
  OW_engine_coupled_UrtextArbitrator_py --> OW_engine_coupled_ScoreMotifGraph_py
  UP_engine_conductor_PopulisConsensus_py --> OW_engine_coupled_ScoreMotifGraph_py
  OW_engine_coupled___init___py --> OW_engine_coupled_ScoreMotifGraph_py
  UP_engine_conductor_GlobalController_py --> OW_engine_coupled_ScoreMotifGraph_py
  OW_engine_coupled_UrtextTrackBuilder_py --> OW_engine_coupled_ScoreMotifGraph_py
  UP_engine_PipelineRMSExport_py --> OW_engine_coupled_ScoreMotifGraph_py
  OW_engine_coupled_ScoreMotifGraph_py --> DN_engine_Schema_py
  OW_engine_coupled_CoupledGraphRunner_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_PosteriorAttributeFuser_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_YourMT3CacheBridge_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_TranskunCacheBridge_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled___init___py --> OW_engine_coupled_StateTensor_py
  UP_engine_structure_FormAnalyzer_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_AcousticGrayZoneOracle_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> OW_engine_coupled_StateTensor_py
  UP_engine_conductor_GlobalController_py --> OW_engine_coupled_StateTensor_py
  UP_engine_spectral_NeuralOrchestra_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled___init___py --> OW_engine_coupled_TranskunCacheBridge_py
  OW_engine_coupled_UrtextTrackBuilder_py --> OW_engine_coupled_UrtextArbitrator_py
  OW_engine_coupled___init___py --> OW_engine_coupled_UrtextArbitrator_py
  OW_engine_coupled_DampedBeliefReinforcement_py --> OW_engine_coupled_UrtextArbitrator_py
  OW_engine_coupled_GapMotifWitness_py --> OW_engine_coupled_UrtextArbitrator_py
  OW_engine_coupled_UrtextArbitrator_py --> DN_engine_Schema_py
  UP_engine_PipelineRMSExport_py --> OW_engine_coupled_UrtextTrackBuilder_py
  UP_engine_Pipeline_py --> OW_engine_coupled_UrtextTrackBuilder_py
  OW_engine_coupled_UrtextTrackBuilder_py --> DN_engine_Schema_py
  OW_engine_coupled_UrtextTrackBuilder_py --> DN_engine_conductor_RhythmQuantizer_py
  OW_engine_coupled_UrtextTrackBuilder_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_coupled_UrtextTrackBuilder_py --> DN_engine_Config_py
  OW_engine_coupled___init___py --> OW_engine_coupled_YourMT3CacheBridge_py
  UP_engine_spectral_NeuralOrchestra_py --> OW_engine_coupled_YourMT3CacheBridge_py
  OW_engine_coupled_YourMT3CacheBridge_py --> DN_engine_neural_yourmt3_YourMT3Runner_py
  OW_engine_coupled_YourMT3CacheBridge_py --> DN_engine_Schema_py
  OW_engine_coupled_YourMT3CacheBridge_py --> OW_engine_coupled_YourMT3LogitController_py
  OW_engine_coupled___init___py --> OW_engine_coupled_YourMT3LogitController_py
  OW_engine_coupled_YourMT3LogitController_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/GlobalController.py` | `14` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/PipelineRMSExport.py` | `10` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/conductor/PopulisConsensus.py` | `7` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/spectral/NeuralOrchestra.py` | `7` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/Pipeline.py` | `6` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/structure/FormAnalyzer.py` | `6` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/PipelineFrontend.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/spectral/NeuralPiano.py` | `5` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `118` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/spectral/HotSpectralDB.py` | `24` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/neural/yourmt3/YourMT3Runner.py` | `13` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/Config.py` | `10` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `10` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/conductor/RhythmQuantizer.py` | `10` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/neural/transkun/Data.py` | `10` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/PipelineFrontend.py` | `9` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `9` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/structure/BeatTracker.py` | `9` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/conductor/GlobalController.py` | `8` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/ropetree/OrchestrationPrior.py` | `7` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py` | `6` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/synthesis/ArticulationFSM.py` | `6` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/PipelineRefinement.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/export/ScoreXMLAssembler.py` | `5` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/ingress/HallReverb.py` | `5` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/structure/FormAnalyzer.py` | `5` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/conductor/RoutingPolicy.py` | `4` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/dna/DNASolver.py` | `4` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/conductor/ConductorPass.py` | `3` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/PopulisConsensus.py` | `3` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/ingress/FFmpegLoader.py` | `3` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/neural/transkun/Util.py` | `3` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/yourmt3/model/ff_layer.py` | `3` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/ropetree/HybridRefiner.py` | `3` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/spectral/DualBandInterpolator.py` | `3` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/MIDISeed.py` | `3` | [23-MIDI-Seed-Fusion](23-MIDI-Seed-Fusion.md) |
| `engine/spectral/PianoHandSplitter.py` | `3` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/structure/__init__.py` | `3` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `3` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/conductor/GridViterbiDP.py` | `1` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/neural/yourmt3/config/vocabulary.py` | `1` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/spectral/EigenNewton.py` | `1` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/synthesis/DualClockBus.py` | `1` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `34` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `18` |
| `tests/test_s08_t5_stitching_r8.py` | `17` |
| `tests/test_s09_urtext_dual_output.py` | `17` |
| `tests/test_s05_yourmt3_wpn4.py` | `16` |
| `tests/test_s04_statetensor_transkun_rob.py` | `13` |
| `tests/test_s07_taxonomy_motif_graph_populis.py` | `12` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `11` |
| `tests/test_s12_coupled_graph_runner.py` | `10` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_transition_step5_dual_winter_wind_full.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/coupled/AcousticGrayZoneOracle.py` | `engine.coupled.AcousticGrayZoneOracle` | `165` | `9` | `C92` | `78` | `8` | `1` | `1` / `8` |
| `engine/coupled/CoupledGraphRunner.py` | `engine.coupled.CoupledGraphRunner` | `408` | `10` | `C31` | `184` | `4` | `2` | `2` / `6` |
| `engine/coupled/DampedBeliefReinforcement.py` | `engine.coupled.DampedBeliefReinforcement` | `240` | `10` | `C73` | `165` | `2` | `2` | `3` / `12` |
| `engine/coupled/GapMotifWitness.py` | `engine.coupled.GapMotifWitness` | `299` | `13` | `C18` | `194` | `0` | `3` | `1` / `19` |
| `engine/coupled/PosteriorAttributeFuser.py` | `engine.coupled.PosteriorAttributeFuser` | `395` | `13` | `C54` | `128` | `3` | `1` | `6` / `6` |
| `engine/coupled/RedNoteSlotOverlay.py` | `engine.coupled.RedNoteSlotOverlay` | `220` | `9` | `C51` | `105` | `3` | `2` | `2` / `10` |
| `engine/coupled/ScoreMotifGraph.py` | `engine.coupled.ScoreMotifGraph` | `474` | `8` | `C34` | `193` | `6` | `1` | `4` / `13` |
| `engine/coupled/StateTensor.py` | `engine.coupled.StateTensor` | `232` | `6` | `C31` | `182` | `2` | `6` | `0` / `2` |
| `engine/coupled/TranskunCacheBridge.py` | `engine.coupled.TranskunCacheBridge` | `499` | `13` | `C74` | `152` | `0` | `1` | `4` / `8` |
| `engine/coupled/UrtextArbitrator.py` | `engine.coupled.UrtextArbitrator` | `368` | `12` | `C37` | `195` | `2` | `3` | `4` / `12` |
| `engine/coupled/UrtextTrackBuilder.py` | `engine.coupled.UrtextTrackBuilder` | `428` | `12` | `C24` | `229` | `0` | `1` | `4` / `15` |
| `engine/coupled/YourMT3CacheBridge.py` | `engine.coupled.YourMT3CacheBridge` | `426` | `14` | `C47` | `156` | `2` | `1` | `6` / `6` |
| `engine/coupled/YourMT3LogitController.py` | `engine.coupled.YourMT3LogitController` | `338` | `13` | `C39` | `144` | `4` | `4` | `2` / `8` |
| `engine/coupled/__init__.py` | `engine.coupled` | `64` | `0` | `C54` | `48` | `0` | `0` | `0` / `0` |

### `engine/coupled/AcousticGrayZoneOracle.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `V1_SILENCE_REL_DB` | `L15` | `-18.0` |
| `V1_SILENCE_ABS_DB` | `L16` | `-55.0` |
| `A1_MARGIN_S0_FLOOR` | `L17` | `-3.5` |
| `A2_BMR_MIN_DB` | `L18` | `10.0` |
| `A2_EIGEN_DEFICIT_FLOOR_DB` | `L19` | `-2.5` |
| `A2_MARGIN_S0_HARD_FLOOR` | `L20` | `-14.0` |
| `VACUUM_S0_FLOOR` | `L21` | `-13.5` |
| `VACUUM_EIGEN_DB` | `L22` | `-12.0` |

#### Classes & Complete Data Contracts

##### `AcousticGrayZoneResult` (`L26`) — Calibrated Channel A1 OR A2 acoustic verdict + V1 hard silence veto for WP-E2 red-note imputation.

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
| `_queryTranskunMarginS0` | internal | `L45` | `6` | `(stateTensor, midiPitch, tSec, durSec) -> float \| None` | - |
| `_queryEigenDeltaDb` | internal | `L59` | `7` | `(stateTensor, midiPitch, tSec, durSec) -> float \| None` | - |
| `_scoreChannelA1` | internal | `L74` | `2` | `(marginS0, eigenDeltaDb, cohS4, medSnrDb, atkJumpDb) -> float` | - |
| `_scoreChannelA2` | internal | `L82` | `2` | `(marginS0, bmrDb, cohS4, eigenDeltaDb) -> float` | - |
| `_isVacuumVeto` | internal | `L90` | `7` | `(marginS0, eigOpt, bmrDb, cohS4, medSnrDb) -> bool` | - |
| `_passesA1` | internal | `L98` | `9` | `(marginS0, eigOpt, cohS4, medSnrDb, atkJumpDb) -> bool` | - |
| `_passesA2` | internal | `L106` | `6` | `(midiPitch, effBw, bmrDb, eigOpt, marginS0) -> bool` | - |
| `_classifyOracleChannel` | internal | `L115` | `6` | `(p, effBw, locRmsDb, relRmsDb, marginS0, eigOpt, eigenDeltaDb, cohS4, medSnrDb, atkJumpDb, b...` | - |
| `queryAcousticGrayZone` | **public** | `L133` | `6` | `(midiPitch, tSec, durSec, hotDb, stateTensor, codecBandwidthHz) -> AcousticGrayZoneResult` | H-08 Calibrated Acoustic Gray-Zone Oracle: Channel A1 OR A2 gated by V1 hard silence veto. |

### `engine/coupled/CoupledGraphRunner.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `PURE_GLOBAL_FEATURES` | `L45` | `('A1', 'A2', 'A5', 'A6', 'A11', 'A12', 'A13', 'A15', 'A17', 'A21', 'A22', 'A23', 'A24', 'A25', 'A31')` |
| `PURE_PER_LINE_FEATURES` | `L49` | `('A3', 'A7', 'A8', 'A10', 'A14', 'A18', 'A19', 'A27', 'A29')` |
| `HYBRID_FEATURES` | `L52` | `('A4', 'A9', 'A16', 'A20', 'A26', 'A28', 'A30', 'A32')` |
| `TWELVE_WAVE_SPECS` | `L81` | `(WaveSpec(1, 'ingress_acoustics', ('A1', 'A2', 'A21', 'A22', 'A23'), (), ('audioMeta', 'hotSpectralDb', 'structurePre', 'routingPlan'), ('R15',)), WaveSpec(2, 'frontend_decode_and_cache', ('A3', 'A4', 'A8', 'A14', 'A1...` |

#### Classes & Complete Data Contracts

##### `WaveSpec` (`L58`) — Static SSA contract for one wave of the 12-Wave Hazard-Free Coupled DAG.

| Field | Type | Default |
|---|---|---|
| `waveId` | `int` | `-` |
| `name` | `str` | `-` |
| `features` | `tuple[str, ...]` | `-` |
| `readsSlots` | `tuple[str, ...]` | `-` |
| `writesSlots` | `tuple[str, ...]` | `-` |
| `channels` | `tuple[str, ...]` | `()` |

##### `DagAuditSummary` (`L70`)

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
| `_validateFeaturePartition` | internal | `L97` | `10` | `(specs) -> tuple[int, int, int]` | - |
| `validateTwelveWaveDag` | **public** | `L108` | `10` | `(specs) -> DagAuditSummary` | Statically verify the 12-Wave DAG for exact 15/9/8 partition and 0 RAW/WAR/WAW hazards. |
| `_buildBarBoundsForBus` | internal | `L132` | `8` | `(structure, durationSec) -> list[tuple[int, float, float]]` | Derive measure `(measureNumber, startSec, endSec)` spans from StructureMap beats. |
| `_commitSlotIfUnwritten` | internal | `L153` | `2` | `(stateTensor, slot, writer, value) -> None` | - |
| `_capturePipelineBusBaseline` | internal | `L158` | `9` | `(stateTensor, graph, structure, hotDb, preset, store, hallProf, cfg, codecProfile) -> None` | Wave 3 `R1` Pass-1 DualClockBus baseline: snapshots frozen `(alpha0, beta0, gamma0, eq0, diag_0)`. |
| `_runWave4And5` | internal | `L201` | `6` | `(stateTensor, graph, fe, structure, hotDb, audio, sr, preset, store, hallProf, routingPlan,...` | - |
| `_runWave7HybridRopetree` | internal | `L247` | `4` | `(stateTensor, graph, isNeuralMode, audio, sr, preset, store, prior, hallProf, cfg, effective...` | - |
| `runCoupled12WaveGraph` | **public** | `L273` | `9` | `(inputAudio, outDir, cfg, seedMidi, exportMscz, autoCalibrate, title, runId) -> RecoveryResult` | Execute the 12-Wave Hazard-Free Coupled DAG over a run-local `StateTensor Z`. |

### `engine/coupled/DampedBeliefReinforcement.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `BETA_BY_TYPE` | `L20` | `(BETA_TEMP, BETA_VERT, BETA_MOT)` |
| `_TUPLET_KINDS` | `L27` | `frozenset({'S1_subset4', 'S2A_alternating_pivot', 'S2B_cyclic_ostinato', 'S2C_octave_cell'})` |

#### Classes & Complete Data Contracts

##### `RedNoteDecision` (`L30`) — Verified WP-E2 advisory red-note decision passing Dual-Evidence Law + KM-damped BP + fatigue caps.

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

##### `BeliefReinforcementOutput` (`L38`) — Deterministic run-local output of `runDampedBeliefReinforcement` (ZERO `.smmdna` mutation).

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
| `_buildBpOperators` | internal | `L43` | `7` | `(nNodes, factorGroups) -> tuple` | - |
| `bpOneStepOperator` | **public** | `L63` | `2` | `(mu, phiAc, cMats, fMat, eF, eU, eT, eW, degNodeType, fDeg) -> tuple[np.ndarray, np.ndarray]` | Single double-normalized cavity-excluded BP operator T(mu) via SciPy CSR SpMM (L_T <= 0.80). |
| `runDampedFactorBp` | **public** | `L81` | `4` | `(phiAc, factorGroups, *, nIters, dampingLambda) -> tuple[np.ndarray, np.ndarray, float]` | Run K<=3 KM-damped (lambda=0.5) cavity-excluded CSR SpMM BP; returns (finalQ, bpDelta, maxStepDelta). |
| `_activeBeatsByInst` | internal | `L100` | `3` | `(graph) -> dict[str, set[int]]` | - |
| `_restVetoReason` | internal | `L108` | `7` | `(prop, ac, bpb, phraseFinalBars, activeBeats) -> str \| None` | - |
| `_computeCandidatePhi` | internal | `L118` | `4` | `(proposals, acResults, vetoes, nAnchors) -> np.ndarray` | - |
| `_buildCandidateFactorGraph` | internal | `L128` | `10` | `(proposals, acResults, vetoes, cleanedAnchorBars) -> tuple[np.ndarray, list[tuple[str, list[...` | - |
| `_isUnanimousTupletBar` | internal | `L152` | `7` | `(ds) -> bool` | - |
| `_computeUnanimousSets` | internal | `L160` | `5` | `(ranked) -> tuple[set[tuple[str, int]], set[int]]` | - |
| `_applyFatigueCaps` | internal | `L167` | `10` | `(accepted, nBlack, nBars, isTutti) -> list[RedNoteDecision]` | - |
| `_buildLedgerDict` | internal | `L185` | `2` | `(status, cleanedAnchors, rawCount, postBp, chosen, bpIters, maxStep) -> dict[str, Any]` | - |
| `_collectAcceptedDecisions` | internal | `L198` | `5` | `(proposals, acResults, vetoes, finalQ, bpDelta) -> list[RedNoteDecision]` | - |
| `_resolveInputs` | internal | `L208` | `6` | `(graphCleaned, arb, hotDb, stateTensor, proposalsOverride) -> tuple[HotSpectralDB \| None, l...` | - |
| `_evaluateAllCandidates` | internal | `L214` | `5` | `(graphCleaned, proposals, bpb, effHotDb, stateTensor, codecBandwidthHz) -> tuple[list[Acoust...` | - |
| `runDampedBeliefReinforcement` | **public** | `L220` | `9` | `(graphCleaned, arb, *, hotDb, stateTensor, totalMeasures, isTutti, codecBandwidthHz, proposa...` | Run WP-E2 Dual-Evidence KM-damped CSR SpMM BP (zero `.smmdna` mutation, deterministic ledger). |

### `engine/coupled/GapMotifWitness.py`

#### Classes & Complete Data Contracts

##### `GapWitnessProposal` (`L21`) — Gap-tolerant symbolic witness proposal (Channel S) for a missing attack or vertical chord partner.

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

##### `_BeatSlot` (`L40`)

| Field | Type | Default |
|---|---|---|
| `onsetSec` | `float` | `-` |
| `pitches` | `tuple[int, ...]` | `-` |
| `leadPitch` | `int` | `-` |

##### `_BeatRec` (`L46`)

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
| `_clusterBeatNotes` | internal | `L56` | `7` | `(beatNotes) -> list[_BeatSlot]` | - |
| `_beatAccChroma` | internal | `L69` | `6` | `(allNotes, instId, t0, t1) -> np.ndarray` | - |
| `_chromaOk` | internal | `L77` | `4` | `(cA, cB, deltaP) -> bool` | - |
| `_packOneBeatInst` | internal | `L81` | `4` | `(bAbs, bpb, instId, t0, t1, instNotes, barPool) -> _BeatRec` | - |
| `_buildBeatRecords` | internal | `L87` | `11` | `(graph) -> tuple[list[_BeatRec], dict[tuple[int, int, str], _BeatRec]]` | - |
| `_detectGapSlots` | internal | `L112` | `12` | `(rec, targetN, refIoi) -> list[tuple[int, float]]` | - |
| `_buildSubset4Index` | internal | `L129` | `7` | `(recs) -> dict[tuple, list[_BeatRec]]` | - |
| `_voteSubsetPeers` | internal | `L141` | `9` | `(rec, peers, obsPos, obsP, sub0, mSlot) -> tuple[int, set[int], int] \| None` | - |
| `_refIoiForRec` | internal | `L159` | `5` | `(r, recMap) -> float` | - |
| `_proposeSource1ForRec` | internal | `L163` | `12` | `(r, recMap, sIdx) -> list[GapWitnessProposal]` | - |
| `_evalPivot` | internal | `L179` | `9` | `(r, mSlot, estOn, barIoi, slotP, recMap) -> GapWitnessProposal \| None` | - |
| `_evalOctaveCell` | internal | `L188` | `10` | `(r, mSlot, estOn, barIoi, slotP) -> GapWitnessProposal \| None` | - |
| `_evalCyclicOstinato` | internal | `L196` | `13` | `(r, mSlot, estOn, barIoi, slotP, recMap) -> GapWitnessProposal \| None` | - |
| `_evalSource2Rec` | internal | `L212` | `11` | `(r, barIoi, recMap) -> list[GapWitnessProposal]` | - |
| `_proposeSource2Bar` | internal | `L224` | `6` | `(bRecs, recMap) -> list[GapWitnessProposal]` | - |
| `_voteVerticalSlot` | internal | `L231` | `10` | `(r, sIdx, peers) -> GapWitnessProposal \| None` | - |
| `_proposeSource3Rec` | internal | `L252` | `5` | `(r, peers) -> list[GapWitnessProposal]` | - |
| `_buildVerticalSigIndex` | internal | `L257` | `6` | `(recs) -> dict[tuple, list[_BeatRec]]` | - |
| `_proposeSource3` | internal | `L267` | `12` | `(recs, byBar) -> list[GapWitnessProposal]` | - |
| `findGapMotifWitnesses` | **public** | `L280` | `13` | `(graph, *, rhoImp, rhoOdd) -> list[GapWitnessProposal]` | H-07 Gap-Tolerant Motif Witness Engine (Sources 1, 2A/2B/2C, 3; sibling to untouched ScoreMotifGraph). |

### `engine/coupled/PosteriorAttributeFuser.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MIN_NOTE_DUR_SEC` | `L14` | `0.02` |
| `_MAX_ONSET_SHIFT_SEC` | `L15` | `0.014` |
| `_POSTERIOR_MATCH_TOL_SEC` | `L16` | `0.055` |

#### Classes & Complete Data Contracts

##### `T5FusionReport` (`L20`) — Telemetry from single canonical `T5` posterior fusion (`A9+A3`, `A7`, `A9+A20`).

| Field | Type | Default |
|---|---|---|
| `notesProcessed` | `int` | `0` |
| `onsetsRefined` | `int` | `0` |
| `meanAbsOnsetShiftMs` | `float` | `0.0` |
| `dualOffsetsSplit` | `int` | `0` |
| `hallTailsTrimmed` | `int` | `0` |
| `velocitiesFused` | `int` | `0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `indexPosteriorsByPitch` | **public** | `L31` | `5` | `(posteriors) -> dict[int, tuple[list[float], list[NotePosteriorRecord]]]` | - |
| `matchPosteriorRecord` | **public** | `L45` | `5` | `(midiPitch, onsetSec, indexed) -> NotePosteriorRecord \| None` | - |
| `_estimateSubFrameRiseSec` | internal | `L66` | `11` | `(fluxRow, microSec, tOn) -> tuple[float \| None, float]` | Locate the early-rise inflection point (35% of local peak flux) to avoid STFT peak lag. |
| `refineOnsetA9A3` | **public** | `L110` | `9` | `(midiPitch, onsetSec, offsetSec, posterior, hotDb) -> float` | Entropy-gated `A9 + A3` sub-frame onset refinement: |
| `_findActiveSustainEnd` | internal | `L150` | `6` | `(onsetSec, offsetSec, sustainSpans) -> float \| None` | Return active `CC64` sustain release time covering `[onsetSec, offsetSec]`, or None if unpedaled. |
| `_estimateAcousticDecayStopSec` | internal | `L160` | `8` | `(magRow, microSec, onsetSec, startCheckSec, maxEndSec, decayRatioFloor) -> float` | Track when `pitchMagH1` decays below `decayRatioFloor * attackPeak` under active sustain. |
| `_trimUnpedaledHallTail` | internal | `L191` | `11` | `(magRow, snrRow, microSec, onsetSec, notatedOff, hallRt60Sec) -> tuple[float, bool]` | Trim verified dead diffuse hall overhang on unpedaled notes (`hallRt60Sec >= 0.8s`). |
| `computeDualOffsetsA7` | **public** | `L220` | `7` | `(midiPitch, onsetSec, offsetSec, sustainSpans, nextSamePitchOnset, hotDb, hallRt60Sec) -> tu...` | Compute `A7` dual `(notatedOffsetSec, acousticOffsetSec, hallTrimmed)` without corrupting pedal notation: |
| `fuseVelocityA9A20` | **public** | `L263` | `3` | `(rawVelocity, acousticTarget, phiDelta, voicingDelta, posterior, velMin, velMax) -> int` | Single canonical `T5` entropy-gated Bayesian `A9 + A20` velocity fusion: |
| `_buildNextOnsetLookup` | internal | `L288` | `3` | `(notes) -> dict[int, list[float]]` | - |
| `_fuseSingleNoteT5` | internal | `L297` | `2` | `(note, rec, sustainSpans, nextSamePitchOnset, hotDb, hallRt60Sec) -> tuple[NoteEvent, NotePo...` | - |
| `applyT5OnsetAndDualOffsetFusion` | **public** | `L342` | `13` | `(graph, hotDb, stateTensor, hallRt60Sec) -> tuple[CandidateNoteGraph, T5FusionReport]` | Execute `T5` sub-frame onset refinement (`A9+A3`) and `A7` dual `acousticOffsetSec`/`notatedOffsetSec` in a single canonical pass, updati... |

### `engine/coupled/RedNoteSlotOverlay.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_STRETCHED_DURS` | `L13` | `{4: (8, 12, 16), 6: (12, 18), 8: (16,)}` |
| `_STEP_TO_GRID` | `L14` | `{4: '1/24', 8: '1/12', 3: '1/32'}` |
| `_TUPLET_SOURCES` | `L15` | `frozenset({'S1_subset4', 'S2A_alternating_pivot', 'S2B_cyclic_ostinato', 'S2C_octave_cell'})` |

#### Classes & Complete Data Contracts

##### `OverlaidRedNoteRecord` (`L19`) — Single post-quantization Stage 3.3b red-note placement record on Track B.

| Field | Type | Default |
|---|---|---|
| `decision` | `RedNoteDecision` | `-` |
| `overlayMode` | `OverlayMode` | `-` |
| `voice` | `int` | `-` |
| `startDiv` | `int` | `-` |
| `endDiv` | `int` | `-` |
| `gridName` | `GridName` | `-` |

##### `RedNoteOverlayResult` (`L25`) — Result of Dual-Mode Stage 3.3b post-quantization slot overlay on Track B.

| Field | Type | Default |
|---|---|---|
| `graphB` | `CandidateNoteGraph` | `-` |
| `records` | `list[OverlaidRedNoteRecord]` | `-` |
| `modeCounts` | `dict[str, int]` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_inferBeatGridStep` | internal | `L30` | `9` | `(beatSlots, sourceKind) -> int` | - |
| `_resolveTargetDivAndStep` | internal | `L40` | `7` | `(dec, v1BarSlots, graphB, measureDivs, maxTotalDivs) -> tuple[int, int]` | - |
| `_isEligibleStretchedCover` | internal | `L59` | `6` | `(covStart, covEnd, absStart, stepDiv, mBase, measureDivs) -> bool` | - |
| `_tryMode1RestSplit` | internal | `L67` | `9` | `(dec, slots, absStart, stepDiv, mBase, mEnd, dynRef, velRef) -> OverlaidRedNoteRecord \| None` | - |
| `_tryMode4Voice2Fallback` | internal | `L86` | `8` | `(dec, slots, absStart, stepDiv, mEnd, dynRef, velRef) -> OverlaidRedNoteRecord \| None` | - |
| `_scanBarAndCovering` | internal | `L105` | `7` | `(slots, instId, mBase, mEnd) -> tuple[list[QuantizedSlot], str, int]` | - |
| `_findSameAndCovering` | internal | `L112` | `9` | `(slots, instId, absStart, pitch) -> tuple[bool, list[QuantizedSlot], list[int]]` | - |
| `_placeRedSlotOne` | internal | `L126` | `8` | `(dec, slots, graphB, measureDivs, maxTotalDivs) -> OverlaidRedNoteRecord \| None` | - |
| `_assertTrackAFirewallZeroRed` | internal | `L152` | `5` | `(trackA) -> None` | - |
| `_assertStreamBarZeroOverlap` | internal | `L157` | `5` | `(streamKey, spans, measureDivs) -> None` | - |
| `verifyOverlayInvariants` | **public** | `L170` | `6` | `(trackA, slotsB, measureDivs, totalMeasuresA) -> None` | Fail-loud post-overlay assertions: 0 Track-A red notes, 0 duplicates, exact durErr == 0 per bar/voice. |
| `applyRedNoteSlotOverlay` | **public** | `L189` | `5` | `(trackA, graphB, decisions, totalMeasuresA) -> RedNoteOverlayResult` | Apply Dual-Mode Stage 3.3b post-quantization overlay strictly onto Track B's copied slots. |

### `engine/coupled/ScoreMotifGraph.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `HUB_MIN_DF` | `L10` | `2` |
| `HUB_MAX_DF` | `L11` | `32` |
| `FO_MIN_LRS` | `L12` | `5` |
| `FO_MIN_CHROMA_COS` | `L13` | `0.85` |
| `_ONSET_CLUSTER_SEC` | `L14` | `0.032` |
| `_CONTOUR9_LUT` | `L17` | `np.array([0] * 8 + [1] * 3 + [2] * 2 + [3] * 2 + [4] + [5] * 2 + [6] * 2 + [7] * 3 + [8] * 9, dtype=np.uint32)` |

#### Classes & Complete Data Contracts

##### `ScoreMotifGraph` (`L53`) — Flat SoA motif lattice u=(m-1)*I+i with O(1) dual hashes, CSR hubs, and verified Factor Oracle.

| Field | Type | Default |
|---|---|---|
| `nMeasures` | `int` | `-` |
| `nInsts` | `int` | `-` |
| `instNames` | `tuple[str, ...]` | `-` |
| `instToIdx` | `dict[str, int]` | `-` |
| `barActiveInstMask` | `np.ndarray` | `-` |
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

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `nNodes` | **public** | `L82` | `1` | `() -> int` | - |
| `nHubs` | **public** | `L86` | `1` | `() -> int` | - |
| `nodeId` | **public** | `L89` | `1` | `(measureNumber, instIdx) -> int` | - |
| `measureOf` | **public** | `L92` | `1` | `(u) -> int` | - |
| `instOf` | **public** | `L95` | `1` | `(u) -> int` | - |
| `temporalPrev` | **public** | `L98` | `2` | `(u) -> int` | - |
| `temporalNext` | **public** | `L101` | `2` | `(u) -> int` | - |
| `verticalSlice` | **public** | `L105` | `1` | `(measureNumber) -> slice` | - |
| `lookupExactHub` | **public** | `L109` | `1` | `(key) -> int` | - |
| `lookupContourHub` | **public** | `L112` | `1` | `(key) -> int` | - |
| `hubMembers` | **public** | `L115` | `1` | `(hubIdx) -> np.ndarray` | - |
| `nodeHubSlice` | **public** | `L118` | `1` | `(u) -> np.ndarray` | - |
| `ramBytes` | **public** | `L121` | `2` | `() -> int` | - |
| `_accumulateHubVotes` | internal | `L131` | `6` | `(measureNumber, minSeparation, earlierOnly, votes) -> None` | - |
| `candidateBarsForMeasure` | **public** | `L144` | `8` | `(measureNumber, minSeparation, earlierOnly, maxCandidates) -> list[int]` | O(1) bounded motif witness bars via CSR hubs + verified Factor Oracle links. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `encodeExactQ4Key` | **public** | `L23` | `5` | `(pitches5, iois4) -> int` | Bijective uint32 q=4 exact chromatic (5b) + coarse log2-IOI (3b) key (0 collisions). |
| `encodeContourQ5Key` | **public** | `L37` | `7` | `(pitches6, iois5) -> int` | Bijective uint32 q=5 9-class contour x 3-class coarse rhythm base-27 key (< 27^5 < 2^24). |
| `_passesSeparation` | internal | `L161` | `2` | `(candM, curM, minSep, earlierOnly) -> bool` | - |
| `_computeActiveLinks` | internal | `L165` | `4` | `(activeMask, nMeasures, nInsts) -> tuple[np.ndarray, np.ndarray]` | Vectorized O(V) prevActive/nextActive computation for O(1) multi-bar rest skipping. |
| `_buildLatticeFeatures` | internal | `L190` | `4` | `(instIdx, measureIdx, pitches, weights, nMeasures, nInsts) -> tuple[np.ndarray, np.ndarray,...` | - |
| `_extractAttackStreams` | internal | `L215` | `4` | `(instIdx, onsetSec, pitches, measureIdx, nInsts) -> tuple[np.ndarray, np.ndarray, np.ndarray...` | Vectorized top-voice onset-cluster deduplication and transition encoding per stream. |
| `_collectWindowHashes` | internal | `L243` | `8` | `(aNode, exactSym, contourSym, streamIndptr) -> tuple[np.ndarray, np.ndarray, np.ndarray, np....` | - |
| `_packCappedHubs` | internal | `L274` | `3` | `(keys, nodes) -> tuple[np.ndarray, np.ndarray, np.ndarray]` | Deduplicate (key, node) and retain IDF-capped hubs 2 <= B <= 32 in contiguous CSR. |
| `_buildUnifiedHubCsr` | internal | `L298` | `7` | `(eKeys, eNodes, cKeys, cNodes, nNodes) -> tuple[dict[int, int], dict[int, int], int, np.ndar...` | - |
| `_buildFactorOracleArrays` | internal | `L326` | `8` | `(symList) -> tuple[list[int], list[int]]` | Online Factor Oracle construction returning (sfx, lrs); discards transient transition dicts. |
| `_isVerifiedOraclePeak` | internal | `L354` | `6` | `(i, nT, lrs, sfx, dpArr) -> tuple[int, int] \| None` | - |
| `_runStreamFactorOracle` | internal | `L361` | `7` | `(symList, dpArr, pitArr, nodeArr, nodeChroma32, outSrc, outDst, outLen, outDp, outCos) -> None` | Verify every Factor Oracle lrs>=5 peak by exact Delta-p + chroma>=0.85 (0% FO FP). |
| `_extractVerifiedFactorOracles` | internal | `L390` | `5` | `(aPit, aNode, dpRaw, exactSym, streamIndptr, nodeChroma, nMeasures, nInsts) -> tuple[np.ndar...` | - |
| `buildScoreMotifGraphFromArrays` | **public** | `L415` | `2` | `(instIdx, measureIdx, onsetSec, pitches, weights, nMeasures, instNames) -> ScoreMotifGraph` | Build flat SoA ScoreMotifGraph directly from contiguous NumPy arrays (<0.5s on 150k-note symphony). |
| `_noteWeight` | internal | `L439` | `3` | `(nt) -> float` | - |
| `_mapOnsetsToMeasures` | internal | `L445` | `2` | `(onsetSec, nMeasures, beatTimesSec, tempoBpm, beatsPerBar) -> np.ndarray` | - |
| `buildScoreMotifGraph` | **public** | `L457` | `8` | `(notes, nBars, beatTimesSec, tempoBpm, beatsPerBar) -> ScoreMotifGraph` | Build ScoreMotifGraph from NoteEvent list using O(log B) vectorized bar mapping. |

### `engine/coupled/StateTensor.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `SINGLE_WRITER_OWNERS` | `L15` | `{'audioMeta': 'Pipeline.ingress', 'structurePre': 'StructureAnalyzer', 'hotSpectralDb': 'HotSpectralDB', 'routingPlan': 'RoutingPolicy', 'transkunCache': 'TranskunCacheBridge', 'yourmt3Cache': 'YourMT3CacheBridge', 'p...` |
| `DEFAULT_SCRATCH_DIR` | `L34` | `Path('D:/SaveMyMusicScratch/state_tensor')` |

#### Classes & Complete Data Contracts

##### `TranskunSegmentCacheEntry` (`L38`)

| Field | Type | Default |
|---|---|---|
| `segIdx` | `int` | `-` |
| `memmapKey` | `str` | `-` |
| `shape` | `tuple[int, int, int, int]` | `-` |
| `nFrames` | `int` | `-` |
| `beginTimeSec` | `float` | `-` |
| `forcedStartPos` | `tuple[int, ...]` | `-` |

##### `NotePosteriorRecord` (`L48`)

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

##### `FrozenBarNuisance` (`L63`)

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

##### `BeatClockLedger` (`L78`)

| Field | Type | Default |
|---|---|---|
| `barBounds` | `list[tuple[int, float, float]]` | `field(default_factory=list)` |
| `beatTimesSec` | `list[float]` | `field(default_factory=list)` |
| `downbeatBeatIndices` | `list[int]` | `field(default_factory=list)` |
| `totalMeasuresA` | `int \| None` | `None` |

##### `MotifLedger` (`L86`)

| Field | Type | Default |
|---|---|---|
| `barFeats16` | `np.ndarray \| None` | `None` |
| `ssm` | `np.ndarray \| None` | `None` |
| `motifGraph` | `Any \| None` | `None` |

##### `StateTensor` (`L107`) — Lean run-local channel carrier (`StateTensor Z`) with auto-cleaned `np.memmap` scratch.

| Field | Type | Default |
|---|---|---|
| `runId` | `str` | `-` |
| `sampleRate` | `int` | `44100` |
| `durationSec` | `float` | `0.0` |
| `leadInSec` | `float` | `0.0` |
| `tuningCents` | `float` | `0.0` |
| `codecBandwidthHz` | `float` | `22050.0` |
| `primaryArchetype` | `str` | `'hammered_plucked_poly'` |
| `tempDir` | `Path \| None` | `None` |
| `transkunSegments` | `dict[int, TranskunSegmentCacheEntry]` | `field(default_factory=dict)` |
| `yourmt3Segments` | `dict[int, str]` | `field(default_factory=dict)` |
| `posteriors` | `list[NotePosteriorRecord]` | `field(default_factory=list)` |
| `beatClock` | `BeatClockLedger \| None` | `None` |
| `motifLedger` | `MotifLedger \| None` | `None` |
| `busBaseline` | `dict[int, FrozenBarNuisance]` | `field(default_factory=dict)` |
| `transkunFrameS0` | `np.ndarray \| None` | `None` |
| `transkunHopSec` | `float` | `1024.0 / 44100.0` |
| `eigenPitchEnergy` | `np.ndarray \| None` | `None` |
| `eigenFrameSec` | `float` | `512.0 / 44100.0` |
| `slots` | `dict[str, Any]` | `field(default_factory=dict)` |
| `_writtenSlots` | `dict[str, str]` | `field(default_factory=dict, repr=False)` |
| `_memmaps` | `dict[str, np.memmap]` | `field(default_factory=dict, repr=False)` |
| `_tmpHandle` | `tempfile.TemporaryDirectory[str] \| None` | `field(default=None, repr=False)` |
| `_closed` | `bool` | `field(default=False, repr=False)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `openRun` | **public** | `L136` | `3` | `(runId, sampleRate, durationSec, leadInSec, tuningCents, codecBandwidthHz, primaryArche...` | Open run-local StateTensor backed by an auto-cleaned memmap directory on `D:\`. |
| `commitSlot` | **public** | `L164` | `4` | `(slot, writer, value) -> None` | Enforce single-writer SSA ownership on canonical StateTensor slots (fail-loud on WAW). |
| `allocateMemmap` | **public** | `L176` | `3` | `(name, shape, dtype) -> np.memmap` | - |
| `storeTranskunPreUp` | **public** | `L184` | `5` | `(segIdx, hPreUp, nFrames, beginTimeSec, forcedStartPos) -> TranskunSegmentCacheEntry` | Store `hTarget_pre_up` strictly in `float32` (`[1, 90, 256, T_down]`, ~8.11 MB/seg). |
| `loadTranskunPreUp` | **public** | `L203` | `1` | `(segIdx) -> np.ndarray` | - |
| `storeYourmt3EncRaw` | **public** | `L206` | `3` | `(segIdx, encRaw) -> str` | Store pre-`pre_decoder` YourMT3+ active latent pairs strictly in `float16`. |
| `loadYourmt3EncRaw` | **public** | `L218` | `1` | `(segIdx) -> np.ndarray` | - |
| `close` | **public** | `L221` | `6` | `() -> None` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolveScratchBase` | internal | `L92` | `4` | `(scratchRoot) -> Path \| None` | - |
| `_closeMemmapHandle` | internal | `L99` | `2` | `(mm) -> None` | - |

### `engine/coupled/TranskunCacheBridge.py`

#### Classes & Complete Data Contracts

##### `SegmentDecodeBundle` (`L22`) — Single-segment First-End-Read output: decoded notes, `hTarget_pre_up` (fp32), posteriors, and `frameS0`.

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
| `_zeroUpperTriangle` | internal | `L33` | `1` | `(score) -> torch.Tensor` | Ensure upper triangle `e < b` is strictly `0.0` (never `-inf`, avoiding `(-inf)*0 = NaN`). |
| `_applyBoundedDeltaScore` | internal | `L40` | `2` | `(score, deltaScore) -> torch.Tensor` | Apply optional `Delta S` strictly on `e >= b + 1` (never diagonal `(j, j)` or upper triangle). |
| `reconstructScoresFromPreUp` | **public** | `L55` | `8` | `(model, hPreUp, nFrames, dirtySyms, deltaScore) -> tuple[torch.Tensor, torch.Tensor, torch.T...` | Reconstruct `(S_sub, S_skip_sub, ctx_sub)` directly from cached `float32` `hTarget_pre_up` `[1, nSym, D, T_down]` using `backbone.upConv1... |
| `computeCalibratedIntervalPosteriors` | **public** | `L101` | `11` | `(score, noiseScore, intervalsByTrack, forcedStartPos) -> dict[tuple[int, int, int], tuple[fl...` | Compute exact calibrated `(P_onset(+-1), P_active, H_bound, s0_nat)` for decoded intervals using `forward_backwardOld` strictly on active... |
| `_decodeAttributesAndBuildNotes` | internal | `L161` | `11` | `(model, ctxBatch, path, lastFrameIdx, posteriors, velocityCriterion) -> tuple[list[Note], li...` | Decode Transkun velocity & continuous sub-frame offset attributes and attach calibrated posteriors. |
| `_extractSegmentFrameMarginS0` | internal | `L244` | `4` | `(model, scoreRaw, noiseScore, maxDurFrames) -> np.ndarray` | H-08: Compute exact `[88, T]` Semi-CRF onset margin `max_L (S_0[b+L, b] - sum noise)` using exact `p2sym`. |
| `_mergeSegmentFrameS0` | internal | `L267` | `4` | `(fullS0, segS0, beginTimeSec, hopSec) -> None` | - |
| `extractSegmentWithPreUpCache` | **public** | `L287` | `6` | `(model, framesBatch, forcedStartPos, lastFrameIdx, computeMarginals, deltaScore, velocityCri...` | Execute 1x Transkun segment forward pass, capturing `hTarget_pre_up [1, 90, 256, T_down]` (fp32) via a `register_forward_pre_hook` guarde... |
| `_mergePedalSegmentEvent` | internal | `L351` | `8` | `(track, ev) -> None` | Coalesce continuous CC64/CC67 pedal spans across 8s seams without 45ms truncation or stub force-close. |
| `_mergeSegmentNotes` | internal | `L371` | `11` | `(eventsByType, segNotes, beginTime) -> None` | Shift segment notes by `beginTime` and stitch 8s boundaries without destructive L813 overwrites. |
| `_eventsToPosteriorRecords` | internal | `L406` | `3` | `(eventsAll) -> list[NotePosteriorRecord]` | - |
| `transcribeWithCacheAndPosteriors` | **public** | `L426` | `13` | `(model, x, stateTensor, computeMarginals, deltaScoreBySeg, velocityCriterion) -> tuple[list[...` | First-End-Read Transkun V2 transcription with exact `TransKun.transcribe()` parity (`< 1e-5` when `deltaScoreBySeg` is None/zeros), `hTar... |

### `engine/coupled/UrtextArbitrator.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_RAW_PRIORS` | `L32` | `{'bach': (0.04, 0.18, 0.02, 0.02), 'mozart': (0.03, 0.15, 0.02, 0.02), 'chopin': (0.06, 0.45, 0.04, 0.04), 'liszt': (0.08, 0.55, 0.05, 0.05), 'mahler': (0.12, 0.58, 0.05, 0.08), 'extended_modern': (0.38, 0.72, 0.15, 0...` |
| `IDIOM_PRIOR_TABLE` | `L39` | `{k: IdiomPriorTuple(rhoVert=v[0], rhoMel=v[1], rhoImp=v[2], rhoOdd=v[3]) for k, v in _RAW_PRIORS.items()}` |

#### Classes & Complete Data Contracts

##### `IdiomPriorTuple(FrozenCamelModel)` (`L24`) — 4 decoupled idiomatic priors (rho_vert, rho_mel, rho_imp, rho_odd) in [0, 1]^4.

| Field | Type | Default |
|---|---|---|
| `rhoVert` | `float` | `Field(ge=0.0, le=1.0)` |
| `rhoMel` | `float` | `Field(ge=0.0, le=1.0)` |
| `rhoImp` | `float` | `Field(ge=0.0, le=1.0)` |
| `rhoOdd` | `float` | `Field(ge=0.0, le=1.0)` |

##### `UrtextEditRecord(CamelModel)` (`L44`) — Single verified Stage-1A Urtext edit emitted into deterministic UrtextDiff.json.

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
| `computeSequentialityPrior` | **public** | `L77` | `10` | `(graph, motifGraph) -> dict[str, float]` | H-05: Zero-shot sequentiality features separating sequential classical from Jazz/Prog/Modern. |
| `_blendSequentialityIntoPriors` | internal | `L104` | `6` | `(base, graph, motifGraph) -> IdiomPriorTuple` | - |
| `resolveIdiomPriors` | **public** | `L120` | `12` | `(songDna, styleOverride, graph, motifGraph) -> IdiomPriorTuple` | Resolve 4 decoupled idiomatic priors (rho_vert, rho_mel, rho_imp, rho_odd) from Song DNA + zero-shot sequentiality. |
| `_interpBeatTime` | internal | `L145` | `3` | `(bts, beatPos, spb) -> float` | - |
| `computeBarBounds` | **public** | `L154` | `10` | `(graph) -> list[tuple[int, float, float]]` | Compute exact 1-based `(measureNumber, startSec, endSec)` spans supporting odd/variable meters. |
| `_clusterBarHandSlots` | internal | `L171` | `7` | `(noteIndices, notes) -> tuple[list[list[int]], float]` | - |
| `_accompanimentChroma` | internal | `L189` | `4` | `(barIndices, handId, notes) -> np.ndarray` | - |
| `_accompanimentMatches` | internal | `L198` | `4` | `(accM, accPeer, deltaP) -> bool` | - |
| `_buildSlotMapping` | internal | `L203` | `10` | `(lSrc, lDst, candIdx) -> tuple[list[tuple[int, int]], int] \| None` | - |
| `_alignPeerSlots` | internal | `L219` | `11` | `(srcSlots, dstSlots, candIdx, notes) -> tuple[int, int] \| None` | - |
| `_candidatePeersFromMotifGraph` | internal | `L237` | `9` | `(motifGraph, measureNum) -> list[int]` | - |
| `_collectPeerVotes` | internal | `L250` | `10` | `(mNum, slotIdx, handId, pA, pB, peerBars, handSlotsByBar, accByBarHand, notes) -> tuple[dict...` | - |
| `_evaluateCandidateSlot` | internal | `L269` | `12` | `(mNum, slotIdx, handId, pairIdxs, monoFrac, localIoi, handSlotsByBar, accByBarHand, peerBars...` | - |
| `_indexBarHands` | internal | `L302` | `11` | `(notes, bounds) -> tuple[dict[tuple[int, str], list[list[int]]], dict[tuple[int, str], float...` | - |
| `_scanCandidateEdits` | internal | `L325` | `11` | `(handSlots, handIoi, accByBarHand, mGraph, notes, priors, totSlots, totM2) -> list[tuple[Urt...` | - |
| `arbitrateUrtextGraph` | **public** | `L346` | `11` | `(graph, routingPlan, songDna, motifGraph, styleOverride) -> UrtextArbitrationResult` | Run Stage-1A 6-Gate Hard Abstention Urtext Arbitrator (strictly dispatched on primaryArchetype). |

### `engine/coupled/UrtextTrackBuilder.py`

#### Classes & Complete Data Contracts

##### `UrtextTrackBuildOutput` (`L44`) — Result of building Track B (`Urtext`) from frozen pre-quantization Track A.

| Field | Type | Default |
|---|---|---|
| `graphB` | `CandidateNoteGraph` | `-` |
| `arbitration` | `UrtextArbitrationResult` | `-` |
| `diffPayload` | `dict[str, Any]` | `-` |
| `totalMeasuresA` | `int` | `-` |
| `elapsedMs` | `float` | `-` |
| `tailElapsedMs` | `float` | `0.0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `toPascalStem` | **public** | `L55` | `9` | `(stem) -> str` | Convert any filename stem cleanly into deterministic Transkun-aligned PascalCase. |
| `buildDeterministicUrtextDiff` | **public** | `L67` | `4` | `(stem, trackANoteCount, trackBNoteCount, totalMeasuresA, arb, *, beliefLedger, redNotes) ->...` | Build byte-deterministic `<PascalStem>UrtextDiff.json` payload (ZERO UUID or timestamps). |
| `writeUrtextDiffJson` | **public** | `L93` | `1` | `(outPath, payload) -> Path` | Persist deterministic Urtext diff JSON with stable key ordering and trailing newline. |
| `_vectorizedMeasures` | internal | `L100` | `3` | `(notes, starts, nBars) -> np.ndarray` | - |
| `_mergeHaloSpans` | internal | `L107` | `5` | `(editedMeasures, nBars) -> list[tuple[int, int]]` | - |
| `_applyHaloVoicing` | internal | `L118` | `7` | `(haloNotes, haloMeas, editedMeasures, printedDyns, isGrandPiano, repairedKeys) -> list[NoteE...` | - |
| `_collectEditedBarDyns` | internal | `L138` | `4` | `(trackAPostRms, editedMeasures, starts, nBars) -> dict[int, str]` | - |
| `_restoreUntouchedArticulations` | internal | `L149` | `6` | `(refinedNotes, origArtMap, editedOnsetsByStream) -> list[NoteEvent]` | Preserve Track-A DualBandInterpolator articulations on clusters outside ±0.05s of any Urtext edit. |
| `_refineSingleHaloSpan` | internal | `L167` | `12` | `(spanNotes, editedMeasures, starts, nBars, trackAPostRms, preset, cfg, store, prior, rt60Sec...` | - |
| `_refineDirtyWindowNotes` | internal | `L204` | `7` | `(editedNotes, editedMeasures, starts, nBars, trackAPostRms, preset, cfg, store, prior, rt60S...` | Surgically refine ONLY edited `(instrumentId, voice)` streams; copy untouched hands verbatim (<15 ms). |
| `_refreshEditedBarPopulisGrids` | internal | `L233` | `4` | `(graphB, editedMeasures, starts, nBars) -> dict[int, str]` | - |
| `_quantizeDirtySpanSlots` | internal | `L250` | `7` | `(graphB, spanNotes, lo, hi, editedMeasures, beatsPerMeasure, measureDivs, cfg) -> list[Quant...` | - |
| `_clampAndSortLockedSlots` | internal | `L274` | `5` | `(merged, maxTotalDivs) -> list[QuantizedSlot]` | - |
| `_requantizeEditedBarsLocked` | internal | `L283` | `11` | `(graphB, trackAPostRms, haloBySpan, editedMeasures, editedInsts, beatsPerMeasure, measureDiv...` | Re-quantize only edited instruments inside dirty bar slices; copy untouched hands verbatim from Track A. |
| `_shallowForkGraph` | internal | `L305` | `1` | `(src, **overrides) -> CandidateNoteGraph` | Copy-on-Write Track-B fork (<1 ms vs 400 ms Pydantic deep copy); never mutates Track A. |
| `_partitionArbitratedNotes` | internal | `L318` | `6` | `(trackAPreQuant, arb) -> tuple[list[NoteEvent], set[tuple[int, float]], set[tuple[str, int]]...` | - |
| `_countNotesByInstrument` | internal | `L341` | `3` | `(finalNotes, preset) -> dict[str, int]` | - |
| `_applyWpE2RedNoteOverlay` | internal | `L348` | `4` | `(trackAPostRms, graphB, arb, cfg, routingPlan, totalMeasuresA, stateTensor) -> tuple[Candida...` | Run WP-E2 Constructive Belief Reinforcement + Dual-Mode Stage 3.3b post-quantization overlay. |
| `buildUrtextTrackB` | **public** | `L380` | `8` | `(trackAPreQuant, trackAPostRms, preset, cfg, routingPlan, stem, store, prior, hallProf, song...` | Build Track B (`Urtext`) via unidirectional post-freeze fork + Minimal Phase-3 Tail + WP-E2 Stage 3.3b. |

### `engine/coupled/YourMT3CacheBridge.py`

> YourMT3+ fp16 `enc_raw` cache bridge, MoE entropy hook `H[B, 110]`, 50% solo stride & FSM decode.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SHA256_STAT_CACHE` | `L28` | `{}` |
| `_LOG_EPS` | `L29` | `1e-12` |

#### Classes & Complete Data Contracts

##### `YourMT3DecodeResult` (`L33`) — Full WP-N4 YourMT3+ decode output: 35-trained direct notes, FSM errors, MoE entropy `H[N, 110]`.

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
| `computeFileSha256` | **public** | `L45` | `5` | `(path) -> str` | Compute streamed SHA-256 digest cached by `(resolvedPath, size, mtime_ns)`. |
| `buildYourmt3CacheKey` | **public** | `L67` | `2` | `(ckptPath, device, adapterPath) -> tuple[str, str, str]` | Immutable `(ckpt_sha256, adapter_sha256, device)` cache key preventing stale checkpoint collisions. |
| `_findTemporalMoeBlocks` | internal | `L80` | `5` | `(model) -> list[MixtralSparseMoeBlock]` | - |
| `captureTemporalMoeEntropy` | **public** | `L92` | `8` | `(model) -> Iterator[list[np.ndarray]]` | Attach read-only `register_forward_hook` on the temporal `MixtralSparseMoeBlock` layers, reducing `[B*K*T, E]` router logits immediately... |
| `_sliceActiveEncRawLatents` | internal | `L127` | `2` | `(encRaw, activeChannels, groupSize) -> torch.FloatTensor` | Slice pre-`pre_decoder` `[B, T=110, K=26, D=128]` to `[B, 110, 2*C_active, 128]`. |
| `_groupSizeForModel` | internal | `L140` | `3` | `(model) -> int` | - |
| `encodeBatchWithMoeEntropy` | **public** | `L146` | `2` | `(model, batchAudio, activeChannels) -> tuple[np.ndarray, np.ndarray]` | Encode one batch `[B, 1, input_frames]` -> `(encRawActiveFp16 [B, 110, 2*C_act, 128], H [B, 110])`. |
| `decodeFromCachedEncRaw` | **public** | `L170` | `7` | `(runner, encRawActiveFp16, activeChannels, slotConstraints, useFsm, applyTiedScaling, acoust...` | Reconstruct `enc_hs` from cached `fp16` active `enc_raw` (`[B, 110, 2*C_act, 128]`), apply calibrated `512**-0.5` scaling + optional per-... |
| `_mergeOverlappingStrideNotes` | internal | `L223` | `13` | `(notes, mergeWindowSec) -> list[DecodedMT3Note]` | Merge duplicate cross-window / cross-channel pitch hits produced by 50% overlapping solo stride. |
| `_recordYourmt3Posteriors` | internal | `L258` | `6` | `(stateTensor, notes) -> None` | - |
| `_decodeEvenOddOverlapGrids` | internal | `L279` | `6` | `(runner, predTokenBatches, predLpBatches, startSecs, slotChannelIds, audioEndSec) -> tuple[l...` | Decode 50% overlapping stride (`hopFraction=0.5`) as two continuous non-overlapping 2.048s grids (Even `[0, 2, 4, ...]` and Odd `[1, 3, 5... |
| `transcribeYourmt3WithCache` | **public** | `L315` | `14` | `(runner, audio16k, sr, preset, stateTensor, useFsm, soloOverlapStride, activeChannelsOverrid...` | Full WP-N4 YourMT3+ transcription: |

### `engine/coupled/YourMT3LogitController.py`

> Per-(b, c) YourMT3+ Token Grammar FSM, preset constraints, and safe `gm_plus` channel selection.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `TRAINED_MT3_FULL_PLUS_PROGRAMS` | `L13` | `frozenset((int(progs[0]) for name, progs in MT3_FULL_PLUS.items() if name != 'Singing Voice (chorus)'))` |
| `_NEG_INF` | `L19` | `-1000000000.0` |
| `_SOLO_CHANNELS_BY_FAMILY` | `L21` | `{'strings': (0, 4, 5, 7, 8, 11, 12), 'woodwinds': (0, 5, 7, 8, 11, 12), 'brass': (0, 2, 5, 6, 9, 11, 12), 'keyboard': (0, 1, 2, 5)}` |
| `_ENSEMBLE_CHANNELS_BY_FAMILY` | `L28` | `{'keyboard': (0,), 'strings': (5,), 'brass': (6,), 'woodwinds': (7, 8), 'percussion': (5,)}` |

#### Classes & Complete Data Contracts

##### `CodecTokenLayout` (`L38`) — Resolved `FastCodec` token ID spans read dynamically from `TaskManager`.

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
| `fromTaskManager` | **public** | `L58` | `2` | `(taskManager) -> CodecTokenLayout` | - |

##### `SlotConstraint` (`L91`) — Hard decoding constraints for one active Multi-T5 channel slot (supports `ch 5` fan-out).

| Field | Type | Default |
|---|---|---|
| `channelId` | `int` | `-` |
| `allowedPrograms` | `frozenset[int]` | `-` |
| `pitchMin` | `int` | `-` |
| `pitchMax` | `int` | `-` |
| `allowDrum` | `bool` | `False` |

##### `_SeqFsmState` (`L102`)

| Field | Type | Default |
|---|---|---|
| `inTie` | `bool` | `True` |
| `shiftTick` | `int` | `0` |
| `prog` | `int \| None` | `None` |
| `vel` | `int \| None` | `None` |
| `activePairs` | `set[tuple[int, int]]` | `field(default_factory=set)` |
| `finished` | `bool` | `False` |

##### `YourMT3GrammarFsmController` (`L274`) — Stateful per-`(b, slot)` Token Grammar & Preset Constraint Controller hooked at BOTH Step 0 (`t5mod_helper:L86`) and Step `t > 0` (`t5mod_helper:L109`).

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L280` | `4` | `(layout, slotConstraints, batchSize, maxLength, acousticBias) -> None` | - |
| `_allowedTokenIdsForState` | internal | `L298` | `4` | `(st, slot, stepIdx) -> list[int]` | - |
| `processLogits` | **public** | `L307` | `11` | `(logits, stepIdx) -> torch.FloatTensor` | Apply strict per-`(b, slot)` grammar + preset range mask (and optional ON-only acoustic bias). |
| `updateState` | **public** | `L332` | `4` | `(selectedIds, _logits, _stepIdx) -> None` | Advance per-`(b, slot)` FSM state after token selection at Step 0 or Step `t > 0`. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_ensembleChannelsForPreset` | internal | `L111` | `11` | `(preset) -> set[int]` | - |
| `selectActiveChannelsForPreset` | **public** | `L127` | `7` | `(preset, numChannels) -> list[int]` | Select safe `gm_plus` 13-channel indices for `preset`: |
| `_programsInChannel` | internal | `L149` | `4` | `(channelId, program2channelVocab) -> frozenset[int]` | - |
| `_presetRangeAndDrumFlag` | internal | `L157` | `9` | `(preset) -> tuple[int, int, bool]` | - |
| `buildPresetSlotConstraints` | **public** | `L167` | `5` | `(preset, taskManager, activeChannels, customSlots) -> list[SlotConstraint]` | Build per-slot `(channelId, allowedPrograms, [pitchMin, pitchMax], allowDrum)` constraints. |
| `_allowedTieTokenIds` | internal | `L194` | `5` | `(st, slot, lay) -> list[int]` | - |
| `_allowedMelodicBodyIds` | internal | `L206` | `10` | `(st, slot, lay) -> list[int]` | - |
| `_allowedBodyTokenIds` | internal | `L222` | `3` | `(st, slot, lay) -> list[int]` | - |
| `_advanceSingleState` | internal | `L234` | `13` | `(st, tok, lay) -> None` | - |
| `_applyAcousticBiasRow` | internal | `L257` | `6` | `(biasTensor, b, s, st, slot, lay, acousticBias) -> None` | - |

### `engine/coupled/__init__.py`

> Coupled 3-Way Bus shared state, neural cache bridges, and verification utilities.

**Package Re-Exports**:

- From `engine.coupled.PosteriorAttributeFuser`: `T5FusionReport`, `applyT5OnsetAndDualOffsetFusion`, `computeDualOffsetsA7`, `fuseVelocityA9A20`, `indexPosteriorsByPitch`, `matchPosteriorRecord`, `refineOnsetA9A3`
- From `engine.coupled.ScoreMotifGraph`: `FO_MIN_CHROMA_COS`, `FO_MIN_LRS`, `HUB_MAX_DF`, `HUB_MIN_DF`, `ScoreMotifGraph`, `buildScoreMotifGraph`, `buildScoreMotifGraphFromArrays`, `encodeContourQ5Key`, `encodeExactQ4Key`
- From `engine.coupled.StateTensor`: `SINGLE_WRITER_OWNERS`, `BeatClockLedger`, `FrozenBarNuisance`, `MotifLedger`, `NotePosteriorRecord`, `StateTensor`, `TranskunSegmentCacheEntry`
- From `engine.coupled.TranskunCacheBridge`: `SegmentDecodeBundle`, `computeCalibratedIntervalPosteriors`, `extractSegmentWithPreUpCache`, `reconstructScoresFromPreUp`, `transcribeWithCacheAndPosteriors`
- From `engine.coupled.UrtextArbitrator`: `IDIOM_PRIOR_TABLE`, `IdiomPriorTuple`, `UrtextArbitrationResult`, `UrtextEditRecord`, `arbitrateUrtextGraph`, `computeBarBounds`, `resolveIdiomPriors`
- From `engine.coupled.YourMT3CacheBridge`: `YourMT3DecodeResult`, `buildYourmt3CacheKey`, `captureTemporalMoeEntropy`, `decodeFromCachedEncRaw`, `encodeBatchWithMoeEntropy`, `transcribeYourmt3WithCache`
- From `engine.coupled.YourMT3LogitController`: `TRAINED_MT3_FULL_PLUS_PROGRAMS`, `CodecTokenLayout`, `SlotConstraint`, `YourMT3GrammarFsmController`, `buildPresetSlotConstraints`, `selectActiveChannelsForPreset`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) | Next: [57. Vendored Transkun V2 Architecture & Semi-CRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md)
