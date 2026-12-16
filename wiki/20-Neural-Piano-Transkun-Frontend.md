# 20. Neural Piano (Transkun V2 Semi-CRF) Frontend

> CPU solo piano transcription with sustain (CC64) and una corda (CC67) extraction in `NeuralPiano.py`.

## Transkun V2 Transformer + Neural Semi-CRF Integration

When `isSoloPianoPreset(preset)` detects a 2-staff Grand Piano preset (`piano_rh` + `piano_lh`), `engine/spectral/NeuralPiano.py` runs the pretrained **Transkun V2 (MAESTRO v3)** model directly on CPU:

- **Input**: 44.1 kHz audio chunked into overlapping 16-second windows (`segmentHopSizeInSecond = 8 s`) via Transkun's internal framewise Mel-spectrum + Transformer + Neural Semi-CRF interval decoder.
- **Outputs**:
  - `RawPianoNote(FrozenCamelModel)`: Exact continuous `(midiPitch, onsetSec, offsetSec, velocity)` for all 88 piano keys (`MIDI 21..108`).
  - `PedalSpan(FrozenCamelModel)`: Decoded damper sustain (`CC64`) and soft una corda (`CC67`) intervals (`pedalType` mapped directly to `PedalEvent` on `CandidateNoteGraph`).

## Dereverberated / Dual-Pass Hygiene & Removed Post-Hoc Hacks

As mandated by the pre-next-phase architectural cleanup, legacy post-hoc `catch_and_grab.py` / `hybrid_merger.py` note-pasting modules were removed because pasting raw NMF peaks after Transkun finished lacked neural onset/velocity coherence and introduced ghost notes. `NeuralPiano.py` now delivers clean `RawPianoNote` + `PedalSpan` outputs directly into `PianoHandSplitter.py`, `GlobalController`, and `DualClockBus` (setting the clean foundation for the planned 3-way fused Transkun Semi-CRF feedback bus in [Page 56](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)).

## Mathematical Formulations & Transkun V2 Semi-CRF Decoding

`NeuralPiano.py` invokes **Transkun V2** (`transcribePianoRawTranskun` / `transcribePianoPhysicsMultiview`), which models each of the `88` piano keys (`A0..C8`) as an **independent Semi-Markov Conditional Random Field (Semi-CRF)** over segment sequences `y = {(s_j, e_j, state_j)}`:

$$
P(y \mid x) = \frac{1}{Z(x)} \exp\!\left( \sum_{j} \Big[ \psi_{\text{emit}}(x, s_j, e_j, \text{state}_j) + \psi_{\text{trans}}(\text{state}_{j-1}, \text{state}_j) \Big] \right)
$$

- **Physics-Aware Multi-View Alignment**: Before inference, `transcribePianoPhysicsMultiview` optionally pitch-shifts input audio `y` by `-tuningCents` to match **A4 = 440 Hz training alignment**, and suppresses **hall-tail false sustains** using `hallRt60Sec`.
- **Next-Phase Direct Fusion Target**: Exposing `psi_emit` and `psi_trans` directly to SaveMyMusic's **3-Way Bus** eliminates systemic upstream hallucinations (such as the Winter Wind Bar 5 right-hand double+persist defect).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `1` module(s) (`NeuralPiano.py`)
- **Graphify Community Membership**: `Community 7`, `Community 22`, `Community 74`, `Community 86`, `Community 129`
- **Live AST Footprint**: `15` Graphify symbol nodes, `203` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (5)"]
    UP_engine_ropetree_SliceCandidateProposer_py["SliceCandidateProposer.py (5)"]
    UP_engine_spectral_PianoHandSplitter_py["PianoHandSplitter.py (2)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_NeuralPiano_py["NeuralPiano.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (13)"]
    DN_engine_spectral_PianoHandSplitter_py["PianoHandSplitter.py (6)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (4)"]
    DN_engine_coupled_TranskunCacheBridge_py["TranskunCacheBridge.py (3)"]
    DN_engine_coupled_StateTensor_py["StateTensor.py (2)"]
    DN_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (2)"]
  end
  UP_engine_PipelineFrontend_py --> OW_engine_spectral_NeuralPiano_py
  UP_engine_ropetree_SliceCandidateProposer_py --> OW_engine_spectral_NeuralPiano_py
  UP_engine_spectral_PianoHandSplitter_py --> OW_engine_spectral_NeuralPiano_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_Schema_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_spectral_PianoHandSplitter_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_ingress_HallReverb_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_coupled_TranskunCacheBridge_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_coupled_StateTensor_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_ropetree_OrchestrationPrior_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineFrontend.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `5` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/spectral/PianoHandSplitter.py` | `2` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `13` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/spectral/PianoHandSplitter.py` | `6` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/ingress/HallReverb.py` | `4` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/coupled/TranskunCacheBridge.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/StateTensor.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ropetree/OrchestrationPrior.py` | `2` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/Config.py` | `1` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s04_statetensor_transkun_rob.py` | `11` |
| `tests/test_gate2_dynamic_tempo.py` | `6` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `6` |
| `tests/test_gate1_neural_piano.py` | `5` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `5` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `5` |
| `tests/test_gate0_transkun_semicrf_parity.py` | `3` |
| `tests/test_gate3_quantizer_engraving.py` | `3` |
| `tests/test_gate4_piano_e2e.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_sprint5_structural_bass_and_phaselock.py` | `3` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `3` |
| `tests/test_transition_step2_forensic_fixes.py` | `3` |
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `3` |
| `tests/test_transition_step4_eigen_newton_byok.py` | `3` |
| `tests/test_unit1d_gate2_exact_96bars.py` | `3` |
| `tests/test_wp3_dual_clock_bus.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/NeuralPiano.py` | `engine.spectral.NeuralPiano` | `458` | `12` | `C86` | `203` | `3` | `2` | `5` / `7` |

### `engine/spectral/NeuralPiano.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_CACHED_TRANSKUN` | `L23` | `None` |
| `_CACHED_TRANSKUN_KEY` | `L24` | `None` |
| `_FILE_SHA256_CACHE` | `L25` | `{}` |

#### Classes & Complete Data Contracts

##### `RawPianoNote(FrozenCamelModel)` (`L28`)

| Field | Type | Default |
|---|---|---|
| `midiPitch` | `int` | `-` |
| `onsetSec` | `float` | `-` |
| `offsetSec` | `float` | `-` |
| `velocity` | `int` | `-` |
| `confidence` | `float \| None` | `None` |
| `pActive` | `float \| None` | `None` |
| `boundaryEntropy` | `float \| None` | `None` |
| `s0Nat` | `float \| None` | `None` |

##### `PedalSpan(FrozenCamelModel)` (`L39`)

| Field | Type | Default |
|---|---|---|
| `ccNumber` | `int` | `-` |
| `startSec` | `float` | `-` |
| `endSec` | `float` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_computeFileSha256` | internal | `L45` | `5` | `(path) -> str` | Compute streamed SHA-256 digest cached by `(resolved_path, size, mtime_ns)`. |
| `getCachedTranskunKey` | **public** | `L67` | `1` | `() -> tuple[str, str, str] \| None` | Return active `(ckpt_sha256, adapter_sha256, device)` cache key, or None if cold. |
| `_resolveTranskunWeightPath` | internal | `L72` | `5` | `(pkgDir) -> Path` | Locate gitignored Transkun 2.0 weights in `data/models/transkun/` with venv fallback. |
| `_loadAdapterPayload` | internal | `L94` | `7` | `(adapterPath, device) -> dict[str, Any]` | - |
| `_mergeOneLoraPair` | internal | `L110` | `7` | `(pref, payload, modelState, adapterPath) -> set[str]` | - |
| `_applyTranskunAdapter` | internal | `L131` | `10` | `(model, adapterPath, device) -> None` | H-11: Real fail-loud Transkun adapter loader supporting LoRA (lora_A/lora_B) & direct weight deltas. |
| `_loadTranskunModel` | internal | `L153` | `12` | `(device, weightPath, adapterPath) -> tuple[Any, int]` | Load and cache in-repo Transkun 2.0 keyed by `(ckpt_sha256, adapter_sha256, device)`. |
| `_rawEventToNoteOrPedal` | internal | `L205` | `10` | `(ev, minDurationSec, minVelocity) -> tuple[RawPianoNote \| None, PedalSpan \| None]` | - |
| `transcribePianoRawTranskun` | **public** | `L239` | `11` | `(audio, sampleRate, minDurationSec, minVelocity, device, stateTensor, adapterPath, computeMa...` | Transcribe unified 88-key piano performance using pretrained Transkun 2.0 (MAESTRO v3). |
| `transcribePianoPhysicsMultiview` | **public** | `L296` | `11` | `(audio, sampleRate, tuningCents, hallRt60Sec, device, enableMultiview, precomputedViews) ->...` | Sprint 9 Physics-Guided Multi-View Neural Frontend (ZERO extra external models!): |
| `isSoloPianoPreset` | **public** | `L383` | `3` | `(preset) -> bool` | Return True when the active preset represents a solo keyboard/piano score. |
| `transcribeSoloPianoNeural` | **public** | `L390` | `9` | `(audio, structure, preset, sampleRate, device, prior, stateTensor, adapterPath) -> tuple[Can...` | Gate 1 Solo Piano Neural AMT Frontend: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [19. Phase-Invariant CQT & Supervised NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) | Next: [21. Piano Hand Splitter (Viterbi DP)](21-Piano-Hand-Splitter-Viterbi-DP.md)
