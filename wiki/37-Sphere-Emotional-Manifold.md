# 37. Sphere Emotional Manifold (S^2 x R_+)

> Continuous musical expression manifold (`SphereManifold.py`) and velocity shaping (`SphereVelocityShaper.py`).

## Geometric Formulation on $S^2 \times \mathbb{R}_+$

Musical phrasing evolves continuously across interrelated perceptual dimensions rather than isolated scalar bars. `engine/synthesis/SphereManifold.py` maps each beat's acoustic and symbolic cues onto a smooth trajectory in spherical expression coordinates $(x, y, z) \in S^2$ scaled by radial acoustic energy $r \in \mathbb{R}_+$:

- **Valence / Brightness ($x$)**: Derived from spectral centroid, harmonic brightness, and major/minor mode polarity.
- **Arousal / Drive ($y$)**: Derived from onset density, local tempo acceleration, and rhythmic subdivision energy.
- **Harmonic Tension ($z$)**: Derived from chromatic dissonance, bass-to-treble span, and cadential expectation.
- **Radial Intensity ($r$)**: Derived from log-RMS acoustic energy calibrated against hall wet/dry profile.

## Velocity & Virtual Mix Shaping (`SphereVelocityShaper.py`)

`SphereVelocityShaper.py` projects the smooth spherical manifold back onto individual notes (`shapeNoteVelocitiesFromSphere`) and computes a `VirtualAcousticMixTarget` (`reverbAuxSend`, `trebleShelfDb`, `stereoWidth`) consumed by `AcousticLayer.py` and `MuseScoreAdapter.py`.

## Mathematical Formulations & Continuous Emotional Sphere Manifold

`SphereManifold.py` and `SphereVelocityShaper.py` embed each phrase's **loudness**, **spectral brightness**, **rhythmic density**, and **harmonic tension** onto a **unit emotional manifold** `S^2` parameterized by **arousal** `a`, **valence/tension** `v`, and **energy radius** `r`:

$$
\mathbf{u}(t) = \big(r(t)\cos\theta(t)\cos\phi(t),\; r(t)\sin\theta(t)\cos\phi(t),\; r(t)\sin\phi(t)\big) \in \mathbb{R}^3
$$

- **Expressive Velocity Shaping**: Maps smooth geodesic trajectories on `S^2` into **calibrated MIDI velocities** `v_i in [1, 127]` aligned with **MuseSounds Core gain curves**, eliminating flat robotic playback.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `2` module(s) (`SphereManifold.py, SphereVelocityShaper.py`)
- **Graphify Community Membership**: `Community 6`, `Community 22`, `Community 40`, `Community 46`, `Community 53`, `Community 55`
- **Live AST Footprint**: `18` Graphify symbol nodes, `172` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (9)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (5)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (4)"]
    UP_engine_export_MuseScoreAdapter_py["MuseScoreAdapter.py (4)"]
    UP_engine_export_AcousticLayer_py["AcousticLayer.py (3)"]
    UP_engine_spectral_GaussNewtonSolver_py["GaussNewtonSolver.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_SphereManifold_py["SphereManifold.py"]
    OW_engine_synthesis_SphereVelocityShaper_py["SphereVelocityShaper.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (21)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (5)"]
  end
  UP_engine_conductor_GlobalController_py --> OW_engine_synthesis_SphereManifold_py
  UP_engine_PipelineRefinement_py --> OW_engine_synthesis_SphereManifold_py
  UP_engine_export_MuseScoreAdapter_py --> OW_engine_synthesis_SphereManifold_py
  UP_engine_PipelineRMSExport_py --> OW_engine_synthesis_SphereManifold_py
  UP_engine_export_AcousticLayer_py --> OW_engine_synthesis_SphereManifold_py
  UP_engine_spectral_GaussNewtonSolver_py --> OW_engine_synthesis_SphereManifold_py
  OW_engine_synthesis_SphereManifold_py --> DN_engine_Schema_py
  OW_engine_synthesis_SphereManifold_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_SphereManifold_py --> OW_engine_synthesis_SphereVelocityShaper_py
  OW_engine_synthesis_SphereVelocityShaper_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/GlobalController.py` | `9` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/PipelineRefinement.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/export/MuseScoreAdapter.py` | `4` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/export/AcousticLayer.py` | `3` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/spectral/GaussNewtonSolver.py` | `3` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `21` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ingress/HallReverb.py` | `5` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_all_features_and_byok_isolated.py` | `3` |
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `3` |
| `tests/test_transition_step4_eigen_newton_byok.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/SphereManifold.py` | `engine.synthesis.SphereManifold` | `423` | `14` | `C46` | `128` | `0` | `3` | `1` / `7` |
| `engine/synthesis/SphereVelocityShaper.py` | `engine.synthesis.SphereVelocityShaper` | `151` | `11` | `C46` | `44` | `1` | `0` | `1` / `4` |

### `engine/synthesis/SphereManifold.py`

#### Classes & Complete Data Contracts

##### `SphereBarNode(CamelModel)` (`L13`) — One musical bar embedded on the continuous emotional manifold `S^2 x R_+`:

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `thetaRad` | `float` | `-` |
| `phiRad` | `float` | `-` |
| `radius` | `float` | `Field(ge=0.0)` |
| `meanBpm` | `float` | `Field(gt=0.0)` |
| `beatBpms` | `list[float]` | `Field(default_factory=list)` |
| `rmsDb` | `float` | `-30.0` |
| `velocityScale` | `float` | `Field(default=1.0, ge=0.4, le=1.8)` |

##### `VirtualAcousticMixTarget(CamelModel)` (`L34`) — Calibrated virtual environment target linking live recording acoustics to MuseScore 4.7.8's native Mixer (`Muse Reverb` aux send/return + EQ tilt + master level).

| Field | Type | Default |
|---|---|---|
| `hallRt60Sec` | `float` | `1.2` |
| `wetDryRatio` | `float` | `0.3` |
| `hfDampingRatio` | `float` | `0.75` |
| `reverbAuxSend` | `float` | `Field(default=0.35, ge=0.0, le=1.0)` |
| `reverbAuxReturnDb` | `float` | `Field(default=0.0, ge=-18.0, le=8.0)` |
| `masterVolumeDb` | `float` | `Field(default=0.0, ge=-12.0, le=6.0)` |
| `lowShelfDb` | `float` | `Field(default=0.0, ge=-10.0, le=10.0)` |
| `midGainDb` | `float` | `Field(default=0.0, ge=-8.0, le=8.0)` |
| `trebleShelfDb` | `float` | `Field(default=0.0, ge=-12.0, le=12.0)` |
| `liveSpectralCentroidHz` | `float` | `1200.0` |
| `lowBandRatio` | `float` | `0.33` |
| `midBandRatio` | `float` | `0.5` |
| `trebleBandRatio` | `float` | `0.17` |

##### `SphereManifoldProfile(CamelModel)` (`L55`) — Full-score Sphere Emotional Manifold (`S^2 x R_+`) + Virtual Acoustic Mix Target.

| Field | Type | Default |
|---|---|---|
| `totalBeats` | `int` | `0` |
| `totalBars` | `int` | `0` |
| `beatTemposBpm` | `list[float]` | `Field(default_factory=list)` |
| `meanPolarThetaRad` | `float` | `1.5708` |
| `rubatoStdPct` | `float` | `0.0` |
| `dynamicRangeDb` | `float` | `0.0` |
| `bars` | `list[SphereBarNode]` | `Field(default_factory=list)` |
| `acousticMix` | `VirtualAcousticMixTarget` | `Field(default_factory=VirtualAcousticMixTarget)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_compute3bandSpectralProfile` | internal | `L68` | `6` | `(audio, sampleRate) -> tuple[float, float, float, float]` | Compute energy-weighted 3-band spectral distribution (Low 55..250 Hz, Mid 250..2000 Hz, Treble 2000..10000 Hz) and spectral centroid of t... |
| `_computeBeatTemposFromGrid` | internal | `L112` | `14` | `(beatTimesSec, fallbackBpm, fermataMeasures, beatsPerBar) -> list[float]` | Compute exact smooth-yet-faithful per-beat human playback tempos (`beat_tempos_bpm[k]`) directly from inter-beat durations `dt_k = t_{k+1... |
| `_extractBarRmsAndSpans` | internal | `L155` | `6` | `(graph, audio, sampleRate, nBars, beatsPerBar, tailDt) -> tuple[np.ndarray, list[tuple[float...` | Per-bar live audio RMS energy envelope (dB) and `(t0, t1)` time spans. |
| `_indexNotesByBar` | internal | `L191` | `4` | `(notes, barTimeSpans, nBars) -> dict[int, list[NoteEvent]]` | Bucket notes into 1-based bar numbers using `bar_time_spans`. |
| `_buildBarNodes` | internal | `L208` | `8` | `(nBars, beatsPerBar, beatBpms, refBpmGlobal, rmsDbArr, rmsP10, dynRangeDb, rmsMedDb, notesBy...` | Build per-bar `SphereBarNode` coordinates `(theta, phi, radius)` on `S^2 x R_+`. |
| `_resolveHallScalars` | internal | `L274` | `3` | `(hallProfile, graph) -> tuple[float, float, float]` | Extract `(rt60Sec, wet_dry_ratio, hf_damping_ratio)` with fallback defaults. |
| `_buildVirtualAcousticMix` | internal | `L290` | `3` | `(audio, sampleRate, hallProfile, graph, referenceDryAudio) -> VirtualAcousticMixTarget` | Compute 3-band spectral tilt & calibrated Virtual Acoustic Mix Target for MuseScore 4.7.8. |
| `buildSphereEmotionalManifold` | **public** | `L337` | `7` | `(graph, audio, sampleRate, hallProfile, referenceDryAudio) -> tuple[CandidateNoteGraph, Sphe...` | Construct the `S^2 x R_+` Sphere Emotional Manifold per bar & beat and derive: |

### `engine/synthesis/SphereVelocityShaper.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DYN_NAMES` | `L9` | `('pp', 'p', 'mp', 'mf', 'f', 'ff')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_beatRmsEnvelope` | internal | `L12` | `11` | `(graph, audio, sampleRate, nBeats, tailDt) -> tuple[np.ndarray, np.ndarray]` | Beat-level live audio RMS envelope (dB) and beat start times. |
| `_topVoiceFlags` | internal | `L43` | `4` | `(notes) -> list[bool]` | Flag the top-pitch melodic voice inside simultaneous clusters (<= 32 ms) for cantabile voicing. |
| `_barDynamicLabels` | internal | `L59` | `8` | `(rmsDbArr, rmsP10, dynRangeDb, nBars) -> list[str]` | Smooth bar-level acoustic loudness with 3-bar hysteresis for CLEAN printed dynamic markings. |
| `_voicingDelta` | internal | `L87` | `7` | `(n, isTop, isTwoHandPiano) -> float` | Concert Piano Cantabile Voicing (RH melody sings cleanly above LH inner accompaniment!). |
| `shapeNoteVelocities` | **public** | `L99` | `7` | `(graph, audio, sampleRate, barPhiByIdx, rmsDbArr, rmsP10, dynRangeDb, nBars, nBeats, beatsPe...` | True Live-Audio Sphere Emotional Shaping: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [36. Phrase Dynamics & SciPy LSQ Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) | Next: [38. Dual-Clock Bus Architecture & Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md)
