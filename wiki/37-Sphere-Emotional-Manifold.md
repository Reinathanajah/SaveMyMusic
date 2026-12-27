# 37. Sphere Emotional Manifold ($S^2 \times \mathbb{R}_+$)

> Continuous musical expression manifold and virtual acoustic mix projection (`SphereManifold.py`).

## Geometric Formulation on $S^2 \times \mathbb{R}_+$

Musical phrasing evolves continuously across interrelated perceptual dimensions rather than isolated scalar bars. `engine/synthesis/SphereManifold.py` maps each beat's acoustic and symbolic cues onto a smooth trajectory in spherical expression coordinates $(x, y, z) \in S^2$ scaled by radial acoustic energy $r \in \mathbb{R}_+$:

- **Valence / Brightness ($x$)**: Derived from spectral centroid, harmonic brightness, and major/minor mode polarity.
- **Arousal / Drive ($y$)**: Derived from onset density, local tempo acceleration, and rhythmic subdivision energy.
- **Harmonic Tension ($z$)**: Derived from chromatic dissonance, bass-to-treble span, and cadential expectation.
- **Radial Intensity ($r$)**: Derived from log-RMS acoustic energy calibrated against hall wet/dry profile.

## Virtual Mix Target (`_buildVirtualAcousticMix`)

`SphereManifold.py` constructs the smooth spherical manifold (`SphereManifoldProfile`) and computes a `VirtualAcousticMixTarget` (`reverbAuxSend`, `trebleShelfDb`, `stereoWidth`) consumed by `AcousticLayer.py` and `MuseScoreAdapter.py`. (The redundant `SphereVelocityShaper.py` module was deleted in `S01 / WP-N1a`.)

## Mathematical Formulations & Continuous Emotional Sphere Manifold

`SphereManifold.py` and `SphereVelocityShaper.py` embed each phrase's **loudness**, **spectral brightness**, **rhythmic density**, and **harmonic tension** onto a **unit emotional manifold** `S^2` parameterized by **arousal** `a`, **valence/tension** `v`, and **energy radius** `r`:

$$
\mathbf{u}(t) = \big(r(t)\cos\theta(t)\cos\phi(t),\; r(t)\sin\theta(t)\cos\phi(t),\; r(t)\sin\phi(t)\big) \in \mathbb{R}^3
$$

- **Expressive Velocity Shaping**: Maps smooth geodesic trajectories on `S^2` into **calibrated MIDI velocities** `v_i in [1, 127]` aligned with **MuseSounds Core gain curves**, eliminating flat robotic playback.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `1` module(s) (`SphereManifold.py`)
- **Graphify Community Membership**: `Community 20`, `Community 112`, `Community 119`, `Community 130`
- **Live AST Footprint**: `19` Graphify symbol nodes, `227` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (11)"]
    UP_engine_export_MuseScoreAdapter_py["MuseScoreAdapter.py (7)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (6)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (5)"]
    UP_engine_export_AcousticLayer_py["AcousticLayer.py (5)"]
    UP_engine_spectral_GaussNewtonSolver_py["GaussNewtonSolver.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_SphereManifold_py["SphereManifold.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (10)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (5)"]
    DN_engine_SchemaBase_py["SchemaBase.py (3)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (3)"]
  end
  UP_engine_conductor_GlobalController_py --> OW_engine_synthesis_SphereManifold_py
  UP_engine_export_MuseScoreAdapter_py --> OW_engine_synthesis_SphereManifold_py
  UP_engine_PipelineRefinement_py --> OW_engine_synthesis_SphereManifold_py
  UP_engine_export_AcousticLayer_py --> OW_engine_synthesis_SphereManifold_py
  UP_engine_PipelineRMSExport_py --> OW_engine_synthesis_SphereManifold_py
  UP_engine_spectral_GaussNewtonSolver_py --> OW_engine_synthesis_SphereManifold_py
  OW_engine_synthesis_SphereManifold_py --> DN_engine_Schema_py
  OW_engine_synthesis_SphereManifold_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_SphereManifold_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_synthesis_SphereManifold_py --> DN_engine_SchemaBase_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/GlobalController.py` | `11` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/export/MuseScoreAdapter.py` | `7` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/PipelineRefinement.py` | `6` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/export/AcousticLayer.py` | `5` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/spectral/GaussNewtonSolver.py` | `3` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `10` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ingress/HallReverb.py` | `5` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/SchemaBase.py` | `3` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `3` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_sphere_manifold_unit.py` | `27` |
| `tests/test_global_controller_unit.py` | `3` |
| `tests/test_musescore_adapter_unit.py` | `3` |
| `tests/test_gauss_newton_unit.py` | `2` |
| `tests/test_synthesis_lazy_exports.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/SphereManifold.py` | `engine.synthesis.SphereManifold` | `545` | `13` | `C112` | `227` | `6` | `3` | `1` / `14` |

### `engine/synthesis/SphereManifold.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PIANO_REF_BANDS` | `L12` | `(0.34, 0.54, 0.12)` |
| `_DEFAULT_CENTROID_HZ` | `L13` | `1200.0` |
| `_ACTIVE_FRAME_RMS_FLOOR` | `L14` | `0.008` |
| `_ACTIVE_BAR_DB_FLOOR` | `L15` | `-60.0` |
| `_MIN_BPM` | `L16` | `15.0` |
| `_MAX_BPM` | `L17` | `235.0` |

#### Classes & Complete Data Contracts

##### `SphereBarNode(FrozenCamelModel)` (`L20`) — One musical bar embedded on the continuous emotional manifold `S^2 x R_+`:

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `thetaRad` | `float` | `Field(ge=0.0, le=math.pi)` |
| `phiRad` | `float` | `Field(ge=-math.pi, le=math.pi)` |
| `radius` | `float` | `Field(ge=0.0)` |
| `meanBpm` | `float` | `Field(gt=0.0)` |
| `beatBpms` | `list[float]` | `Field(default_factory=list)` |
| `rmsDb` | `float` | `-30.0` |
| `velocityScale` | `float` | `Field(default=1.0, ge=0.4, le=1.8)` |

##### `VirtualAcousticMixTarget(FrozenCamelModel)` (`L41`) — Calibrated virtual environment target linking live recording acoustics to MuseScore 4.7.8's native Mixer (`Muse Reverb` aux send/return + EQ tilt + master level).

| Field | Type | Default |
|---|---|---|
| `hallRt60Sec` | `float` | `Field(default=1.2, ge=0.0, le=15.0)` |
| `wetDryRatio` | `float` | `Field(default=0.3, ge=0.0, le=1.0)` |
| `hfDampingRatio` | `float` | `Field(default=0.75, ge=0.0, le=1.0)` |
| `reverbAuxSend` | `float` | `Field(default=0.35, ge=0.0, le=1.0)` |
| `reverbAuxReturnDb` | `float` | `Field(default=0.0, ge=-18.0, le=8.0)` |
| `masterVolumeDb` | `float` | `Field(default=0.0, ge=-12.0, le=6.0)` |
| `lowShelfDb` | `float` | `Field(default=0.0, ge=-10.0, le=10.0)` |
| `midGainDb` | `float` | `Field(default=0.0, ge=-8.0, le=8.0)` |
| `trebleShelfDb` | `float` | `Field(default=0.0, ge=-12.0, le=12.0)` |
| `liveSpectralCentroidHz` | `float` | `Field(default=_DEFAULT_CENTROID_HZ, ge=0.0, le=24000.0)` |
| `lowBandRatio` | `float` | `Field(default=_PIANO_REF_BANDS[0], ge=0.0, le=1.0)` |
| `midBandRatio` | `float` | `Field(default=_PIANO_REF_BANDS[1], ge=0.0, le=1.0)` |
| `trebleBandRatio` | `float` | `Field(default=_PIANO_REF_BANDS[2], ge=0.0, le=1.0)` |

##### `SphereManifoldProfile(CamelModel)` (`L62`) — Full-score Sphere Emotional Manifold (`S^2 x R_+`) + Virtual Acoustic Mix Target.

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
| `_toMonoFiniteAudio` | internal | `L75` | `7` | `(audio) -> np.ndarray` | Fold 1D or 2D (`(N, C)` / `(C, N)`) audio to finite 1D `float64`; fail-loud on NaN/Inf. |
| `_harmonicMeanBpm` | internal | `L91` | `7` | `(bpms, fallback) -> float` | Exact time-conserving harmonic mean tempo `K / sum(1 / bpm_k)`. |
| `_validateSampleRate` | internal | `L99` | `4` | `(sampleRate) -> None` | - |
| `_analyzeAudioSpectrum` | internal | `L104` | `5` | `(mono, sampleRate) -> tuple[float, float, float, float, float, bool]` | Vectorized active-frame 3-band spectral profile & active RMS (dBFS). |
| `_compute3bandSpectralProfile` | internal | `L155` | `1` | `(audio, sampleRate) -> tuple[float, float, float, float]` | Compute energy-weighted 3-band spectral distribution (Low 55..250 Hz, Mid 250..2000 Hz, Treble 2000..10000 Hz) and spectral centroid of t... |
| `_smoothTempoOutliersConservingTime` | internal | `L168` | `10` | `(rawBpms, fermataBeatSet, safeFb, dtMin, dtMax) -> list[float]` | Damp single-beat jitter spikes while conserving 3-beat cumulative duration. |
| `_computeBeatTemposFromGrid` | internal | `L195` | `13` | `(beatTimesSec, fallbackBpm, fermataMeasures, beatsPerBar, durationSec, leadInSec) -> list[fl...` | Compute per-beat human playback tempos (`beatTemposBpm[k]`) from inter-beat durations `dt_k = t_{k+1} - t_k` with time-conserving outlier... |
| `_extractBarRmsAndSpans` | internal | `L235` | `9` | `(graph, audio, sampleRate, nBars, beatsPerBar, tailDt) -> tuple[np.ndarray, list[tuple[float...` | Per-bar live audio RMS energy envelope (dB) and `(t0, t1)` time spans. |
| `_indexNotesByBar` | internal | `L281` | `7` | `(notes, barTimeSpans, nBars) -> dict[int, list[NoteEvent]]` | Bucket notes into 1-based bar numbers in `O(N log M)` via `np.searchsorted`. |
| `_barPitchSlope` | internal | `L299` | `5` | `(mNotes) -> float` | Order-invariant melodic pitch slope across distinct onset clusters (static chords -> 0.0). |
| `_buildBarNodes` | internal | `L314` | `7` | `(nBars, beatsPerBar, beatBpms, refBpmGlobal, rmsDbArr, rmsP10, dynRangeDb, rmsMedDb, notesBy...` | Build per-bar `SphereBarNode` coordinates `(theta, phi, radius)` on `S^2 x R_+`. |
| `_safeHallFloat` | internal | `L379` | `5` | `(data, key, default, lo, hi) -> float` | - |
| `_resolveHallScalars` | internal | `L392` | `3` | `(hallProfile, graph) -> tuple[float, float, float]` | Extract finite bounded `(rt60Sec, wetDryRatio, hfDampingRatio)` with fallback defaults. |
| `_buildVirtualAcousticMix` | internal | `L412` | `7` | `(audio, sampleRate, hallProfile, graph, referenceDryAudio) -> VirtualAcousticMixTarget` | Compute 3-band spectral tilt & calibrated Virtual Acoustic Mix Target for MuseScore 4.7.8. |
| `buildSphereEmotionalManifold` | **public** | `L468` | `7` | `(graph, audio, sampleRate, hallProfile, referenceDryAudio) -> tuple[CandidateNoteGraph, Sphe...` | Construct the `S^2 x R_+` Sphere Emotional Manifold per bar & beat and derive: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [36. Phrase Dynamics & SciPy LSQ Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) | Next: [38. Dual-Clock Bus Architecture & Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md)
