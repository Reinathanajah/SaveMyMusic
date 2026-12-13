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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/synthesis/SphereManifold.py` | `engine.synthesis.SphereManifold` | 423 | 13 | 3 | 8 |
| `engine/synthesis/SphereVelocityShaper.py` | `engine.synthesis.SphereVelocityShaper` | 151 | 11 | 0 | 5 |

### `engine/synthesis/SphereManifold.py`
#### Classes & Data Contracts

- **`SphereBarNode(CamelModel)`**: One musical bar embedded on the continuous emotional manifold `S^2 x R_+`:
  - Fields: `measureNumber`, `thetaRad`, `phiRad`, `radius`, `meanBpm`, `beatBpms`, `rmsDb`, `velocityScale`
- **`VirtualAcousticMixTarget(CamelModel)`**: Calibrated virtual environment target linking live recording acoustics to
  - Fields: `hallRt60Sec`, `wetDryRatio`, `hfDampingRatio`, `reverbAuxSend`, `reverbAuxReturnDb`, `masterVolumeDb`, `lowShelfDb`, `midGainDb`, `trebleShelfDb`, `liveSpectralCentroidHz`, `lowBandRatio`, `midBandRatio`, `trebleBandRatio`
- **`SphereManifoldProfile(CamelModel)`**: Full-score Sphere Emotional Manifold (`S^2 x R_+`) + Virtual Acoustic Mix Target.
  - Fields: `totalBeats`, `totalBars`, `beatTemposBpm`, `meanPolarThetaRad`, `rubatoStdPct`, `dynamicRangeDb`, `bars`, `acousticMix`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `buildSphereEmotionalManifold` | `(graph, audio, sampleRate, hallProfile, referenceDryAudio)` | 6 | Construct the `S^2 x R_+` Sphere Emotional Manifold per bar & beat and derive: |

### `engine/synthesis/SphereVelocityShaper.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `shapeNoteVelocities` | `(graph, audio, sampleRate, barPhiByIdx, rmsDbArr, rmsP10, ...)` -> `list[NoteEvent]` | 7 | True Live-Audio Sphere Emotional Shaping: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [36. Phrase Dynamics & SciPy LSQ Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) | Next: [38. Dual-Clock Bus Architecture & Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md)
