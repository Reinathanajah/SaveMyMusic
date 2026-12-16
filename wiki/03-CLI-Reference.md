# 03. CLI Reference

> Complete command-line reference for the packaged `savemymusic` executable (`engine.CLI:main`).

## Entrypoint & Subcommands

`pyproject.toml` exposes the console script `savemymusic = "engine.CLI:main"`. All CLI flags retain standard POSIX `--kebab-case` conventions and emit machine-parseable JSON summaries on `stdout`.

| Subcommand | Purpose | Primary Output |
|---|---|---|
| `savemymusic verify` | Validate local MuseScore 4, FFmpeg, and configured BYOK keys | JSON toolchain status (`status: "ok"`) |
| `savemymusic calibrate` | Run batched `MuseScore4.exe -j` timbre & de-tail calibration | SQLite `calibration.sqlite` templates + JSON count |
| `savemymusic train-prior` | Fit empirical Bayesian co-occurrence & voice-leading prior | Updated `orchestration_priors` table in SQLite |
| `savemymusic build-dna-universe` | Compile external open-source scores & live audio into `.smmdna` | SHA-256 signed binary vEB blackbox + JSON manifest |
| `savemymusic analyze-dna` | Solve dynamic `SongDNAProfile` for an input MusicXML/MIDI score | JSON `SongDNAProfile` |
| `savemymusic recover` | End-to-end audio-to-MusicXML 4.0 / `.mscz` recovery | `.musicxml`, `.mscz`, `residual_heatmap.html/json`, JSON `RecoveryResult` |

## Common CLI Invocations

```bash
# 1. Verify local MuseScore 4 and FFmpeg toolchain
savemymusic verify

# 2. Calibrate chamber strings against 4-platform social lossy ensemble
savemymusic calibrate --preset chamber_strings --youtube-codec social_lossy_mix --step 2

# 3. Recover a solo piano recording (full Stage 2 with DNA bridge)
savemymusic recover performance.m4a -o out/ --preset solo_piano --youtube-codec social_lossy_mix

# 4. Recover with optional BYOK symbolic musicologist (zero audio uploaded)
savemymusic recover performance.webm -o out/ --preset chamber_strings --byok --byok-provider deepseek
```

## Key Recovery Flags (`recover`)

- `--preset`: Preset name in `data/instrumentation_presets/` or path to a custom preset JSON.
- `--youtube-codec`: One of `none`, `youtube_opus128`, `youtube_aac128`, `social_lossy_mix`. Automatically downgraded to `none` for lossless `.wav`/`.flac` inputs via `resolveEffectiveCodecProfile`.
- `--stage1-only`: Bypass Stage 2 closed-loop RopeTree, GlobalController, and BYOK refinement.
- `--max-loop-iters` / `--bars-per-slice`: Bound Stage 2 dirty-slice MuseScore 4 render iterations.
- `--byok`, `--byok-provider`, `--byok-model`, `--byok-base-url`: Enable Stage 3C symbolic patching over HTTPS using local `.env` credentials.
- `--dna-db` / `--no-dna`: Configure or disable Stage 3++ vEB Song DNA reinforcement.

## Mathematical Formulations & CLI Determinism Guarantees

The packaged entrypoint `savemymusic` (`engine.CLI:main`) enforces **stateless deterministic execution** across subcommands (`verify`, `calibrate`, `train-prior`, `recover`, `build-dna-universe`). Given fixed audio bytes `X`, preset `P`, and configuration `C`, the **output hash** `H(G)` is strictly invariant across repeated runs:

$$
H\big(\text{recover}(X, P, C)_{t_1}\big) = H\big(\text{recover}(X, P, C)_{t_2}\big)
$$

- **Zero-Audio-Egress Guarantee**: When `--byok-provider` is enabled, **raw waveform bytes transmitted** `B_audio` are strictly `0`:

$$
B_{\text{audio}}^{\text{egress}} = 0 \quad (\text{symbolic JSON only})
$$

## Graphify Tree Observability

- **Architectural Layer**: **Core & Contracts**
- **Owned Tree Nodes**: `1` module(s) (`CLI.py`)
- **Graphify Community Membership**: `Community 37`, `Community 102`
- **Live AST Footprint**: `3` Graphify symbol nodes, `53` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_CLI_py["CLI.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Pipeline_py["Pipeline.py (11)"]
    DN_engine_Config_py["Config.py (9)"]
    DN_engine_ingress_FFmpegLoader_py["FFmpegLoader.py (3)"]
    DN_engine_refiner_LLMClient_py["LLMClient.py (3)"]
    DN_engine_dna___init___py["__init__.py (1)"]
  end
  OW_engine_CLI_py --> DN_engine_Pipeline_py
  OW_engine_CLI_py --> DN_engine_Config_py
  OW_engine_CLI_py --> DN_engine_refiner_LLMClient_py
  OW_engine_CLI_py --> DN_engine_ingress_FFmpegLoader_py
  OW_engine_CLI_py --> DN_engine_dna___init___py
```

### Upstream Callers & Importers (`engine/`)

- **Root entrypoint or top-level facade**: no upstream `engine/` callers outside this page.

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Pipeline.py` | `11` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/Config.py` | `9` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ingress/FFmpegLoader.py` | `3` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/refiner/LLMClient.py` | `3` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |
| `engine/dna/__init__.py` | `1` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_conductor_rtree.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `3` |
| `tests/test_export_roundtrip.py` | `2` |
| `tests/test_rope_tree.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/CLI.py` | `engine.CLI` | `309` | `12` | `C102` | `53` | `0` | `0` | `1` / `1` |

### `engine/CLI.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_buildParser` | internal | `L34` | `1` | `() -> argparse.ArgumentParser` | - |
| `main` | **public** | `L171` | `12` | `(argv) -> int` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [02. Pipeline Orchestration](02-Pipeline-Orchestration.md) | Next: [04. Configuration & Presets](04-Configuration-And-Presets.md)
