# 03. CLI Reference

> Complete command-line reference for the packaged `savemymusic` executable (`engine.CLI:main`).

## Entrypoint & Subcommands

`pyproject.toml` exposes the console script `savemymusic = "engine.CLI:main"`. All CLI flags retain standard POSIX `--kebab-case` conventions (`allow_abbrev=False`) and emit clean machine-parseable JSON summaries on `stdout` (all neural/loader diagnostics route strictly to `stderr`).

| Subcommand | Purpose | Primary Output |
|---|---|---|
| `savemymusic verify` | Validate local MuseScore 4 CLI and FFmpeg binaries | JSON toolchain status (`status: "ok"`) |
| `savemymusic calibrate` | Run batched `MuseScore4.exe -j` timbre & de-tail calibration | SQLite `calibration.sqlite` templates + JSON count |
| `savemymusic train-prior` | Fit empirical Bayesian co-occurrence & voice-leading prior | Updated `orchestration_priors` table in SQLite |
| `savemymusic build-dna-universe` | Compile external open-source scores & live audio into `.smmdna` | SHA-256 signed binary `.smmdna` blackbox + JSON manifest |
| `savemymusic analyze-dna` | Solve dynamic `SongDNAProfile` for an input MusicXML/MXL/MIDI score | JSON `SongDNAProfile` |
| `savemymusic recover` | End-to-end audio-to-MusicXML 4.0 / `.mscz` recovery | `.musicxml`, `.mscz`, `residual_heatmap.html/json`, JSON `RecoveryResult` |

## Common CLI Invocations

```bash
# 1. Verify local MuseScore 4 and FFmpeg toolchain
savemymusic verify

# 2. Calibrate chamber strings against 4-platform social lossy ensemble
savemymusic calibrate --preset chamber_strings --youtube-codec social_lossy_mix --step 2

# 3. Recover a solo piano recording (full Stage 2 with CSR-IVF DNA bridge)
savemymusic recover performance.m4a -o out/ --preset solo_piano --youtube-codec social_lossy_mix

# 4. Recover with an optional trained Transkun V2 LoRA adapter checkpoint
savemymusic recover performance.m4a -o out/ --preset solo_piano --transkun-adapter data/models/transkun_adapter.pt
```

## Key Recovery Flags (`recover`)

- `--preset`: Preset name in `data/instrumentation_presets/` or path to a custom preset JSON.
- `--youtube-codec`: One of `none`, `youtube_opus128`, `youtube_aac128`, `tiktok_aac96`, `repost_mp3_128`, `social_lossy_mix`. Automatically downgraded to `none` for lossless `.wav`/`.flac` inputs via `resolveEffectiveCodecProfile`.
- `--stage1-only`: Bypass Stage 2 closed-loop RopeTree, GlobalController, and Coupled DAG refinement.
- `--max-loop-iters` / `--bars-per-slice`: Bound Stage 2 adaptive dirty-slice MuseScore 4 render iterations.
- `--dna-db`, `--no-dna`, `--dna-styles`: Configure, disable, or shelf-filter (`baroque,classical,...`) Stage 3++ Song DNA Governor 1R.
- `--transkun-adapter` / `--yourmt3-adapter`: Load optional trained LoRA/MoE adapter checkpoints for neural transcription frontends.
- `--seed-midi`, `--no-mscz`, `--title`: Supply optional external AMT MIDI seed, write MusicXML-only without `.mscz`, or set score title metadata.
- `--urtext`, `--no-urtext`, `--red-notes`, `--no-red-notes`, `--red-note-playback {off,on}`: Opt-in Track-B editorial Urtext / advisory red-note controls (strictly disabled by default on Track-A Recovered-only runs). *(Legacy `--byok*` flags were removed with `engine/refiner/` in Wave 28.)*

## Mathematical Formulations & CLI Determinism Guarantees

The packaged entrypoint `savemymusic` (`engine.CLI:main`) enforces **stateless deterministic execution** across subcommands (`verify`, `calibrate`, `train-prior`, `recover`, `build-dna-universe`, `analyze-dna`). Given fixed audio bytes `X`, preset `P`, and configuration `C`, the **output symbolic hash** `H(G)` is strictly invariant across repeated runs:

$$
H\big(\text{recover}(X, P, C)_{t_1}\big) = H\big(\text{recover}(X, P, C)_{t_2}\big)
$$

- **Clean JSON Stdout Contract**: All neural checkpoint loaders (`inference_loader.py`) and diagnostic loggers route strictly to `sys.stderr`, guaranteeing valid machine-parseable JSON on `stdout` for `savemymusic verify` and `savemymusic recover`.

## Graphify Tree Observability

- **Architectural Layer**: **Core & Contracts**
- **Owned Tree Nodes**: `1` module(s) (`CLI.py`)
- **Graphify Community Membership**: `Community 78`, `Community 156`, `Community 193`
- **Live AST Footprint**: `14` Graphify symbol nodes, `131` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_CLI_py["CLI.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Config_py["Config.py (28)"]
  end
  OW_engine_CLI_py --> DN_engine_Config_py
```

### Upstream Callers & Importers (`engine/`)

- **Root entrypoint or top-level facade**: no upstream `engine/` callers outside this page.

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Config.py` | `28` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_cli_contracts.py` | `12` |
| `tests/test_conductor_rtree.py` | `3` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `3` |
| `tests/test_w4d2_02_ingress_and_physics.py` | `3` |
| `tests/test_export_roundtrip.py` | `2` |
| `tests/test_rope_tree.py` | `2` |
| `tests/test_t1_octave_urtext_and_audio_flow.py` | `2` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `2` |
| `tests/test_s09_urtext_dual_output.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/CLI.py` | `engine.CLI` | `494` | `13` | `C78` | `131` | `5` | `0` | `2` / `11` |

### `engine/CLI.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_EXTERNAL_CORPUS_DIR` | `L27` | `DATA_DIR / 'external_corpus'` |
| `_CODEC_CHOICES` | `L40` | `list(get_args(CodecProfileName))` |
| `_UNLIMITED_MAX_BARS` | `L41` | `1000000` |
| `_STAGE2_FLAGS` | `L42` | `('--max-loop-iters', '--bars-per-slice', '--dna-db', '--no-dna', '--urtext', '--no-urtext', '--red-notes', '--no-red-notes', '--red-note-playback')` |
| `_COMMAND_HANDLERS` | `L472` | `{'verify': _cmdVerify, 'calibrate': _cmdCalibrate, 'train-prior': _cmdTrainPrior, 'build-dna-universe': _cmdBuildDnaUniverse, 'analyze-dna': _cmdAnalyzeDna, 'recover': _cmdRecover}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_lazyAttr` | internal | `L55` | `2` | `(attrName, moduleName) -> Any` | - |
| `_nonNegativeInt` | internal | `L62` | `3` | `(raw) -> int` | - |
| `buildParser` | **public** | `L72` | `1` | `() -> argparse.ArgumentParser` | - |
| `_emitJson` | internal | `L240` | `2` | `(payload) -> None` | - |
| `_resolveValidBinary` | internal | `L245` | `4` | `(resolver, explicit, label) -> tuple[Path \| None, str \| None]` | - |
| `_cmdVerify` | internal | `L262` | `6` | `(args, _rawTokens) -> int` | - |
| `_cmdCalibrate` | internal | `L280` | `1` | `(args, _rawTokens) -> int` | - |
| `_cmdTrainPrior` | internal | `L305` | `1` | `(args, _rawTokens) -> int` | - |
| `_cmdBuildDnaUniverse` | internal | `L323` | `1` | `(args, _rawTokens) -> int` | - |
| `_cmdAnalyzeDna` | internal | `L352` | `13` | `(args, _rawTokens) -> int` | - |
| `_warnStage1IgnoredFlags` | internal | `L408` | `7` | `(args, rawTokens) -> None` | - |
| `_cmdRecover` | internal | `L422` | `9` | `(args, rawTokens) -> int` | - |
| `main` | **public** | `L482` | `3` | `(argv) -> int` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [02. Pipeline Orchestration](02-Pipeline-Orchestration.md) | Next: [04. Configuration & Presets](04-Configuration-And-Presets.md)
