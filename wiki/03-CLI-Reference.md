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
- **Graphify Community Membership**: `Community 37`, `Community 121`, `Community 190`
- **Live AST Footprint**: `14` Graphify symbol nodes, `128` incident edges, **`0` circular imports**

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
| `tests/test_export_roundtrip.py` | `2` |
| `tests/test_rope_tree.py` | `2` |
| `tests/test_t1_octave_urtext_and_audio_flow.py` | `2` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `2` |
| `tests/test_s09_urtext_dual_output.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/CLI.py` | `engine.CLI` | `490` | `13` | `C37` | `128` | `5` | `0` | `2` / `11` |

### `engine/CLI.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_EXTERNAL_CORPUS_DIR` | `L27` | `DATA_DIR / 'external_corpus'` |
| `_CODEC_CHOICES` | `L40` | `list(get_args(CodecProfileName))` |
| `_UNLIMITED_MAX_BARS` | `L41` | `1000000` |
| `_STAGE2_FLAGS` | `L42` | `('--max-loop-iters', '--bars-per-slice', '--dna-db', '--no-dna', '--urtext', '--no-urtext', '--red-notes', '--no-red-notes', '--red-note-playback')` |
| `_COMMAND_HANDLERS` | `L468` | `{'verify': _cmdVerify, 'calibrate': _cmdCalibrate, 'train-prior': _cmdTrainPrior, 'build-dna-universe': _cmdBuildDnaUniverse, 'analyze-dna': _cmdAnalyzeDna, 'recover': _cmdRecover}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_lazyAttr` | internal | `L55` | `2` | `(attrName, moduleName) -> Any` | - |
| `_nonNegativeInt` | internal | `L62` | `3` | `(raw) -> int` | - |
| `buildParser` | **public** | `L72` | `1` | `() -> argparse.ArgumentParser` | - |
| `_emitJson` | internal | `L236` | `2` | `(payload) -> None` | - |
| `_resolveValidBinary` | internal | `L241` | `4` | `(resolver, explicit, label) -> tuple[Path \| None, str \| None]` | - |
| `_cmdVerify` | internal | `L258` | `6` | `(args, _rawTokens) -> int` | - |
| `_cmdCalibrate` | internal | `L276` | `1` | `(args, _rawTokens) -> int` | - |
| `_cmdTrainPrior` | internal | `L301` | `1` | `(args, _rawTokens) -> int` | - |
| `_cmdBuildDnaUniverse` | internal | `L319` | `1` | `(args, _rawTokens) -> int` | - |
| `_cmdAnalyzeDna` | internal | `L348` | `13` | `(args, _rawTokens) -> int` | - |
| `_warnStage1IgnoredFlags` | internal | `L404` | `7` | `(args, rawTokens) -> None` | - |
| `_cmdRecover` | internal | `L418` | `9` | `(args, rawTokens) -> int` | - |
| `main` | **public** | `L478` | `3` | `(argv) -> int` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [02. Pipeline Orchestration](02-Pipeline-Orchestration.md) | Next: [04. Configuration & Presets](04-Configuration-And-Presets.md)
