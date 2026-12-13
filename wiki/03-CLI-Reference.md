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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/CLI.py` | `engine.CLI` | 298 | 12 | 0 | 2 |

### `engine/CLI.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `main` | `(argv)` -> `int` | 12 | Internal pipeline helper. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [02. Pipeline Orchestration](02-Pipeline-Orchestration.md) | Next: [04. Configuration & Presets](04-Configuration-And-Presets.md)
