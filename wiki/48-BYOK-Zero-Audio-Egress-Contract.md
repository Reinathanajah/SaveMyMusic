# 48. BYOK Zero-Audio-Egress Contract & Stateless HTTPS Client

> Strict symbolic-only serialization (`Prompts.py`) and direct stateless HTTPS client (`LLMClient.py`) for DeepSeek, OpenAI, Gemini, Anthropic, and generic endpoints.

## Hard Zero-Audio-Egress Security Boundary

Stage 3C (BYOK Symbolic Musicologist) is **100% optional** (`--byok`) and enforces a hard programmatic firewall before every network call:

```mermaid
flowchart LR
  G["CandidateNoteGraph + Flagged Bars + Eigen/DNA Context"] --> SER["buildSymbolicRefinerPayload (symbolic JSON only)"]
  SER --> FW["assertZeroAudioEgress (recursive key + size + binary guard)"]
  FW -- Rejects PCM/WAV/CQT/bytes --> ERR["ValueError: Audio egress blocked"]
  FW -- Clean symbolic JSON --> HTTP["httpx.Client direct HTTPS (local .env key)"]
  HTTP --> VAL["Pydantic SymbolicPatchSet strict schema validation + JSON repair"]
```

### Supported Providers (`LLMClient.py`)

| Provider Key | Environment Variable(s) | Default Endpoint |
|---|---|---|
| `deepseek` | `DEEPSEEK_API_KEY` | `https://api.deepseek.com/chat/completions` |
| `openai` | `OPENAI_API_KEY` | `https://api.openai.com/v1/chat/completions` |
| `gemini` | `GEMINI_API_KEY` | Google Generative Language REST endpoint |
| `anthropic` | `ANTHROPIC_API_KEY` | `https://api.anthropic.com/v1/messages` |
| `generic` | `BYOK_API_KEY` + `BYOK_BASE_URL` (+ optional `BYOK_MODEL`) | Any OpenAI-compatible local/remote server |

API keys are read strictly from local process environment or `.env` (`.gitignore`d) and are never logged, persisted to receipts, or transmitted anywhere except the chosen provider's HTTPS authorization header.

## Mathematical Formulations & Zero-Audio-Egress Privacy Boundary

`LLMClient.py` and `Prompts.py` enforce a **strict information-theoretic firewall**: only compact symbolic JSON (`payload_sym`) for **high-residual flagged bars** (`r_m >= tau_flag`) crosses HTTPS directly to the user's chosen provider (`OpenAI`, `Gemini`, `Anthropic`, `DeepSeek`):

$$
\text{Egress}(G, y_{\text{obs}}) = \text{JSON}\big(\{m \mid r_m \ge \tau_{\text{flag}}\}\big), \qquad I(\text{Egress};\; y_{\text{raw}}) = 0 \text{ bytes transmitted}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 6: BYOK Symbolic Refiner**
- **Owned Tree Nodes**: `3` module(s) (`LLMClient.py, Prompts.py, __init__.py`)
- **Graphify Community Membership**: `Community 6`, `Community 20`, `Community 23`, `Community 82`, `Community 119`
- **Live AST Footprint**: `35` Graphify symbol nodes, `431` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_refiner_PatchApplier_py["PatchApplier.py (26)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (8)"]
    UP_engine_dna_Benchmark_py["Benchmark.py (8)"]
    UP_engine_CLI_py["CLI.py (3)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_refiner_LLMClient_py["LLMClient.py"]
    OW_engine_refiner_Prompts_py["Prompts.py"]
    OW_engine_refiner___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (32)"]
    DN_engine_dna_DNASolver_py["DNASolver.py (7)"]
    DN_engine_Config_py["Config.py (6)"]
    DN_engine_dna_DNABridge_py["DNABridge.py (2)"]
    DN_engine_refiner_PatchApplier_py["PatchApplier.py (1)"]
  end
  UP_engine_PipelineRefinement_py --> OW_engine_refiner_LLMClient_py
  OW_engine_refiner___init___py --> OW_engine_refiner_LLMClient_py
  UP_engine_CLI_py --> OW_engine_refiner_LLMClient_py
  UP_engine_dna_Benchmark_py --> OW_engine_refiner_LLMClient_py
  UP_engine_PipelineRMSExport_py --> OW_engine_refiner_LLMClient_py
  OW_engine_refiner_LLMClient_py --> DN_engine_Schema_py
  OW_engine_refiner_LLMClient_py --> DN_engine_Config_py
  OW_engine_refiner_LLMClient_py --> DN_engine_dna_DNASolver_py
  UP_engine_refiner_PatchApplier_py --> OW_engine_refiner_Prompts_py
  OW_engine_refiner_LLMClient_py --> OW_engine_refiner_Prompts_py
  OW_engine_refiner___init___py --> OW_engine_refiner_Prompts_py
  UP_engine_dna_Benchmark_py --> OW_engine_refiner_Prompts_py
  OW_engine_refiner_Prompts_py --> DN_engine_Schema_py
  OW_engine_refiner_Prompts_py --> DN_engine_dna_DNASolver_py
  OW_engine_refiner_Prompts_py --> DN_engine_dna_DNABridge_py
  OW_engine_refiner_Prompts_py --> DN_engine_refiner_PatchApplier_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/refiner/PatchApplier.py` | `26` | [49-BYOK-Symbolic-Patch-Applier-And-Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md) |
| `engine/PipelineRefinement.py` | `8` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/Benchmark.py` | `8` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/CLI.py` | `3` | [03-CLI-Reference](03-CLI-Reference.md) |
| `engine/PipelineRMSExport.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `32` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/dna/DNASolver.py` | `7` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/Config.py` | `6` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/dna/DNABridge.py` | `2` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/refiner/PatchApplier.py` | `1` | [49-BYOK-Symbolic-Patch-Applier-And-Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_refiner.py` | `23` |
| `tests/test_dna_part_d.py` | `17` |
| `tests/test_all_features_and_byok_isolated.py` | `14` |
| `tests/test_transition_step4_eigen_newton_byok.py` | `12` |
| `tests/test_sprint10_dna_byok_closedloop_rms.py` | `11` |
| `tests/test_real_world_blind_benchmarks.py` | `7` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `7` |
| `tests/test_dna_part_e_benchmark.py` | `3` |
| `tests/test_full_e2e_live_cli.py` | `3` |
| `tests/test_unit1g_full_fase1_winter_wind.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/refiner/LLMClient.py` | `engine.refiner.LLMClient` | `543` | `10` | `C20` | `219` | `3` | `1` | `4` / `12` |
| `engine/refiner/Prompts.py` | `engine.refiner.Prompts` | `338` | `10` | `C82` | `199` | `2` | `7` | `2` / `5` |
| `engine/refiner/__init__.py` | `engine.refiner` | `33` | `0` | `C82` | `13` | `0` | `0` | `0` / `0` |

### `engine/refiner/LLMClient.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PROVIDER_ENV_VARS` | `L57` | `{'deepseek': 'DEEPSEEK_API_KEY', 'openai': 'OPENAI_API_KEY', 'gemini': 'GEMINI_API_KEY', 'anthropic': 'ANTHROPIC_API_KEY', 'generic': 'BYOK_API_KEY'}` |
| `_DEFAULT_MODELS` | `L65` | `{'deepseek': 'deepseek-reasoner', 'openai': 'gpt-4o-mini', 'gemini': 'gemini-2.5-flash', 'anthropic': 'claude-3-5-haiku-latest', 'generic': 'gpt-4o-mini'}` |
| `_PROVIDER_PRIORITY` | `L73` | `('deepseek', 'openai', 'gemini', 'anthropic', 'generic')` |

#### Classes & Complete Data Contracts

##### `BYOKCallReceipt(CamelModel)` (`L29`) — Verifiable live HTTP & reasoning telemetry receipt for BYOK calls (NEVER stores API keys).

| Field | Type | Default |
|---|---|---|
| `provider` | `str` | `-` |
| `model` | `str` | `-` |
| `endpointUrl` | `str` | `-` |
| `httpStatus` | `int` | `200` |
| `responseId` | `str` | `''` |
| `latencyMs` | `float` | `0.0` |
| `payloadBytes` | `int` | `0` |
| `promptTokens` | `int` | `0` |
| `completionTokens` | `int` | `0` |
| `reasoningTokens` | `int` | `0` |
| `totalTokens` | `int` | `0` |
| `reasoningExcerpt` | `str` | `''` |
| `musicologistNotes` | `str` | `''` |
| `proposedRangeFixes` | `int` | `0` |
| `proposedPairedSwaps` | `int` | `0` |
| `proposedInpaintedNotes` | `int` | `0` |
| `proposedSpuriousDeletions` | `int` | `0` |
| `proposedExpressions` | `int` | `0` |
| `proposedPatchSet` | `dict` | `Field(default_factory=dict)` |
| `applyReport` | `dict` | `Field(default_factory=dict)` |
| `rollbackTriggered` | `bool` | `False` |
| `rollbackReason` | `str` | `''` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_getEnvSecret` | internal | `L76` | `6` | `(varName, envPath) -> str \| None` | Load an API key from process env or local .env without ever logging its value. |
| `listConfiguredByokProviders` | **public** | `L86` | `3` | `(envPath) -> list[BYOKProvider]` | Return provider names that have non-empty API keys configured (never returns key values). |
| `resolveByokProviderAndKey` | **public** | `L95` | `9` | `(preferred, envPath) -> tuple[BYOKProvider, str]` | Resolve active BYOK provider + secret key from environment or local `.env`. |
| `_extractJsonObject` | internal | `L129` | `6` | `(rawText) -> dict` | Robustly extract a JSON object even if the model wrapped it in markdown fences or minor syntax quirks. |
| `_resolveModelName` | internal | `L148` | `7` | `(provider, model, apiKey, envPath) -> str` | - |
| `_postWithRetry` | internal | `L167` | `8` | `(client, url, *, jsonBody, headers, maxRetries, hasTransport) -> httpx.Response` | - |
| `_resolveOpenaiCompatUrl` | internal | `L194` | `8` | `(provider, apiKey, baseUrl, envPath) -> str` | - |
| `_extractOpenaiUsage` | internal | `L217` | `7` | `(data) -> dict[str, int]` | - |
| `_callOpenaiCompat` | internal | `L228` | `10` | `(client, provider, apiKey, modelName, userMsg, temperature, baseUrl, envPath, hasTransport)...` | - |
| `_callGemini` | internal | `L285` | `1` | `(client, apiKey, modelName, userMsg, temperature, hasTransport) -> tuple[str, dict]` | - |
| `_callAnthropic` | internal | `L321` | `3` | `(client, apiKey, modelName, userMsg, temperature, hasTransport) -> tuple[str, dict]` | - |
| `_buildByokReceipt` | internal | `L362` | `1` | `(provider, modelName, telemetry, latencyMs, payloadBytes, patchSet) -> BYOKCallReceipt` | - |
| `callByokSymbolicRefiner` | **public** | `L393` | `5` | `(payload, provider, apiKey, model, timeoutSec, temperature, transport, baseUrl, envPath, rec...` | Direct stateless HTTPS request to DeepSeek, OpenAI, Gemini, Anthropic, or any generic OpenAI-compatible endpoint using httpx. |
| `_hasEigenCandidates` | internal | `L450` | `4` | `(eigenAnomalies) -> bool` | - |
| `_callRefinerWithJsonRetry` | internal | `L460` | `7` | `(payload, provider, apiKey, rcfg, transport, envPath, localReceipts) -> SymbolicPatchSet \|...` | - |
| `refineGraphByok` | **public** | `L494` | `10` | `(graph, preset, refinerCfg, flaggedBars, envPath, transport, songDna, eigenAnomalies, dnaHar...` | Stage 3C + DNA + Eigen + Motif-Guided symbolic BYOK coordinator. |

### `engine/refiner/Prompts.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `SYSTEM_PROMPT` | `L95` | `'You are an expert orchestral engraver and musicologist assisting SaveMyMusic, a local score recovery engine.\nYou receive ONLY compact symbolic JSON describing:\n1. Score metadata (tempo, meter, key, instrument playa...` |
| `_FORBIDDEN_AUDIO_KEYS` | `L141` | `{'audio', 'pcm', 'wav', 'waveform', 'samples', 'audio_base64', 'raw_audio', 'spectrogram', 'cqt_matrix'}` |

#### Classes & Complete Data Contracts

##### `RangeFixPatch(CamelModel)` (`L21`)

| Field | Type | Default |
|---|---|---|
| `noteIndex` | `int` | `Field(ge=0)` |
| `instrumentId` | `str` | `-` |
| `oldMidiPitch` | `int` | `Field(ge=21, le=108)` |
| `newMidiPitch` | `int` | `Field(ge=21, le=108)` |
| `reason` | `str` | `''` |

##### `InpaintNotePatch(CamelModel)` (`L29`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `instrumentId` | `str` | `-` |
| `midiPitch` | `int` | `Field(ge=21, le=108)` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `dynamic` | `Literal['pp', 'p', 'mp', 'mf', 'f', 'ff']` | `'mf'` |
| `reason` | `str` | `''` |

##### `ExpressionTextPatch(CamelModel)` (`L39`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `instrumentId` | `str` | `'all'` |
| `text` | `str` | `Field(min_length=1, max_length=48)` |
| `reason` | `str` | `''` |

##### `DeleteNotePatch(CamelModel)` (`L46`)

| Field | Type | Default |
|---|---|---|
| `noteIndex` | `int` | `Field(ge=0)` |
| `instrumentId` | `str` | `-` |
| `midiPitch` | `int` | `Field(ge=21, le=108)` |
| `reason` | `str` | `''` |

##### `PairedSwapPatch(CamelModel)` (`L53`) — Surgical +-1 semitone or +-12 octave pitch swap strictly from HotSpectralDB paired candidates.

| Field | Type | Default |
|---|---|---|
| `noteIndex` | `int` | `Field(ge=0)` |
| `instrumentId` | `str` | `-` |
| `oldMidiPitch` | `int` | `Field(ge=21, le=108)` |
| `newMidiPitch` | `int` | `Field(ge=21, le=108)` |
| `swapKind` | `Literal['semitone', 'octave']` | `'semitone'` |
| `reason` | `str` | `''` |

##### `SymbolicPatchSet(CamelModel)` (`L64`) — Strict Pydantic contract for symbolic-only BYOK orchestral refinements.

| Field | Type | Default |
|---|---|---|
| `rangeFixes` | `list[RangeFixPatch]` | `Field(default_factory=list)` |
| `pairedSwapFixes` | `list[PairedSwapPatch]` | `Field(default_factory=list)` |
| `inpaintedNotes` | `list[InpaintNotePatch]` | `Field(default_factory=list)` |
| `deleteSpuriousNotes` | `list[DeleteNotePatch]` | `Field(default_factory=list)` |
| `expressions` | `list[ExpressionTextPatch]` | `Field(default_factory=list)` |
| `musicologistNotes` | `str` | `''` |

##### `RefinerApplyReport(CamelModel)` (`L75`)

| Field | Type | Default |
|---|---|---|
| `rangeFixesApplied` | `int` | `0` |
| `pairedSwapsApplied` | `int` | `0` |
| `inpaintedNotesAdded` | `int` | `0` |
| `spuriousNotesDeleted` | `int` | `0` |
| `expressionsAdded` | `int` | `0` |
| `rejectedPatches` | `int` | `0` |
| `dnaOvercorrectionsBlocked` | `int` | `0` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `totalApplied` | **public** | `L85` | `1` | `() -> int` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_walkAudioEgress` | internal | `L154` | `10` | `(obj, path) -> None` | - |
| `assertZeroAudioEgress` | **public** | `L169` | `2` | `(payload) -> None` | Hard security guard ensuring zero raw audio, PCM, or spectrogram bytes ever leave localhost. |
| `_collectOutOfRangeNotes` | internal | `L178` | `4` | `(graph, instMap) -> list[dict[str, Any]]` | - |
| `_collectContextNotes` | internal | `L200` | `8` | `(graph, topFlagged, hasOutOfRange) -> list[dict[str, Any]]` | - |
| `_buildScoreMetadata` | internal | `L233` | `4` | `(graph, preset) -> dict[str, Any]` | - |
| `_attachOptionalContext` | internal | `L258` | `6` | `(payload, topFlagged, songDna, eigenAnomalies, dnaHarmonicJudgments, motifAnchorComparisons)...` | - |
| `buildSymbolicRefinerPayload` | **public** | `L281` | `7` | `(graph, preset, flaggedBars, maxFlaggedBars, songDna, eigenAnomalies, dnaHarmonicJudgments,...` | Serialize ONLY compact symbolic score metadata, out-of-range notes, and flagged bars. |

### `engine/refiner/__init__.py`

**Package Re-Exports**:

- From `engine.refiner.LLMClient`: `BYOKProvider`, `callByokSymbolicRefiner`, `listConfiguredByokProviders`, `refineGraphByok`, `resolveByokProviderAndKey`
- From `engine.refiner.Prompts`: `ExpressionTextPatch`, `InpaintNotePatch`, `RangeFixPatch`, `RefinerApplyReport`, `SymbolicPatchSet`, `applySymbolicPatches`, `assertZeroAudioEgress`, `buildSymbolicRefinerPayload`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [47. External Corpus Builder & Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) | Next: [49. BYOK Patch Applier & Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md)
