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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/refiner/Prompts.py` | `engine.refiner.Prompts` | 338 | 10 | 7 | 7 |
| `engine/refiner/LLMClient.py` | `engine.refiner.LLMClient` | 543 | 10 | 1 | 16 |
| `engine/refiner/__init__.py` | `engine.refiner` | 33 | 0 | 0 | 0 |

### `engine/refiner/Prompts.py`
**Constants:** `SYSTEM_PROMPT`

#### Classes & Data Contracts

- **`RangeFixPatch(CamelModel)`**
  - Fields: `noteIndex`, `instrumentId`, `oldMidiPitch`, `newMidiPitch`, `reason`
- **`InpaintNotePatch(CamelModel)`**
  - Fields: `measureNumber`, `instrumentId`, `midiPitch`, `onsetSec`, `offsetSec`, `dynamic`, `reason`
- **`ExpressionTextPatch(CamelModel)`**
  - Fields: `measureNumber`, `instrumentId`, `text`, `reason`
- **`DeleteNotePatch(CamelModel)`**
  - Fields: `noteIndex`, `instrumentId`, `midiPitch`, `reason`
- **`PairedSwapPatch(CamelModel)`**: Surgical +-1 semitone or +-12 octave pitch swap strictly from HotSpectralDB paired candidates.
  - Fields: `noteIndex`, `instrumentId`, `oldMidiPitch`, `newMidiPitch`, `swapKind`, `reason`
- **`SymbolicPatchSet(CamelModel)`**: Strict Pydantic contract for symbolic-only BYOK orchestral refinements.
  - Fields: `rangeFixes`, `pairedSwapFixes`, `inpaintedNotes`, `deleteSpuriousNotes`, `expressions`, `musicologistNotes`
- **`RefinerApplyReport(CamelModel)`**
  - Fields: `rangeFixesApplied`, `pairedSwapsApplied`, `inpaintedNotesAdded`, `spuriousNotesDeleted`, `expressionsAdded`, `rejectedPatches`, `dnaOvercorrectionsBlocked`
  - Methods: `totalApplied()`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `assertZeroAudioEgress` | `(payload)` -> `None` | 2 | Hard security guard ensuring zero raw audio, PCM, or spectrogram bytes ever leave localhost. |
| `buildSymbolicRefinerPayload` | `(graph, preset, flaggedBars, maxFlaggedBars, songDna, eigenAnomalies, ...)` -> `dict[str, Any]` | 6 | Serialize ONLY compact symbolic score metadata, out-of-range notes, and flagged bars. |

### `engine/refiner/LLMClient.py`
#### Classes & Data Contracts

- **`BYOKCallReceipt(CamelModel)`**: Verifiable live HTTP & reasoning telemetry receipt for BYOK calls (NEVER stores API keys).
  - Fields: `provider`, `model`, `endpointUrl`, `httpStatus`, `responseId`, `latencyMs`, `payloadBytes`, `promptTokens`, `completionTokens`, `reasoningTokens`, `totalTokens`, `reasoningExcerpt`, `musicologistNotes`, `proposedRangeFixes`, `proposedPairedSwaps`, `proposedInpaintedNotes`, `proposedSpuriousDeletions`, `proposedExpressions` *(+4 more)*

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `listConfiguredByokProviders` | `(envPath)` -> `list[BYOKProvider]` | 2 | Return provider names that have non-empty API keys configured (never returns key values). |
| `resolveByokProviderAndKey` | `(preferred, envPath)` -> `tuple[BYOKProvider, str]` | 9 | Resolve active BYOK provider + secret key from environment or local `.env`. |
| `callByokSymbolicRefiner` | `(payload, provider, apiKey, model, timeoutSec, temperature, ...)` -> `SymbolicPatchSet` | 6 | Direct stateless HTTPS request to DeepSeek, OpenAI, Gemini, Anthropic, or any generic |
| `refineGraphByok` | `(graph, preset, refinerCfg, flaggedBars, envPath, transport, ...)` | 10 | Stage 3C + DNA + Eigen + Motif-Guided symbolic BYOK coordinator. |

### `engine/refiner/__init__.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [47. External Corpus Builder & Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) | Next: [49. BYOK Patch Applier & Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md)
