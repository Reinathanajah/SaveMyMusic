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

This engineering reference page governs the **global SaveMyMusic codebase tree** tracked by **Graphify** (`8684` AST nodes, `32175` directed edges, `200` Leiden communities, **`0` circular imports**).

### Top-10 Architectural God Nodes (Live Graphify Centrality)

| Rank | Symbol | Owning Module | Community | Edges | Owning Wiki Page |
|---:|---|---|---|---:|---|
| `1` | `NoteEvent` | `engine/Schema.py` (`L136`) | `Community 6` | `1112` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L304`) | `Community 165` | `695` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `CQTConfig` | `engine/Config.py` (`L209`) | `Community 12` | `449` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `4` | `InstrumentationPreset` | `engine/Schema.py` (`L56`) | `Community 191` | `384` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `5` | `loadPreset()` | `engine/Config.py` (`L193`) | `Community 165` | `360` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `6` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 165` | `304` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `7` | `Config.py` | `engine/Config.py` (`L1`) | `Community 165` | `207` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `8` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L45`) | `Community 40` | `188` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `9` | `HallAcousticProfile` | `engine/ingress/HallReverb.py` (`L18`) | `Community 38` | `168` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `10` | `EngineConfig` | `engine/Config.py` (`L401`) | `Community 148` | `149` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [47. External Corpus Builder & Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) | Next: [49. BYOK Patch Applier & Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md)
