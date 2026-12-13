from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import httpx

from pydantic import Field

from engine.Config import PROJECT_ROOT, RefinerConfig, _loadDotenv
from engine.refiner.Prompts import (
    SYSTEM_PROMPT,
    RefinerApplyReport,
    SymbolicPatchSet,
    applySymbolicPatches,
    assertZeroAudioEgress,
    buildSymbolicRefinerPayload,
)
from engine.Schema import CamelModel, CandidateNoteGraph, InstrumentationPreset, ResidualBar

if TYPE_CHECKING:
    from engine.dna.DNASolver import SongDNAProfile


class BYOKCallReceipt(CamelModel):
    """Verifiable live HTTP & reasoning telemetry receipt for BYOK calls (NEVER stores API keys)."""

    provider: str
    model: str
    endpointUrl: str
    httpStatus: int = 200
    responseId: str = ""
    latencyMs: float = 0.0
    payloadBytes: int = 0
    promptTokens: int = 0
    completionTokens: int = 0
    reasoningTokens: int = 0
    totalTokens: int = 0
    reasoningExcerpt: str = ""
    musicologistNotes: str = ""
    proposedRangeFixes: int = 0
    proposedPairedSwaps: int = 0
    proposedInpaintedNotes: int = 0
    proposedSpuriousDeletions: int = 0
    proposedExpressions: int = 0
    proposedPatchSet: dict = Field(default_factory=dict)
    applyReport: dict = Field(default_factory=dict)
    rollbackTriggered: bool = False
    rollbackReason: str = ""

BYOKProvider = Literal["deepseek", "openai", "gemini", "anthropic", "generic"]

_PROVIDER_ENV_VARS: dict[BYOKProvider, str] = {
    "deepseek": "DEEPSEEK_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "generic": "BYOK_API_KEY",
}

_DEFAULT_MODELS: dict[BYOKProvider, str] = {
    "deepseek": "deepseek-reasoner",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-3-5-haiku-latest",
    "generic": "gpt-4o-mini",
}

_PROVIDER_PRIORITY: tuple[BYOKProvider, ...] = ("deepseek", "openai", "gemini", "anthropic", "generic")


def _getEnvSecret(varName: str, envPath: Path | None = None) -> str | None:
    """Load an API key from process env or local .env without ever logging its value."""
    direct = os.environ.get(varName)
    if direct and direct.strip():
        return direct.strip()
    vals = _loadDotenv(envPath or (PROJECT_ROOT / ".env"))
    found = vals.get(varName)
    return found.strip() if found and found.strip() else None


def listConfiguredByokProviders(envPath: Path | None = None) -> list[BYOKProvider]:
    """Return provider names that have non-empty API keys configured (never returns key values)."""
    return [
        prov
        for prov in _PROVIDER_PRIORITY
        if _getEnvSecret(_PROVIDER_ENV_VARS[prov], envPath=envPath) is not None
    ]


def resolveByokProviderAndKey(
    preferred: Literal["auto", "deepseek", "openai", "gemini", "anthropic", "generic", "none"] = "auto",
    envPath: Path | None = None,
) -> tuple[BYOKProvider, str]:
    """Resolve active BYOK provider + secret key from environment or local `.env`."""
    if preferred == "none":
        raise RuntimeError("BYOK provider explicitly set to 'none'.")

    if preferred == "auto":
        for prov in _PROVIDER_PRIORITY:
            key = _getEnvSecret(_PROVIDER_ENV_VARS[prov], envPath=envPath)
            if key:
                return prov, key
        raise RuntimeError(
            "No BYOK API key found in environment or .env. "
            "Set DEEPSEEK_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY, or BYOK_API_KEY."
        )

    if preferred == "generic":
        for var in ("BYOK_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
            key = _getEnvSecret(var, envPath=envPath)
            if key:
                return "generic", key
        raise RuntimeError(
            "BYOK provider 'generic' selected, but none of BYOK_API_KEY / OPENAI_API_KEY / DEEPSEEK_API_KEY is set."
        )

    envVar = _PROVIDER_ENV_VARS[preferred]
    key = _getEnvSecret(envVar, envPath=envPath)
    if not key:
        raise RuntimeError(f"BYOK provider '{preferred}' selected, but {envVar} is not set.")
    return preferred, key


def _extractJsonObject(rawText: str) -> dict:
    """Robustly extract a JSON object even if the model wrapped it in markdown fences or minor syntax quirks."""
    cleaned = rawText.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("LLM response did not contain a valid JSON object.")
    snippet = cleaned[start : end + 1]
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        # Attempt safe mechanical cleanup: trailing commas & raw control chars inside strings
        repaired = re.sub(r",\s*([}\]])", r"\1", snippet)
        return json.loads(repaired, strict=False)


def _resolveModelName(
    provider: BYOKProvider,
    model: str | None,
    apiKey: str,
    envPath: Path | None,
) -> str:
    if provider == "generic" and model is None:
        envModel = _getEnvSecret("BYOK_MODEL", envPath=envPath)
        if envModel:
            return envModel
        if (
            _getEnvSecret("BYOK_BASE_URL", envPath=envPath) is None
            and _getEnvSecret("DEEPSEEK_API_KEY", envPath=envPath) == apiKey
        ):
            return "deepseek-reasoner"
        return _DEFAULT_MODELS["generic"]
    return model or _DEFAULT_MODELS[provider]


def _postWithRetry(
    client: httpx.Client,
    url: str,
    *,
    jsonBody: dict,
    headers: dict[str, str] | None = None,
    maxRetries: int = 2,
    hasTransport: bool = False,
) -> httpx.Response:
    lastExc: Exception | None = None
    for attempt in range(maxRetries + 1):
        try:
            resp = client.post(url, headers=headers, json=jsonBody)
            if resp.status_code in (429, 502, 503, 504) and attempt < maxRetries and not hasTransport:
                time.sleep(1.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadTimeout) as exc:
            lastExc = exc
            if attempt < maxRetries and not hasTransport:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"BYOK HTTPS request failed after retries: {lastExc}")


def _resolveOpenaiCompatUrl(
    provider: BYOKProvider,
    apiKey: str,
    baseUrl: str | None,
    envPath: Path | None,
) -> str:
    if provider == "generic":
        rawBase = (
            baseUrl
            or _getEnvSecret("BYOK_BASE_URL", envPath=envPath)
            or _getEnvSecret("OPENAI_BASE_URL", envPath=envPath)
        )
        if rawBase:
            cleanBase = rawBase.rstrip("/")
            return cleanBase if cleanBase.endswith("/chat/completions") else f"{cleanBase}/chat/completions"
        if _getEnvSecret("DEEPSEEK_API_KEY", envPath=envPath) == apiKey:
            return "https://api.deepseek.com/chat/completions"
        return "https://api.openai.com/v1/chat/completions"
    if provider == "deepseek":
        return "https://api.deepseek.com/chat/completions"
    return "https://api.openai.com/v1/chat/completions"


def _extractOpenaiUsage(data: dict) -> dict[str, int]:
    usage = data.get("usage") or {}
    compDetails = usage.get("completion_tokens_details") or {}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
        "reasoning_tokens": int(compDetails.get("reasoning_tokens", 0) or 0),
    }


def _callOpenaiCompat(
    client: httpx.Client,
    provider: BYOKProvider,
    apiKey: str,
    modelName: str,
    userMsg: str,
    temperature: float,
    baseUrl: str | None,
    envPath: Path | None,
    hasTransport: bool,
) -> tuple[str, dict]:
    url = _resolveOpenaiCompatUrl(provider, apiKey, baseUrl, envPath)
    headers = {
        "Authorization": f"Bearer {apiKey}",
        "Content-Type": "application/json",
    }
    body: dict = {
        "model": modelName,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": userMsg},
        ],
        "response_format": {"type": "json_object"},
    }
    # deepseek-reasoner (extra-high Chain-of-Thought reasoning):
    # allocate generous 8192 token budget and NEVER send `temperature`
    if modelName == "deepseek-reasoner":
        body["max_tokens"] = 8192
    else:
        body["temperature"] = temperature

    try:
        resp = _postWithRetry(
            client, url, headers=headers, jsonBody=body, hasTransport=hasTransport
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 400 and "response_format" in body:
            bodyNoRf = {k: v for k, v in body.items() if k != "response_format"}
            resp = _postWithRetry(
                client, url, headers=headers, jsonBody=bodyNoRf, hasTransport=hasTransport
            )
        else:
            raise
    data = resp.json()
    msgObj = data["choices"][0]["message"]
    reasoningText = str(msgObj.get("reasoning_content") or "")
    content = msgObj.get("content") or reasoningText or ""
    telemetry = {
        "endpoint_url": url,
        "http_status": int(resp.status_code),
        "response_id": str(data.get("id", "")),
        "reasoning_text": reasoningText,
        **_extractOpenaiUsage(data),
    }
    return content, telemetry


def _callGemini(
    client: httpx.Client,
    apiKey: str,
    modelName: str,
    userMsg: str,
    temperature: float,
    hasTransport: bool,
) -> tuple[str, dict]:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{modelName}:generateContent?key={apiKey}"
    )
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": userMsg}]}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }
    resp = _postWithRetry(client, url, jsonBody=body, hasTransport=hasTransport)
    data = resp.json()
    content = data["candidates"][0]["content"]["parts"][0]["text"]
    telemetry = {
        "endpoint_url": f"https://generativelanguage.googleapis.com/v1beta/models/{modelName}:generateContent",
        "http_status": int(resp.status_code),
        "response_id": "",
        "reasoning_text": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }
    return content, telemetry


def _callAnthropic(
    client: httpx.Client,
    apiKey: str,
    modelName: str,
    userMsg: str,
    temperature: float,
    hasTransport: bool,
) -> tuple[str, dict]:
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": apiKey,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    body = {
        "model": modelName,
        "max_tokens": 1536,
        "temperature": temperature,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": userMsg}],
    }
    resp = _postWithRetry(
        client, url, headers=headers, jsonBody=body, hasTransport=hasTransport
    )
    data = resp.json()
    content = "".join(
        block.get("text", "") for block in data.get("content", []) if block.get("type") == "text"
    )
    telemetry = {
        "endpoint_url": url,
        "http_status": int(resp.status_code),
        "response_id": str(data.get("id", "")),
        "reasoning_text": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }
    return content, telemetry


def _buildByokReceipt(
    provider: BYOKProvider,
    modelName: str,
    telemetry: dict,
    latencyMs: float,
    payloadBytes: int,
    patchSet: SymbolicPatchSet,
) -> BYOKCallReceipt:
    return BYOKCallReceipt(
        provider=provider,
        model=modelName,
        endpointUrl=telemetry["endpoint_url"],
        httpStatus=telemetry["http_status"],
        responseId=telemetry["response_id"],
        latencyMs=latencyMs,
        payloadBytes=payloadBytes,
        promptTokens=telemetry["prompt_tokens"],
        completionTokens=telemetry["completion_tokens"],
        reasoningTokens=telemetry["reasoning_tokens"],
        totalTokens=telemetry["total_tokens"],
        reasoningExcerpt=telemetry["reasoning_text"][:3000],
        musicologistNotes=patchSet.musicologistNotes,
        proposedRangeFixes=len(patchSet.rangeFixes),
        proposedPairedSwaps=len(patchSet.pairedSwapFixes),
        proposedInpaintedNotes=len(patchSet.inpaintedNotes),
        proposedSpuriousDeletions=len(patchSet.deleteSpuriousNotes),
        proposedExpressions=len(patchSet.expressions),
        proposedPatchSet=patchSet.model_dump(),
    )


def callByokSymbolicRefiner(
    payload: dict,
    provider: BYOKProvider,
    apiKey: str,
    model: str | None = None,
    timeoutSec: float = 45.0,
    temperature: float = 0.15,
    transport: httpx.BaseTransport | None = None,
    baseUrl: str | None = None,
    envPath: Path | None = None,
    receiptOut: list[BYOKCallReceipt] | None = None,
) -> SymbolicPatchSet:
    """
    Direct stateless HTTPS request to DeepSeek, OpenAI, Gemini, Anthropic, or any generic
    OpenAI-compatible endpoint using httpx.
    Enforces zero-audio-egress before sending and strict Pydantic validation on the response.
    When `receipt_out` list is provided, appends a verifiable `BYOKCallReceipt` (zero secrets).
    """
    assertZeroAudioEgress(payload)
    payloadBytes = len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    tCall0 = time.perf_counter()
    modelName = _resolveModelName(provider, model, apiKey, envPath)
    userMsg = (
        "Analyze this symbolic orchestral score context and return ONLY valid JSON matching "
        "SymbolicPatchSet:\n" + json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    )
    hasTransport = transport is not None

    with httpx.Client(timeout=timeoutSec, transport=transport) as client:
        if provider in ("deepseek", "openai", "generic"):
            content, telemetry = _callOpenaiCompat(
                client, provider, apiKey, modelName, userMsg,
                temperature, baseUrl, envPath, hasTransport,
            )
        elif provider == "gemini":
            content, telemetry = _callGemini(
                client, apiKey, modelName, userMsg, temperature, hasTransport
            )
        elif provider == "anthropic":
            content, telemetry = _callAnthropic(
                client, apiKey, modelName, userMsg, temperature, hasTransport
            )
        else:
            raise ValueError(f"Unsupported BYOK provider: {provider}")

    parsed = _extractJsonObject(content)
    patchSet = SymbolicPatchSet.model_validate(parsed)
    if receiptOut is not None:
        latencyMs = round((time.perf_counter() - tCall0) * 1000.0, 1)
        receiptOut.append(
            _buildByokReceipt(
                provider, modelName, telemetry, latencyMs, payloadBytes, patchSet
            )
        )
    return patchSet


def _hasEigenCandidates(eigenAnomalies: dict | None) -> bool:
    if not eigenAnomalies:
        return False
    return bool(
        eigenAnomalies.get("paired_swap_candidates")
        or eigenAnomalies.get("missing_note_candidates")
        or eigenAnomalies.get("spurious_note_candidates")
    )


def _callRefinerWithJsonRetry(
    payload: dict,
    provider: BYOKProvider,
    apiKey: str,
    rcfg: RefinerConfig,
    transport: httpx.BaseTransport | None,
    envPath: Path | None,
    localReceipts: list[BYOKCallReceipt],
) -> SymbolicPatchSet | None:
    maxAttempts = 2 if transport is None else 1
    for attempt in range(maxAttempts):
        try:
            return callByokSymbolicRefiner(
                payload=payload,
                provider=provider,
                apiKey=apiKey,
                model=rcfg.model,
                timeoutSec=rcfg.timeoutSec,
                temperature=0.0 if attempt > 0 else rcfg.temperature,
                transport=transport,
                baseUrl=rcfg.baseUrl,
                envPath=envPath,
                receiptOut=localReceipts,
            )
        except (json.JSONDecodeError, ValueError) as exc:
            # Never swallow zero-audio-egress security violations!
            if "Zero-audio-egress" in str(exc):
                raise
            if attempt + 1 >= maxAttempts:
                return None
            time.sleep(0.5)
    return None


def refineGraphByok(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    refinerCfg: RefinerConfig | None = None,
    flaggedBars: list[ResidualBar] | None = None,
    envPath: Path | None = None,
    transport: httpx.BaseTransport | None = None,
    songDna: SongDNAProfile | None = None,
    eigenAnomalies: dict | None = None,
    dnaHarmonicJudgments: list[dict] | None = None,
    motifAnchorComparisons: list[dict] | None = None,
    receiptOut: list[BYOKCallReceipt] | None = None,
) -> tuple[CandidateNoteGraph, RefinerApplyReport, BYOKProvider | None]:
    """Stage 3C + DNA + Eigen + Motif-Guided symbolic BYOK coordinator."""
    rcfg = refinerCfg or RefinerConfig()
    if not rcfg.enabled or rcfg.provider == "none":
        return graph, RefinerApplyReport(), None

    payload = buildSymbolicRefinerPayload(
        graph=graph,
        preset=preset,
        flaggedBars=flaggedBars,
        maxFlaggedBars=rcfg.maxFlaggedBars,
        songDna=songDna,
        eigenAnomalies=eigenAnomalies,
        dnaHarmonicJudgments=dnaHarmonicJudgments,
        motifAnchorComparisons=motifAnchorComparisons,
    )
    if not payload["out_of_range_notes"] and not payload["flagged_bars"] and not _hasEigenCandidates(eigenAnomalies):
        return graph, RefinerApplyReport(), None

    provider, apiKey = resolveByokProviderAndKey(rcfg.provider, envPath=envPath)
    localReceipts: list[BYOKCallReceipt] = []
    patchSet = _callRefinerWithJsonRetry(
        payload, provider, apiKey, rcfg, transport, envPath, localReceipts
    )
    if patchSet is None:
        return graph, RefinerApplyReport(), provider
    updated, report = applySymbolicPatches(
        graph=graph,
        preset=preset,
        patchSet=patchSet,
        flaggedBars=flaggedBars,
        songDna=songDna,
        eigenAnomalies=eigenAnomalies,
    )
    if receiptOut is not None and localReceipts:
        rec = localReceipts[-1].model_copy(update={"applyReport": report.model_dump()})
        receiptOut.append(rec)
    return updated, report, provider
