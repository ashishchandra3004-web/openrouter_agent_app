"""OpenRouter LLM client wrapper with rate-limit retries and model fallbacks."""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from backend.config_loader import LLMConfig

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS_URL = f"{OPENROUTER_BASE_URL}/models"
_MODEL_CACHE_TTL_SECONDS = 300.0
_model_cache: dict[str, Any] = {"expires_at": 0.0, "models": []}


class FreeModelInfo(BaseModel):
    id: str
    name: str
    context_length: Optional[int] = None
    supports_tools: bool = False


def _is_zero_cost(pricing: Dict[str, Any]) -> bool:
    """Return True when prompt, completion, and request pricing are all zero."""
    if not isinstance(pricing, dict):
        return False
    for key in ("prompt", "completion"):
        try:
            if float(pricing.get(key, -1)) != 0.0:
                return False
        except (TypeError, ValueError):
            return False
    req = pricing.get("request", "0")
    try:
        return float(req) == 0.0
    except (TypeError, ValueError):
        return False


def fetch_free_models(
    force_refresh: bool = False,
    get_fn: Callable[..., Any] = httpx.get,
    now_fn: Callable[[], float] = time.monotonic,
) -> List[FreeModelInfo]:
    """Fetch currently available free models from OpenRouter's public catalog."""
    now = now_fn()
    if not force_refresh and _model_cache["models"] and now < _model_cache["expires_at"]:
        return list(_model_cache["models"])

    default_router = FreeModelInfo(
        id="openrouter/free",
        name="OpenRouter Free Auto-Router",
        supports_tools=True,
    )

    try:
        resp = get_fn(OPENROUTER_MODELS_URL, timeout=10.0)
        resp.raise_for_status()
        raw_models = resp.json().get("data", [])
    except Exception:
        return [default_router]

    free_models: List[FreeModelInfo] = [default_router]
    seen = {"openrouter/free"}

    for item in raw_models:
        model_id = item.get("id")
        if not model_id or model_id in seen:
            continue
        pricing = item.get("pricing") or {}
        if not (model_id.endswith(":free") or _is_zero_cost(pricing)):
            continue
        seen.add(model_id)
        params = item.get("supported_parameters") or []
        free_models.append(
            FreeModelInfo(
                id=model_id,
                name=item.get("name") or model_id,
                context_length=item.get("context_length"),
                supports_tools="tools" in params,
            )
        )

    free_models[1:] = sorted(free_models[1:], key=lambda m: m.name.lower())
    _model_cache["models"] = free_models
    _model_cache["expires_at"] = now + _MODEL_CACHE_TTL_SECONDS
    return list(free_models)


def get_client(api_key: Optional[str] = None) -> OpenAI:
    """Create an OpenAI-compatible client pointed at OpenRouter."""
    key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=key,
        default_headers={
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "OpenRouter Free Agent Starter",
        },
    )


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for rate-limit (429) or transient upstream (5xx) errors."""
    text = str(exc)
    status = getattr(exc, "status_code", None)
    return status in {429, 502, 503, 504} or "429" in text or "rate limit" in text.lower()


def _candidate_models(llm_config: LLMConfig, model_override: Optional[str]) -> List[str]:
    """Build an ordered, deduplicated list of candidate models to try."""
    raw = [model_override] if model_override else [llm_config.default_model]
    raw.extend(llm_config.fallback_models)
    seen: set[str] = set()
    ordered: List[str] = []
    for item in raw:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _create_completion(
    messages: List[Dict[str, Any]],
    llm_config: LLMConfig,
    tools: Optional[List[Dict[str, Any]]] = None,
    model_override: Optional[str] = None,
    stream: bool = False,
    client: Optional[OpenAI] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Any, str]:
    """Call OpenRouter with exponential-backoff retries and fallback models."""
    active_client = client or get_client()
    candidates = _candidate_models(llm_config, model_override)
    last_error: Optional[Exception] = None

    for model in candidates:
        for attempt in range(llm_config.max_retries):
            try:
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": llm_config.temperature,
                    "max_tokens": llm_config.max_tokens,
                    "stream": stream,
                }
                if tools:
                    kwargs["tools"] = tools
                response = active_client.chat.completions.create(**kwargs)
                return response, model
            except Exception as exc:
                last_error = exc
                if _is_retryable_error(exc) and attempt < llm_config.max_retries - 1:
                    delay = llm_config.retry_backoff_seconds ** attempt
                    sleep_fn(delay)
                    continue
                break

    raise RuntimeError(f"OpenRouter request failed across models {candidates}: {last_error}") from last_error


def chat_completion(
    messages: List[Dict[str, Any]],
    llm_config: LLMConfig,
    tools: Optional[List[Dict[str, Any]]] = None,
    model_override: Optional[str] = None,
    client: Optional[OpenAI] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Any, str]:
    """Call OpenRouter synchronously (non-streaming) with retries and fallbacks."""
    return _create_completion(
        messages=messages,
        llm_config=llm_config,
        tools=tools,
        model_override=model_override,
        stream=False,
        client=client,
        sleep_fn=sleep_fn,
    )


def stream_chat_completion(
    messages: List[Dict[str, Any]],
    llm_config: LLMConfig,
    tools: Optional[List[Dict[str, Any]]] = None,
    model_override: Optional[str] = None,
    client: Optional[OpenAI] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Any, str]:
    """Call OpenRouter with streaming enabled, retries, and fallback models."""
    return _create_completion(
        messages=messages,
        llm_config=llm_config,
        tools=tools,
        model_override=model_override,
        stream=True,
        client=client,
        sleep_fn=sleep_fn,
    )
