"""Access the GoModel APIs used by token budgeting and run accounting."""

import asyncio
import hashlib
import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger

GOMODEL_MODEL_PREFIX = "gomodel/"

class GoModelError(ValueError):
    """Signal an unavailable or malformed GoModel response."""


@dataclass(frozen=True)
class GoModelModelMetadata:
    """The subset of GoModel model metadata used for prompt budgeting."""

    context_window: int = 0
    max_output_tokens: int = 0
    capabilities: dict[str, bool] = field(default_factory=dict)
    categories: tuple[str, ...] = ()


_metadata_cache: dict[tuple[str, str, str], GoModelModelMetadata] = {}
_metadata_cache_lock = Lock()


def is_gomodel_model(model) -> bool:
    """Identify models routed through an explicitly configured GoModel gateway."""
    if not isinstance(model, str) or not model.strip():
        return False
    if model.startswith(GOMODEL_MODEL_PREFIX):
        return True
    try:
        settings = get_settings()
        api_base = settings.get("GOMODEL.API_BASE", None) or os.environ.get("GOMODEL_API_BASE")
    except Exception:
        return False
    return isinstance(api_base, str) and bool(api_base.strip())


def _model_id(model: str) -> str:
    if not is_gomodel_model(model):
        raise GoModelError("Model ID is required")
    model_id = model.strip().removeprefix(GOMODEL_MODEL_PREFIX)
    if not model_id:
        raise GoModelError("GoModel model ID was not resolved")
    return model_id


def _request_route() -> tuple[str, str | None, int]:
    settings = get_settings()
    api_base = settings.get("GOMODEL.API_BASE", None) or os.environ.get("GOMODEL_API_BASE")
    if not isinstance(api_base, str) or not api_base.strip():
        raise GoModelError("GoModel API base was not resolved; set GOMODEL.API_BASE")
    api_key = settings.get("GOMODEL.API_KEY", None) or os.environ.get("GOMODEL_API_KEY")
    timeout = settings.get("config.ai_timeout", 120)
    try:
        timeout_seconds = max(1, int(timeout))
    except (TypeError, ValueError, OverflowError):
        timeout_seconds = 120
    normalized_base = api_base.rstrip("/")
    if normalized_base.rsplit("/", 1)[-1].lower() != "v1":
        normalized_base = f"{normalized_base}/v1"
    return normalized_base, api_key if isinstance(api_key, str) and api_key.strip() else None, timeout_seconds


def _join_url(api_base: str, path: str) -> str:
    return f"{api_base}/{path.lstrip('/')}"


def _request_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except Exception as error:
        get_logger().debug(f"GoModel request failed with {type(error).__name__}")
        raise GoModelError("GoModel API request failed") from error

    try:
        parsed = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GoModelError("GoModel returned an invalid JSON response") from error
    if not isinstance(parsed, dict):
        raise GoModelError("GoModel returned an unexpected JSON response")
    return parsed


def _positive_int(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def metadata_from_response(response: dict[str, Any]) -> GoModelModelMetadata:
    """Parse a GoModel `/v1/models/{model}` response."""
    metadata = response.get("metadata")
    if not isinstance(metadata, dict):
        raise GoModelError("GoModel model response did not include metadata")

    raw_capabilities = metadata.get("capabilities")
    capabilities = raw_capabilities if isinstance(raw_capabilities, dict) else {}
    parsed_capabilities = {
        str(name): bool(value)
        for name, value in capabilities.items()
        if isinstance(value, bool)
    }
    raw_categories = metadata.get("categories")
    categories = raw_categories if isinstance(raw_categories, list) else []
    parsed_categories = tuple(
        str(category) for category in categories
        if isinstance(category, str) and category
    )
    return GoModelModelMetadata(
        context_window=_positive_int(metadata.get("context_window")),
        max_output_tokens=_positive_int(metadata.get("max_output_tokens")),
        capabilities=parsed_capabilities,
        categories=parsed_categories,
    )


def get_cached_model_metadata(model) -> GoModelModelMetadata | None:
    """Return metadata warmed by prepare_model_token_limits."""
    if not is_gomodel_model(model):
        return None
    try:
        api_base, api_key, _ = _request_route()
    except GoModelError:
        return None
    with _metadata_cache_lock:
        return _metadata_cache.get(_cache_key(api_base, model, api_key))


def _metadata_model_key(model: str) -> str:
    """Canonicalize the metadata selector shared by preparation and dispatch."""
    return model.strip().removeprefix(GOMODEL_MODEL_PREFIX)


def _cache_key(api_base: str, model: str, api_key: str | None) -> tuple[str, str, str]:
    key_digest = hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()
    return api_base, _metadata_model_key(model), key_digest


async def fetch_model_metadata(model) -> GoModelModelMetadata:
    """Fetch and cache GoModel model metadata."""
    model_id = _model_id(model)
    api_base, api_key, timeout = _request_route()
    url = _join_url(api_base, f"models/{urllib.parse.quote(model_id, safe='')}")
    response = await asyncio.to_thread(_request_json, url, api_key=api_key, timeout=timeout)
    metadata = metadata_from_response(response)
    with _metadata_cache_lock:
        _metadata_cache[_cache_key(api_base, model, api_key)] = metadata
    return metadata


async def count_input_tokens(model, text: str) -> int:
    """Count input tokens through GoModel's Responses input-token endpoint."""
    model_id = _model_id(model)
    return await _count_response_payload(model_id, {"input": text})


async def _count_response_payload(model_id: str, payload: dict[str, Any]) -> int:
    api_base, api_key, timeout = _request_route()
    url = _join_url(api_base, "responses/input_tokens")
    response = await asyncio.to_thread(
        _request_json,
        url,
        method="POST",
        payload={"model": model_id, **payload},
        api_key=api_key,
        timeout=timeout,
    )
    return _positive_int(response.get("input_tokens"))


async def count_prompt_tokens(model, system: str, user: str) -> int:
    """Count a rendered chat prompt as GoModel Responses instructions plus input."""
    model_id = _model_id(model)
    payload = {"input": user}
    if system:
        payload["instructions"] = system
    return await _count_response_payload(model_id, payload)


def count_prompt_tokens_sync(model, system: str, user: str) -> int:
    """Count a rendered prompt from a synchronous command call site."""
    from pr_agent.algo.token_handler import _await_coroutine

    return _await_coroutine(count_prompt_tokens(model, system, user))
