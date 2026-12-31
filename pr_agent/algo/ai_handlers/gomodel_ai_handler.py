import asyncio
import hashlib
import json
import math
import os
import re
from urllib.parse import urlparse

import aiohttp
import httpx
import openai
from openai import AsyncOpenAI
from starlette_context import context
from tenacity import RetryCallState, retry, retry_if_exception, wait_random_exponential

from pr_agent.algo import (
    CLAUDE_EXTENDED_THINKING_MODELS,
    GPT6_MODELS,
    GPT6_MODELS_WITHOUT_NONE_EFFORT,
    GPT6_OPENROUTER_ROUTING_SUFFIXES,
    GROK_REASONING_EFFORT_LEVELS,
    STREAMING_REQUIRED_MODELS,
)
from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.gomodel import get_cached_model_metadata
from pr_agent.algo.instruction_context import append_protected_system_instructions
from pr_agent.algo.run_details import record_ai_call
from pr_agent.algo.setting_utils import _as_bool_setting, normalize_setting_list
from pr_agent.algo.utils import ReasoningEffort
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.log import get_logger

KEYLESS_GOMODEL_API_KEY = "gomodel-keyless"
MODEL_RETRIES = 2
DEFAULT_NUM_RETRIES = 4
MAX_CONFIG_NUM_RETRIES = 10
MAX_RETRY_AFTER_SECONDS = 30
_PROCESS_SESSION_ID = f"pr-agent-{hashlib.sha256(__name__.encode()).hexdigest()[:16]}"
_IMAGE_HEAD_TIMEOUT_SECONDS = 5
_IMAGE_NOT_ALIVE_MESSAGE = (
    "The image link is not [alive](img_path).\n"
    "Please repost the original image as a comment, and send the question again with 'quote reply' "
    "(see [instructions](https://docs.pr-agent.ai/commands/ask/#ask-on-images))."
)


def _message_logging_disabled(settings=None) -> bool:
    """Whether prompts and responses are omitted from PR-Agent debug logs."""
    active_settings = settings or get_settings()
    key = "GOMODEL.TURN_OFF_MESSAGE_LOGGING"
    if context.exists() and context.get("_pr_agent_host_message_logging_disabled", False):
        return True
    return any(
        _as_bool_setting(source.get(key, False), setting_name=key)
        for source in (global_settings, active_settings)
    )


message_logging_disabled = _message_logging_disabled


def _coerce_positive_int(value, default=0):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _model_matches_setting(model: str, values) -> bool:
    values = normalize_setting_list(values, split_commas=True)
    normalized = model.lower()
    return any(
        normalized == str(value).lower() or normalized.endswith(f"/{str(value).lower()}")
        for value in values
    )


def _coerce_token_value(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def _normalize_api_base(api_base: str) -> str:
    normalized = api_base.rstrip("/")
    if normalized.rsplit("/", 1)[-1].lower() != "v1":
        normalized = f"{normalized}/v1"
    return normalized


def _go_model_settings(settings=None):
    active_settings = settings or get_settings()
    api_base = (
        active_settings.get("gomodel.api_base", None)
        or active_settings.get("GOMODEL.API_BASE", None)
        or os.environ.get("GOMODEL_API_BASE")
    )
    api_key = (
        active_settings.get("gomodel.api_key", None)
        or active_settings.get("GOMODEL.API_KEY", None)
        or os.environ.get("GOMODEL_API_KEY")
    )
    if not api_base:
        raise ValueError("GoModel api_base is required; set [gomodel] api_base")
    return str(api_base), api_key


def _response_headers(exc):
    headers = getattr(exc, "response_headers", None) or getattr(exc, "headers", None)
    if isinstance(headers, dict):
        return headers
    response = getattr(exc, "response", None)
    return getattr(response, "headers", None)


def _retry_after_seconds(exc):
    headers = _response_headers(exc)
    if not headers:
        return None
    value = next((value for key, value in headers.items() if key.lower() == "retry-after"), None)
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds <= 0 or seconds > MAX_RETRY_AFTER_SECONDS:
        return None
    return seconds


def _is_rejected_request(exc: BaseException) -> bool:
    """Identify transient provider failures that may succeed on a replay."""
    if not isinstance(exc, openai.APIError):
        return False
    if isinstance(exc, openai.APITimeoutError):
        return False
    if isinstance(exc, openai.RateLimitError):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code >= 500:
        return True
    cause = exc.__cause__ or exc.__context__
    while cause is not None:
        if isinstance(cause, httpx.TransportError) and not isinstance(cause, httpx.TimeoutException):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def _configured_client_retries() -> int:
    value = get_settings().config.get("num_retries", None)
    if value is None:
        return DEFAULT_NUM_RETRIES
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        get_logger().warning(f"Ignoring invalid config.num_retries: {value!r}")
        return DEFAULT_NUM_RETRIES
    if parsed < 0:
        get_logger().warning(f"Ignoring negative config.num_retries: {parsed}")
        return DEFAULT_NUM_RETRIES
    if parsed > MAX_CONFIG_NUM_RETRIES:
        get_logger().warning(f"Clamping config.num_retries from {parsed} to {MAX_CONFIG_NUM_RETRIES}")
        return MAX_CONFIG_NUM_RETRIES
    return parsed


def _should_retry_same_model(exc: BaseException) -> bool:
    if isinstance(exc, (
        openai.BadRequestError,
        openai.UnprocessableEntityError,
        openai.AuthenticationError,
        openai.PermissionDeniedError,
    )):
        return False
    if isinstance(exc, openai.APITimeoutError):
        return _as_bool_setting(
            get_settings().config.get("retry_same_model_on_timeout", True),
            setting_name="CONFIG.RETRY_SAME_MODEL_ON_TIMEOUT",
        )
    if isinstance(exc, EmptyTruncatedResponseError):
        return _as_bool_setting(
            get_settings().config.get("retry_same_model_on_length", False),
            setting_name="CONFIG.RETRY_SAME_MODEL_ON_LENGTH",
        )
    return isinstance(exc, openai.APIError)


def _stop_same_model_retries(retry_state: RetryCallState) -> bool:
    if _is_rejected_request(retry_state.outcome.exception()):
        return retry_state.attempt_number > _configured_client_retries()
    return retry_state.attempt_number >= MODEL_RETRIES


def _same_model_retry_wait(retry_state: RetryCallState) -> float:
    exc = retry_state.outcome.exception()
    if not _is_rejected_request(exc):
        return 0
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        return retry_after
    return wait_random_exponential(multiplier=1, max=20)(retry_state)


def _message_content(message) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text", None)
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(getattr(part, "text", None), str):
                parts.append(part.text)
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def _stream_delta_content(delta):
    content = getattr(delta, "content", None)
    if isinstance(content, str):
        return content
    return _message_content(delta)


class EmptyTruncatedResponseError(openai.APIError):
    """The model returned no content because it exhausted the output budget."""


class GoModelAIHandler(BaseAiHandler):
    """Send all inference traffic to a GoModel OpenAI-compatible gateway."""

    def __init__(self):
        pass

    @property
    def _settings(self):
        return get_settings()

    @property
    def deployment_id(self):
        per_attempt = self._settings.get("openai.deployment_id", None)
        if per_attempt not in (None, ""):
            return per_attempt
        return self._settings.get("gomodel.deployment_id", None)

    @property
    def _openrouter_controls(self) -> dict:
        return {
            key: self._settings.get(f"openrouter.{key}", default)
            for key, default in (
                ("provider_only", []),
                ("provider_order", []),
                ("allow_fallbacks", True),
                ("reasoning_effort", ""),
                ("reasoning_max_tokens", 0),
                ("max_tokens", 0),
            )
        }

    @property
    def _claude_thinking_controls(self) -> dict:
        return {
            "enable_claude_adaptive_thinking": get_settings().config.get(
                "enable_claude_adaptive_thinking", False
            ),
            "enable_claude_extended_thinking": get_settings().config.get(
                "enable_claude_extended_thinking", False
            ),
            "extended_thinking_budget_tokens": get_settings().config.get(
                "extended_thinking_budget_tokens", 2048
            ),
            "extended_thinking_max_output_tokens": get_settings().config.get(
                "extended_thinking_max_output_tokens", 4096
            ),
        }

    @property
    def claude_extended_thinking_models(self) -> list[str]:
        override = self._validated_model_name_list("claude_extended_thinking_models_override")
        return override or CLAUDE_EXTENDED_THINKING_MODELS

    @property
    def _default_reasoning_effort(self):
        return self._settings.config.get("reasoning_effort", None)

    def _model_supports_reasoning(self, model: str) -> bool:
        """Return whether gateway metadata or an explicit config entry supports reasoning."""
        if self._grok_reasoning_levels_for(model) is not None:
            return True
        metadata = get_cached_model_metadata(self._gateway_model(model))
        if metadata is not None and metadata.capabilities.get("reasoning") is True:
            return True
        return _model_matches_setting(
            model,
            get_settings().config.get("additional_reasoning_effort_models", []),
        )

    def prompt_cache_active(self, model: str, *, prompt_tokens: int | None = None) -> bool:
        injection_points = self._cache_control_injection_points() or []
        return self._is_claude_model(model) and any(
            isinstance(point, dict)
            and point.get("location") == "message"
            and point.get("role") == "system"
            for point in injection_points
        )

    def _is_claude_model(self, model: str) -> bool:
        return isinstance(model, str) and (
            "claude" in model.lower()
            or model.strip() in self._validated_model_name_list("claude_adaptive_thinking_models_override")
            or model.strip() in self.claude_extended_thinking_models
        )

    @staticmethod
    def _validate_reasoning_effort(configured_effort) -> str:
        """Normalize a configured reasoning effort, falling back to MEDIUM for an unknown level."""
        try:
            ReasoningEffort(configured_effort)
            return configured_effort
        except (ValueError, TypeError):
            reasoning_effort = ReasoningEffort.MEDIUM.value
            if configured_effort is not None:
                get_logger().warning(
                    f"Invalid reasoning_effort '{configured_effort}' in config. "
                    f"Using default '{reasoning_effort}'. Valid values: {[e.value for e in ReasoningEffort]}"
                )
            return reasoning_effort

    _GEMINI_LOW_FLOOR_CEILING = {
        "gemini-3.7-flash": "high",
        "gemini-3.8-flash": "high",
        "gemini-4-argon": "high",
        "gemini-4-hydrogen": "xhigh",
    }

    @classmethod
    def _gemini_reasoning_ceiling_for(cls, model: str) -> str | None:
        """Return the highest documented thinking level for a low-floor Gemini model."""
        normalized_model = model.rsplit(":", 1)[0] if model.startswith("openrouter/") else model
        for gemini_id, ceiling in cls._GEMINI_LOW_FLOOR_CEILING.items():
            if normalized_model == gemini_id or normalized_model.endswith("/" + gemini_id):
                return ceiling
        return None

    @classmethod
    def _clamp_gemini_reasoning_effort(cls, model: str, reasoning_effort: str) -> str:
        """Clamp unsupported Gemini reasoning efforts to the model's documented bounds."""
        ceiling = cls._gemini_reasoning_ceiling_for(model)
        if ceiling is None:
            return reasoning_effort
        if reasoning_effort == "minimal":
            return "low"
        if reasoning_effort == "max":
            return ceiling
        if reasoning_effort == "xhigh" and ceiling == "high":
            return "high"
        return reasoning_effort

    @classmethod
    def _grok_reasoning_levels_for(cls, model: str) -> set[str] | None:
        """Return the reasoning-effort levels accepted by a registered Grok model."""
        normalized_model = model.rsplit(":", 1)[0] if model.startswith("openrouter/") else model
        return next(
            (
                levels
                for grok_id, levels in GROK_REASONING_EFFORT_LEVELS.items()
                if normalized_model == grok_id or normalized_model.endswith("/" + grok_id)
            ),
            None,
        )

    @classmethod
    def _clamp_grok_reasoning_effort(cls, model: str, reasoning_effort: str) -> str:
        """Clamp a configured reasoning effort to the closest supported Grok level."""
        grok_levels = cls._grok_reasoning_levels_for(model)
        if not grok_levels or reasoning_effort in grok_levels:
            return reasoning_effort
        try:
            ReasoningEffort(reasoning_effort)
        except (ValueError, TypeError):
            return reasoning_effort
        if reasoning_effort in ("max", "xhigh"):
            return "xhigh" if "xhigh" in grok_levels else "high"
        return "low"

    @classmethod
    def _gpt6_model_name(cls, model: str) -> str | None:
        """Return the supported GPT-6 model name for OpenRouter reasoning clamps."""
        model = model.removeprefix("openrouter/")
        while model.startswith(("openai/", "azure/", "azure_ai/", "aiohttp_openai/")):
            model = model.split("/", 1)[1]
        if model.endswith(GPT6_OPENROUTER_ROUTING_SUFFIXES):
            model = model.rsplit(":", 1)[0]
        model = model.removesuffix("_thinking")
        return model if model in GPT6_MODELS else None

    @classmethod
    def _clamp_openrouter_reasoning_effort(
        cls, model: str, reasoning_effort: str, reasoning_max_tokens: int = 0
    ) -> str:
        """Apply OpenRouter-side reasoning-effort clamps and return the level requested."""
        if not reasoning_effort:
            return reasoning_effort

        gpt6_model = cls._gpt6_model_name(model.removeprefix("openrouter/"))
        if reasoning_effort == ReasoningEffort.MINIMAL.value and reasoning_max_tokens <= 0:
            if gpt6_model:
                get_logger().info(f"{model} does not support reasoning_effort='minimal'; using 'low' instead.")
                reasoning_effort = ReasoningEffort.LOW.value
        if reasoning_effort == ReasoningEffort.NONE.value:
            if gpt6_model in GPT6_MODELS_WITHOUT_NONE_EFFORT:
                get_logger().info(f"{model} does not support reasoning_effort='none'; using 'low' instead.")
                reasoning_effort = ReasoningEffort.LOW.value

        clamped_effort = cls._clamp_grok_reasoning_effort(model, reasoning_effort)
        if clamped_effort != reasoning_effort:
            get_logger().info(
                f"Grok model {model} does not support reasoning_effort="
                f"'{reasoning_effort}'; using '{clamped_effort}' instead."
            )
            reasoning_effort = clamped_effort

        gemini_ceiling = cls._gemini_reasoning_ceiling_for(model)
        if gemini_ceiling is not None:
            if reasoning_effort == "none":
                get_logger().info(
                    f"Gemini model {model} does not support reasoning_effort='none'; using 'low' instead."
                )
                reasoning_effort = "low"
            elif reasoning_effort == "max" or (reasoning_effort == "xhigh" and gemini_ceiling == "high"):
                get_logger().info(
                    f"Gemini model {model} does not support reasoning_effort="
                    f"'{reasoning_effort}'; using '{gemini_ceiling}' instead."
                )
                reasoning_effort = gemini_ceiling
        return reasoning_effort

    def get_output_token_limit(self, model: str) -> int:
        """Return the output cap that this handler can use for the supplied model."""
        return self._resolve_output_token_limit(self._gateway_model(model))

    def _apply_openrouter_request_controls(
        self, model: str, extra_body: dict, inherited_reasoning_effort: str | None = None
    ) -> dict:
        """Apply OpenRouter routing, reasoning, and output controls to a gateway request."""
        controls = self._openrouter_controls
        provider_only = normalize_setting_list(controls.get("provider_only", []), split_commas=True)
        provider_order = normalize_setting_list(controls.get("provider_order", []), split_commas=True)
        if provider_only:
            extra_body.setdefault("provider", {})["only"] = provider_only
        elif provider_order:
            provider = extra_body.setdefault("provider", {})
            provider["order"] = provider_order
            provider["allow_fallbacks"] = _as_bool_setting(
                controls.get("allow_fallbacks", True),
                default=True,
                setting_name="OPENROUTER.ALLOW_FALLBACKS",
            )

        reasoning = {}
        effective_reasoning_effort = str(controls.get("reasoning_effort", "") or "").strip().lower()
        reasoning_max_tokens = _coerce_token_value(controls.get("reasoning_max_tokens", 0))
        if effective_reasoning_effort:
            try:
                ReasoningEffort(effective_reasoning_effort)
            except (TypeError, ValueError):
                get_logger().warning(
                    f"Ignoring invalid openrouter.reasoning_effort '{effective_reasoning_effort}'. "
                    f"Valid values: {[effort.value for effort in ReasoningEffort]}."
                )
                effective_reasoning_effort = ""
        if not effective_reasoning_effort:
            if reasoning_max_tokens > 0 and inherited_reasoning_effort:
                if inherited_reasoning_effort == "none":
                    get_logger().warning(
                        f"Ignoring config.reasoning_effort='{inherited_reasoning_effort}' because "
                        "openrouter.reasoning_max_tokens takes precedence."
                    )
                else:
                    get_logger().info(
                        "Using openrouter.reasoning_max_tokens over"
                        f" config.reasoning_effort='{inherited_reasoning_effort}'."
                    )
            elif reasoning_max_tokens <= 0:
                effective_reasoning_effort = inherited_reasoning_effort or ""

        if effective_reasoning_effort and not self._model_supports_reasoning(model):
            get_logger().info(f"Ignoring reasoning effort for model {model}: gateway metadata does not report it.")
            effective_reasoning_effort = ""

        if effective_reasoning_effort:
            effective_reasoning_effort = self._clamp_openrouter_reasoning_effort(
                model, effective_reasoning_effort, reasoning_max_tokens
            )
        if effective_reasoning_effort == "none":
            if reasoning_max_tokens > 0:
                get_logger().warning(
                    "Ignoring openrouter.reasoning_max_tokens because "
                    "openrouter.reasoning_effort='none' disables reasoning."
                )
            reasoning["enabled"] = False
        elif reasoning_max_tokens > 0:
            if effective_reasoning_effort:
                get_logger().warning(
                    f"Ignoring openrouter.reasoning_effort='{effective_reasoning_effort}' because "
                    "openrouter.reasoning_max_tokens takes precedence."
                )
            reasoning["max_tokens"] = reasoning_max_tokens
        elif effective_reasoning_effort:
            reasoning["effort"] = "xhigh" if effective_reasoning_effort == "max" else effective_reasoning_effort
        if reasoning:
            get_logger().info(f"Adding OpenRouter reasoning {reasoning} to model {model}.")
            extra_body["reasoning"] = reasoning
        return extra_body

    def _claude_thinking_mode(self, model: str) -> str | None:
        """Return the thinking mode selected by request construction for this model."""
        adaptive_model = self._model_uses_adaptive_thinking(model)
        if adaptive_model and self._claude_thinking_controls["enable_claude_adaptive_thinking"]:
            return "adaptive"
        normalized_model = model.removeprefix("openrouter/")
        if (
            normalized_model in self.claude_extended_thinking_models
            and self._claude_thinking_controls["enable_claude_extended_thinking"]
        ):
            return "unsupported_extended" if adaptive_model else "extended"
        return None

    def _get_claude_extended_thinking_limits(self) -> tuple[int, int]:
        """Validate and return the extended-thinking budget and output cap."""
        budget_tokens = self._claude_thinking_controls["extended_thinking_budget_tokens"]
        max_output_tokens = self._claude_thinking_controls["extended_thinking_max_output_tokens"]
        if not isinstance(budget_tokens, int) or budget_tokens <= 0:
            raise ValueError(f"extended_thinking_budget_tokens must be a positive integer, got {budget_tokens}")
        if not isinstance(max_output_tokens, int) or max_output_tokens <= 0:
            raise ValueError(
                f"extended_thinking_max_output_tokens must be a positive integer, got {max_output_tokens}"
            )
        if max_output_tokens < budget_tokens:
            raise ValueError(
                f"extended_thinking_max_output_tokens ({max_output_tokens}) must be greater than "
                f"or equal to extended_thinking_budget_tokens ({budget_tokens})"
            )
        return budget_tokens, max_output_tokens

    @staticmethod
    def _validated_model_name_list(setting_name: str, settings=None) -> list[str]:
        """Return a stripped config list of model names, or an empty list when malformed."""
        value = (settings or get_settings()).config.get(setting_name, []) or []
        if not value:
            return []
        if not isinstance(value, list) or not all(isinstance(model, str) and model.strip() for model in value):
            get_logger().warning(
                f"Invalid {setting_name} in config; expected a list of model name strings. "
                "Ignoring it and using the built-in Claude thinking model detection."
            )
            return []
        return [model.strip() for model in value]

    @staticmethod
    def _is_claude_adaptive_thinking_model(model: str) -> bool:
        """Return whether a Claude model requires the adaptive thinking API."""
        normalized_model = model.lower().replace("_", "-").replace(".", "-")
        return re.search(
            r"claude-(?:opus-4-(?:7|8)|(?:opus|sonnet|fable)-5|haiku-5-5)(?:[^0-9]|$)",
            normalized_model,
        ) is not None

    def _model_uses_adaptive_thinking(self, model: str) -> bool:
        """Return whether a model should receive the adaptive-thinking payload."""
        return (
            isinstance(model, str)
            and model.strip() in self._validated_model_name_list("claude_adaptive_thinking_models_override")
        ) or self._is_claude_adaptive_thinking_model(model)

    def _configure_claude_adaptive_thinking(self, model: str, payload: dict) -> dict:
        """Configure thinking for Claude models that reject token budgets."""
        extra_body = payload.get("extra_body") or {}
        extra_body["thinking"] = {"type": "adaptive"}
        effort = self._default_reasoning_effort
        if effort in ("low", "medium", "high", "xhigh", "max"):
            extra_body["output_config"] = {"effort": effort}
        payload["extra_body"] = extra_body
        get_logger().info(
            f"Using adaptive thinking for model {model}"
            + (f" with output_config effort '{effort}'" if "output_config" in extra_body else "")
        )
        payload.pop("temperature", None)
        return payload

    def _configure_claude_extended_thinking(self, model: str, payload: dict) -> dict:
        """Configure Claude extended-thinking parameters for the gateway request."""
        budget_tokens, max_output_tokens = self._get_claude_extended_thinking_limits()
        final_output_tokens = payload.get("max_tokens", max_output_tokens)
        if not isinstance(final_output_tokens, int) or isinstance(final_output_tokens, bool) or (
            final_output_tokens < budget_tokens
        ):
            raise ValueError(
                f"Resolved max output tokens ({final_output_tokens}) must be greater than or equal to "
                f"extended_thinking_budget_tokens ({budget_tokens})"
            )
        extra_body = payload.get("extra_body") or {}
        extra_body["thinking"] = {"type": "enabled", "budget_tokens": budget_tokens}
        payload["extra_body"] = extra_body
        payload.setdefault("max_tokens", max_output_tokens)
        payload["temperature"] = 1
        get_logger().info(
            f"Adding max output tokens {max_output_tokens} to model {model}, "
            f"extended thinking budget tokens: {budget_tokens}"
        )
        return payload

    def _resolve_output_token_limit(self, model: str) -> int:
        """Return the positive output cap selected by request controls."""
        output_tokens = _coerce_positive_int(self._settings.config.get("max_output_tokens", 0), 0)

        if model.startswith("openrouter/"):
            openrouter_output_tokens = _coerce_token_value(self._openrouter_controls.get("max_tokens", 0))
            if openrouter_output_tokens > 0:
                output_tokens = (
                    min(output_tokens, openrouter_output_tokens)
                    if output_tokens > 0
                    else openrouter_output_tokens
                )
        if self._claude_thinking_mode(model) == "extended" and output_tokens <= 0:
            _, output_tokens = self._get_claude_extended_thinking_limits()
        return max(0, output_tokens)

    def get_output_token_reserve(self, model: str, default_output_tokens: int) -> int:
        """Return output headroom to reserve while fitting a request prompt."""
        output_tokens = self.get_output_token_limit(model)
        if output_tokens > 0:
            return output_tokens
        try:
            default_tokens = int(default_output_tokens)
        except (TypeError, ValueError, OverflowError):
            return 0
        default_tokens = max(default_tokens, 0)
        metadata = get_cached_model_metadata(model)
        if metadata and metadata.max_output_tokens > 0:
            return min(default_tokens, metadata.max_output_tokens)
        return default_tokens

    def _cache_control_injection_points(self) -> list[dict]:
        value = self._settings.get("gomodel.cache_control_injection_points", [])
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as error:
                raise ValueError("GOMODEL.CACHE_CONTROL_INJECTION_POINTS contains invalid JSON") from error
        if value in (None, "", []):
            return []
        if not isinstance(value, list) or any(not isinstance(point, dict) for point in value):
            raise ValueError("GOMODEL.CACHE_CONTROL_INJECTION_POINTS must be a JSON/TOML array of objects")
        return value

    def _apply_prompt_cache_control(self, messages: list[dict], model: str) -> None:
        if not self._is_claude_model(model):
            return
        for point in self._cache_control_injection_points():
            if point.get("location") != "message" or not isinstance(point.get("role"), str):
                continue
            message = next((item for item in messages if item.get("role") == point["role"]), None)
            if message is None:
                continue
            control = point.get("control") or {"type": "ephemeral"}
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = [{"type": "text", "text": content, "cache_control": control}]
            elif isinstance(content, list) and content:
                last_text = next(
                    (part for part in reversed(content) if isinstance(part, dict) and part.get("type") == "text"),
                    None,
                )
                if last_text is not None:
                    last_text["cache_control"] = control

    @staticmethod
    def _is_gomodel_request(model: str) -> bool:
        return isinstance(model, str) and model.startswith("gomodel/")

    def _gateway_model(self, model: str) -> str:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("GoModel model ID is required")
        model = model.strip()
        if GoModelAIHandler._is_gomodel_request(model):
            model = model.removeprefix("gomodel/")
        if not model:
            raise ValueError("GoModel model ID was not resolved; use gomodel/<model-id>")
        deployment_id = self.deployment_id
        if deployment_id and (
            model.startswith("azure/") or str(self._settings.get("openai.api_type", "")).lower() == "azure"
        ):
            return f"azure/{deployment_id}"
        return model

    def _requires_streaming(self, model: str) -> bool:
        return _model_matches_setting(model, STREAMING_REQUIRED_MODELS)

    @staticmethod
    def normalize_request_prompts(model: str, system_prompt: str, user_prompt: str) -> tuple[str, str]:
        """Normalize prompts before token fitting and request construction."""
        if isinstance(model, str) and "claude" in model.lower() and not system_prompt:
            system_prompt = "No system prompt provided"
        return system_prompt, user_prompt

    @staticmethod
    def _message_content(message):
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text", None)
                    if isinstance(text, str):
                        parts.append(text)
                elif isinstance(getattr(part, "text", None), str):
                    parts.append(part.text)
            return "".join(parts)
        if content is None:
            return ""
        return str(content)

    @staticmethod
    def _response_content(message):
        content = GoModelAIHandler._message_content(message)
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            serialized_tool_calls = []
            for tool_call in tool_calls:
                if isinstance(tool_call, dict):
                    serialized = tool_call
                else:
                    model_dump = getattr(tool_call, "model_dump", None)
                    serialized = model_dump(exclude_none=True) if callable(model_dump) else None
                if isinstance(serialized, dict):
                    serialized_tool_calls.append(serialized)
            if serialized_tool_calls:
                return json.dumps(
                    {"type": "tool_calls", "content": content, "tool_calls": serialized_tool_calls},
                    ensure_ascii=False,
                )
        if content and not content.isspace():
            return content
        return content

    @staticmethod
    def _capture_log_context(probe_key: str, message: str) -> dict:
        probe = object()
        captured_extra = []

        def capture_logs(logged_message):
            extra = logged_message.record.get("extra") or {}
            if extra.get(probe_key) is not probe:
                return
            captured_extra.append({
                key: extra[key] for key in ("command", "pr_url") if extra.get(key) is not None
            })

        handler_id = get_logger().add(capture_logs)
        try:
            get_logger().debug(message, **{probe_key: probe})
        finally:
            get_logger().remove(handler_id)
        return captured_extra[0] if captured_extra else {}

    def _request_session_id(self) -> str:
        context = self._capture_log_context("session_id_probe", "Capturing the request context")
        pr_url = context.get("pr_url")
        if not isinstance(pr_url, str) or not pr_url:
            return _PROCESS_SESSION_ID
        parsed = urlparse(pr_url)
        raw = f"{parsed.netloc.rpartition('@')[2]}{parsed.path}" if parsed.netloc else pr_url
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", raw)
        slug = re.sub(r"-{2,}", "-", slug).strip("-_").lower()
        if not slug:
            return _PROCESS_SESSION_ID
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        prefix = "pr-agent-"
        slug_budget = 128 - len(prefix) - len(digest) - 1
        slug = slug[:slug_budget].rstrip("-_")
        return f"{prefix}{slug}-{digest}"

    def _request_user_field(self) -> str:
        context = self._capture_log_context("user_field_probe", "Capturing the user field context")
        if not context:
            return ""
        for key, max_len in (("command", 30), ("pr_url", 200)):
            value = context.get(key)
            if isinstance(value, str) and len(value) > max_len:
                context[key] = value[:max_len]
        return json.dumps(context, separators=(",", ":"))

    def build_request_messages(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        *,
        image_path: str | None = None,
    ) -> list[dict]:
        system_prompt = append_protected_system_instructions(system_prompt)
        combine_prompts = _as_bool_setting(
            self._settings.config.get("custom_reasoning_model", False),
            setting_name="CONFIG.CUSTOM_REASONING_MODEL",
        )
        if combine_prompts:
            user_prompt = f"{system_prompt}\n\n\n{user_prompt}"
            content: str | list[dict] = user_prompt
            if image_path:
                content = [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": image_path}},
                ]
            return [{"role": "user", "content": content}]

        user_content: str | list[dict] = user_prompt
        if image_path:
            user_content = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": image_path}},
            ]
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _build_payload(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        *,
        stream: bool = False,
        tools=None,
        tool_choice=None,
        parallel_tool_calls=None,
        response_format=None,
        request_extra_body=None,
    ) -> dict:
        payload = {"model": model, "messages": messages}
        custom_reasoning_model = _as_bool_setting(
            self._settings.config.get("custom_reasoning_model", False),
            setting_name="CONFIG.CUSTOM_REASONING_MODEL",
        )
        no_temperature_models = normalize_setting_list(
            self._settings.config.get("no_temperature_models", []), split_commas=True
        )
        if not custom_reasoning_model and not _model_matches_setting(model, no_temperature_models):
            payload["temperature"] = temperature
        max_output_tokens = self._resolve_output_token_limit(model)
        if max_output_tokens > 0:
            payload["max_tokens"] = max_output_tokens

        reasoning_effort = self._validate_reasoning_effort(
            self._settings.config.get("reasoning_effort", None)
        )
        repetition_penalty = self._settings.config.get("repetition_penalty", None)
        extra_body = dict(request_extra_body or {})
        configured_extra_body = self._settings.get("gomodel.extra_body", None)
        if configured_extra_body:
            if isinstance(configured_extra_body, str):
                try:
                    configured_extra_body = json.loads(configured_extra_body)
                except json.JSONDecodeError as error:
                    raise ValueError("GOMODEL.EXTRA_BODY contains invalid JSON") from error
            if not isinstance(configured_extra_body, dict):
                raise ValueError("GOMODEL.EXTRA_BODY must be a JSON object")
            allowed_keys = {"processing_mode", "service_tier", "chat_template_kwargs", "thinking_token_budget"}
            unsupported_keys = set(configured_extra_body) - allowed_keys
            if unsupported_keys:
                raise ValueError(f"GOMODEL.EXTRA_BODY contains unsupported keys: {', '.join(sorted(unsupported_keys))}")
            collisions = set(configured_extra_body) & (set(payload) | set(extra_body))
            if collisions:
                names = ", ".join(sorted(collisions))
                raise ValueError(f"GOMODEL.EXTRA_BODY cannot override existing parameters: {names}")
            extra_body.update(configured_extra_body)
        if model.startswith("openrouter/"):
            extra_body = self._apply_openrouter_request_controls(model, extra_body, reasoning_effort)
        elif reasoning_effort:
            if not self._model_supports_reasoning(model):
                get_logger().info(f"Ignoring reasoning effort for model {model}: gateway metadata does not report it.")
            else:
                clamped_reasoning_effort = self._clamp_gemini_reasoning_effort(model, str(reasoning_effort))
                extra_body.setdefault("reasoning_effort", clamped_reasoning_effort)
        if repetition_penalty is not None:
            extra_body.setdefault("repetition_penalty", repetition_penalty)
        if extra_body:
            payload["extra_body"] = extra_body

        seed = self._settings.config.get("seed", None)
        if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0:
            if temperature > 0:
                raise ValueError(f"Seed ({seed}) is not supported with temperature ({temperature}) > 0")
            payload["seed"] = seed

        if _as_bool_setting(
            self._settings.config.get("add_user_to_requests", False),
            setting_name="CONFIG.ADD_USER_TO_REQUESTS",
        ):
            request_user = self._request_user_field()
            if request_user:
                payload["user"] = request_user

        thinking_mode = self._claude_thinking_mode(model)
        if thinking_mode == "adaptive":
            payload = self._configure_claude_adaptive_thinking(model, payload)
        elif thinking_mode == "extended":
            payload = self._configure_claude_extended_thinking(model, payload)
        elif thinking_mode == "unsupported_extended":
            get_logger().warning(
                f"Skipping extended thinking for {model}: adaptive-only models reject "
                "budget_tokens. Enable config.enable_claude_adaptive_thinking instead."
            )

        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = parallel_tool_calls
        if response_format is not None:
            payload["response_format"] = response_format

        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _client(self, settings=None) -> AsyncOpenAI:
        settings = settings or self._settings
        api_base, api_key = _go_model_settings(settings)
        timeout = _coerce_positive_int(settings.config.get("ai_timeout", None), 120)
        configured_extra_headers = settings.get("gomodel.extra_headers", None)
        if configured_extra_headers is not None:
            if isinstance(configured_extra_headers, str):
                try:
                    configured_extra_headers = json.loads(configured_extra_headers)
                except json.JSONDecodeError as error:
                    raise ValueError("GOMODEL.EXTRA_HEADERS contains invalid JSON") from error
            if not isinstance(configured_extra_headers, dict):
                raise ValueError("GOMODEL.EXTRA_HEADERS must be a JSON object")
        headers = dict(configured_extra_headers or {})
        if _as_bool_setting(
            settings.get("gomodel.add_session_id_to_requests", False),
            setting_name="GOMODEL.ADD_SESSION_ID_TO_REQUESTS",
        ):
            headers.setdefault("X-Session-Id", self._request_session_id())
        return AsyncOpenAI(
            api_key=api_key or KEYLESS_GOMODEL_API_KEY,
            base_url=_normalize_api_base(api_base),
            timeout=timeout,
            max_retries=0,
            default_headers=headers or None,
        )

    @staticmethod
    async def _image_url_error(img_path: str) -> str | None:
        from pr_agent.algo.url_safety import with_safe_redirects

        async def _status(response, _url):
            return response.status

        timeout = aiohttp.ClientTimeout(total=_IMAGE_HEAD_TIMEOUT_SECONDS)
        try:
            async with (
                asyncio.timeout(_IMAGE_HEAD_TIMEOUT_SECONDS),
                aiohttp.ClientSession(timeout=timeout, trust_env=True) as session,
            ):
                status = await with_safe_redirects(session, img_path, _status, method="HEAD")
        except Exception as error:
            get_logger().error(f"Error fetching image: {img_path}", error)
            return f"Error fetching image: {img_path}"
        if status is None:
            get_logger().error("Blocked unsafe or over-redirecting image URL")
            return _IMAGE_NOT_ALIVE_MESSAGE
        if status == 404:
            return _IMAGE_NOT_ALIVE_MESSAGE
        return None

    @staticmethod
    def _assert_content(content: str, finish_reason, model: str):
        if content and not content.isspace():
            return content
        get_logger().warning(f"Empty content in model response, finish_reason: {finish_reason}")
        message = f"Empty content in model response (finish_reason: {finish_reason})"
        request = httpx.Request("POST", "https://gomodel.invalid/v1/chat/completions")
        if finish_reason == "length":
            raise EmptyTruncatedResponseError(message, request=request, body=None)
        raise openai.APIError(message, request=request, body=None)

    @staticmethod
    def _record_usage(usage, model: str):
        record_ai_call(usage, model=model)

    @retry(
        retry=retry_if_exception(_should_retry_same_model),
        stop=_stop_same_model_retries,
        wait=_same_model_retry_wait,
        reraise=True,
    )
    async def _chat_completion_with_retry(
        self,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.2,
        img_path: str = None,
        tools=None,
        tool_choice=None,
        parallel_tool_calls=None,
        response_format=None,
        request_extra_body=None,
    ):
        gateway_model = self._gateway_model(model)
        if img_path:
            image_error = await self._image_url_error(img_path)
            if image_error is not None:
                get_logger().error(image_error)
                return image_error, "error"

        system, user = self.normalize_request_prompts(gateway_model, system, user)
        hide_message_logs = message_logging_disabled(self._settings)
        if not hide_message_logs:
            get_logger().debug("Prompts", artifact={"system": system, "user": user})
        messages = self.build_request_messages(
            gateway_model,
            system,
            user,
            image_path=img_path,
        )
        self._apply_prompt_cache_control(messages, gateway_model)
        stream = self._requires_streaming(gateway_model) or _as_bool_setting(
            self._settings.get("gomodel.force_streaming", False),
            setting_name="GOMODEL.FORCE_STREAMING",
        )
        payload = self._build_payload(
            gateway_model,
            messages,
            temperature,
            stream=stream,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            response_format=response_format,
            request_extra_body=request_extra_body,
        )
        client = self._client()
        try:
            response = await client.chat.completions.create(**payload)
            if stream:
                content, finish_reason, usage = await self._consume_stream(response, gateway_model)
            else:
                if not getattr(response, "choices", None):
                    raise openai.APIError(
                        f"No choices in model response from {gateway_model}",
                        request=httpx.Request("POST", "https://gomodel.invalid/v1/chat/completions"),
                        body=None,
                    )
                message = response.choices[0].message
                content = self._response_content(message)
                finish_reason = response.choices[0].finish_reason
                usage = response.usage
                content = self._assert_content(content, finish_reason, gateway_model)
            self._record_usage(usage, model)
            if not hide_message_logs:
                get_logger().debug(
                    "AI response",
                    artifact={"response": content, "messages": messages},
                )
            get_logger().info("AI response received", finish_reason=finish_reason, model=model)
            return content, finish_reason
        except openai.RateLimitError as error:
            get_logger().error(f"Rate limit error during LLM inference: {error}")
            raise
        except openai.APIError as error:
            get_logger().warning(f"Error during LLM inference: {error}")
            raise
        except Exception as error:
            get_logger().warning(f"Unknown error during LLM inference: {error}")
            raise
        finally:
            await self._close_client(client)

    async def _consume_stream(self, response, model: str) -> tuple[str, str | None, object]:
        content_parts = []
        tool_calls: dict[int, dict] = {}
        finish_reason = None
        usage = None
        try:
            async for chunk in response:
                if getattr(chunk, "usage", None) is not None:
                    usage = chunk.usage
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    choice = choices[0]
                    content = _stream_delta_content(choice.delta)
                    if content:
                        content_parts.append(content)
                    for tool_call in getattr(choice.delta, "tool_calls", None) or []:
                        if isinstance(tool_call, dict):
                            index = tool_call.get("index")
                            call_id = tool_call.get("id")
                            call_type = tool_call.get("type")
                            function = tool_call.get("function") or {}
                        else:
                            index = getattr(tool_call, "index", None)
                            call_id = getattr(tool_call, "id", None)
                            call_type = getattr(tool_call, "type", None)
                            function = getattr(tool_call, "function", None)
                        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                            index = len(tool_calls)
                        normalized = tool_calls.setdefault(
                            index,
                            {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if isinstance(call_id, str) and call_id:
                            normalized["id"] = call_id
                        if isinstance(call_type, str) and call_type:
                            normalized["type"] = call_type
                        if isinstance(function, dict):
                            name = function.get("name")
                            arguments = function.get("arguments")
                        else:
                            name = getattr(function, "name", None)
                            arguments = getattr(function, "arguments", None)
                        if isinstance(name, str):
                            normalized["function"]["name"] += name
                        if isinstance(arguments, str):
                            normalized["function"]["arguments"] += arguments
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason
        except httpx.ReadError as error:
            request = httpx.Request("POST", "https://gomodel.invalid/v1/chat/completions")
            raise openai.APIError(
                f"Streaming model response failed: {error}", request=request, body=None
            ) from error
        except httpx.TimeoutException as error:
            request = httpx.Request("POST", "https://gomodel.invalid/v1/chat/completions")
            raise openai.APITimeoutError(request=request) from error
        finally:
            await self._close_stream(response)
        content = "".join(content_parts)
        if tool_calls:
            content = json.dumps(
                {
                    "type": "tool_calls",
                    "content": content,
                    "tool_calls": [tool_calls[index] for index in sorted(tool_calls)],
                },
                ensure_ascii=False,
            )
        content = self._assert_content(content, finish_reason, model)
        return content, finish_reason, usage

    @staticmethod
    async def _close_stream(response):
        close = getattr(response, "close", None) or getattr(response, "aclose", None)
        if close is None:
            return
        try:
            result = close()
            if hasattr(result, "__await__"):
                await result
        except Exception as error:
            get_logger().warning(f"Failed to close streaming response: {type(error).__name__}")

    @staticmethod
    async def _close_client(client):
        close = getattr(client, "close", None) or getattr(client, "aclose", None)
        if not callable(close):
            return
        try:
            result = close()
            if hasattr(result, "__await__"):
                await result
        except Exception as error:
            get_logger().warning(f"Failed to close GoModel client: {type(error).__name__}")

    async def chat_completion(
        self,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.2,
        img_path: str = None,
        tools=None,
        tool_choice=None,
        parallel_tool_calls=None,
        response_format=None,
        request_extra_body=None,
    ):
        return await self._chat_completion_with_retry(
            model,
            system,
            user,
            temperature,
            img_path,
            tools,
            tool_choice,
            parallel_tool_calls,
            response_format,
            request_extra_body,
        )

    async def probe_completion(self, model: str, *, max_tokens: int = 10, timeout: int = 10) -> None:
        gateway_model = self._gateway_model(model)
        client = self._client()
        try:
            await client.chat.completions.create(
                model=gateway_model,
                messages=[{"role": "user", "content": "ok"}],
                max_tokens=max_tokens,
                timeout=timeout,
            )
        finally:
            await self._close_client(client)
