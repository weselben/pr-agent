"""Details of a single PR-Agent run, collected while the command executes.

The data is held in a ``ContextVar`` so that the AI handler can record token
usage without changing ``chat_completion``'s return signature. Context vars are
copied into ``asyncio`` child tasks while still referencing the same mutable
``RunDetails`` object, so concurrent AI calls accumulate into one instance and
stay isolated between concurrent requests.
"""

import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Optional

from pr_agent.algo.gomodel import is_gomodel_model

_run_details: ContextVar[Optional["RunDetails"]] = ContextVar(
    "pr_agent_run_details", default=None
)


@dataclass
class RunDetails:
    """Counters and identifiers accumulated over a single command run.

    Every field is filled opportunistically: whatever the provider does not report
    stays at its default, and the renderer omits the corresponding line rather than
    displaying a zero.
    """

    # Model that produced the answer, which differs from `config.model` when a fallback
    # took over. Stays None when no prediction succeeded, which the renderer reads as
    # "nothing worth showing".
    model_used: str | None = None
    # Retain every model contributing to a merged review; keep scalar output for other commands.
    models_used: list[str] = field(default_factory=list)
    # Sticky: once a fallback has won, a later success on the primary model must not
    # clear this, or the comment would hide that a fallback ran at all.
    fallback_used: bool = False
    # Input/output tokens summed over every AI call of the run. Named after the
    # normalized usage object, which is what the collector reads. Both stay 0 when no usage
    # reaches the collector, e.g. streaming responses or the langchain handler.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Provider-reported total when available, otherwise derived from prompt + completion.
    # Counts failed fallback attempts as well, so it reflects what the run really cost,
    # while `model_used` names only the model behind the final answer.
    total_tokens: int = 0
    # Provider-reported prompt-cache activity summed over every AI call of the run.
    # Named after normalized usage fields (Anthropic cache_read_input_tokens /
    # cache_creation_input_tokens; OpenAI/GoModel details and DeepSeek aliases map onto them).
    # Both stay 0 when the provider does not report cache usage.
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    # Successful LLM invocations, counted even when their token usage is unavailable.
    num_ai_calls: int = 0
    # Accumulate costs only when cost output is enabled and a provider or gateway can
    # synchronously price a successful response. Use the known-call count to distinguish
    # priced calls from missing pricing data. Retain per-model totals to
    # keep fallback and multi-call runs auditable.
    total_cost_usd: Decimal = field(default_factory=lambda: Decimal(0))
    known_cost_call_count: int = 0
    model_costs_usd: dict[str, Decimal] = field(default_factory=dict)
    # Monotonic reference taken when the collector is installed, i.e. at the top of the
    # command's run(). Monotonic so that wall-clock adjustments cannot yield a negative duration.
    start_time: float = field(default_factory=time.monotonic)
    # Set when a command caught its own error and, because `propagate_command_errors` is false by
    # default, returned normally anyway. Without this a caller cannot tell a run that published
    # nothing because it failed from one that had nothing to say.
    command_failed: bool = False

    @property
    def duration_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.start_time)

    @property
    def has_token_usage(self) -> bool:
        return (
            self.total_tokens > 0
            or self.prompt_tokens > 0
            or self.completion_tokens > 0
        )

    @property
    def has_cache_usage(self) -> bool:
        return self.cache_read_tokens > 0 or self.cache_creation_tokens > 0

    @property
    def cost_status(self) -> str:
        """Return whether every, some, or none of the successful calls were priced."""
        if self.known_cost_call_count == 0:
            return "unavailable"
        if self.known_cost_call_count == self.num_ai_calls:
            return "complete"
        return "partial"


def init_run_details() -> RunDetails:
    """Install a fresh collector for the current run and return it."""
    details = RunDetails()
    _run_details.set(details)
    return details


def get_run_details() -> RunDetails | None:
    """Return the collector for the current run, or None if not initialized."""
    return _run_details.get()


def record_command_failure() -> None:
    """Mark the current run as failed, for a command that is about to swallow its own error."""
    details = get_run_details()
    if details is None:
        return
    details.command_failed = True


def command_failed() -> bool:
    """Whether the current run recorded a swallowed failure."""
    details = get_run_details()
    return bool(details is not None and details.command_failed)


def record_model_used(model: str, is_fallback: bool) -> None:
    """Record the model that produced a successful completion."""
    details = get_run_details()
    if details is None:
        return
    details.model_used = model
    if is_fallback:
        # sticky: later primary success must not hide that a fallback ran
        details.fallback_used = True


def _usage_value(usage, name: str):
    if isinstance(usage, dict):
        return usage.get(name)
    value = getattr(usage, name, None)
    if value is None and hasattr(usage, "model_dump"):
        try:
            serialized = usage.model_dump()
        except Exception:
            return None
        if isinstance(serialized, dict):
            value = serialized.get(name)
    return value


def _read_token_field(usage, *names: str) -> int:
    for name in names:
        value = _usage_value(usage, name)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return 0


def _read_cache_token_field(usage, public_name: str, private_name: str) -> int:
    """Read a cache-token field from a provider usage object or dict.

    LiteLLM normalizes common provider fields, while raw payloads may use the
    OpenAI details objects or Anthropic/DeepSeek names. The details sub-object
    may be None, so the lookup must never assume it is a mapping.
    """
    read_aliases = ("prompt_tokens_details", "prompt_cache_hit_tokens", "input_tokens_details")
    if isinstance(usage, dict):
        value = _usage_value(usage, public_name)
    else:
        value = _usage_value(usage, public_name)
        if value is None:
            value = getattr(usage, private_name, None)
    if value is None and public_name == "cache_read_input_tokens":
        for alias in read_aliases:
            details = _usage_value(usage, alias)
            if isinstance(details, dict):
                value = details.get("cached_tokens")
            elif isinstance(details, int) and not isinstance(details, bool):
                value = details
            elif details is not None:
                value = getattr(details, "cached_tokens", None)
            if value is not None:
                break
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def add_token_usage(usage) -> None:
    """Accumulate token counts from a provider-neutral usage object or dict."""
    details = get_run_details()
    if details is None or usage is None:
        return
    prompt_tokens = _read_token_field(usage, "prompt_tokens", "input_tokens")
    completion_tokens = _read_token_field(usage, "completion_tokens", "output_tokens")
    total_tokens = _read_token_field(usage, "total_tokens") or (
        prompt_tokens + completion_tokens
    )
    details.prompt_tokens += prompt_tokens
    details.completion_tokens += completion_tokens
    details.total_tokens += total_tokens
    details.cache_read_tokens += _read_cache_token_field(
        usage, "cache_read_input_tokens", "_cache_read_input_tokens"
    )
    details.cache_creation_tokens += _read_cache_token_field(
        usage, "cache_creation_input_tokens", "_cache_creation_input_tokens"
    )


def _as_decimal_cost(cost_usd, *, allow_zero: bool = False) -> Decimal | None:
    """Normalize a positive finite USD value without introducing float math.

    Zero is rejected on purpose: litellm.completion_cost returns 0.0 both for
    zero-priced model entries (e.g. local/ollama models) and for usage without
    billable tokens, so a zero here means "could not be priced", not "free" —
    recording it would render a false "$0.00" with cost status complete.
    """
    if cost_usd is None or isinstance(cost_usd, bool):
        return None
    try:
        cost = cost_usd if isinstance(cost_usd, Decimal) else Decimal(str(cost_usd))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not cost.is_finite() or cost < 0 or (cost == 0 and not allow_zero):
        return None
    return cost


def _read_usage_cost(usage) -> Decimal | None:
    for name in ("cost", "response_cost"):
        value = _usage_value(usage, name)
        if value is None or isinstance(value, bool):
            continue
        try:
            return Decimal(str(value))
        except (InvalidOperation, TypeError, ValueError):
            continue
    return None


def record_ai_call(usage=None, model: str | None = None, cost_usd=None) -> None:
    """Count one successful AI call and accumulate usage and known cost."""
    details = get_run_details()
    if details is None:
        return
    details.num_ai_calls += 1
    if usage is not None:
        add_token_usage(usage)
    cost = _as_decimal_cost(cost_usd)
    fallback_cost = _as_decimal_cost(cost_usd, allow_zero=True)
    if cost is None and is_gomodel_model(model) and not fallback_cost:
        # GoModel's usage.cost=0 marks a priced free request; unlike LiteLLM,
        # zero is known there rather than a substitute for unavailable pricing.
        cost = _as_decimal_cost(_read_usage_cost(usage), allow_zero=True)
    if cost is not None:
        details.total_cost_usd += cost
        details.known_cost_call_count += 1
        model_name = model or "unknown"
        details.model_costs_usd[model_name] = details.model_costs_usd.get(model_name, Decimal(0)) + cost
