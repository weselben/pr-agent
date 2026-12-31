"""GoModel gateway preflight checks used by the CLI and GitHub Action."""

import asyncio
import os
import sys

from pr_agent.algo.ai_handlers.gomodel_ai_handler import GoModelAIHandler
from pr_agent.algo.output_sinks import _check_output_sinks
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.git_provider import redact_credentials
from pr_agent.log import get_logger

DOCTOR_COMMANDS = ("doctor",)
_PING_MODEL_SYSTEM = "You are a health check probe. Reply with exactly: ok"


def _api_base() -> str:
    settings = get_settings()
    value = (
        settings.get("gomodel.api_base", None)
        or settings.get("GOMODEL.API_BASE", None)
        or os.environ.get("GOMODEL_API_BASE")
    )
    return value.strip() if isinstance(value, str) else ""


def missing_provider_key_env_vars() -> tuple[str, tuple[str, ...]] | None:
    """Keep the Action gate API stable while checking the gateway endpoint it needs."""
    if _api_base():
        return None
    return "gomodel", ("GOMODEL_API_BASE", "GOMODEL__API_BASE")


def _check_config(model: str) -> tuple[bool, str]:
    if model:
        return True, f"config.model = {model}"
    return False, "config.model is empty; set it in configuration.toml or CONFIG__MODEL"


def _check_gateway() -> tuple[bool, str]:
    if _api_base():
        return True, "GoModel gateway endpoint configured"
    return False, "GoModel api_base is empty; set GOMODEL_API_BASE or GOMODEL__API_BASE"


async def _check_model_ping(handler: GoModelAIHandler, model: str, timeout: int) -> tuple[bool, str]:
    try:
        await handler.probe_completion(model, timeout=timeout)
    except Exception as error:
        error_type = type(error).__name__
        get_logger().debug(f"Doctor GoModel ping failed: {error_type}")
        return False, f"model completion failed: {error_type}"
    return True, "model completion succeeded"


def _print_report(report: str) -> None:
    try:
        print(report)
    except UnicodeEncodeError:
        buffer = getattr(sys.stdout, "buffer", None)
        if buffer is None:
            raise
        sys.stdout.flush()
        buffer.write((report + "\n").encode("utf-8"))
        buffer.flush()


async def run_doctor_checks() -> int:
    """Check the configured gateway, one model request, and output-sink settings."""
    settings = get_settings()
    model = str(settings.config.get("model", "") or "")
    timeout = settings.get("MOSAICO.HEALTH_TIMEOUT_SECONDS", 10)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        timeout = 10
    handler = GoModelAIHandler()

    results = [
        _check_config(model),
        _check_gateway(),
    ]
    if model and _api_base():
        try:
            async with asyncio.timeout(timeout):
                results.append(await _check_model_ping(handler, model, int(timeout)))
        except Exception as error:
            reason = redact_credentials(str(error).split("\n")[0])[:200]
            results.append((False, f"model completion failed: {reason}"))
    else:
        results.append((False, "model completion skipped until model and GoModel endpoint are configured"))
    try:
        sink_result = _check_output_sinks(settings.get("push_outputs", {}) or {})
    except Exception:
        sink_result = False, "push_outputs configuration could not be checked"
    if sink_result is not None:
        results.append(sink_result)

    lines = [f"{'✓' if ok else '✗'} {detail}" for ok, detail in results]
    passed = sum(1 for ok, _ in results if ok)
    lines.append(f"{passed} of {len(results)} checks passed")
    _print_report("\n".join(lines))
    return 0 if passed == len(results) else 1
