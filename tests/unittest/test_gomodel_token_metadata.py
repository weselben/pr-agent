import asyncio
import threading
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pr_agent.algo import gomodel, token_budget, token_handler
from pr_agent.algo.run_details import get_run_details, init_run_details, record_ai_call
from pr_agent.commands import pr_help_message


def test_go_model_token_routes_normalize_endpoint_version(monkeypatch):
    settings_object = SimpleNamespace(
        get=lambda key, default=None: {
            "GOMODEL.API_BASE": "https://gateway.example",
            "config.ai_timeout": 7,
        }.get(key, default)
    )
    monkeypatch.setattr(gomodel, "get_settings", lambda: settings_object)

    api_base, _api_key, timeout = gomodel._request_route()

    assert api_base == "https://gateway.example/v1"
    assert timeout == 7


def settings(monkeypatch, *, custom_model_max_tokens=-1, max_model_tokens=0):
    values = {
        "GOMODEL.API_BASE": "https://gateway.example/v1/",
        "GOMODEL.API_KEY": "synthetic-gomodel-key",
        "config.ai_timeout": 7,
        "config.custom_model_max_tokens": custom_model_max_tokens,
        "config.max_model_tokens": max_model_tokens,
    }
    settings_object = SimpleNamespace(
        config=SimpleNamespace(
            custom_model_max_tokens=custom_model_max_tokens,
            max_model_tokens=max_model_tokens,
        ),
        get=lambda key, default=None: values.get(key, default),
    )
    monkeypatch.setattr(gomodel, "get_settings", lambda use_context=False: settings_object)
    monkeypatch.setattr(token_budget, "get_settings", lambda use_context=False: settings_object)
    return settings_object


async def test_model_metadata_is_fetched_with_encoded_model_id(monkeypatch):
    settings(monkeypatch)
    requests = []

    def request_json(url, *, api_key=None, timeout=None):
        requests.append((url, api_key, timeout))
        return {
            "id": "openai/gpt-6-luna",
            "metadata": {
                "context_window": 100000,
                "max_output_tokens": 16000,
                "capabilities": {"reasoning": True},
                "categories": ["text_generation"],
            },
        }

    monkeypatch.setattr(gomodel, "_request_json", request_json)
    metadata = await gomodel.fetch_model_metadata("gomodel/openai/gpt-6-luna")
    assert requests == [("https://gateway.example/v1/models/openai%2Fgpt-6-luna", "synthetic-gomodel-key", 7)]
    assert metadata.context_window == 100000
    assert metadata.max_output_tokens == 16000
    assert metadata.capabilities == {"reasoning": True}
    assert metadata.categories == ("text_generation",)


async def test_input_tokens_uses_responses_endpoint_with_instructions(monkeypatch):
    settings(monkeypatch)
    requests = []

    def request_json(url, *, method="GET", payload=None, api_key=None, timeout=None):
        requests.append((url, method, payload, api_key))
        return {"input_tokens": 543}

    monkeypatch.setattr(gomodel, "_request_json", request_json)
    count = await gomodel.count_prompt_tokens("gomodel/openai/gpt-6-luna", "system prompt", "user prompt")
    assert count == 543
    assert len(requests) == 1
    url, method, payload, api_key = requests[0]
    assert url == "https://gateway.example/v1/responses/input_tokens"
    assert method == "POST"
    assert payload == {
        "model": "openai/gpt-6-luna",
        "input": "user prompt",
        "instructions": "system prompt",
    }
    assert api_key == "synthetic-gomodel-key"


async def test_prepared_go_model_context_limits_prompt_budget(monkeypatch):
    settings(monkeypatch)
    monkeypatch.setattr(gomodel, "_metadata_cache", {})
    requests = []

    def request_json(url, *, api_key=None, timeout=None):
        requests.append(url)
        return {"metadata": {"context_window": 100000}}

    monkeypatch.setattr(gomodel, "_request_json", request_json)

    await token_budget.prepare_model_token_limits(object(), "gomodel/openai/gpt-6-luna")
    assert token_budget.get_max_tokens("gomodel/openai/gpt-6-luna") == 100000
    assert requests == ["https://gateway.example/v1/models/openai%2Fgpt-6-luna"]


async def test_custom_limit_still_fetches_go_model_metadata_request(monkeypatch):
    settings(monkeypatch, custom_model_max_tokens=12000)
    fetch = AsyncMock(return_value=gomodel.GoModelModelMetadata(context_window=100000))
    monkeypatch.setattr(gomodel, "fetch_model_metadata", fetch)

    await token_budget.prepare_model_token_limits(object(), "gomodel/openai/gpt-6-luna")
    assert token_budget.get_max_tokens("gomodel/openai/gpt-6-luna") == 12000
    fetch.assert_awaited_once_with("gomodel/openai/gpt-6-luna")


async def test_token_handler_uses_go_model_counter_for_go_models(monkeypatch):
    settings(monkeypatch)
    count = AsyncMock(return_value=555)
    monkeypatch.setattr(gomodel, "count_input_tokens", count)
    handler = token_handler.TokenHandler(model="gomodel/openai/gpt-6-luna")

    result = await asyncio.to_thread(handler.count_tokens, "large patch", True)

    assert result >= 555
    count.assert_awaited_once_with("gomodel/openai/gpt-6-luna", "large patch")


def test_token_handler_falls_back_locally_when_go_model_prompt_count_is_unusable(monkeypatch):
    settings(monkeypatch)
    monkeypatch.setattr(token_handler, "append_protected_system_instructions", lambda prompt: prompt)

    def encode(text, *, disallowed_special=()):
        assert text in ("system", "user")
        return "abc" if text == "system" else "wxyz"

    encoder = SimpleNamespace(encode=encode)
    monkeypatch.setattr(
        token_handler.TokenEncoder,
        "get_token_encoder",
        classmethod(lambda cls, model=None: encoder),
    )
    monkeypatch.setattr(
        gomodel,
        "count_prompt_tokens",
        AsyncMock(return_value=0),
    )
    handler = token_handler.TokenHandler(object(), {}, "system", "user", model="gomodel/my-model")

    assert handler.prompt_tokens == 7


def test_token_handler_falls_back_locally_when_go_model_prompt_count_fails(monkeypatch):
    settings(monkeypatch)
    monkeypatch.setattr(token_handler, "append_protected_system_instructions", lambda prompt: prompt)

    def encode(text, *, disallowed_special=()):
        assert text in ("system", "user")
        return "abc" if text == "system" else "wxyz"

    encoder = SimpleNamespace(encode=encode)
    monkeypatch.setattr(
        token_handler.TokenEncoder,
        "get_token_encoder",
        classmethod(lambda cls, model=None: encoder),
    )
    monkeypatch.setattr(
        gomodel,
        "count_prompt_tokens",
        AsyncMock(side_effect=RuntimeError("unavailable")),
    )
    handler = token_handler.TokenHandler(object(), {}, "system", "user", model="gomodel/my-model")

    assert handler.prompt_tokens == 7


async def test_token_handler_constructor_uses_local_count_inside_event_loop(monkeypatch):
    settings(monkeypatch)
    monkeypatch.setattr(token_handler, "append_protected_system_instructions", lambda prompt: prompt)
    remote_count = AsyncMock(return_value=500)
    monkeypatch.setattr(gomodel, "count_prompt_tokens", remote_count)
    patch_counter = AsyncMock(return_value=600)
    monkeypatch.setattr(gomodel, "count_input_tokens", patch_counter)
    encoder = SimpleNamespace(encode=lambda text, *, disallowed_special=(): "x" * len(text))
    monkeypatch.setattr(
        token_handler.TokenEncoder,
        "get_token_encoder",
        classmethod(lambda cls, model=None: encoder),
    )

    handler = token_handler.TokenHandler(object(), {}, "system", "user", model="gomodel/my-model")

    assert handler.prompt_tokens == len("system") + len("user")
    assert handler.count_tokens("large patch", force_accurate=True) > 0
    remote_count.assert_not_awaited()
    patch_counter.assert_not_awaited()


async def test_go_model_metadata_cache_is_scoped_to_credentials(monkeypatch):
    monkeypatch.setattr(gomodel, "_metadata_cache", {})
    values = {
        "GOMODEL.API_BASE": "https://gateway.example/v1/",
        "GOMODEL.API_KEY": "key-one",
    }
    settings_object = SimpleNamespace(
        get=lambda key, default=None: values.get(key, default)
    )
    monkeypatch.setattr(gomodel, "get_settings", lambda use_context=False: settings_object)

    def request_json(url, *, api_key=None, timeout=None):
        assert url == "https://gateway.example/v1/models/openai%2Fgpt-6-luna"
        return {"metadata": {"context_window": 100000 if api_key == "key-one" else 200000}}

    monkeypatch.setattr(gomodel, "_request_json", request_json)
    first = await gomodel.fetch_model_metadata("gomodel/openai/gpt-6-luna")
    values["GOMODEL.API_KEY"] = "key-two"
    second = await gomodel.fetch_model_metadata("gomodel/openai/gpt-6-luna")

    assert first.context_window == 100000
    assert second.context_window == 200000


async def test_go_model_metadata_cache_is_scoped_to_api_base_and_model(monkeypatch):
    monkeypatch.setattr(gomodel, "_metadata_cache", {})
    values = {
        "GOMODEL.API_BASE": "https://gateway-one.example/v1",
        "GOMODEL.API_KEY": "same-key",
    }
    settings_object = SimpleNamespace(
        get=lambda key, default=None: values.get(key, default)
    )
    monkeypatch.setattr(gomodel, "get_settings", lambda use_context=False: settings_object)

    def request_json(url, *, api_key=None, timeout=None):
        if "gateway-one" in url:
            context_window = 100000
        elif "claude" in url:
            context_window = 300000
        else:
            context_window = 200000
        return {"metadata": {"context_window": context_window}}

    monkeypatch.setattr(gomodel, "_request_json", request_json)
    model = "gomodel/openai/gpt-6-luna"
    first = await gomodel.fetch_model_metadata(model)
    assert gomodel.get_cached_model_metadata(model) == first

    values["GOMODEL.API_BASE"] = "https://gateway-two.example/v1"
    assert gomodel.get_cached_model_metadata(model) is None
    second = await gomodel.fetch_model_metadata(model)
    other_model = await gomodel.fetch_model_metadata("gomodel/anthropic/claude-sonnet-5")

    assert second.context_window == 200000
    assert other_model.context_window == 300000
    assert gomodel.get_cached_model_metadata(model) == second
    assert gomodel.get_cached_model_metadata("gomodel/anthropic/claude-sonnet-5") == other_model


async def test_go_model_metadata_cache_is_normalized_across_selectors(monkeypatch):
    monkeypatch.setattr(gomodel, "_metadata_cache", {})
    values = {
        "GOMODEL.API_BASE": "https://gateway.example/v1",
        "GOMODEL.API_KEY": "same-key",
    }
    settings_object = SimpleNamespace(
        get=lambda key, default=None: values.get(key, default)
    )
    monkeypatch.setattr(gomodel, "get_settings", lambda use_context=False: settings_object)

    def request_json(url, *, api_key=None, timeout=None):
        assert url == "https://gateway.example/v1/models/openai%2Ftest-model"
        return {"metadata": {"context_window": 32000, "max_output_tokens": 4096}}

    monkeypatch.setattr(gomodel, "_request_json", request_json)
    first = await gomodel.fetch_model_metadata("gomodel/openai/test-model")

    assert gomodel.get_cached_model_metadata("openai/test-model") == first


async def test_prepare_model_token_limits_fetches_metadata_with_custom_limit(monkeypatch):
    settings(monkeypatch, custom_model_max_tokens=8000)
    fetch = AsyncMock(return_value=gomodel.GoModelModelMetadata(context_window=32000))
    monkeypatch.setattr(gomodel, "fetch_model_metadata", fetch)

    await token_budget.prepare_model_token_limits(None, "gomodel/openai/test-model")

    fetch.assert_awaited_once_with("gomodel/openai/test-model")


async def test_stale_metadata_is_not_a_custom_limit(monkeypatch):
    settings(monkeypatch)
    stale_metadata = gomodel.GoModelModelMetadata(context_window=32000)
    monkeypatch.setattr(gomodel, "get_cached_model_metadata", lambda model: stale_metadata)
    fetch = AsyncMock(side_effect=gomodel.GoModelError("metadata unavailable"))
    monkeypatch.setattr(gomodel, "fetch_model_metadata", fetch)

    with pytest.raises(token_budget.ModelContextPreparationError):
        await token_budget.prepare_model_token_limits(None, "gomodel/openai/test-model")


def test_help_go_model_metadata_limits_output_budget(monkeypatch):
    settings(monkeypatch, custom_model_max_tokens=1000)
    metadata = gomodel.GoModelModelMetadata(context_window=1000, max_output_tokens=200)
    monkeypatch.setattr(pr_help_message, "get_cached_model_metadata", lambda model: metadata)
    message = object.__new__(pr_help_message.PRHelpMessage)
    message.ai_handler = object()

    assert message._get_prompt_budget("gomodel/my-model") == 800


def test_help_go_model_budget_honors_requested_output_cap(monkeypatch):
    settings(monkeypatch)
    help_settings = SimpleNamespace(
        config=SimpleNamespace(
            get=lambda key, default=None: {"max_output_tokens": 2000}.get(key, default)
        )
    )
    metadata = gomodel.GoModelModelMetadata(context_window=32000, max_output_tokens=32000)
    monkeypatch.setattr(pr_help_message, "get_settings", lambda: help_settings)
    monkeypatch.setattr(pr_help_message, "get_cached_model_metadata", lambda model: metadata)
    monkeypatch.setattr(pr_help_message, "get_max_tokens", lambda *args, **kwargs: 32000)
    monkeypatch.setattr(pr_help_message, "get_max_input_tokens", lambda model: None)
    message = object.__new__(pr_help_message.PRHelpMessage)
    message.ai_handler = SimpleNamespace(get_output_token_limit=lambda model: 4096)

    assert message._get_prompt_budget("gomodel/my-model") == 27904


def test_help_go_model_budget_bounds_effective_output_cap_with_metadata(monkeypatch):
    settings(monkeypatch)
    help_settings = SimpleNamespace(
        config=SimpleNamespace(
            get=lambda key, default=None: {"max_output_tokens": 5000}.get(key, default)
        )
    )
    metadata = gomodel.GoModelModelMetadata(context_window=20000, max_output_tokens=2000)
    monkeypatch.setattr(pr_help_message, "get_settings", lambda: help_settings)
    monkeypatch.setattr(pr_help_message, "get_cached_model_metadata", lambda model: metadata)
    monkeypatch.setattr(pr_help_message, "get_max_tokens", lambda *args, **kwargs: 20000)
    monkeypatch.setattr(pr_help_message, "get_max_input_tokens", lambda model: None)
    message = object.__new__(pr_help_message.PRHelpMessage)
    message.ai_handler = SimpleNamespace(get_output_token_limit=lambda model: 5000)

    assert message._get_prompt_budget("gomodel/my-model") == 18000


def test_help_go_model_without_metadata_uses_default_output_reserve(monkeypatch):
    settings(monkeypatch, custom_model_max_tokens=5000)
    help_settings = SimpleNamespace(
        config=SimpleNamespace(
            get=lambda key, default=None: {"max_output_tokens": 2000}.get(key, default)
        )
    )
    monkeypatch.setattr(pr_help_message, "get_settings", lambda: help_settings)
    monkeypatch.setattr(pr_help_message, "get_cached_model_metadata", lambda model: None)
    message = object.__new__(pr_help_message.PRHelpMessage)
    message.ai_handler = object()

    assert message._get_prompt_budget("gomodel/my-model") == 3000


async def test_help_prompt_fitting_runs_off_event_loop_thread(monkeypatch):
    loop_thread = threading.get_ident()
    fit_threads = []
    message = object.__new__(pr_help_message.PRHelpMessage)
    message.vars = {"question": "help", "snippets": "docs"}
    message.ai_handler = SimpleNamespace(
        chat_completion=AsyncMock(return_value=("response: ok", "stop"))
    )
    message._available_docs_files = set()

    def fit_prompts(variables, model):
        fit_threads.append(threading.get_ident())
        return "system", "user", variables["snippets"]

    message._fit_prompts = fit_prompts
    monkeypatch.setattr(pr_help_message, "prepare_model_token_limits", AsyncMock())
    monkeypatch.setattr(
        pr_help_message,
        "get_settings",
        lambda: SimpleNamespace(config=SimpleNamespace(temperature=0.2)),
    )

    result = await message._prepare_prediction("gomodel/my-model")

    assert result == {"response": "ok"}
    assert fit_threads and fit_threads[0] != loop_thread


def test_help_command_uses_go_model_prompt_counter(monkeypatch):
    def count(model, system, user):
        return 777

    monkeypatch.setattr(pr_help_message, "count_prompt_tokens_sync", count)
    assert pr_help_message.PRHelpMessage._count_prompt_tokens("gomodel/my-model", "system", "user") == 777


def test_go_model_usage_aliases_and_zero_cost_are_recorded(monkeypatch):
    settings(monkeypatch)
    init_run_details()
    record_ai_call(
        {
            "input_tokens": 11,
            "output_tokens": 3,
            "total_tokens": 14,
            "input_tokens_details": {"cached_tokens": 5},
            "cost": "0",
        },
        model="gomodel/my-model",
        cost_usd=0.25,
    )
    details = get_run_details()
    assert details.prompt_tokens == 11
    assert details.completion_tokens == 3
    assert details.total_tokens == 14
    assert details.cache_read_tokens == 5
    assert details.total_cost_usd == 0
    assert details.known_cost_call_count == 1
    assert details.cost_status == "complete"


def test_go_model_usage_cost_overrides_positive_cost_estimate(monkeypatch):
    settings(monkeypatch)
    init_run_details()
    record_ai_call({"cost": "0.10"}, model="gomodel/my-model", cost_usd=0.25)

    details = get_run_details()

    assert details.total_cost_usd == Decimal("0.10")
