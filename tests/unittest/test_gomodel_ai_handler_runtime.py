"""Focused tests for the direct GoModel OpenAI-compatible chat client."""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from pr_agent.algo.ai_handlers import gomodel_ai_handler
from pr_agent.log import get_logger


class FakeConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


class FakeSettings:
    def __init__(self, settings=None, config=None):
        self.config = FakeConfig(config)
        self.values = settings or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


class FakeCompletions:
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            return None
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeChatClient:
    def __init__(self, responses=()):
        self.chat = SimpleNamespace(completions=FakeCompletions(responses))
        self.init_args = {}
        self.closed = False

    async def close(self):
        self.closed = True


class FakeStream:
    def __init__(self, chunks=(), usage=None):
        self.chunks = list(chunks)
        self.usage = usage
        self.closed = False

    def __aiter__(self):
        async def iterate():
            for chunk in self.chunks:
                yield chunk
            yield SimpleNamespace(choices=[], usage=self.usage)

        return iterate()

    async def aclose(self):
        self.closed = True


@pytest.fixture
def fake_settings(monkeypatch):
    settings = FakeSettings(
        settings={
            "gomodel.api_base": "https://go-model-endpoint.test",
            "gomodel.api_key": "safe-key",
            "GOMODEL.TURN_OFF_MESSAGE_LOGGING": True,
        },
        config={
            "num_retries": 1,
            "reasoning_effort": "low",
            "repetition_penalty": 0.3,
            "max_output_tokens": 250,
            "add_user_to_requests": False,
            "custom_reasoning_model": False,
            "no_temperature_models": [],
            "additional_reasoning_effort_models": ["gpt-4o"],
        },
    )
    monkeypatch.setattr(gomodel_ai_handler, "get_settings", lambda: settings)
    monkeypatch.setattr(gomodel_ai_handler, "global_settings", settings)
    return settings


def _completion_message(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _completion_response(content="ok", tool_calls=None, finish_reason="stop", usage=None):
    choice = SimpleNamespace(
        message=_completion_message(content=content, tool_calls=tool_calls),
        finish_reason=finish_reason,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def _stream_chunk(content=None, finish_reason=None, usage=None, tool_calls=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def _patch_client(monkeypatch, responses=()):
    client = FakeChatClient(responses)

    def factory(**kwargs):
        client.init_args = kwargs
        return client

    monkeypatch.setattr(gomodel_ai_handler, "AsyncOpenAI", factory)
    return client


@pytest.mark.asyncio
async def test_direct_client_preserves_provider_selectors(fake_settings, monkeypatch):
    client = _patch_client(monkeypatch, [_completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    await handler.chat_completion("chatgpt/gpt-4o", "system", "user")

    payload = client.chat.completions.calls[0]
    assert payload["model"] == "chatgpt/gpt-4o"
    assert client.init_args["base_url"] == "https://go-model-endpoint.test/v1"
    assert client.init_args["max_retries"] == 0
    assert "custom_llm_provider" not in payload
    assert client.closed is True


@pytest.mark.asyncio
async def test_gemini_selector_routes_through_gateway_without_provider_credentials(
    fake_settings, monkeypatch
):
    monkeypatch.setenv("GOOGLE_API_KEY", "unrelated-gemini-key")
    client = _patch_client(monkeypatch, [_completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    await handler.chat_completion("gemini/gemini-3.8-pro", "system", "user")

    payload = client.chat.completions.calls[0]
    assert payload["model"] == "gemini/gemini-3.8-pro"
    assert client.init_args["api_key"] == "safe-key"
    assert "custom_llm_provider" not in payload


@pytest.mark.asyncio
async def test_openai_credentials_are_not_forwarded_to_gateway(fake_settings, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
    client = _patch_client(monkeypatch, [_completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    await handler.chat_completion("openai/gpt-4o", "system", "user")

    assert client.init_args["api_key"] == "safe-key"
    assert "custom_llm_provider" not in client.chat.completions.calls[0]


@pytest.mark.asyncio
async def test_legacy_gomodel_prefix_is_stripped(fake_settings, monkeypatch):
    client = _patch_client(monkeypatch, [_completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    await handler.chat_completion("gomodel/gemini/gemini-3.8-pro", "system", "user")

    payload = client.chat.completions.calls[0]
    assert payload["model"] == "gemini/gemini-3.8-pro"


@pytest.mark.asyncio
async def test_keyless_gateway_request_uses_gomodel_key_alias(monkeypatch):
    settings = FakeSettings({"gomodel.api_base": "https://go-model-endpoint.test"})
    monkeypatch.setattr(gomodel_ai_handler, "get_settings", lambda: settings)
    monkeypatch.setattr(gomodel_ai_handler, "global_settings", settings)
    for name in ("GOMODEL_API_KEY", "GOMODEL__API_KEY", "OPENAI_API_KEY", "OPENAI_LIKE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    client = _patch_client(monkeypatch, [_completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    await handler.chat_completion("gomodel/openai/gpt-4o", "system", "user")

    assert client.init_args["api_key"] == gomodel_ai_handler.KEYLESS_GOMODEL_API_KEY


@pytest.mark.asyncio
async def test_probe_routes_original_gateway_selector(fake_settings, monkeypatch):
    client = _patch_client(monkeypatch, [_completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    await handler.probe_completion(model="gomodel/openai/gpt-4o")

    assert client.chat.completions.calls[0]["model"] == "openai/gpt-4o"
    assert client.init_args["base_url"] == "https://go-model-endpoint.test/v1"
    assert client.closed is True


@pytest.mark.asyncio
async def test_empty_gateway_model_fails_before_client_creation(fake_settings, monkeypatch):
    client = _patch_client(monkeypatch)
    handler = gomodel_ai_handler.GoModelAIHandler()

    with pytest.raises(ValueError, match="GoModel model ID was not resolved"):
        await handler.chat_completion("gomodel/", "system", "user")

    assert client.chat.completions.calls == []


@pytest.mark.asyncio
async def test_non_streaming_response_records_display_model(fake_settings, monkeypatch):
    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3)
    client = _patch_client(monkeypatch, [_completion_response("ok", usage=usage)])
    recorded = []
    monkeypatch.setattr(
        gomodel_ai_handler,
        "record_ai_call",
        lambda call_usage, model=None: recorded.append((call_usage, model)),
    )
    handler = gomodel_ai_handler.GoModelAIHandler()

    response, finish_reason = await handler.chat_completion("gomodel/openai/gpt-4o", "system", "user")

    assert response == "ok"
    assert finish_reason == "stop"
    assert recorded == [(usage, "gomodel/openai/gpt-4o")]
    assert client.chat.completions.calls[0]["model"] == "openai/gpt-4o"


@pytest.mark.asyncio
async def test_request_maps_special_fields_into_extra_body(fake_settings, monkeypatch):
    client = _patch_client(monkeypatch, [_completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    await handler.chat_completion("openai/gpt-4o", "system", "user")

    payload = client.chat.completions.calls[0]
    assert payload["max_tokens"] == 250
    assert payload["extra_body"]["reasoning_effort"] == "low"
    assert payload["extra_body"]["repetition_penalty"] == 0.3
    assert "reasoning" not in payload
    assert "repetition_penalty" not in payload


def test_comma_delimited_no_temperature_setting_is_split(fake_settings, monkeypatch):
    fake_settings.config.values["no_temperature_models"] = "gpt-4o,o1"
    handler = gomodel_ai_handler.GoModelAIHandler()

    payload = handler._build_payload(
        "openai/gpt-4o",
        [{"role": "user", "content": "user"}],
        0.2,
    )

    assert "temperature" not in payload


def test_string_false_does_not_combine_prompts(fake_settings):
    fake_settings.config.values["custom_reasoning_model"] = "false"
    handler = gomodel_ai_handler.GoModelAIHandler()

    messages = handler.build_request_messages("openai/gpt-4o", "system", "user")

    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[1]["content"] == "user"


@pytest.mark.asyncio
async def test_request_forwards_tool_and_response_format_options(fake_settings, monkeypatch):
    client = _patch_client(monkeypatch, [_completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()
    tools = [{"type": "function", "function": {"name": "noop", "parameters": {}}}]

    await handler.chat_completion(
        "openai/gpt-4o",
        "system",
        "user",
        tools=tools,
        tool_choice="auto",
        parallel_tool_calls=True,
        response_format={"type": "json_object"},
    )

    payload = client.chat.completions.calls[0]
    assert payload["tools"] == tools
    assert payload["tool_choice"] == "auto"
    assert payload["parallel_tool_calls"] is True
    assert payload["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_tool_only_response_is_normalized_without_empty_content_error(fake_settings, monkeypatch):
    tool_calls = [
        openai.types.chat.ChatCompletionMessageToolCall(
            id="call-1",
            type="function",
            function={"name": "noop", "arguments": "{}"},
        )
    ]
    _patch_client(
        monkeypatch,
        [_completion_response(content=None, tool_calls=tool_calls, finish_reason="tool_calls")],
    )
    handler = gomodel_ai_handler.GoModelAIHandler()

    response, finish_reason = await handler.chat_completion("openai/gpt-4o", "system", "user")

    assert finish_reason == "tool_calls"
    assert json.loads(response)["tool_calls"][0]["function"]["name"] == "noop"


@pytest.mark.asyncio
async def test_streaming_request_and_response(fake_settings, monkeypatch):
    fake_settings.values["gomodel.force_streaming"] = True
    chunks = [_stream_chunk(content="stream", finish_reason="stop")]
    stream_response = FakeStream(
        chunks,
        usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2, total_tokens=6),
    )
    client = _patch_client(monkeypatch, [stream_response])
    handler = gomodel_ai_handler.GoModelAIHandler()

    response, finish_reason = await handler.chat_completion("openai/gpt-4o", "system", "user")

    payload = client.chat.completions.calls[0]
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}
    assert response == "stream"
    assert finish_reason == "stop"
    assert stream_response.closed is True
    assert client.closed is True


@pytest.mark.asyncio
async def test_string_false_does_not_force_streaming(fake_settings, monkeypatch):
    fake_settings.values["gomodel.force_streaming"] = "false"
    client = _patch_client(monkeypatch, [_completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    await handler.chat_completion("openai/gpt-4o", "system", "user")

    assert client.chat.completions.calls[0].get("stream", False) is False


@pytest.mark.asyncio
async def test_rate_limit_error_is_retried(fake_settings, monkeypatch):
    request = httpx.Request("POST", "https://go-model-endpoint.test/v1/chat/completions")
    error = openai.RateLimitError(
        "rate limit",
        response=httpx.Response(429, headers={"Retry-After": "0.001"}, request=request),
        body=None,
    )
    client = _patch_client(monkeypatch, [error, _completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    response, finish_reason = await handler.chat_completion("openai/gpt-4o", "system", "user")

    assert response == "ok"
    assert finish_reason == "stop"
    assert len(client.chat.completions.calls) == 2
    assert client.closed is True


@pytest.mark.asyncio
async def test_zero_num_retries_makes_one_attempt(fake_settings, monkeypatch):
    fake_settings.config.values["num_retries"] = 0
    request = httpx.Request("POST", "https://go-model-endpoint.test/v1/chat/completions")
    error = openai.RateLimitError(
        "rate limit",
        response=httpx.Response(429, request=request),
        body=None,
    )
    client = _patch_client(monkeypatch, [error, _completion_response("unused")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    with pytest.raises(openai.RateLimitError):
        await handler.chat_completion("openai/gpt-4o", "system", "user")

    assert len(client.chat.completions.calls) == 1
    assert client.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_enabled, expected_calls", [(False, 1), (True, 2)])
async def test_timeout_retry_respects_same_model_setting(fake_settings, monkeypatch, retry_enabled, expected_calls):
    fake_settings.config.values["retry_same_model_on_timeout"] = retry_enabled
    request = httpx.Request("POST", "https://go-model-endpoint.test/v1/chat/completions")
    error = openai.APITimeoutError(request=request)
    client = _patch_client(monkeypatch, [error, _completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    if retry_enabled:
        response, finish_reason = await handler.chat_completion("openai/gpt-4o", "system", "user")
        assert (response, finish_reason) == ("ok", "stop")
    else:
        with pytest.raises(openai.APITimeoutError):
            await handler.chat_completion("openai/gpt-4o", "system", "user")

    assert len(client.chat.completions.calls) == expected_calls
    assert client.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_enabled, expected_calls", [(False, 1), (True, 2)])
async def test_length_retry_respects_same_model_setting(fake_settings, monkeypatch, retry_enabled, expected_calls):
    fake_settings.config.values["retry_same_model_on_length"] = retry_enabled
    truncated = _completion_response(content=None, finish_reason="length")
    client = _patch_client(monkeypatch, [truncated, _completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    if retry_enabled:
        response, finish_reason = await handler.chat_completion("openai/gpt-4o", "system", "user")
        assert (response, finish_reason) == ("ok", "stop")
    else:
        with pytest.raises(gomodel_ai_handler.EmptyTruncatedResponseError):
            await handler.chat_completion("openai/gpt-4o", "system", "user")

    assert len(client.chat.completions.calls) == expected_calls
    assert client.closed is True


@pytest.mark.asyncio
async def test_streamed_tool_calls_are_preserved(fake_settings, monkeypatch):
    fake_settings.values["gomodel.force_streaming"] = True
    first_call = SimpleNamespace(
        index=0,
        id="call-1",
        type="function",
        function=SimpleNamespace(name="noop", arguments="{"),
    )
    final_call = SimpleNamespace(
        index=0,
        id=None,
        type=None,
        function=SimpleNamespace(name=None, arguments="}"),
    )
    stream_response = FakeStream([
        _stream_chunk(tool_calls=[first_call]),
        _stream_chunk(finish_reason="tool_calls", tool_calls=[final_call]),
    ])
    client = _patch_client(monkeypatch, [stream_response])
    handler = gomodel_ai_handler.GoModelAIHandler()

    response, finish_reason = await handler.chat_completion("openai/gpt-4o", "system", "user")

    parsed = json.loads(response)
    assert finish_reason == "tool_calls"
    assert parsed["tool_calls"][0]["function"] == {"name": "noop", "arguments": "{}"}
    assert stream_response.closed is True
    assert client.closed is True


@pytest.mark.asyncio
async def test_request_scoped_settings_are_reflected_on_new_requests(fake_settings, monkeypatch):
    client = _patch_client(
        monkeypatch,
        [_completion_response("ok"), _completion_response("ok")],
    )
    handler = gomodel_ai_handler.GoModelAIHandler()
    created_clients = []

    def factory(**kwargs):
        client.init_args = kwargs
        created_clients.append(dict(kwargs))
        return client

    monkeypatch.setattr(gomodel_ai_handler, "AsyncOpenAI", factory)
    await handler.chat_completion("openai/gpt-4o", "system", "user")
    fake_settings.values["gomodel.api_base"] = "https://go-model-endpoint-2.test"
    fake_settings.values["gomodel.api_key"] = "safe-key-2"
    await handler.chat_completion("openai/gpt-4o", "system", "user")

    assert created_clients[0]["base_url"] == "https://go-model-endpoint.test/v1"
    assert created_clients[1]["base_url"] == "https://go-model-endpoint-2.test/v1"
    assert created_clients[1]["api_key"] == "safe-key-2"


@pytest.mark.asyncio
async def test_environment_aliases_resolve_endpoint_and_key(monkeypatch):
    settings = FakeSettings(
        settings={"GOMODEL.TURN_OFF_MESSAGE_LOGGING": True},
        config={"num_retries": 1, "max_output_tokens": 128},
    )
    monkeypatch.setattr(gomodel_ai_handler, "get_settings", lambda: settings)
    monkeypatch.setattr(gomodel_ai_handler, "global_settings", settings)
    monkeypatch.setenv("GOMODEL_API_BASE", "https://go-model-endpoint-env.test")
    monkeypatch.setenv("GOMODEL_API_KEY", "safe-env-key")
    client = _patch_client(monkeypatch, [_completion_response("ok")])
    handler = gomodel_ai_handler.GoModelAIHandler()

    await handler.chat_completion("gomodel/openai/gpt-4o", "system", "user")

    assert client.init_args["base_url"] == "https://go-model-endpoint-env.test/v1"
    assert client.init_args["api_key"] == "safe-env-key"


@pytest.mark.asyncio
async def test_missing_endpoint_fails_before_client_creation(fake_settings, monkeypatch):
    monkeypatch.delenv("GOMODEL_API_BASE", raising=False)
    fake_settings.values["gomodel.api_base"] = ""
    client = _patch_client(monkeypatch)
    handler = gomodel_ai_handler.GoModelAIHandler()

    with pytest.raises(ValueError, match="GoModel api_base is required"):
        await handler.chat_completion("openai/gpt-4o", "system", "user")

    assert client.chat.completions.calls == []


def test_message_logging_uses_gomodel_setting_only(fake_settings, monkeypatch):
    monkeypatch.setattr(gomodel_ai_handler, "global_settings", fake_settings)
    assert gomodel_ai_handler.message_logging_disabled(fake_settings) is True

    fake_settings.values["GOMODEL.TURN_OFF_MESSAGE_LOGGING"] = False
    assert gomodel_ai_handler.message_logging_disabled(fake_settings) is False


def test_active_message_logging_opt_out_overrides_global_false(fake_settings, monkeypatch):
    monkeypatch.setattr(
        gomodel_ai_handler,
        "global_settings",
        {"GOMODEL.TURN_OFF_MESSAGE_LOGGING": False},
    )
    fake_settings.values["GOMODEL.TURN_OFF_MESSAGE_LOGGING"] = True

    assert gomodel_ai_handler.message_logging_disabled(fake_settings) is True


def test_session_header_uses_request_context_without_credential_leak(fake_settings, monkeypatch):
    fake_settings.values["gomodel.add_session_id_to_requests"] = True
    _patch_client(monkeypatch)
    handler = gomodel_ai_handler.GoModelAIHandler()

    with get_logger().contextualize(pr_url="https://github.com/org/repo/pull/42"):
        session_id = handler._request_session_id()
        client = handler._client()

    assert session_id.startswith("pr-agent-github-com-org-repo-pull-42-")
    assert client.init_args["default_headers"]["X-Session-Id"] == session_id
    assert client.init_args["api_key"] == "safe-key"


def test_custom_reasoning_model_suppresses_temperature(fake_settings):
    fake_settings.config.values["custom_reasoning_model"] = True
    handler = gomodel_ai_handler.GoModelAIHandler()

    payload = handler._build_payload(
        "openai/gpt-4o",
        [{"role": "user", "content": "user"}],
        0.2,
    )

    assert "temperature" not in payload


def test_reasoning_effort_requires_gateway_metadata_or_allowlist(fake_settings, monkeypatch):
    fake_settings.config.values["additional_reasoning_effort_models"] = []
    monkeypatch.setattr(
        gomodel_ai_handler,
        "get_cached_model_metadata",
        lambda model: SimpleNamespace(capabilities={"reasoning": True}),
    )
    handler = gomodel_ai_handler.GoModelAIHandler()

    assert handler._model_supports_reasoning("openai/gpt-4o") is True

    monkeypatch.setattr(
        gomodel_ai_handler,
        "get_cached_model_metadata",
        lambda model: SimpleNamespace(capabilities={}),
    )
    assert handler._model_supports_reasoning("openai/gpt-4o") is False
    payload = handler._build_payload("openai/gpt-4o", [{"role": "user", "content": "user"}], 0.2)
    assert "reasoning_effort" not in payload.get("extra_body", {})


def test_claude_thinking_controls_select_adaptive_mode(fake_settings):
    fake_settings.config.values["enable_claude_adaptive_thinking"] = True
    handler = gomodel_ai_handler.GoModelAIHandler()
    model = "anthropic/claude-opus-4-7"

    assert handler._claude_thinking_mode(model) == "adaptive"
    payload = handler._configure_claude_adaptive_thinking(model, {"temperature": 0.2})
    assert payload["extra_body"]["thinking"] == {"type": "adaptive"}
    assert "temperature" not in payload

    fake_settings.config.values["enable_claude_adaptive_thinking"] = False
    assert handler._claude_thinking_mode(model) is None


def test_claude_extended_thinking_controls_configure_budget(fake_settings):
    fake_settings.config.values["enable_claude_extended_thinking"] = True
    fake_settings.config.values["claude_extended_thinking_models_override"] = ["test-model"]
    handler = gomodel_ai_handler.GoModelAIHandler()

    assert handler._claude_thinking_mode("test-model") == "extended"
    payload = handler._configure_claude_extended_thinking("test-model", {})

    thinking = payload["extra_body"]["thinking"]
    assert thinking["type"] == "enabled"
    assert thinking["budget_tokens"] == 2048
    assert payload["max_tokens"] == 4096
    assert payload["temperature"] == 1


def test_claude_extended_thinking_preserves_openrouter_output_cap(fake_settings):
    fake_settings.config.values["enable_claude_extended_thinking"] = True
    fake_settings.config.values["claude_extended_thinking_models_override"] = ["test-model"]
    fake_settings.config.values["max_output_tokens"] = 0
    fake_settings.values["openrouter.max_tokens"] = 2048
    handler = gomodel_ai_handler.GoModelAIHandler()
    payload = {"model": "openrouter/test-model", "max_tokens": 2048}

    assert handler._resolve_output_token_limit("openrouter/test-model") == 2048
    payload = handler._configure_claude_extended_thinking("openrouter/test-model", payload)

    assert payload["max_tokens"] == 2048


def test_claude_extended_thinking_rejects_cap_below_budget(fake_settings):
    fake_settings.config.values["enable_claude_extended_thinking"] = True
    fake_settings.config.values["claude_extended_thinking_models_override"] = ["test-model"]
    fake_settings.config.values["max_output_tokens"] = 0
    fake_settings.values["openrouter.max_tokens"] = 250
    handler = gomodel_ai_handler.GoModelAIHandler()
    payload = {"model": "openrouter/test-model", "max_tokens": 250}
    handler._claude_thinking_controls["extended_thinking_budget_tokens"] = 1000

    with pytest.raises(ValueError, match="Resolved max output tokens"):
        handler._configure_claude_extended_thinking("openrouter/test-model", payload)


def test_unset_output_limit_leaves_default_input_capacity(fake_settings, monkeypatch):
    fake_settings.config.values["max_output_tokens"] = 0
    handler = gomodel_ai_handler.GoModelAIHandler()
    monkeypatch.setattr(
        gomodel_ai_handler,
        "get_cached_model_metadata",
        lambda model: SimpleNamespace(max_output_tokens=100000),
    )

    assert handler._resolve_output_token_limit("gomodel/openai/gpt-4o") == 0
    assert handler.get_output_token_reserve("gomodel/openai/gpt-4o", 4096) == 4096


def test_output_token_reserve_uses_metadata_or_default(fake_settings, monkeypatch):
    fake_settings.config.values["max_output_tokens"] = 0
    handler = gomodel_ai_handler.GoModelAIHandler()
    monkeypatch.setattr(
        gomodel_ai_handler,
        "get_cached_model_metadata",
        lambda model: SimpleNamespace(max_output_tokens=200),
    )
    assert handler.get_output_token_reserve("gomodel/openai/gpt-4o", 4096) == 200

    monkeypatch.setattr(gomodel_ai_handler, "get_cached_model_metadata", lambda model: None)
    assert handler.get_output_token_reserve("gomodel/openai/gpt-4o", 4096) == 4096


def test_configured_json_extra_headers_are_forwarded(fake_settings, monkeypatch):
    fake_settings.values["gomodel.extra_headers"] = json.dumps({"X-Gateway-Feature": "enabled"})
    _patch_client(monkeypatch)
    handler = gomodel_ai_handler.GoModelAIHandler()

    client = handler._client()

    assert client.init_args["default_headers"] == {"X-Gateway-Feature": "enabled"}


def test_invalid_json_extra_headers_fail_fast(fake_settings):
    fake_settings.values["gomodel.extra_headers"] = "{not-json"
    handler = gomodel_ai_handler.GoModelAIHandler()

    with pytest.raises(ValueError, match="GOMODEL.EXTRA_HEADERS contains invalid JSON"):
        handler._client()


def test_empty_fallback_deployment_is_preserved(fake_settings):
    fake_settings.values["gomodel.deployment_id"] = ""
    fake_settings.values["openai.deployment_id"] = "legacy-deployment"
    handler = gomodel_ai_handler.GoModelAIHandler()

    assert handler._gateway_model("openai/gpt-4o") == "openai/gpt-4o"


class ExplodingStream:
    def __init__(self):
        self.closed = False

    async def __aiter__(self):
        yield _stream_chunk(content="partial")
        raise httpx.ReadTimeout("read timed out")

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_stream_read_timeout_becomes_api_timeout_error(fake_settings):
    stream = ExplodingStream()
    handler = gomodel_ai_handler.GoModelAIHandler()

    with pytest.raises(openai.APITimeoutError):
        await handler._consume_stream(stream, "openai/gpt-4o")

    assert stream.closed is True


def test_configured_extra_body_fields_are_forwarded(fake_settings):
    fake_settings.values["gomodel.extra_body"] = {"service_tier": "priority"}
    handler = gomodel_ai_handler.GoModelAIHandler()

    payload = handler._build_payload(
        "openai/gpt-4o",
        [{"role": "user", "content": "user"}],
        0.2,
        request_extra_body={"reasoning_effort": "high"},
    )

    assert payload["extra_body"] == {
        "reasoning_effort": "high",
        "repetition_penalty": 0.3,
        "service_tier": "priority",
    }


def test_azure_deployment_id_is_routed_through_gomodel(fake_settings):
    fake_settings.values["openai.deployment_id"] = "deployment-42"
    fake_settings.values["openai.api_type"] = "azure"
    handler = gomodel_ai_handler.GoModelAIHandler()

    assert handler._gateway_model("openai/gpt-4o") == "azure/deployment-42"


def test_claude_prompt_cache_uses_native_message_blocks(fake_settings):
    fake_settings.values["gomodel.cache_control_injection_points"] = [
        {"location": "message", "role": "system"}
    ]
    handler = gomodel_ai_handler.GoModelAIHandler()
    messages = handler.build_request_messages("anthropic/claude-sonnet-5", "system", "user")

    assert handler.prompt_cache_active("anthropic/claude-sonnet-5") is True
    handler._apply_prompt_cache_control(messages, "anthropic/claude-sonnet-5")

    assert messages[0]["content"] == [
        {"type": "text", "text": "system", "cache_control": {"type": "ephemeral"}}
    ]
