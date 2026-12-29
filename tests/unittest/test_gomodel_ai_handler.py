"""Tests for GoModel routing through the OpenAI-compatible LiteLLM transport."""

from unittest.mock import AsyncMock, MagicMock, patch

import litellm
import pytest

import pr_agent.algo.ai_handlers.litellm_ai_handler as litellm_handler
from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler


def _make_settings(overrides=None, force_streaming=False):
    overrides = overrides or {}
    litellm_values = {
        "extra_headers": overrides.get("LITELLM.EXTRA_HEADERS"),
        "get": lambda self, key, default=None: default,
    }
    if force_streaming:
        litellm_values["force_streaming_custom_llm_provider"] = "openai_like"
        litellm_values["force_streaming_api_base_substrings"] = ["go-model-endpoint"]
    return type("Settings", (), {
        "config": type("Config", (), {
            "reasoning_effort": None,
            "ai_timeout": 30,
            "custom_reasoning_model": False,
            "max_model_tokens": 32000,
            "verbosity_level": 0,
            "model": overrides.get("config.model"),
            "seed": -1,
            "get": lambda self, key, default=None: default,
        })(),
        "litellm": type("LiteLLM", (), litellm_values)(),
        "get": lambda self, key, default=None: overrides.get(key, default),
    })()


def _mock_response():
    mock = MagicMock()
    mock.__getitem__ = lambda self, key: {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]
    }[key]
    mock.dict.return_value = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    return mock


async def _call(handler, model):
    with patch(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
        new_callable=AsyncMock,
    ) as mock_completion:
        mock_completion.return_value = _mock_response()
        await handler.chat_completion(model=model, system="sys", user="usr")
    return mock_completion.call_args.kwargs


@pytest.mark.asyncio
async def test_gomodel_model_routes_to_openai_like(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "GOMODEL.API_BASE": "https://go-model-endpoint.test/v1",
    }))
    monkeypatch.delenv("GOMODEL_API_KEY", raising=False)
    monkeypatch.delenv("GOMODEL_API_BASE", raising=False)

    kwargs = await _call(LiteLLMAIHandler(), "gomodel/my-model")

    assert kwargs["model"] == "openai_like/my-model"
    assert kwargs["custom_llm_provider"] == "openai_like"
    assert kwargs["api_base"] == "https://go-model-endpoint.test/v1"


@pytest.mark.asyncio
async def test_gomodel_dynaconf_settings_resolve(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "GOMODEL.API_BASE": "https://go-model-endpoint.test/v1",
        "GOMODEL.API_KEY": "configured-gomodel-key",
    }))
    monkeypatch.delenv("GOMODEL__API_BASE", raising=False)
    monkeypatch.delenv("GOMODEL__API_KEY", raising=False)
    monkeypatch.delenv("GOMODEL_API_BASE", raising=False)
    monkeypatch.delenv("GOMODEL_API_KEY", raising=False)

    kwargs = await _call(LiteLLMAIHandler(), "gomodel/my-model")

    assert kwargs["api_base"] == "https://go-model-endpoint.test/v1"
    assert kwargs["api_key"] == "configured-gomodel-key"


@pytest.mark.asyncio
async def test_gomodel_key_is_forwarded_without_openai_fallback(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "GOMODEL.API_KEY": "configured-gomodel-key",
        "GOMODEL.API_BASE": "https://go-model-endpoint.test/v1",
    }))
    monkeypatch.setattr(litellm, "api_key", "unrelated-openai-key")
    monkeypatch.setattr(litellm, "openai_key", "another-unrelated-openai-key")
    monkeypatch.setenv("OPENAI_API_KEY", "environment-openai-key")

    kwargs = await _call(LiteLLMAIHandler(), "gomodel/my-model")

    assert kwargs["api_key"] == "configured-gomodel-key"


@pytest.mark.asyncio
async def test_gomodel_blocks_unrelated_openai_credentials(monkeypatch):
    monkeypatch.setenv("GOMODEL_API_BASE", "https://go-model-endpoint.test/v1")
    monkeypatch.delenv("GOMODEL__API_KEY", raising=False)
    monkeypatch.delenv("GOMODEL_API_KEY", raising=False)
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "OPENAI.KEY": "configured-openai-key",
        "OPENAI.API_BASE": "https://openai-endpoint.test/v1",
    }))
    monkeypatch.setattr(litellm, "api_key", "unrelated-openai-key")
    monkeypatch.setattr(litellm, "openai_key", "another-unrelated-openai-key")
    monkeypatch.setenv("OPENAI_API_KEY", "environment-openai-key")

    kwargs = await _call(LiteLLMAIHandler(), "gomodel/my-model")

    assert kwargs["api_key"] == litellm_handler.DUMMY_LITELLM_API_KEY


@pytest.mark.asyncio
async def test_gomodel_masks_openai_like_environment(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "GOMODEL.API_BASE": "https://go-model-endpoint.test/v1",
    }))
    monkeypatch.setenv("GOMODEL_API_BASE", "https://go-model-endpoint.test/v1")
    monkeypatch.delenv("GOMODEL__API_KEY", raising=False)
    monkeypatch.delenv("GOMODEL_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_LIKE_API_KEY", "unrelated-openai-like-key")

    kwargs = await _call(LiteLLMAIHandler(), "gomodel/my-model")

    assert kwargs["api_key"] == litellm_handler.DUMMY_LITELLM_API_KEY


@pytest.mark.asyncio
async def test_gomodel_keyless_request_has_no_api_key(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "GOMODEL.API_BASE": "https://go-model-endpoint.test/v1",
    }))
    monkeypatch.delenv("GOMODEL_API_KEY", raising=False)
    monkeypatch.delenv("GOMODEL__API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_LIKE_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", None)
    monkeypatch.setattr(litellm, "openai_like_key", None)

    kwargs = await _call(LiteLLMAIHandler(), "gomodel/my-model")

    assert "api_key" not in kwargs


@pytest.mark.asyncio
async def test_gomodel_probe_routes_to_openai_like(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "GOMODEL.API_BASE": "https://go-model-endpoint.test/v1",
    }))
    handler = LiteLLMAIHandler()
    with patch.object(handler, "_acompletion", new_callable=AsyncMock) as mock_completion:
        mock_completion.return_value = MagicMock()
        await handler.probe_completion(model="gomodel/my-model")

    kwargs = mock_completion.call_args.kwargs
    assert kwargs["model"] == "openai_like/my-model"
    assert kwargs["custom_llm_provider"] == "openai_like"
    assert kwargs["api_base"] == "https://go-model-endpoint.test/v1"


@pytest.mark.asyncio
async def test_empty_gomodel_model_id_raises_without_completion(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "GOMODEL.API_BASE": "https://go-model-endpoint.test/v1",
    }))
    monkeypatch.delenv("GOMODEL_API_BASE", raising=False)
    with patch(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
        new_callable=AsyncMock,
    ) as mock_completion:
        with pytest.raises(ValueError, match="set config.model to gomodel/<model-id>"):
            await LiteLLMAIHandler().chat_completion(
                model="gomodel/", system="sys", user="usr",
            )

    mock_completion.assert_not_called()


@pytest.mark.asyncio
async def test_missing_gomodel_endpoint_raises_without_completion(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings())
    monkeypatch.delenv("GOMODEL__API_BASE", raising=False)
    monkeypatch.delenv("GOMODEL_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_key", "unrelated-openai-key")
    monkeypatch.setattr(litellm, "openai_key", "another-unrelated-openai-key")
    monkeypatch.setenv("OPENAI_API_KEY", "environment-openai-key")
    with patch(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
        new_callable=AsyncMock,
    ) as mock_completion:
        with pytest.raises(ValueError, match="set GOMODEL.API_BASE"):
            await LiteLLMAIHandler().chat_completion(
                model="gomodel/my-model", system="sys", user="usr",
            )

    mock_completion.assert_not_called()


@pytest.mark.asyncio
async def test_gomodel_streaming_request_and_response(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "GOMODEL.API_BASE": "https://go-model-endpoint.test/v1",
    }, force_streaming=True))
    recorded = []

    def record_completion_metadata(response, model=None, display_model=None):
        recorded.append((response, model, display_model))

    monkeypatch.setattr(
        LiteLLMAIHandler,
        "_record_completion_metadata",
        staticmethod(record_completion_metadata),
    )
    mock_chunk = MagicMock()
    mock_chunk.usage = None
    mock_chunk.choices = [MagicMock(
        delta=MagicMock(content="streamed", finish_reason=None),
        finish_reason="stop",
    )]

    class FakeStream:
        def __init__(self):
            self.closed = False

        def __aiter__(self):
            async def iterate():
                yield mock_chunk
            return iterate()

        async def aclose(self):
            self.closed = True

    fake_stream = FakeStream()
    handler = LiteLLMAIHandler()

    with patch(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
        new_callable=AsyncMock,
        return_value=fake_stream,
    ) as mock_completion:
        response, finish_reason = await handler.chat_completion(
            model="gomodel/my-model", system="sys", user="usr",
        )

    kwargs = mock_completion.call_args.kwargs
    assert kwargs["stream"] is True
    assert kwargs["stream_options"] == {"include_usage": True}
    assert response == "streamed"
    assert finish_reason == "stop"
    recorded_response, recorded_model, recorded_display_model = recorded[0]
    assert recorded_model == "openai_like/my-model"
    assert recorded_display_model == "gomodel/my-model"
    assert recorded_response.dict()["choices"][0]["message"]["content"] == "streamed"
    assert fake_stream.closed


@pytest.mark.asyncio
async def test_non_streaming_response_is_returned_and_display_model_recorded(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "GOMODEL.API_BASE": "https://go-model-endpoint.test/v1",
    }))
    recorded = []

    def record_completion_metadata(response, model=None, display_model=None):
        recorded.append((response, model, display_model))

    monkeypatch.setattr(
        LiteLLMAIHandler,
        "_record_completion_metadata",
        staticmethod(record_completion_metadata),
    )
    mock_response = _mock_response()
    with patch(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        response, finish_reason = await LiteLLMAIHandler().chat_completion(
            model="gomodel/my-model", system="sys", user="usr",
        )

    assert response == "ok"
    assert finish_reason == "stop"
    assert recorded == [(mock_response, "openai_like/my-model", "gomodel/my-model")]
