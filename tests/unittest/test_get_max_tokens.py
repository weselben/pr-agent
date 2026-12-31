from types import SimpleNamespace

import pytest

import pr_agent.algo.gomodel as gomodel_tokens
from pr_agent.algo import MAX_TOKENS, token_budget
from pr_agent.algo.token_budget import get_max_input_tokens, get_max_tokens


def _settings(limit=0, max_limit=0, provider=""):
    return SimpleNamespace(
        config=SimpleNamespace(custom_model_max_tokens=limit, max_model_tokens=max_limit),
        gomodel=SimpleNamespace(custom_llm_provider=provider),
    )


def _use_settings(monkeypatch, settings, *, gateway_base=None):
    monkeypatch.setattr(token_budget, "get_settings", lambda: settings)
    monkeypatch.setattr(
        gomodel_tokens,
        "get_settings",
        lambda: SimpleNamespace(
            get=lambda key, default=None: (
                "https://gateway.example/v1" if key == "GOMODEL.API_BASE" else gateway_base
            ) if gateway_base is not None else default,
        ),
    )
    monkeypatch.delenv("GOMODEL_API_BASE", raising=False)


def test_registered_model_limit_has_registry_priority(monkeypatch):
    _use_settings(monkeypatch, _settings())
    monkeypatch.setattr(
        gomodel_tokens,
        "get_cached_model_metadata",
        lambda *_args: pytest.fail("Registered limits must not need gateway metadata"),
    )
    assert get_max_tokens("gpt-5.4") == MAX_TOKENS["gpt-5.4"]


def test_custom_limit_is_used_for_unregistered_model(monkeypatch):
    _use_settings(monkeypatch, _settings(limit="16000"))
    monkeypatch.setattr(
        gomodel_tokens,
        "get_cached_model_metadata",
        lambda *_args: pytest.fail("Explicit custom limit must bypass metadata"),
    )
    assert get_max_tokens("vendor/unmapped-model") == 16000


def test_gomodel_metadata_resolves_context_window(monkeypatch):
    settings = _settings()
    _use_settings(monkeypatch, settings)
    metadata = SimpleNamespace(context_window=120000, max_output_tokens=8000)
    monkeypatch.setattr(gomodel_tokens, "get_cached_model_metadata", lambda _model: metadata)
    assert get_max_tokens("gomodel/test-model") == 120000
    assert get_max_input_tokens("gomodel/test-model") is None


def test_max_model_tokens_caps_without_replacing_missing_limit(monkeypatch):
    settings = _settings(limit=200000, max_limit="32000")
    _use_settings(monkeypatch, settings)
    metadata = SimpleNamespace(context_window=120000, max_output_tokens=8000)
    monkeypatch.setattr(gomodel_tokens, "get_cached_model_metadata", lambda _model: metadata)
    assert get_max_tokens("gomodel/test-model") == 32000

    missing = _settings(max_limit="32000")
    _use_settings(monkeypatch, missing)
    monkeypatch.setattr(gomodel_tokens, "get_cached_model_metadata", lambda _model: None)
    with pytest.raises(Exception, match="custom_model_max_tokens"):
        get_max_tokens("gomodel/test-model")


def test_ignore_max_model_tokens_keeps_gateway_window(monkeypatch):
    settings = _settings(limit=200000, max_limit="32000")
    _use_settings(monkeypatch, settings)
    metadata = SimpleNamespace(context_window=120000, max_output_tokens=8000)
    monkeypatch.setattr(gomodel_tokens, "get_cached_model_metadata", lambda _model: metadata)
    assert get_max_tokens("gomodel/test-model", ignore_max_model_tokens=True) == 200000


@pytest.mark.parametrize("model", ["gpt-6-sol", "openai/gpt-6.1-sol"])
@pytest.mark.parametrize("provider, expected", [("", 922000), ("openrouter", 922000), ("ollama", None)])
def test_native_gpt6_input_ceiling_depends_on_route(monkeypatch, model, provider, expected):
    _use_settings(monkeypatch, _settings(limit=1050000, provider=provider), gateway_base=None)
    assert get_max_input_tokens(model, custom_llm_provider=provider) == expected


def test_unknown_limit_requires_a_verified_custom_limit(monkeypatch):
    settings = _settings()
    _use_settings(monkeypatch, settings)
    monkeypatch.setattr(gomodel_tokens, "get_cached_model_metadata", lambda _model: None)
    with pytest.raises(Exception, match="custom_model_max_tokens"):
        get_max_tokens("vendor/unmapped-model")
