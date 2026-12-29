"""Mosaico maps its single model endpoint and key to GoModel settings."""

import pytest

from pr_agent.config_loader import get_settings
from pr_agent.mosaico.env_bridge import apply_mosaico_env
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

_SNAPSHOT_KEYS = (
    "GOMODEL.API_BASE",
    "GOMODEL.API_KEY",
    "OPENAI.API_BASE",
    "OPENAI.KEY",
    "CONFIG.MODEL",
    "CONFIG.FALLBACK_MODELS",
    "CONFIG.CUSTOM_MODEL_MAX_TOKENS",
    "LITELLM.SUCCESS_CALLBACK",
    "LITELLM.FAILURE_CALLBACK",
    "LITELLM.ENABLE_CALLBACKS",
)
_ENV_KEYS = ("API_BASE", "API_KEY", "MODEL_NAME", "MODEL_MAX_TOKENS")
@pytest.fixture
def mosaico_settings(monkeypatch):
    before = snapshot_settings(_SNAPSHOT_KEYS)
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    yield get_settings()
    restore_settings(before)


def test_env_bridge_is_noop_without_mosaico_values(mosaico_settings):
    before = {key: mosaico_settings.get(key, None) for key in _SNAPSHOT_KEYS}
    apply_mosaico_env()

    assert {key: mosaico_settings.get(key, None) for key in _SNAPSHOT_KEYS} == before


def test_env_bridge_maps_mosaico_endpoint_and_key_to_gomodel(mosaico_settings, monkeypatch):
    monkeypatch.setenv("API_BASE", "https://mosaico.example/v1")
    monkeypatch.setenv("API_KEY", "gateway-key")
    monkeypatch.setenv("MODEL_NAME", "gemini/gemini-test")
    apply_mosaico_env()

    assert mosaico_settings.get("GOMODEL.API_BASE") == "https://mosaico.example/v1"
    assert mosaico_settings.get("GOMODEL.API_KEY") == "gateway-key"
    assert mosaico_settings.get("CONFIG.MODEL") == "gemini/gemini-test"
    assert mosaico_settings.get("CONFIG.FALLBACK_MODELS") == []
    assert mosaico_settings.get("OPENAI.API_BASE") is None
    assert mosaico_settings.get("OPENAI.KEY") is None


def test_env_bridge_adds_openai_provider_prefix_for_bare_models(mosaico_settings, monkeypatch):
    monkeypatch.setenv("MODEL_NAME", "gpt-4o")

    apply_mosaico_env()

    assert mosaico_settings.get("CONFIG.MODEL") == "openai/gpt-4o"


def test_langfuse_settings_do_not_register_litellm_callbacks(mosaico_settings, monkeypatch):
    monkeypatch.setenv("LANGFUSE_HOST", "https://langfuse.example")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret-key")
    mosaico_settings.set("LITELLM.SUCCESS_CALLBACK", ["existing"])
    mosaico_settings.set("LITELLM.FAILURE_CALLBACK", ["existing"])

    apply_mosaico_env()

    assert mosaico_settings.get("LITELLM.SUCCESS_CALLBACK") == ["existing"]
    assert mosaico_settings.get("LITELLM.FAILURE_CALLBACK") == ["existing"]
    assert mosaico_settings.get("LITELLM.ENABLE_CALLBACKS") is not True
