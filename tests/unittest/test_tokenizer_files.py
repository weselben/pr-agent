"""Verify host-controlled tiktoken cache selection without external downloads."""

import os
from types import SimpleNamespace

import pytest

from pr_agent.algo import token_handler


@pytest.fixture
def clean_cache_env(monkeypatch):
    for name in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR", "CUSTOM_TIKTOKEN_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)


def test_defaults_do_not_select_a_provider_specific_cache(clean_cache_env):
    token_handler._use_custom_tiktoken_files()

    assert "TIKTOKEN_CACHE_DIR" not in os.environ
    assert "DATA_GYM_CACHE_DIR" not in os.environ


@pytest.mark.parametrize("variable", ["TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"])
def test_keeps_host_chosen_cache(clean_cache_env, monkeypatch, variable):
    monkeypatch.setenv(variable, "/host/cache")

    token_handler._use_custom_tiktoken_files()

    assert os.environ[variable] == "/host/cache"
    assert variable == "TIKTOKEN_CACHE_DIR" or "TIKTOKEN_CACHE_DIR" not in os.environ


def test_honours_custom_cache_variable(clean_cache_env, monkeypatch):
    monkeypatch.setenv("CUSTOM_TIKTOKEN_CACHE_DIR", "/custom/cache")

    token_handler._use_custom_tiktoken_files()

    assert os.environ["TIKTOKEN_CACHE_DIR"] == "/custom/cache"


def test_encoder_settings_carry_the_configured_model(monkeypatch):
    monkeypatch.setattr(
        token_handler,
        "get_settings",
        lambda use_context=True: SimpleNamespace(config=SimpleNamespace(model="test-model")),
    )
    monkeypatch.setattr(
        token_handler,
        "encoding_for_model",
        lambda model: SimpleNamespace(name=model),
    )

    encoder = token_handler.TokenEncoder.get_token_encoder("gpt-4o")

    assert encoder.name == "gpt-4o"
