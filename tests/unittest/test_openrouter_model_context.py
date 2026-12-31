"""GoModel gateway metadata controls prompt budgets for unknown models."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import pr_agent.algo.gomodel as gomodel_tokens
import pr_agent.algo.token_budget as budgets

MODEL = "gomodel/example/new-model"


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.setattr(gomodel_tokens, "_metadata_cache", {})
    settings = SimpleNamespace(
        config=SimpleNamespace(custom_model_max_tokens=0, max_model_tokens=32000),
    )
    monkeypatch.setattr(budgets, "get_settings", lambda: settings)
    monkeypatch.setattr(
        gomodel_tokens,
        "_request_route",
        lambda: ("https://gateway.example/v1", "synthetic-key", 30),
    )
    responses = []

    def request_json(*_args, **_kwargs):
        try:
            return {"metadata": {"context_window": responses.pop(0), "max_output_tokens": 4000}}
        except IndexError:
            pytest.fail("Unexpected gateway metadata request")

    request = Mock(side_effect=request_json)
    monkeypatch.setattr(gomodel_tokens, "_request_json", request)
    return responses, request


async def test_prepared_metadata_feeds_the_attempt_budget(gateway):
    responses, request = gateway
    responses.extend([100000, 120000])
    assert await budgets.prepare_model_token_limits(Mock(), MODEL) is None
    budget = budgets.AttemptTokenBudget.for_attempt(MODEL, Mock(prompt_tokens=2000))
    assert budget.context_window == 32000
    assert budget.max_input_tokens is None
    assert budget.input_token_limit(2000) == 28000
    assert request.call_count == 1

    other = "gomodel/example/next-release"
    await budgets.prepare_model_token_limits(Mock(), other)
    other_budget = budgets.AttemptTokenBudget.for_attempt(other, Mock(prompt_tokens=2000))
    assert other_budget.context_window == 32000
    assert request.call_count == 2


async def test_custom_limit_overrides_prepared_metadata(gateway):
    responses, request = gateway
    responses.append(100000)
    assert await budgets.prepare_model_token_limits(Mock(), MODEL) is None
    budgets.get_settings().config.custom_model_max_tokens = 12000
    budget = budgets.AttemptTokenBudget.for_attempt(MODEL, Mock(prompt_tokens=100))
    assert budget.context_window == 12000
    assert request.call_count == 1


async def test_missing_or_invalid_metadata_is_not_accepted(gateway):
    responses, request = gateway
    responses.extend([0, 100000])
    with pytest.raises(budgets.ModelContextPreparationError, match="GoModel has no context window"):
        await budgets.prepare_model_token_limits(Mock(), MODEL)
    assert request.call_count == 1

    assert await budgets.prepare_model_token_limits(Mock(), MODEL) is None
    assert request.call_count == 2


async def test_transport_failure_raises_a_fallback_eligible_error(monkeypatch):
    monkeypatch.setattr(gomodel_tokens, "_metadata_cache", {})
    settings = SimpleNamespace(config=SimpleNamespace(custom_model_max_tokens=0, max_model_tokens=32000))
    monkeypatch.setattr(budgets, "get_settings", lambda: settings)
    monkeypatch.setattr(
        gomodel_tokens,
        "_request_route",
        lambda: ("https://gateway.example/v1", None, 30),
    )

    def request_json(*_args, **_kwargs):
        raise gomodel_tokens.GoModelError("GoModel API request failed")

    monkeypatch.setattr(gomodel_tokens, "_request_json", Mock(side_effect=request_json))
    with pytest.raises(budgets.ModelContextPreparationError, match="GoModelError"):
        await budgets.prepare_model_token_limits(Mock(), MODEL)
    assert not gomodel_tokens._metadata_cache
