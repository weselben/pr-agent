"""Mosaico health route tests for the GoModel inference path."""

from unittest.mock import AsyncMock, MagicMock, call

import httpx
import pytest

from pr_agent.algo.ai_handlers.gomodel_ai_handler import GoModelAIHandler
from pr_agent.config_loader import get_settings
from pr_agent.mosaico import executor as executor_mod
from pr_agent.mosaico import server as server_mod
from pr_agent.mosaico.executor import health_check
from pr_agent.mosaico.server import build_app
from tests.unittest._settings_helpers import restore_settings, snapshot_settings


async def _get_health(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.get("/health")


@pytest.fixture
def gateway_settings():
    snapshot = snapshot_settings([
        "CONFIG.MODEL",
        "GOMODEL.API_BASE",
        "GOMODEL.API_KEY",
        "MOSAICO.HEALTH_TIMEOUT_SECONDS",
    ])
    settings = get_settings()
    settings.set("CONFIG.MODEL", "gemini/gemini-test")
    settings.set("GOMODEL.API_BASE", "https://gateway.example/v1")
    settings.set("GOMODEL.API_KEY", "gateway-key")
    settings.set("MOSAICO.HEALTH_TIMEOUT_SECONDS", 10)
    yield settings
    restore_settings(snapshot)


def _app(monkeypatch, health_value):
    async def fake_health_check():
        return health_value

    monkeypatch.setattr(server_mod, "health_check", fake_health_check)
    return build_app()


@pytest.mark.asyncio
async def test_healthy_returns_200(monkeypatch):
    response = await _get_health(_app(monkeypatch, "OK"))
    assert response.status_code == 200
    assert response.json()["is_healthy"] is True


@pytest.mark.asyncio
async def test_unhealthy_returns_503(monkeypatch):
    response = await _get_health(_app(monkeypatch, "Unhealthy: gateway unavailable"))
    assert response.status_code == 503
    assert response.json()["is_healthy"] is False


@pytest.mark.asyncio
async def test_health_probe_uses_go_model_gateway(gateway_settings, monkeypatch):
    probe = AsyncMock()
    monkeypatch.setattr(GoModelAIHandler, "probe_completion", probe)

    assert await health_check() == "OK"
    probe.assert_awaited_once_with("gemini/gemini-test", timeout=10)


@pytest.mark.asyncio
async def test_health_probe_failure_does_not_expose_provider_error(gateway_settings, monkeypatch):
    error = RuntimeError("credential=health-test-secret")
    probe = AsyncMock(side_effect=error)
    logger = MagicMock()
    monkeypatch.setattr(GoModelAIHandler, "probe_completion", probe)
    monkeypatch.setattr(executor_mod, "get_logger", lambda: logger)

    assert await health_check() == "Unhealthy: LLM probe failed"
    assert logger.mock_calls == [call.warning("MOSAICO health_check unhealthy: RuntimeError")]
