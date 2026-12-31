"""GoModel-only diagnostics used by `pr-agent doctor`."""

from types import SimpleNamespace

import pytest

from pr_agent import gomodel_doctor


class FakeSettings:
    def __init__(self, values=None, model="openai/gpt-4o"):
        self.values = values or {}
        self.config = SimpleNamespace(get=lambda key, default=None: {"model": model}.get(key, default))

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_missing_gateway_endpoint_is_reported_with_supported_environment_names(monkeypatch):
    settings = FakeSettings()
    monkeypatch.setattr(gomodel_doctor, "get_settings", lambda: settings)
    monkeypatch.delenv("GOMODEL_API_BASE", raising=False)

    assert gomodel_doctor.missing_provider_key_env_vars() == (
        "gomodel",
        ("GOMODEL_API_BASE", "GOMODEL__API_BASE"),
    )


@pytest.mark.parametrize("setting_name", ("gomodel.api_base", "GOMODEL.API_BASE"))
def test_gateway_endpoint_from_settings_is_accepted(monkeypatch, setting_name):
    settings = FakeSettings({setting_name: "https://gateway.example/v1"})
    monkeypatch.setattr(gomodel_doctor, "get_settings", lambda: settings)

    assert gomodel_doctor.missing_provider_key_env_vars() is None


@pytest.mark.asyncio
async def test_doctor_checks_go_model_gateway_without_provider_credentials(monkeypatch, capsys):
    settings = FakeSettings({"gomodel.api_base": "https://gateway.example/v1"})
    monkeypatch.setattr(gomodel_doctor, "get_settings", lambda: settings)
    probed = []

    class FakeHandler:
        async def probe_completion(self, model, *, timeout):
            probed.append((model, timeout))

    monkeypatch.setattr(gomodel_doctor, "GoModelAIHandler", FakeHandler)

    result = await gomodel_doctor.run_doctor_checks()

    assert result == 0
    assert probed == [("openai/gpt-4o", 10)]
    assert "GoModel gateway endpoint configured" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_doctor_missing_gateway_skips_model_probe(monkeypatch, capsys):
    monkeypatch.delenv("GOMODEL_API_BASE", raising=False)
    settings = FakeSettings()
    monkeypatch.setattr(gomodel_doctor, "get_settings", lambda: settings)

    class FakeHandler:
        async def probe_completion(self, *args, **kwargs):
            raise AssertionError("must not probe without an endpoint")

    monkeypatch.setattr(gomodel_doctor, "GoModelAIHandler", FakeHandler)

    assert await gomodel_doctor.run_doctor_checks() == 1
    output = capsys.readouterr().out
    assert "GOMODEL_API_BASE" in output
    assert "skipped" in output


@pytest.mark.asyncio
async def test_doctor_redacts_gateway_probe_errors(monkeypatch, capsys):
    settings = FakeSettings({"gomodel.api_base": "https://gateway.example/v1"})
    monkeypatch.setattr(gomodel_doctor, "get_settings", lambda: settings)

    class FakeHandler:
        async def probe_completion(self, *args, **kwargs):
            raise RuntimeError("credential=health-test-secret")

    monkeypatch.setattr(gomodel_doctor, "GoModelAIHandler", FakeHandler)

    assert await gomodel_doctor.run_doctor_checks() == 1
    output = capsys.readouterr().out
    assert "health-test-secret" not in output
