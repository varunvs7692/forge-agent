"""Tests for Prometheus /metrics, Bearer Auth, Rate Limiter, and PII Redaction."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from forge_agent.api.app import create_app
from forge_agent.core.config import ForgeSettings
from forge_agent.sandbox.guardrails import redact_pii


def test_forge_auth_rate_limit_metrics_and_pii_redaction(tmp_path: Path) -> None:
    cleaned, kinds = redact_pii("Leak sk-abcdefghijklmnop123456 by alice@example.com")
    assert "[REDACTED_TOKEN]" in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert set(kinds) == {"EMAIL", "TOKEN"}

    app = create_app(
        ForgeSettings(
            db_path=tmp_path / "forge.db",
            api_key="forge-secret-token",
            rate_limit_rpm=2,
        )
    )
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/api/tasks").status_code == 401

    headers = {"Authorization": "Bearer forge-secret-token"}
    assert client.get("/api/tasks", headers=headers).status_code == 200
    assert client.get("/api/tasks", headers=headers).status_code == 200
    assert client.get("/api/tasks", headers=headers).status_code == 429

    prom = client.get("/metrics")
    assert prom.status_code == 200
    assert "http_requests_total" in prom.text
    assert "security_auth_rejections_total" in prom.text
    assert "security_rate_limited_total" in prom.text
