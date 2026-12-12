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
            rate_limit_rpm=50,
        )
    )
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/api/tasks").status_code == 401

    headers = {"Authorization": "Bearer forge-secret-token"}
    assert client.get("/metrics").status_code == 401
    assert client.get("/api/runs/nonexistent_run_123", headers=headers).status_code == 404
    assert client.get("/unknown_path_abc", headers=headers).status_code == 404
    assert (
        client.get("/api/polyglot-map", params={"workspace_path": "../../etc"}, headers=headers)
        .status_code
        == 403
    )
    assert (
        client.post("/api/runs", json={"workspace_path": "~/.ssh"}, headers=headers).status_code
        == 403
    )

    prom = client.get("/metrics", headers=headers)
    assert prom.status_code == 200
    assert "http_requests_total" in prom.text
    assert 'path="/api/runs/{run_id}"' in prom.text
    assert 'path="/unmatched"' in prom.text
    assert "nonexistent_run_123" not in prom.text
    assert "unknown_path_abc" not in prom.text
    assert "security_auth_rejections_total" in prom.text
    assert "security_rate_limited_total" in prom.text

    # After 3 /api calls above, rate limit (rpm=2) blocks the 3rd protected call
    rl_app = create_app(
        ForgeSettings(db_path=tmp_path / "rl.db", api_key="forge-secret-token", rate_limit_rpm=2)
    )
    rl_client = TestClient(rl_app)
    assert rl_client.get("/api/tasks", headers=headers).status_code == 200
    assert rl_client.get("/api/tasks", headers=headers).status_code == 200
    assert rl_client.get("/api/tasks", headers=headers).status_code == 429
    rl_prom = rl_client.get("/metrics", headers=headers)
    assert 'security_rate_limited_total{service="forge-agent"} 1' in rl_prom.text
