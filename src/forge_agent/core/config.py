"""Application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class ForgeSettings(BaseSettings):
    """Runtime configuration for Forge Agent."""

    model_config = SettingsConfigDict(env_prefix="FORGE_", env_file=".env", extra="ignore")

    provider: Literal["replay", "local_hf", "openai", "anthropic", "ollama"] = "replay"
    model: str = "replay-solver-v1"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434/v1"

    sandbox_backend: Literal["local", "docker"] = "local"
    docker_image: str = "python:3.11-slim"
    sandbox_timeout_sec: int = 30
    max_steps: int = 12
    max_repairs: int = 2
    max_cost_usd: float = 0.50
    max_context_tokens: int = 4500

    require_hitl: bool = False
    hitl_line_threshold: int = 40
    db_path: Path = Path(".forge_runs/forge.db")
    trace_jsonl_path: Path = Path(".forge_runs/traces.jsonl")
    otlp_endpoint: str | None = None
    api_key: str | None = None
    rate_limit_rpm: int = 240


@lru_cache(maxsize=1)
def get_settings() -> ForgeSettings:
    """Return cached runtime settings instance."""
    return ForgeSettings()
