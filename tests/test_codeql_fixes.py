"""Regression tests for CodeQL security fixes in forge-agent."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi import HTTPException

from forge_agent.api.app import _resolve_confined_dir


def test_resolve_confined_dir_blocks_escapes_and_prefix_collision(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    sub = allowed / "repo"
    sibling = tmp_path / "allowed_evil"
    sub.mkdir(parents=True)
    sibling.mkdir(parents=True)

    # Valid relative and absolute sub-directories resolve inside allowed root.
    assert _resolve_confined_dir("repo", allowed) == sub.resolve()
    assert _resolve_confined_dir(str(sub), allowed) == sub.resolve()

    # Sibling directory sharing string prefix must be rejected.
    with pytest.raises(HTTPException) as exc_sib:
        _resolve_confined_dir(str(sibling), allowed)
    assert exc_sib.value.status_code == 403

    # Relative traversal and NUL bytes must be rejected.
    with pytest.raises(HTTPException) as exc_trav:
        _resolve_confined_dir("../allowed_evil", allowed)
    assert exc_trav.value.status_code == 403

    with pytest.raises(HTTPException) as exc_nul:
        _resolve_confined_dir("repo\x00evil", allowed)
    assert exc_nul.value.status_code == 400


def test_eval_real_llm_gemini_hostname_check() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_real_llm.py"
    spec = importlib.util.spec_from_file_location("eval_real_llm", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    check = mod._is_gemini_endpoint
    assert check("https://generativelanguage.googleapis.com/v1beta/openai") is True
    assert check("https://GENERATIVELANGUAGE.GOOGLEAPIS.COM/v1beta") is True
    assert check("https://evil.example/?next=generativelanguage.googleapis.com") is False
    assert check("https://generativelanguage.googleapis.com.evil.example/v1") is False
    assert check("https://sub.generativelanguage.googleapis.com/v1") is False
    assert check("") is False
