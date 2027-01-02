"""Deterministic non-tainted fixture for SARIF v2.1.0 ingestion contract tests."""

from __future__ import annotations

import os


def run_noop_command() -> int:
    """Invoke a constant-literal command for static SARIF fixture generation."""
    return os.system("true")
