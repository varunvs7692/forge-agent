"""Zero-setup CLI launcher for Forge Agent (works with or without editable install)."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from forge_agent.cli import app  # noqa: E402

if __name__ == "__main__":
    app()
