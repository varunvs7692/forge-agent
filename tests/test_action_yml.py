"""Tests validating the composite GitHub Action PR Auditor (action.yml)."""

from __future__ import annotations

import ast
import json
import textwrap
from pathlib import Path

from forge_agent.toolkit import audit_workspace

ROOT = Path(__file__).resolve().parents[1]


def test_action_yml_structure_and_node24() -> None:
    action_path = ROOT / "action.yml"
    assert action_path.exists()
    text = action_path.read_text(encoding="utf-8")

    assert "using: 'composite'" in text
    assert "actions/setup-python@v7" in text
    assert "actions/setup-python@v5" not in text
    assert "<!-- forge-agent-audit -->" in text
    assert "forge audit" in text
    for required in (
        "high-risk-count:",
        "warning-count:",
        "files-scanned:",
        "cross-file-edges:",
        "comment-pr:",
        "strict:",
    ):
        assert required in text


def test_action_audit_json_contract_matches_python_snippet(tmp_path: Path) -> None:
    sample = tmp_path / "app.py"
    sample.write_text("import os\ndef run(x: str) -> None:\n    os.system(x)\n", encoding="utf-8")

    report = audit_workspace(workspace=tmp_path, max_files=10, include_tests=True)
    payload = json.loads(report.model_dump_json())
    assert payload["files_scanned"] == 1
    assert payload["high_risk_count"] >= 1
    assert isinstance(payload["findings"], list)

    action_text = (ROOT / "action.yml").read_text(encoding="utf-8")
    marker_start = action_text.index("python - <<'PY'\n") + len("python - <<'PY'\n")
    marker_end = action_text.index("\n        PY", marker_start)
    snippet = textwrap.dedent(action_text[marker_start:marker_end])
    ast.parse(snippet)
