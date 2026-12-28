"""Tests validating the composite GitHub Action PR Auditor (action.yml)."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

from forge_agent.toolkit import audit_workspace

ROOT = Path(__file__).resolve().parents[1]


def _extract_action_snippet() -> str:
    action_text = (ROOT / "action.yml").read_text(encoding="utf-8")
    marker_start = action_text.index("python - <<'PY'\n") + len("python - <<'PY'\n")
    marker_end = action_text.index("\n        PY", marker_start)
    return textwrap.dedent(action_text[marker_start:marker_end])


def _run_action_snippet(
    tmp_path: Path, payload: dict[str, Any], *, strict: str = "true"
) -> tuple[subprocess.CompletedProcess[str], str, str, str]:
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir(parents=True, exist_ok=True)
    (runner_temp / "forge_audit.json").write_text(json.dumps(payload), encoding="utf-8")
    gh_output = tmp_path / "github_output.txt"
    gh_summary = tmp_path / "github_step_summary.md"

    env = {
        **os.environ,
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_OUTPUT": str(gh_output),
        "GITHUB_STEP_SUMMARY": str(gh_summary),
        "FORGE_STRICT": strict,
    }
    proc = subprocess.run(
        [sys.executable, "-c", _extract_action_snippet()],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    out_text = gh_output.read_text(encoding="utf-8") if gh_output.exists() else ""
    summ_text = gh_summary.read_text(encoding="utf-8") if gh_summary.exists() else ""
    md_path = runner_temp / "forge_audit.md"
    md_text = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
    return proc, out_text, summ_text, md_text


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

    ast.parse(_extract_action_snippet())

    proc, gh_out, gh_summ, md = _run_action_snippet(tmp_path, payload, strict="true")
    assert proc.returncode == 0, proc.stderr
    assert f"high_risk_count={payload['high_risk_count']}" in gh_out
    assert "files_scanned=1" in gh_out
    assert "### Forge Agent Audit — **FAIL**" in md
    assert md == gh_summ


def test_action_snippet_pass_and_non_strict(tmp_path: Path) -> None:
    clean_payload = {
        "high_risk_count": 0,
        "warning_count": 0,
        "files_scanned": 3,
        "cross_file_edges": 5,
        "languages_detected": ["python"],
        "findings": [],
    }
    proc, gh_out, _, md = _run_action_snippet(tmp_path / "clean", clean_payload, strict="true")
    assert proc.returncode == 0, proc.stderr
    assert "high_risk_count=0\n" in gh_out
    assert "cross_file_edges=5\n" in gh_out
    assert "### Forge Agent Audit — **PASS**" in md
    assert "| Severity |" not in md

    warn_payload = {
        "high_risk_count": 2,
        "warning_count": 1,
        "files_scanned": 4,
        "cross_file_edges": 8,
        "languages_detected": ["python", "typescript"],
        "findings": [
            {"severity": "high", "path": "a.py", "rule": "r1", "detail": "bad"},
        ],
    }
    proc2, _, _, md2 = _run_action_snippet(tmp_path / "nonstrict", warn_payload, strict="false")
    assert proc2.returncode == 0, proc2.stderr
    assert "### Forge Agent Audit — **PASS**" in md2


def test_action_snippet_sanitizes_newlines_and_pipes_in_table_cells(tmp_path: Path) -> None:
    findings = [
        {
            "severity": "high",
            "path": "src/a|b\nc\rd.py",
            "rule": "rule|one\ntwo\rthree",
            "detail": "msg|line1\nline2\rline3",
        }
    ]
    # Add 21 more findings to verify truncation marker (>20 findings)
    for i in range(21):
        findings.append(
            {"severity": "warn", "path": f"f{i}.py", "rule": "warn_rule", "detail": f"d{i}"}
        )

    payload = {
        "high_risk_count": 1,
        "warning_count": 21,
        "files_scanned": 22,
        "cross_file_edges": 0,
        "languages_detected": ["python"],
        "findings": findings,
    }
    proc, gh_out, _, md = _run_action_snippet(tmp_path, payload, strict="true")
    assert proc.returncode == 0, proc.stderr
    assert "high_risk_count=1\n" in gh_out
    assert "warning_count=21\n" in gh_out

    row_lines = [ln for ln in md.splitlines() if ln.startswith("| `HIGH` |")]
    assert len(row_lines) == 1
    row = row_lines[0]
    assert "\r" not in md
    assert "`src/a\\|b c d.py`" in row
    assert "`rule\\|one two three`" in row
    assert "msg\\|line1 line2 line3" in row
    assert "_...and 2 more finding(s)._" in md


def test_action_snippet_escapes_backticks_in_path_and_rule(tmp_path: Path) -> None:
    payload = {
        "high_risk_count": 1,
        "warning_count": 2,
        "files_scanned": 3,
        "cross_file_edges": 0,
        "languages_detected": ["python"],
        "findings": [
            {
                "severity": "high",
                "path": "src/a`b.py",
                "rule": "rule``name",
                "detail": "Function `foo` triggered check",
            },
            {
                "severity": "warn",
                "path": "`edge`",
                "rule": "`",
                "detail": "wrapped backticks",
            },
            {
                "severity": "warn",
                "path": "",
                "rule": "",
                "detail": "empty cells",
            },
        ],
    }
    proc, _, _, md = _run_action_snippet(tmp_path, payload, strict="true")
    assert proc.returncode == 0, proc.stderr

    lines = md.splitlines()
    assert (
        "| `HIGH` | ``src/a`b.py`` | ```rule``name``` | Function `foo` triggered check |" in lines
    )
    assert "| `WARN` | `` `edge` `` | `` ` `` | wrapped backticks |" in lines
    assert "| `WARN` |  |  | empty cells |" in lines


def test_action_snippet_escapes_backslash_pipe_sequences(tmp_path: Path) -> None:
    payload = {
        "high_risk_count": 1,
        "warning_count": 2,
        "files_scanned": 3,
        "cross_file_edges": 0,
        "languages_detected": ["python"],
        "findings": [
            {
                "severity": "high",
                "path": r"src/a\|b.py",
                "rule": r"r\\|1",
                "detail": r"literal \| and \\| and a|b",
            },
            {
                "severity": "warn",
                "path": r"src\normal.py",
                "rule": "r\\\n|p",
                "detail": "ok",
            },
        ],
    }
    proc, _, _, md = _run_action_snippet(tmp_path, payload, strict="true")
    assert proc.returncode == 0, proc.stderr

    lines = md.splitlines()
    assert (
        r"| `HIGH` | `src/a\\\|b.py` | `r\\\|1` | literal \\\| and \\\| and a\|b |" in lines
    )
    assert r"| `WARN` | `src\normal.py` | `r\ \|p` | ok |" in lines
