"""Tests for SARIF v2.1.0 audit export, CLI/action contracts, and Best-of-N verifier."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from forge_agent import __version__
from forge_agent.agents import best_of_n
from forge_agent.agents.single_agent import AgentExecutionOutcome
from forge_agent.cli import app
from forge_agent.core.config import ForgeSettings
from forge_agent.core.models import (
    FailureMode,
    LLMMessage,
    LLMResponse,
    RetrievalMode,
    TokenUsage,
)
from forge_agent.observability.tracer import RunTracer
from forge_agent.providers.base import LLMProvider
from forge_agent.research.verifier import CandidateSample, LearnedPatchVerifier
from forge_agent.sandbox.runner import SandboxExecutionResult
from forge_agent.sandbox.sarif import (
    SARIF_SCHEMA,
    SARIF_VERSION,
    audit_report_to_sarif,
    normalize_artifact_uri,
)
from forge_agent.toolkit import FileAuditFinding, WorkspaceAuditReport

ROOT = Path(__file__).resolve().parents[1]


class _NoopProvider(LLMProvider):
    model = "noop-test"

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        stage: str = "agent",
    ) -> LLMResponse:
        del messages, tools, temperature, max_tokens, stage
        return LLMResponse(
            content="noop",
            tool_calls=[],
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
            model=self.model,
        )


class _FixedSandbox:
    name = "fixed-test"

    def __init__(self, passing_by_marker: dict[str, bool] | None = None) -> None:
        self._passing_by_marker = passing_by_marker

    async def run_command(
        self, workspace: Path, command: str, timeout_sec: int = 30
    ) -> SandboxExecutionResult:
        del command, timeout_sec
        passed = True
        if self._passing_by_marker is not None:
            app_py = workspace / "app.py"
            body = app_py.read_text(encoding="utf-8") if app_py.exists() else ""
            passed = any(
                marker in body and ok for marker, ok in self._passing_by_marker.items()
            )
        return SandboxExecutionResult(
            command="pytest -q",
            exit_code=0 if passed else 1,
            stdout="ok" if passed else "fail",
            stderr="",
            duration_ms=1.0,
            timed_out=False,
        )


class _StubVerifier(LearnedPatchVerifier):
    """Deterministic fitted verifier scoring candidates by marker substring."""

    def __init__(self, score_by_marker: dict[str, float]) -> None:
        super().__init__()
        self._score_by_marker = score_by_marker
        self._fitted = True
        self.seen_before: dict[str, str] = {}
        self.seen_after: list[dict[str, str]] = []

    def score_candidates(
        self,
        issue_text: str,
        before_files: dict[str, str],
        candidates: list[dict[str, str]],
    ) -> list[float]:
        del issue_text
        self.seen_before = dict(before_files)
        self.seen_after = list(candidates)
        scores: list[float] = []
        for snap in candidates:
            body = snap.get("app.py", "")
            matched = 0.0
            for marker, value in self._score_by_marker.items():
                if marker in body:
                    matched = value
                    break
            scores.append(matched)
        return scores


def _fit_real_verifier() -> LearnedPatchVerifier:
    samples = [
        CandidateSample(
            sample_id=f"pos_{i}",
            task_id=f"t_pos_{i}",
            candidate_kind="good",
            resolved=True,
            features=[1.0, 1.0, 0.2, 0.1, 0.8, 0.0, 0.0, 0.0, 0.0, 2.0],
        )
        for i in range(4)
    ] + [
        CandidateSample(
            sample_id=f"neg_{i}",
            task_id=f"t_neg_{i}",
            candidate_kind="bad",
            resolved=False,
            features=[0.0, 1.0, 1.5, 0.1, 0.0, 1.0, 9.0, 2.0, 0.9, -1.0],
        )
        for i in range(4)
    ]
    verifier = LearnedPatchVerifier(random_state=42, model_kind="logreg")
    verifier.fit(samples)
    return verifier


def test_normalize_artifact_uri_handles_windows_and_spaces() -> None:
    assert normalize_artifact_uri(r"pkg\sub\app.py") == "pkg/sub/app.py"
    assert normalize_artifact_uri(r".\pkg\sub\app.py") == "pkg/sub/app.py"
    assert normalize_artifact_uri("././src//mod.py") == "src/mod.py"
    assert normalize_artifact_uri("src/my module.py") == "src/my%20module.py"
    assert (
        normalize_artifact_uri(
            r"D:\Repo\src\app.py",
            workspace=r"d:\Repo",
        )
        == "src/app.py"
    )
    assert normalize_artifact_uri("/abs/path/app.py", workspace="/abs/path") == "app.py"
    assert normalize_artifact_uri("/abs/path/app.py") == "abs/path/app.py"
    assert normalize_artifact_uri("/other/app.py", workspace="/abs/path") == "file:///other/app.py"
    assert normalize_artifact_uri("src/../pkg/app.py") == "pkg/app.py"
    assert normalize_artifact_uri("src/./app.py") == "src/app.py"
    assert (
        normalize_artifact_uri(r"D:\Repo\sub\..\src\app.py", workspace=r"d:\Repo")
        == "src/app.py"
    )
    assert (
        normalize_artifact_uri(r"D:\Repo2\app.py", workspace=r"D:\Repo")
        == "file:///D:/Repo2/app.py"
    )
    assert normalize_artifact_uri(r"C:\other\ext.py") == "file:///C:/other/ext.py"
    assert (
        normalize_artifact_uri(r"\\server\share\sub\..\app.py")
        == "file://server/share/app.py"
    )
    assert normalize_artifact_uri("../outside.py") == "../outside.py"
    assert normalize_artifact_uri("") == "."


def test_audit_report_to_sarif_dedup_levels_order_and_line_region() -> None:
    report = WorkspaceAuditReport(
        workspace=r"D:\sample\repo",
        files_scanned=3,
        languages_detected=["python"],
        cross_file_edges=2,
        high_risk_count=2,
        warning_count=2,
        findings=[
            FileAuditFinding(
                path=r".\pkg\z_mod.py",
                severity="warn",
                rule="bare_except_clause",
                detail="Bare except detected",
                line=14,
            ),
            FileAuditFinding(
                path=r"pkg\a_mod.py",
                severity="high",
                rule="os_system",
                detail="Matched os.system",
                line=7,
            ),
            FileAuditFinding(
                path=r"D:\sample\repo\pkg\b_mod.py",
                severity="warn",
                rule="os_system",
                detail="Lower severity same rule upgrades defaultConfiguration to error",
            ),
            FileAuditFinding(
                path="pkg/c_mod.py",
                severity="high",
                rule="custom_rule",
                detail="Custom issue",
            ),
        ],
    )

    sarif = audit_report_to_sarif(report)
    assert sarif["$schema"] == SARIF_SCHEMA
    assert sarif["version"] == SARIF_VERSION
    assert len(sarif["runs"]) == 1

    run = sarif["runs"][0]
    driver = run["tool"]["driver"]
    assert driver["name"] == "forge-agent"
    assert driver["version"] == __version__
    assert run["invocations"] == [{"executionSuccessful": True}]

    rules = driver["rules"]
    rule_ids = [r["id"] for r in rules]
    # Rules are deduplicated and sorted deterministically.
    assert rule_ids == [
        "forge/bare_except_clause",
        "forge/custom_rule",
        "forge/os_system",
    ]
    rule_by_id = {r["id"]: r for r in rules}
    assert rule_by_id["forge/bare_except_clause"]["defaultConfiguration"]["level"] == "warning"
    assert rule_by_id["forge/os_system"]["defaultConfiguration"]["level"] == "error"

    results = run["results"]
    assert len(results) == 4
    uris = [r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] for r in results]
    assert uris == ["pkg/a_mod.py", "pkg/b_mod.py", "pkg/c_mod.py", "pkg/z_mod.py"]

    for res in results:
        idx = res["ruleIndex"]
        assert rules[idx]["id"] == res["ruleId"]
        phys = res["locations"][0]["physicalLocation"]
        assert phys["artifactLocation"]["uriBaseId"] == "%SRCROOT%"
        assert "\\" not in phys["artifactLocation"]["uri"]

    # Region.startLine emitted only when line >= 1 is present.
    assert results[0]["level"] == "error"
    assert results[0]["locations"][0]["physicalLocation"]["region"] == {"startLine": 7}
    assert results[1]["level"] == "warning"
    assert "region" not in results[1]["locations"][0]["physicalLocation"]
    assert results[3]["level"] == "warning"
    assert results[3]["locations"][0]["physicalLocation"]["region"] == {"startLine": 14}

    # Empty findings produces valid SARIF with empty rules & results.
    empty = WorkspaceAuditReport(
        workspace=r"D:\empty",
        files_scanned=0,
        languages_detected=[],
        cross_file_edges=0,
        high_risk_count=0,
        warning_count=0,
        findings=[],
    )
    empty_sarif = audit_report_to_sarif(empty)
    assert empty_sarif["version"] == "2.1.0"
    assert empty_sarif["runs"][0]["tool"]["driver"]["rules"] == []
    assert empty_sarif["runs"][0]["results"] == []


def test_cli_audit_sarif_json_table_output_and_strict_exit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "bad.py").write_text(
        "import os\ndef run(cmd: str) -> None:\n    os.system(cmd)\n",
        encoding="utf-8",
    )
    runner = CliRunner()

    # --format sarif to stdout
    res_stdout = runner.invoke(app, ["audit", str(repo), "--format", "sarif"])
    assert res_stdout.exit_code == 0, res_stdout.output
    sarif_stdout = json.loads(res_stdout.stdout)
    assert sarif_stdout["version"] == "2.1.0"
    assert sarif_stdout["runs"][0]["results"][0]["ruleId"] == "forge/os_system"
    assert sarif_stdout["runs"][0]["results"][0]["level"] == "error"
    assert (
        sarif_stdout["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]
        == {"startLine": 3}
    )

    # --output pointing to an existing directory fails cleanly with exit code 2
    res_dir_out = runner.invoke(
        app, ["audit", str(repo), "--format", "sarif", "--output", str(tmp_path)]
    )
    assert res_dir_out.exit_code == 2
    plain_dir_err = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", res_dir_out.output).split())
    assert "directory" in plain_dir_err

    # --format sarif --output with --strict still writes LF UTF-8 file and exits 1
    sarif_file = tmp_path / "nested" / "report.sarif"
    res_strict = runner.invoke(
        app,
        ["audit", str(repo), "--format", "sarif", "--output", str(sarif_file), "--strict"],
    )
    assert res_strict.exit_code == 1
    raw = sarif_file.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")
    sarif_disk = json.loads(raw.decode("utf-8"))
    assert sarif_disk == sarif_stdout

    # --format json and legacy --json match identically
    res_json_flag = runner.invoke(app, ["audit", str(repo), "--json"])
    res_fmt_json = runner.invoke(app, ["audit", str(repo), "--format", "json"])
    assert res_json_flag.exit_code == 0
    assert res_fmt_json.exit_code == 0
    assert json.loads(res_json_flag.stdout) == json.loads(res_fmt_json.stdout)

    # --format table --output writes plain LF UTF-8 report
    table_file = tmp_path / "report.txt"
    res_table = runner.invoke(
        app, ["audit", str(repo), "--format", "table", "--output", str(table_file)]
    )
    assert res_table.exit_code == 0
    table_raw = table_file.read_bytes()
    assert b"\r\n" not in table_raw
    assert "os_system" in table_raw.decode("utf-8")

    # Conflicting --json and --format sarif fails cleanly
    res_conflict = runner.invoke(app, ["audit", str(repo), "--json", "--format", "sarif"])
    assert res_conflict.exit_code == 2
    plain_err = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", res_conflict.output).split())
    assert "Cannot combine --json with --format sarif" in plain_err


def test_action_yml_exposes_sarif_output_contract() -> None:
    action_text = (ROOT / "action.yml").read_text(encoding="utf-8")
    assert "sarif-output:" in action_text
    assert "FORGE_SARIF_OUTPUT: ${{ inputs.sarif-output }}" in action_text
    assert 'AUDIT_ARGS+=("--sarif-output" "${FORGE_SARIF_OUTPUT}")' in action_text
    assert action_text.count('forge audit "${') == 1
    assert 'forge audit "${AUDIT_ARGS[@]}" > "${RUNNER_TEMP}/forge_audit.json"' in action_text
    assert "value: ${{ steps.audit.outputs.sarif_output }}" in action_text
    assert "printf 'sarif_output=%s\\n' \"${SARIF_OUT}\" >> \"${GITHUB_OUTPUT}\"" in action_text


def test_cli_audit_single_pass_json_and_sarif_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import forge_agent.cli as cli_mod
    from forge_agent.toolkit import audit_workspace as real_audit

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "bad.py").write_text(
        "import os\ndef run(cmd: str) -> None:\n    os.system(cmd)\n",
        encoding="utf-8",
    )
    calls = 0

    def _spy_audit(*args: Any, **kwargs: Any) -> WorkspaceAuditReport:
        nonlocal calls
        calls += 1
        return real_audit(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "audit_workspace", _spy_audit)
    runner = CliRunner()

    sarif_file = tmp_path / "out" / "single.sarif"
    res = runner.invoke(
        app,
        ["audit", str(repo), "--json", "--sarif-output", str(sarif_file)],
    )
    assert res.exit_code == 0, res.output
    assert calls == 1
    json_payload = json.loads(res.stdout)
    assert json_payload["high_risk_count"] >= 1
    raw = sarif_file.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")
    sarif_payload = json.loads(raw.decode("utf-8"))
    assert sarif_payload["version"] == "2.1.0"
    assert sarif_payload["runs"][0]["results"][0]["ruleId"] == "forge/os_system"

    res_dir = runner.invoke(
        app,
        ["audit", str(repo), "--json", "--sarif-output", str(tmp_path)],
    )
    assert res_dir.exit_code == 2
    plain_err = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", res_dir.output).split())
    assert "directory" in plain_err


@pytest.mark.asyncio
async def test_best_of_n_without_verifier_prefers_resolved_patch_over_2000_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "app.py").write_text("x = 0\n", encoding="utf-8")
    large_body = "\n".join(f"y_{i} = {i}" for i in range(2100))

    async def _fake_multi_agent(**kwargs: Any) -> AgentExecutionOutcome:
        tools = kwargs["tools"]
        ret_mode: RetrievalMode = kwargs["retrieval_mode"]
        target = tools.workspace / "app.py"
        old_code = target.read_text(encoding="utf-8")
        if ret_mode == RetrievalMode.HYBRID_RRF:
            target.write_text("# failing_small\n", encoding="utf-8")
        else:
            target.write_text(f"# passing_large\n{large_body}\n", encoding="utf-8")
        tools.modified_files.add("app.py")
        tools.original_snapshots["app.py"] = old_code
        return AgentExecutionOutcome(
            summary=ret_mode.value,
            usage=TokenUsage(prompt_tokens=2, completion_tokens=2),
            cost_usd=0.01,
            steps=1,
            repairs=0,
            failure_mode=FailureMode.NONE,
        )

    monkeypatch.setattr(best_of_n, "run_multi_agent", _fake_multi_agent)
    out, files, _diff = await best_of_n.run_best_of_n_swarm(
        workspace=tmp_path,
        issue_description="Fix x with large patch",
        test_command="pytest -q",
        provider=_NoopProvider(),
        sandbox=_FixedSandbox({"failing_small": False, "passing_large": True}),
        tracer=RunTracer(run_id="bon_large_no_ver"),
        cfg=ForgeSettings(db_path=tmp_path / "large.db"),
        n_candidates=2,
        verifier=None,
    )
    assert out.failure_mode == FailureMode.NONE
    assert files == ["app.py"]
    assert "passing_large" in (tmp_path / "app.py").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_best_of_n_unfitted_verifier_raises(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("def f() -> int:\n    return 0\n", encoding="utf-8")
    unfitted = LearnedPatchVerifier()
    with pytest.raises(RuntimeError, match="must be fitted"):
        await best_of_n.run_best_of_n_swarm(
            workspace=tmp_path,
            issue_description="Fix f",
            test_command="pytest -q",
            provider=_NoopProvider(),
            sandbox=_FixedSandbox(),
            tracer=RunTracer(run_id="bon_unfitted"),
            cfg=ForgeSettings(db_path=tmp_path / "bon.db"),
            n_candidates=2,
            verifier=unfitted,
        )


@pytest.mark.asyncio
async def test_best_of_n_verifier_breaks_exact_ties_and_logs_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "app.py").write_text("def solve(x: int) -> int:\n    return 0\n", encoding="utf-8")

    variants = {
        RetrievalMode.HYBRID_RRF: ("def solve(x: int) -> int:\n    return x  # cand_a\n", "cand_a"),
        RetrievalMode.BM25: ("def solve(x: int) -> int:\n    return x  # cand_b\n", "cand_b"),
    }

    async def _fake_multi_agent(**kwargs: Any) -> AgentExecutionOutcome:
        tools = kwargs["tools"]
        ret_mode: RetrievalMode = kwargs["retrieval_mode"]
        new_code, tag = variants[ret_mode]
        target = tools.workspace / "app.py"
        old_code = target.read_text(encoding="utf-8")
        target.write_text(new_code, encoding="utf-8")
        tools.modified_files.add("app.py")
        tools.original_snapshots["app.py"] = old_code
        return AgentExecutionOutcome(
            summary=f"applied {tag}",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
            cost_usd=0.01,
            steps=1,
            repairs=0,
            failure_mode=FailureMode.NONE,
        )

    monkeypatch.setattr(best_of_n, "run_multi_agent", _fake_multi_agent)

    # Default verifier=None keeps candidate 0 (cand_a) on an exact tie.
    ws_default = tmp_path / "ws_default"
    ws_default.mkdir()
    (ws_default / "app.py").write_text(
        "def solve(x: int) -> int:\n    return 0\n", encoding="utf-8"
    )
    tracer_default = RunTracer(run_id="bon_default")
    out_def, files_def, _diff_def = await best_of_n.run_best_of_n_swarm(
        workspace=ws_default,
        issue_description="Return x from solve",
        test_command="pytest -q",
        provider=_NoopProvider(),
        sandbox=_FixedSandbox(),
        tracer=tracer_default,
        cfg=ForgeSettings(db_path=tmp_path / "d.db"),
        n_candidates=2,
    )
    assert out_def.failure_mode == FailureMode.NONE
    assert files_def == ["app.py"]
    assert "cand_a" in (ws_default / "app.py").read_text(encoding="utf-8")
    def_span = next(s for s in tracer_default.flush() if s.name == "stage.best_of_n_swarm")
    assert def_span.attributes["swarm.winner_index"] == 0
    assert "swarm.verifier_enabled" not in def_span.attributes

    # Stub verifier prefers cand_b on an exact utility tie and records span metadata.
    ws_ver = tmp_path / "ws_ver"
    ws_ver.mkdir()
    (ws_ver / "app.py").write_text("def solve(x: int) -> int:\n    return 0\n", encoding="utf-8")
    tracer_ver = RunTracer(run_id="bon_ver")
    stub = _StubVerifier({"cand_a": 0.25, "cand_b": 0.91})
    out_ver, files_ver, _diff_ver = await best_of_n.run_best_of_n_swarm(
        workspace=ws_ver,
        issue_description="Return x from solve",
        test_command="pytest -q",
        provider=_NoopProvider(),
        sandbox=_FixedSandbox(),
        tracer=tracer_ver,
        cfg=ForgeSettings(db_path=tmp_path / "v.db"),
        n_candidates=2,
        verifier=stub,
    )
    assert out_ver.failure_mode == FailureMode.NONE
    assert files_ver == ["app.py"]
    assert "cand_b" in (ws_ver / "app.py").read_text(encoding="utf-8")
    assert "return 0" in stub.seen_before["app.py"]
    assert len(stub.seen_after) == 2

    ver_span = next(s for s in tracer_ver.flush() if s.name == "stage.best_of_n_swarm")
    assert ver_span.attributes["swarm.verifier_enabled"] is True
    assert ver_span.attributes["swarm.winner_index"] == 1
    assert ver_span.attributes["swarm.winner_verifier_score"] == 0.91
    assert json.loads(str(ver_span.attributes["swarm.verifier_scores"])) == {
        "c0": 0.25,
        "c1": 0.91,
    }


@pytest.mark.asyncio
async def test_best_of_n_resolved_patch_beats_unresolved_even_with_lower_verifier_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "app.py").write_text("def solve(x: int) -> int:\n    return 0\n", encoding="utf-8")

    variants = {
        RetrievalMode.HYBRID_RRF: "def solve(x: int) -> int:\n    return x  # passing_a\n",
        RetrievalMode.BM25: "def solve(x: int) -> int:\n    return -1  # failing_b\n",
    }

    async def _fake_multi_agent(**kwargs: Any) -> AgentExecutionOutcome:
        tools = kwargs["tools"]
        ret_mode: RetrievalMode = kwargs["retrieval_mode"]
        target = tools.workspace / "app.py"
        old_code = target.read_text(encoding="utf-8")
        target.write_text(variants[ret_mode], encoding="utf-8")
        tools.modified_files.add("app.py")
        tools.original_snapshots["app.py"] = old_code
        return AgentExecutionOutcome(
            summary=ret_mode.value,
            usage=TokenUsage(prompt_tokens=5, completion_tokens=5),
            cost_usd=0.01,
            steps=1,
            repairs=0,
            failure_mode=FailureMode.NONE,
        )

    monkeypatch.setattr(best_of_n, "run_multi_agent", _fake_multi_agent)
    tracer = RunTracer(run_id="bon_resolved_wins")
    stub = _StubVerifier({"passing_a": 0.05, "failing_b": 0.99})
    out, _files, _diff = await best_of_n.run_best_of_n_swarm(
        workspace=tmp_path,
        issue_description="Return x from solve",
        test_command="pytest -q",
        provider=_NoopProvider(),
        sandbox=_FixedSandbox({"passing_a": True, "failing_b": False}),
        tracer=tracer,
        cfg=ForgeSettings(db_path=tmp_path / "r.db"),
        n_candidates=2,
        verifier=stub,
    )
    assert out.failure_mode == FailureMode.NONE
    assert "passing_a" in (tmp_path / "app.py").read_text(encoding="utf-8")
    span = next(s for s in tracer.flush() if s.name == "stage.best_of_n_swarm")
    assert span.attributes["swarm.winner_index"] == 0
    assert span.attributes["swarm.winner_verifier_score"] == 0.05


@pytest.mark.asyncio
async def test_best_of_n_with_real_fitted_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "app.py").write_text("def solve(x: int) -> int:\n    return 0\n", encoding="utf-8")
    variants = {
        RetrievalMode.HYBRID_RRF: "def solve(x: int) -> int:\n    return x\n",
        RetrievalMode.BM25: (
            "def solve(x: int) -> int:\n"
            "    if not isinstance(x, int):\n"
            "        raise ValueError('bad')\n"
            "    return x\n"
        ),
    }

    async def _fake_multi_agent(**kwargs: Any) -> AgentExecutionOutcome:
        tools = kwargs["tools"]
        ret_mode: RetrievalMode = kwargs["retrieval_mode"]
        target = tools.workspace / "app.py"
        old_code = target.read_text(encoding="utf-8")
        target.write_text(variants[ret_mode], encoding="utf-8")
        tools.modified_files.add("app.py")
        tools.original_snapshots["app.py"] = old_code
        return AgentExecutionOutcome(
            summary=ret_mode.value,
            usage=TokenUsage(prompt_tokens=8, completion_tokens=4),
            cost_usd=0.01,
            steps=1,
            repairs=0,
            failure_mode=FailureMode.NONE,
        )

    monkeypatch.setattr(best_of_n, "run_multi_agent", _fake_multi_agent)
    verifier = _fit_real_verifier()
    tracer = RunTracer(run_id="bon_real_ver")
    out, files, _diff = await best_of_n.run_best_of_n_swarm(
        workspace=tmp_path,
        issue_description="Guard solve input with ValueError isinstance",
        test_command="pytest -q",
        provider=_NoopProvider(),
        sandbox=_FixedSandbox(),
        tracer=tracer,
        cfg=ForgeSettings(db_path=tmp_path / "real.db"),
        n_candidates=2,
        verifier=verifier,
    )
    assert out.failure_mode == FailureMode.NONE
    assert files == ["app.py"]
    span = next(s for s in tracer.flush() if s.name == "stage.best_of_n_swarm")
    assert span.attributes["swarm.verifier_enabled"] is True
    parsed_scores = json.loads(str(span.attributes["swarm.verifier_scores"]))
    assert set(parsed_scores.keys()) == {"c0", "c1"}
    assert all(0.0 <= float(v) <= 1.0 for v in parsed_scores.values())


def test_sarif_omits_uri_base_id_for_external_uris_and_populates_real_lines(
    tmp_path: Path,
) -> None:
    ext_report = WorkspaceAuditReport(
        workspace=r"D:\repo",
        files_scanned=3,
        languages_detected=["python"],
        cross_file_edges=0,
        high_risk_count=3,
        warning_count=0,
        findings=[
            FileAuditFinding(
                path=r"C:\other\ext.py", severity="high", rule="os_system", detail="a"
            ),
            FileAuditFinding(path="../outside.py", severity="high", rule="os_system", detail="b"),
            FileAuditFinding(path=r"D:\repo\ok.py", severity="high", rule="os_system", detail="c"),
        ],
    )
    ext_sarif = audit_report_to_sarif(ext_report)
    locs = [
        r["locations"][0]["physicalLocation"]["artifactLocation"]
        for r in ext_sarif["runs"][0]["results"]
    ]
    by_uri = {loc["uri"]: loc for loc in locs}
    assert "uriBaseId" not in by_uri["file:///C:/other/ext.py"]
    assert "uriBaseId" not in by_uri["../outside.py"]
    assert by_uri["ok.py"]["uriBaseId"] == "%SRCROOT%"

    # Real audit_workspace populates accurate 1-based lines for SARIF region.startLine.
    fake_tok = "ghp_" + "AbCdEf0123456789GhIjKlMn"
    branches = "\n".join(f"    if x == {i}:\n        return {i}" for i in range(18))
    (tmp_path / "sample.py").write_text(
        "import os\n"
        f'TOKEN = "{fake_tok}"\n'
        "def messy(x: int, cache: list[int] = []) -> int:\n"
        "    try:\n"
        "        os.system('echo hi')\n"
        "    except:\n"
        "        pass\n"
        f"{branches}\n"
        "    return 0\n",
        encoding="utf-8",
    )
    from forge_agent.toolkit import audit_workspace

    rep = audit_workspace(tmp_path, include_tests=True)
    line_by_rule = {f.rule: f.line for f in rep.findings}
    assert line_by_rule["hardcoded_secret"] == 2
    assert line_by_rule["mutable_default_arg"] == 3
    assert line_by_rule["high_cyclomatic_complexity"] == 3
    assert line_by_rule["os_system"] == 5
    assert line_by_rule["bare_except_clause"] == 6

    real_sarif = audit_report_to_sarif(rep)
    for res in real_sarif["runs"][0]["results"]:
        rule_name = res["ruleId"].removeprefix("forge/")
        assert res["locations"][0]["physicalLocation"]["region"] == {
            "startLine": line_by_rule[rule_name]
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf")])
async def test_best_of_n_rejects_non_finite_verifier_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_score: float
) -> None:
    (tmp_path / "app.py").write_text("x = 0\n", encoding="utf-8")

    async def _fake_multi_agent(**kwargs: Any) -> AgentExecutionOutcome:
        tools = kwargs["tools"]
        ret_mode: RetrievalMode = kwargs["retrieval_mode"]
        tag = "cand_a" if ret_mode == RetrievalMode.HYBRID_RRF else "cand_b"
        (tools.workspace / "app.py").write_text(f"# {tag}\n", encoding="utf-8")
        tools.modified_files.add("app.py")
        return AgentExecutionOutcome(
            summary=tag,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
            cost_usd=0.01,
            steps=1,
            repairs=0,
            failure_mode=FailureMode.NONE,
        )

    monkeypatch.setattr(best_of_n, "run_multi_agent", _fake_multi_agent)
    bad_ver = _StubVerifier({"cand_a": bad_score, "cand_b": 0.9})
    with pytest.raises(RuntimeError, match="non-finite"):
        await best_of_n.run_best_of_n_swarm(
            workspace=tmp_path,
            issue_description="Fix x",
            test_command="pytest -q",
            provider=_NoopProvider(),
            sandbox=_FixedSandbox({"cand_a": False, "cand_b": True}),
            tracer=RunTracer(run_id="bon_nonfinite"),
            cfg=ForgeSettings(db_path=tmp_path / "nf.db"),
            n_candidates=2,
            verifier=bad_ver,
        )


@pytest.mark.asyncio
async def test_best_of_n_resolved_flag_and_failure_mode_not_fooled_by_large_verifier_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _fake_multi_agent(**kwargs: Any) -> AgentExecutionOutcome:
        tools = kwargs["tools"]
        ret_mode: RetrievalMode = kwargs["retrieval_mode"]
        tag = "failing_a" if ret_mode == RetrievalMode.HYBRID_RRF else "passing_b"
        (tools.workspace / "app.py").write_text(f"# {tag}\n", encoding="utf-8")
        tools.modified_files.add("app.py")
        return AgentExecutionOutcome(
            summary=tag,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
            cost_usd=0.01,
            steps=1,
            repairs=0,
            # Simulate agent believing it succeeded even when sandbox tests fail.
            failure_mode=FailureMode.NONE,
        )

    monkeypatch.setattr(best_of_n, "run_multi_agent", _fake_multi_agent)

    # 1. Even with a huge finite verifier score (2000.0), unresolved must never beat resolved.
    ws_dom = tmp_path / "ws_dom"
    ws_dom.mkdir()
    (ws_dom / "app.py").write_text("x = 0\n", encoding="utf-8")
    out_dom, _files, _diff = await best_of_n.run_best_of_n_swarm(
        workspace=ws_dom,
        issue_description="Fix x",
        test_command="pytest -q",
        provider=_NoopProvider(),
        sandbox=_FixedSandbox({"failing_a": False, "passing_b": True}),
        tracer=RunTracer(run_id="bon_large_score"),
        cfg=ForgeSettings(db_path=tmp_path / "dom.db"),
        n_candidates=2,
        verifier=_StubVerifier({"failing_a": 2000.0, "passing_b": 0.1}),
    )
    assert out_dom.failure_mode == FailureMode.NONE
    assert "passing_b" in (ws_dom / "app.py").read_text(encoding="utf-8")

    # 2. When ALL candidates fail tests, failure_mode must never be FailureMode.NONE.
    ws_fail = tmp_path / "ws_fail"
    ws_fail.mkdir()
    (ws_fail / "app.py").write_text("x = 0\n", encoding="utf-8")
    out_fail, _files2, _diff2 = await best_of_n.run_best_of_n_swarm(
        workspace=ws_fail,
        issue_description="Fix x",
        test_command="pytest -q",
        provider=_NoopProvider(),
        sandbox=_FixedSandbox({"failing_a": False, "passing_b": False}),
        tracer=RunTracer(run_id="bon_all_fail"),
        cfg=ForgeSettings(db_path=tmp_path / "fail.db"),
        n_candidates=2,
        verifier=_StubVerifier({"failing_a": 600.0, "passing_b": 550.0}),
    )
    assert out_fail.failure_mode == FailureMode.TEST_FAILURE


def _assert_valid_github_upload_sarif(sarif: dict[str, Any]) -> None:
    assert sarif["$schema"] == SARIF_SCHEMA
    assert sarif["version"] == "2.1.0"
    runs = sarif["runs"]
    assert isinstance(runs, list) and len(runs) == 1

    run = runs[0]
    driver = run["tool"]["driver"]
    assert driver["name"] == "forge-agent"
    assert isinstance(driver.get("rules"), list) and len(driver["rules"]) > 0
    rules = driver["rules"]
    for rule in rules:
        assert isinstance(rule["id"], str) and rule["id"].startswith("forge/")
        assert isinstance(rule["shortDescription"]["text"], str)
        assert rule["shortDescription"]["text"]
        assert rule["defaultConfiguration"]["level"] in {"error", "warning", "note"}

    results = run["results"]
    assert isinstance(results, list) and len(results) > 0
    for res in results:
        idx = res["ruleIndex"]
        assert isinstance(idx, int) and 0 <= idx < len(rules)
        assert rules[idx]["id"] == res["ruleId"]
        assert res["level"] in {"error", "warning", "note"}
        assert isinstance(res["message"]["text"], str) and res["message"]["text"]
        phys = res["locations"][0]["physicalLocation"]
        art = phys["artifactLocation"]
        assert isinstance(art["uri"], str) and art["uri"]
        assert "\\" not in art["uri"]
        assert art["uriBaseId"] == "%SRCROOT%"
        assert phys["region"]["startLine"] >= 1


def test_committed_sarif_fixture_meets_upload_sarif_contract(tmp_path: Path) -> None:
    fixture_dir = ROOT / "tests" / "fixtures" / "sarif_sample"
    fixture_sarif_path = ROOT / "tests" / "fixtures" / "sample_audit.sarif"
    assert (fixture_dir / "insecure.py").exists()
    assert fixture_sarif_path.exists()

    committed = json.loads(fixture_sarif_path.read_text(encoding="utf-8"))
    _assert_valid_github_upload_sarif(committed)

    from forge_agent.toolkit import audit_workspace

    report = audit_workspace(fixture_dir, include_tests=True)
    assert report.high_risk_count >= 1
    generated = audit_report_to_sarif(report)
    _assert_valid_github_upload_sarif(generated)
    assert generated["runs"][0]["tool"]["driver"]["rules"] == (
        committed["runs"][0]["tool"]["driver"]["rules"]
    )
    assert generated["runs"][0]["results"] == committed["runs"][0]["results"]

    runner = CliRunner()
    sarif_out = tmp_path / "fixture_out.sarif"
    res = runner.invoke(
        app,
        [
            "audit",
            str(fixture_dir),
            "--include-tests",
            "--json",
            "--sarif-output",
            str(sarif_out),
        ],
    )
    assert res.exit_code == 0, res.output
    cli_report = json.loads(res.stdout)
    assert cli_report["high_risk_count"] == report.high_risk_count
    cli_sarif = json.loads(sarif_out.read_text(encoding="utf-8"))
    _assert_valid_github_upload_sarif(cli_sarif)
    assert cli_sarif["runs"][0]["results"] == committed["runs"][0]["results"]
