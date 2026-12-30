"""Pure SARIF v2.1.0 formatter for Forge Agent static audit reports."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote

from forge_agent import __version__

if TYPE_CHECKING:
    from forge_agent.toolkit import FileAuditFinding, WorkspaceAuditReport

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
TOOL_NAME = "forge-agent"
TOOL_INFO_URI = "https://github.com/varunvs7692/forge-agent"

_RULE_DESCRIPTIONS: dict[str, str] = {
    "hardcoded_secret": "Potential hardcoded secret or API credential detected.",
    "shell_injection_risk": "Potential shell injection via subprocess call with shell=True.",
    "dynamic_exec": "Dynamic code execution via eval() or exec().",
    "os_system": "Unsafe OS command execution via os.system().",
    "bare_except_clause": "Bare except clause catches unexpected base exceptions.",
    "mutable_default_arg": "Mutable default argument shared across function invocations.",
    "high_cyclomatic_complexity": "Function McCabe cyclomatic complexity exceeds threshold.",
    "complexity_spike": "Patch introduced a significant cyclomatic complexity increase.",
}


def _to_rule_id(rule: str) -> str:
    cleaned = rule.strip() or "finding"
    if cleaned.startswith("forge/"):
        return cleaned
    return f"forge/{cleaned}"


def _severity_to_level(severity: str) -> Literal["error", "warning"]:
    if severity.strip().lower() in {"high", "error", "critical"}:
        return "error"
    return "warning"


def _strip_workspace_prefix(normalized_path: str, workspace: str | None) -> str:
    if not workspace:
        return normalized_path
    ws_norm = re.sub(r"/{2,}", "/", workspace.replace("\\", "/")).rstrip("/")
    if not ws_norm:
        return normalized_path
    prefix = f"{ws_norm}/"
    if normalized_path.startswith(prefix):
        return normalized_path[len(prefix) :]
    # Case-insensitive match handles Windows drive letter casing differences.
    if (
        len(ws_norm) >= 2
        and ws_norm[1] == ":"
        and normalized_path.lower().startswith(prefix.lower())
    ):
        return normalized_path[len(prefix) :]
    return normalized_path


def normalize_artifact_uri(path: str, workspace: str | None = None) -> str:
    """Normalize a finding file path into a forward-slash relative SARIF artifact URI."""
    normalized = re.sub(r"/{2,}", "/", path.replace("\\", "/"))
    normalized = _strip_workspace_prefix(normalized, workspace)
    while normalized.startswith("./"):
        normalized = normalized[2:]
    while normalized.startswith("/"):
        normalized = normalized[1:]
    if not normalized:
        return "."
    return quote(normalized, safe="/._-~")


def _rule_short_description(raw_rule: str) -> str:
    key = raw_rule.strip().removeprefix("forge/")
    if key in _RULE_DESCRIPTIONS:
        return _RULE_DESCRIPTIONS[key]
    return f"Forge Agent audit rule: {key or 'finding'}."


def _build_rules(
    findings: list[FileAuditFinding],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    meta: dict[str, tuple[str, Literal["error", "warning"]]] = {}
    for finding in findings:
        rule_id = _to_rule_id(finding.rule)
        level = _severity_to_level(finding.severity)
        if rule_id not in meta:
            meta[rule_id] = (finding.rule.strip() or "finding", level)
        elif level == "error":
            raw_rule, _prev = meta[rule_id]
            meta[rule_id] = (raw_rule, "error")

    rules: list[dict[str, Any]] = []
    rule_index: dict[str, int] = {}
    for idx, rule_id in enumerate(sorted(meta)):
        raw_rule, default_level = meta[rule_id]
        name = raw_rule.removeprefix("forge/")
        rule_index[rule_id] = idx
        rules.append(
            {
                "id": rule_id,
                "name": name,
                "shortDescription": {"text": _rule_short_description(raw_rule)},
                "defaultConfiguration": {"level": default_level},
            }
        )
    return rules, rule_index


def _build_result(
    finding: FileAuditFinding,
    workspace: str | None,
    rule_index: dict[str, int],
) -> tuple[tuple[str, str, int, str], dict[str, Any]]:
    rule_id = _to_rule_id(finding.rule)
    uri = normalize_artifact_uri(finding.path, workspace=workspace)
    line = finding.line
    has_line = isinstance(line, int) and not isinstance(line, bool) and line >= 1

    physical_location: dict[str, Any] = {
        "artifactLocation": {
            "uri": uri,
            "uriBaseId": "%SRCROOT%",
        }
    }
    if has_line:
        physical_location["region"] = {"startLine": line}

    result: dict[str, Any] = {
        "ruleId": rule_id,
        "ruleIndex": rule_index[rule_id],
        "level": _severity_to_level(finding.severity),
        "message": {"text": finding.detail},
        "locations": [{"physicalLocation": physical_location}],
    }
    sort_key = (uri, rule_id, line if has_line and line is not None else 0, finding.detail)
    return sort_key, result


def audit_report_to_sarif(report: WorkspaceAuditReport) -> dict[str, Any]:
    """Convert a WorkspaceAuditReport into a deterministic SARIF v2.1.0 dictionary."""
    rules, rule_index = _build_rules(report.findings)
    keyed_results = [
        _build_result(finding, report.workspace, rule_index) for finding in report.findings
    ]
    keyed_results.sort(key=lambda item: item[0])
    results = [res for _key, res in keyed_results]

    return {
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": __version__,
                        "informationUri": TOOL_INFO_URI,
                        "rules": rules,
                    }
                },
                "invocations": [{"executionSuccessful": True}],
                "results": results,
            }
        ],
    }


def render_sarif_json(report: WorkspaceAuditReport, *, indent: int = 2) -> str:
    """Serialize a WorkspaceAuditReport as formatted UTF-8 SARIF v2.1.0 JSON."""
    return json.dumps(audit_report_to_sarif(report), indent=indent)
