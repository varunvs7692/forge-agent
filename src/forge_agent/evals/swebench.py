"""SWE-bench JSONL task loader for evaluating against external benchmark datasets."""

from __future__ import annotations

import json
from pathlib import Path

from forge_agent.core.models import BenchmarkTask


def load_swebench_jsonl(
    jsonl_path: Path,
    repos_root: Path | None = None,
    limit: int | None = None,
) -> list[BenchmarkTask]:
    """Load tasks from a SWE-bench / SWE-bench Lite JSONL file.

    If `repos_root` contains pre-checked-out repo directories keyed by `instance_id`
    (or sanitized repo name), their files are loaded into `BenchmarkTask.files`;
    otherwise metadata is preserved for external workspace runners.
    """
    tasks: list[BenchmarkTask] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh):
            if limit is not None and idx >= limit:
                break
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            instance_id = str(row["instance_id"])
            repo_files: dict[str, str] = {}
            if repos_root is not None:
                candidate = repos_root / instance_id
                if candidate.exists() and candidate.is_dir():
                    for path in sorted(candidate.rglob("*")):
                        if path.is_file() and ".git" not in path.parts:
                            rel = path.relative_to(candidate).as_posix()
                            try:
                                repo_files[rel] = path.read_text(encoding="utf-8")
                            except (OSError, UnicodeDecodeError):
                                continue

            tasks.append(
                BenchmarkTask(
                    task_id=instance_id,
                    title=f"{row.get('repo', 'repo')}#{instance_id}",
                    description=str(row.get("problem_statement", "")),
                    difficulty="swebench",
                    category=str(row.get("repo", "external")),
                    test_command=str(row.get("test_command", "pytest -q")),
                    files=repo_files,
                    metadata={
                        "base_commit": row.get("base_commit", ""),
                        "repo": row.get("repo", ""),
                        "version": row.get("version", ""),
                    },
                )
            )
    return tasks
