"""SWE-bench JSONL task loader for evaluating against external benchmark datasets."""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from forge_agent.core.models import BenchmarkTask, RetrievalMode
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever

_PATCH_FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class SweBenchLocSummary:
    """Measured retrieval accuracy on real cloned SWE-bench_Lite repositories."""

    mode: str
    tasks_evaluated: int
    mean_repo_files: float
    recall_at_1: float
    recall_at_5: float
    mrr: float
    mean_latency_ms: float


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
                        "patch": row.get("patch", ""),
                    },
                )
            )
    return tasks


def fetch_swebench_lite(
    limit: int = 8,
    offset: int = 0,
    cache_path: Path | None = None,
) -> list[BenchmarkTask]:
    """Fetch real verified princeton-nlp/SWE-bench_Lite tasks via HF Datasets Server API."""
    import httpx

    target = cache_path or (Path.home() / ".cache" / "forge-agent" / "swebench_lite.jsonl")
    if target.exists() and target.stat().st_size > 0:
        cached = load_swebench_jsonl(target, limit=limit)
        if len(cached) >= min(limit, 1):
            return cached

    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset=princeton-nlp%2FSWE-bench_Lite&config=default&split=test"
        f"&offset={offset}&length={limit}"
    )
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(url)
        resp.raise_for_status()
        payload = resp.json()

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for item in payload.get("rows", []):
            row = item.get("row", {})
            fh.write(json.dumps(row) + "\n")
    return load_swebench_jsonl(target, limit=limit)
<<<<<<< HEAD


def extract_patch_files(patch_text: str) -> list[str]:
    """Extract normalized target file paths modified in a unified SWE-bench patch."""
    seen: list[str] = []
    for match in _PATCH_FILE_RE.findall(patch_text):
        p = match.strip()
        if p and p != "/dev/null" and p not in seen:
            seen.append(p)
    return seen


def fetch_swebench_tasks_for_repos(
    repos: tuple[str, ...] = ("pallets/flask", "psf/requests"),
    limit: int = 6,
    cache_path: Path | None = None,
) -> list[BenchmarkTask]:
    """Fetch real SWE-bench_Lite tasks filtered to compact production repos."""
    import httpx

    target = cache_path or (
        Path.home() / ".cache" / "forge-agent" / "swebench_lite_compact.jsonl"
    )
    if target.exists() and target.stat().st_size > 0:
        cached = [t for t in load_swebench_jsonl(target) if t.category in repos]
        if len(cached) >= min(limit, 1):
            return cached[:limit]

    matched_rows: list[dict[str, object]] = []
    repo_set = set(repos)
    with httpx.Client(timeout=30.0) as client:
        for offset in (100, 200, 0):
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=princeton-nlp%2FSWE-bench_Lite&config=default&split=test"
                f"&offset={offset}&length=100"
            )
            resp = client.get(url)
            resp.raise_for_status()
            for item in resp.json().get("rows", []):
                row = item.get("row", {})
                if str(row.get("repo", "")) in repo_set and extract_patch_files(
                    str(row.get("patch", ""))
                ):
                    matched_rows.append(row)
            if len(matched_rows) >= limit:
                break

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for row in matched_rows:
            fh.write(json.dumps(row) + "\n")
    return load_swebench_jsonl(target, limit=limit)


def _checkout_repo_at_commit(repo: str, base_commit: str, cache_dir: Path) -> Path:
    """Treeless-clone `repo` once and materialize a detached worktree at `base_commit`."""
    safe_repo = repo.replace("/", "__")
    bare_dir = cache_dir / "mirrors" / safe_repo
    worktree_dir = cache_dir / "worktrees" / f"{safe_repo}_{base_commit[:10]}"

    if not bare_dir.exists():
        bare_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--bare",
                "--filter=blob:none",
                f"https://github.com/{repo}.git",
                str(bare_dir),
            ],
            check=True,
        )

    if not worktree_dir.exists():
        worktree_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(bare_dir),
                "worktree",
                "add",
                "--quiet",
                "--detach",
                str(worktree_dir),
                base_commit,
            ],
            check=True,
        )
    return worktree_dir


def evaluate_swebench_localization(
    repos: tuple[str, ...] = ("pallets/flask", "psf/requests"),
    limit: int = 6,
    modes: tuple[RetrievalMode, ...] = (
        RetrievalMode.GREP,
        RetrievalMode.BM25,
        RetrievalMode.HYBRID_RRF,
        RetrievalMode.NEURAL_RERANK,
    ),
    cache_dir: Path | None = None,
) -> list[SweBenchLocSummary]:
    """Benchmark file localization on real cloned SWE-bench_Lite GitHub repositories."""
    tasks = fetch_swebench_tasks_for_repos(repos=repos, limit=limit)
    root = cache_dir or (Path.home() / ".cache" / "forge-agent" / "swe_repos")

    prepared: list[tuple[BenchmarkTask, list[str], HybridCodeRetriever]] = []
    for task in tasks:
        gold = extract_patch_files(str(task.metadata.get("patch", "")))
        base_commit = str(task.metadata.get("base_commit", "")).strip()
        if not gold or not base_commit:
            continue
        wt = _checkout_repo_at_commit(task.category, base_commit, root)
        prepared.append((task, gold, HybridCodeRetriever(wt)))

    summaries: list[SweBenchLocSummary] = []
    for mode in modes:
        r1_hits = 0
        r5_hits = 0
        mrr_sum = 0.0
        lat_ms: list[float] = []
        for task, gold, retriever in prepared:
            t0 = time.perf_counter()
            hits = retriever.search(
                query=task.description[:1200],
                mode=mode,
                top_k=5,
                include_tests=False,
            )
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            ranked = [h.path for h in hits]
            gold_set = set(gold)
            if ranked and ranked[0] in gold_set:
                r1_hits += 1
            if any(p in gold_set for p in ranked[:5]):
                r5_hits += 1
            mrr_sum += next(
                (1.0 / rank for rank, p in enumerate(ranked[:5], 1) if p in gold_set),
                0.0,
            )

        n_t = max(1, len(prepared))
        mean_files = sum(len(r.docs) for _, _, r in prepared) / n_t
        summaries.append(
            SweBenchLocSummary(
                mode=mode.value,
                tasks_evaluated=len(prepared),
                mean_repo_files=round(mean_files, 1),
                recall_at_1=round(r1_hits / n_t, 4),
                recall_at_5=round(r5_hits / n_t, 4),
                mrr=round(mrr_sum / n_t, 4),
                mean_latency_ms=round(sum(lat_ms) / n_t, 2),
            )
        )
    return summaries
=======
>>>>>>> 26d787dbd2b52f2b9caf41eabf878fc3c6eeaf3f
