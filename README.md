# Forge Agent (`v0.5.0`) — Polyglot Code Intelligence CLI, IDE MCP Tool & Coding Pipeline

[![CI](https://github.com/varunvs7692/forge-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/varunvs7692/forge-agent/actions/workflows/ci.yml)
[![M8ven Score](https://m8ven.ai/badge/mcp/varunvs7692-forge-agent-v44fzw?v=e78ee827d0d5a9381bc8b8521904f58c)](https://m8ven.ai/mcp/varunvs7692-forge-agent-v44fzw?s=readme)

![Live Forge Agent OTel Waterfall, Syntax Diff & Tree-sitter Console](docs/console_agents.png)

An installable **Developer Tool, IDE MCP Server, and Multi-Agent Coding Evaluation Pipeline** built in async Python without heavyweight orchestration wrappers. Plug it into **Cursor, Claude Desktop, VS Code, or Antigravity** (or run from any terminal via `forge`) for **Polyglot Tree-sitter + NetworkX PageRank RepoMaps (`Python/JS/TS/TSX/Go/Rust/Java`)**, **Hybrid RRF + BGE/MS-MARCO Bug Localization**, **Static Security & McCabe Complexity Audits (`forge audit --strict`)**, **Sandboxed Git-Worktree Patch Verification**, **Bearer Auth + Rate-Limit + Prometheus `/metrics`**, **OpenTelemetry Tracing**, and **Real `SWE-bench_Lite` + `SecBench` Benchmarks**.

## Use as a Standalone CLI & IDE MCP Tool

Install directly from GitHub or run ephemerally with `uvx` against **any local Python/JS/TS/Go/Rust/Java repository**:

```bash
pip install git+https://github.com/varunvs7692/forge-agent
# Or zero-install via uvx:
uvx --from git+https://github.com/varunvs7692/forge-agent forge --version
```

```bash
# 1. Rank files matching a bug description (Hybrid RRF + Tree-sitter PageRank)
forge locate "Prometheus metrics endpoint fetch" /path/to/repo --top-k 5

# 2. CI/Pre-commit strict audit: secrets, shell injection, AST anti-patterns & complexity hotspots
forge audit /path/to/repo --strict

# 3. Polyglot Tree-sitter symbol graph + PageRank centrality
forge repo-map /path/to/repo

# 4. Generate copy-paste MCP config JSON for Cursor, Claude Desktop, VS Code, or Antigravity
forge mcp-config --client all --runner uvx
```

### Drop-in MCP Server (`forge mcp`)
Exposes **7 sandboxed tools** over stdio (`forge_polyglot_map`, `forge_repo_map`, `forge_hybrid_search`, `forge_code_audit`, `forge_impact_analysis`, `forge_safe_read`, `forge_verify_patch`). Add to Cursor / Claude Desktop / Antigravity `mcpServers`:

```json
{
  "mcpServers": {
    "forge-agent": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/varunvs7692/forge-agent", "forge", "mcp"],
      "env": {
        "FORGE_MCP_ROOT": "/path/to/allowed/workspaces"
      }
    }
  }
}
```

> **Optional root confinement:** Setting `FORGE_MCP_ROOT` (or `FORGE_WORKSPACE_ROOT`) restricts all 7 MCP tools to workspaces under that directory tree, rejecting NUL bytes, path traversal, and escaping symlinks during `forge_verify_patch`.

### Drop-in GitHub Action PR Auditor ([`action.yml`](action.yml))
Run `forge audit --strict` + Tree-sitter PageRank blast-radius checks on any PR directly on your own GitHub Actions runner (zero hosted infra required):

```yaml
permissions:
  contents: read
  pull-requests: write

jobs:
  forge-audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: varunvs7692/forge-agent@main
        with:
          strict: 'true'
          comment-pr: 'true'
```

## System Architecture

```mermaid
flowchart TD
    I[Issue + Repository] --> P[Stage 1: Triage & Planner Agent<br/>Reads AST Repo Map]
    P --> R[Stage 2: Hybrid Retriever + Token Budgeter<br/>BM25 + SVD Dense + RRF + Reverse Deps]
    R --> BT[Stage 3: Baseline Test Capture<br/>Sandboxed Pytest Execution]
    BT --> A[Stage 4: Patch Author Agent<br/>Search/Read/Patch Tool Loop]
    A --> G{Guardrails & HITL Gate<br/>Path, Command, AST Syntax, Secrets, Diff Threshold}
    G -- Blocked / Rejected --> FAIL[Structured Failure Taxonomy]
    G -- Approved --> SB[Sandboxed Test Runner<br/>Local Scrubbed Worktree or Docker --network=none]
    SB -- Pass --> PASS[Resolved + Unified Diff + OTel Trace]
    SB -- Fail & Repairs Left --> C[Stage 5: Verifier & Critic Agent<br/>Root-Cause Diagnosis]
    C --> A
```

## Production Engineering Highlights

1. **Polyglot Tree-sitter RepoMap, Neural Code Rerank & Call-Graph** ([`retrieval/`](src/forge_agent/retrieval)):
   - Parses Python, JavaScript, TypeScript/TSX, Go, Rust, and Java modules via native C-backed **`tree-sitter`** grammars into cross-file dependency graphs ranked by **NetworkX PageRank** (`forge repo-map .` -> `81 files / 859 cross-file edges`) plus Python `ast` 2-hop upstream caller impact radius ([`call_graph.py`](src/forge_agent/retrieval/call_graph.py)).
   - Fuses **Okapi BM25** + **TF-IDF/SVD** via **Reciprocal Rank Fusion ($k=60$)** + Tree-sitter PageRank, or enables pretrained **`BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2`** neural reranking (`RetrievalMode.NEURAL_RERANK`).
   - Packs highest-signal code strictly within `max_context_tokens`.
2. **Defense-in-Depth Sandbox, AST Critic & Security Benchmark (`SecBench`)** ([`sandbox/`](src/forge_agent/sandbox), [`security_eval.py`](src/forge_agent/evals/security_eval.py)):
   - Workspace path confinement blocking traversal (`..`), absolute paths, and secret files (`.env`, `.pem`, `.key`, `.git/`).
   - Strict command allowlisting (`pytest`, `python -m pytest/unittest`, `ruff check`, `mypy`) rejecting shell chaining (`&&`, `|`, `;`).
   - Pre-apply Python `ast.parse` syntax validation, AST cyclomatic complexity & anti-pattern checks ([`ast_critic.py`](src/forge_agent/sandbox/ast_critic.py)), test-file tamper prevention, secret scanning, and `LocalWorktreeSandbox` or hardened `DockerSandbox`.
   - `forge sec-eval` verifies **10/10 (100.0%)** author-written guardrail probes blocked (`SecBench`).
3. **Human-in-the-Loop (HITL) Approval Gate** ([`hitl.py`](src/forge_agent/sandbox/hitl.py)):
   - Pauses execution via async queue (UI/API) or interactive CLI prompt whenever patch blast radius or risk score exceeds policy thresholds.
4. **OpenTelemetry Observability & Failure Taxonomy** ([`observability/`](src/forge_agent/observability)):
   - Emits hierarchical OTel spans (`orchestrator -> planner/retriever/author/critic -> tool`) capturing per-step `prompt_tokens`, `completion_tokens`, `cost_usd`, latency, and failure codes (`context_miss`, `syntax_error`, `test_failure`, `hitl_rejected`, `guardrail_blocked`, `budget_exceeded`).
   - Persists runs, spans, and ablation reports to SQLite + JSONL, streamed live over SSE to the web console, and optionally exports spans to **Jaeger / OTLP** (`FORGE_OTLP_ENDPOINT`).
5. **Resilient Multi-Provider Layer** ([`providers/`](src/forge_agent/providers)):
   - Supports OpenAI-compatible (`/chat/completions` — OpenAI, Gemini compat, Ollama, vLLM), Anthropic (`/v1/messages`), local HuggingFace **`SmolLM2-135M-Instruct`** tool calling (`FORGE_PROVIDER=local_hf` in [`hf_provider.py`](src/forge_agent/providers/hf_provider.py)), and deterministic `replay-solver-v1` for CI ablations.
   - Exponential jittered retries on 429/5xx + sliding-threshold `CircuitBreaker`.
6. **MCP Server, Best-of-N Swarm, MCTS UCB1 Tree Search & Live `SWE-bench_Lite`** ([`mcp_server.py`](src/forge_agent/mcp_server.py), [`tree_search.py`](src/forge_agent/agents/tree_search.py), [`swebench.py`](src/forge_agent/evals/swebench.py)):
   - Exposes all 7 tools (`forge_repo_map`, `forge_impact_analysis`, `forge_hybrid_search`, `forge_polyglot_map`, `forge_code_audit`, `forge_safe_read`, and non-destructive `forge_verify_patch`) over `MCPServer` stdio transport (`forge mcp`), with optional `FORGE_MCP_ROOT` / `FORGE_WORKSPACE_ROOT` confinement.
   - `AgentMode.MCTS_TREE_SEARCH` explores candidate patches across hybrid/neural/BM25 nodes via **UCB1 selection**, expanding child branches with sandbox stderr reflexion traces when tests fail.
   - `forge swebench-lite` / `/api/swebench-lite` pulls verified `princeton-nlp/SWE-bench_Lite` instances directly from HuggingFace (`astropy__astropy-12907`, `astropy__astropy-14182`, `astropy__astropy-14365`).
   - `forge swebench-localize` / `/api/swebench-localize` treeless-clones real GitHub repositories at each task `base_commit`, indexes the checked-out source, and reports Recall@1, Recall@5, MRR, and latency by retrieval mode.

## Measured 4-Arm Ablation Benchmark (`forge-bench-v1`, 12 Multi-File Tasks — CI Mechanics Test)

Executed via `python -m forge_agent.cli ablate --concurrency 6 --out BENCHMARK.md` using the offline deterministic reference harness (**CI mechanics test:** `replay-solver-v1`, mini-tier cost table) across 12 verified-failing Python bugfix repositories:

| Architecture Arm | Pass@1 | Resolved | Mean Cost | Cost / Solved | p50 (ms) | p95 (ms) | Mean Tokens | Mean Steps | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Single-Agent (Grep) | 58.3% | 7/12 | $0.00055 | $0.00094 | 4645.1 | 4854.3 | 3054 | 4.5 | test_failure:5 |
| Multi-Agent (BM25 + Critic) | 100.0% | 12/12 | $0.00063 | $0.00063 | 9982.1 | 12254.0 | 3376 | 4.5 | none |
| Multi-Agent (Hybrid, No Critic) | 83.3% | 10/12 | $0.00053 | $0.00063 | 10072.5 | 11293.1 | 2774 | 4.0 | test_failure:2 |
| Multi-Agent Full (Hybrid + Critic) | 100.0% | 12/12 | $0.00063 | $0.00063 | 12151.2 | 15091.8 | 3376 | 4.5 | none |

## Live Real LLM Evaluation (`gemini-3.5-flash-lite`, 12 Tasks × 3 Seeds = 36 Runs)

Executed via [`scripts/eval_real_llm.py`](scripts/eval_real_llm.py) against Google AI Studio (`generativelanguage.googleapis.com/v1beta/openai/`) with full multi-turn OpenAI-compatible tool calling (`Single-Agent ReAct + Hybrid RRF`, `max_steps=6`, `temp=0.2`):

| Seed | Resolved | Pass@1 | Mean Tokens | Modeled Cost / Task | p50 Latency (ms) | Failure Breakdown |
|---:|---:|---:|---:|---:|---:|---|
| 42 | 9/12 | 75.0% | 7,087.1 | $0.000845 | 25,587.25 | `test_failure: 3` |
| 43 | 10/12 | 83.3% | 7,199.7 | $0.000858 | 26,297.01 | `test_failure: 2` |
| 44 | 9/12 | 75.0% | 7,114.0 | $0.000849 | 25,427.53 | `test_failure: 3` |
| **Mean (3 seeds)** | **28/36** | **77.8%** | **7,133.6** | **$0.000851** (`$0` bill) | **25,537.14** | `test_failure: 8 (22.2%)`, `provider_error: 0` |

*See full per-task table across all 12 tasks (`8/12` solved `3/3`, `2/12` solved `2/3`, `task_08_currency_ledger` & `task_11_chunk_splitter` `0/3`) in [`results/real_llm.md`](results/real_llm.md).*

### Live Controlled Architecture Ablation (`gemini-3.5-flash-lite`, `seed=42`, 12 Tasks)
Executed via [`scripts/eval_real_llm.py`](scripts/eval_real_llm.py) (`--mode multi_agent --max-steps 8`) against the exact same live endpoint:
- **Single-Agent ReAct (`seed=42`):** `9/12` (**`75.0% pass@1`**), `7,087.1` tokens, `$0.000845` modeled, `25,587 ms` p50.
- **Multi-Agent + Hybrid RRF + Critic Repair (`seed=42`):** **`12/12` (`100.0% pass@1`, `+25.0 pp`)**, `11,984.6` tokens (`+69.1%`), `$0.001472` modeled, `33,751 ms` p50, **`0` failures** ([`results/live_multi_agent_ablation.md`](results/live_multi_agent_ablation.md)).
- **Verifier Calibration (`subtle_logic_mutant` holdout, `56` train / `28` test):** `logreg` reaches `0.9942` ROC-AUC / `0.0737` ECE vs **`gbdt` (`HistGradientBoostingClassifier`) `0.9912` ROC-AUC / `100%` Recall / `0.9474` F1 / `0.0391` ECE (`1.88×` tighter calibration)**, both selecting `100%` Top-1 over `50%` random.

### Honest Analysis of Results
- **Offline CI Mechanics (`replay-solver-v1`) — Single-Agent (`58.3%`, `$0.00094 / solved`) vs Multi-Agent (`100.0%`, `$0.00063 / solved`)**: In the deterministic reference harness, grep-only discovery missed 5/12 tasks and disabling the Critic dropped 2/12 edge-case tasks (`task_08_currency_ledger`, `task_12_circuit_breaker`) from `83.3% -> 100.0%`. These offline numbers validate pipeline mechanics, not frontier LLM capability.
- **Live Model Signal (`gemini-3.5-flash-lite`, `seed=42`, `n=12`)**: Multi-Agent + Critic improved live pass@1 from `9/12` (`75.0%`) to `12/12` (`100.0%`, `+25.0 pp`) at `+69.1%` token spend (`7,087.1 -> 11,984.6` mean tokens). Because this controlled comparison is a single seed over 12 self-contained tasks, treat it as directional rather than statistically conclusive.
- **Frontier / External Evaluation**: Set `FORGE_PROVIDER=openai` (or `anthropic`) and pass `--swebench <lite.jsonl>` to benchmark frontier models on external repositories.

## Real Cloned `SWE-bench_Lite` File Localization (`pallets/flask`, avg 97 `.py` files/repo)

Measured via `python run.py swebench-localize --limit 6` cloning real GitHub history at `base_commit`:

| Retrieval Mode | Avg Repo Files | Recall@1 | Recall@5 | MRR | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `bm25` | 97 | **33.3%** | **100.0%** | **0.528** | 6.2 |
| `hybrid_rrf` (+ Tree-sitter PageRank) | 97 | **33.3%** | **100.0%** | 0.500 | 11.8 |
| `neural_rerank` (BGE + MS-MARCO MiniLM) | 97 | 0.0% | 66.7% | 0.278 | 3751.6 |
| `grep` | 97 | 0.0% | 66.7% | 0.222 | 22.2 |

## Code Retrieval Micro-Benchmark (`forge-bench-v1`, 12 Multi-File Repos)

Measured via `python -m forge_agent.cli retrieval-eval`:

| Retrieval Mode | Tasks | Recall@1 | Recall@3 | MRR |
|---|---:|---:|---:|---:|
| `grep` | 12 | 100.0% | 100.0% | 1.000 |
| `bm25` | 12 | 91.7% | 100.0% | 0.958 |
| `hybrid_rrf` | 12 | 91.7% | 100.0% | 0.958 |

## Research Suite (`research-scaling`, `verifier-eval`, `memory-eval`, `export-flywheel`)

Measured empirically on local CPU ([`src/forge_agent/research/`](src/forge_agent/research)):

1. **Test-Time Compute Scaling (`forge research-scaling --neural`)**:
   - `Single-Agent ReAct (k=1)`: `58.33%` (`7/12`), `3,054.3` mean tokens, `$0.000547`
   - `Multi-Agent (k=1)`: `100.0%` (`12/12`), `3,376.0` mean tokens, `$0.000628`
   - `Best-of-N Swarm (N=3)`: `100.0%` (`12/12`), `9,525.8` mean tokens (`2.82×` spend)
   - `MCTS UCB1 (R=4)`: `100.0%` (`12/12`), **`3,375.5` mean tokens** (early termination)
   - Stochastic **`HuggingFaceTB/SmolLM2-135M-Instruct`** (`temp=0.75`, 4 samples × 4 tasks): `6.25%` format valid, `0.0%` AST valid, `0.0% pass@1..pass@4` — motivating the cross-repo Data Flywheel.
2. **Zero-Execution Learned Patch Verifier (`forge verifier-eval`, strict task-ID holdout `task_01..08` vs unseen `task_09..12`)**:
   - Held-out **`0.9926` ROC-AUC** (`91.67%` accuracy, `0.8889` F1) over 24 unseen candidates using pure static AST/diff/security features.
   - Zero-exec Best-of-N Top-1 selection: **`100.0%` (`4/4`)** vs `50.0%` (`2/4`) random baseline (`pytest` skipped at inference).
3. **Paired Reflexion Memory Ablation (`forge memory-eval`, SQLite + TF-IDF excluding self-task)**:
   - Unconditional lesson injection added **`+462.6` tokens/task** (`3,375.9 -> 3,838.5`) with **`0.0%` solve-rate gain** at `0.0436` mean cross-task similarity, showing retrieval gating is required before injecting prior lessons.
4. **Closed-Loop Trajectory Export (`forge export-flywheel`)**: Exports `8/8` passing `train` trajectories (`task_01..08`, mean `3,210.6` tok) + `4` strictly disjoint `eval_heldout` tasks (`task_09..12`) for `lora-forge` distillation.

## Quickstart

```bash
cd forge-agent

# 1. Lint (`ruff`), strict typecheck (`mypy`), diagnostics, and full test suite (`pytest -v`)
ruff check src tests
mypy src tests
forge doctor
forge repo-map .
forge locate "bug description" . --top-k 5
forge audit . --strict
forge mcp-config --client cursor --runner uvx
python run.py swebench-lite --limit 3
python run.py swebench-localize --limit 6
python run.py sec-eval
pytest -v

# 2. Run MCTS UCB1 Tree Search or Best-of-N swarm
forge run --task task_08_currency_ledger --mode mcts_tree_search

# 3. Launch Model Context Protocol (MCP) stdio server
forge mcp

# 4. Run full 4-arm ablation study
forge ablate --out BENCHMARK.md

# 5. Evaluate against SWE-bench JSONL tasks with a live model
# set FORGE_PROVIDER=openai && set FORGE_OPENAI_API_KEY=sk-... && set FORGE_MODEL=gpt-4o-mini
# forge eval --swebench swebench_lite.jsonl --repos-root ./repos --limit 30

# 6. Start FastAPI + SSE Live Trace & Diff Dashboard (http://127.0.0.1:8000)
forge serve --port 8000
```

## What This Proves / What This Does NOT Prove

| What Is Proven (Verified Locally) | What Is NOT Proven Here |
|---|---|
| End-to-end sandboxed agent loop mechanics (`replay-solver-v1` offline CI mechanics test) plus live `gemini-3.5-flash-lite` runs on `forge-bench-v1`: `28/36` (`77.8%`) Single-Agent across 3 seeds ([`results/real_llm.md`](results/real_llm.md)) and `12/12` (`100.0%`) Multi-Agent on `seed=42` ([`results/live_multi_agent_ablation.md`](results/live_multi_agent_ablation.md)). | A full 300-task `SWE-bench_Lite` patch-generation pass rate or multi-seed statistical significance for the Multi-Agent lift (live eval covers `12` self-contained tasks; `replay-solver-v1` does not measure LLM reasoning). |
| `LocalWorktreeSandbox` process-level hygiene (isolated temp copy, scrubbed secret env vars, allowlisted commands, timeouts) and `SecBench` (**10/10** authored guardrail probes blocked). | Container/kernel isolation (`DockerSandbox` `--network=none` / `--cap-drop=ALL` was unit-tested via argv construction, not run against a live Docker daemon or Jaeger OTLP collector), or defense against an external red-team / prompt-injection suite. |
| Real polyglot `tree-sitter` + PageRank RepoMap (`forge repo-map .` -> `81 files / 859 cross-file edges`) and real cloned `pallets/flask` localization (`100% R@5`, `0.528 MRR`, `n=6`). | Generalization of localization accuracy across diverse languages/repositories beyond the 6 cloned `pallets/flask` issues. |
| Standalone `forge` CLI (`locate`, `audit --strict`, `mcp-config`), reusable [`action.yml`](action.yml) PR Auditor, 7-tool MCP server with optional `FORGE_MCP_ROOT` / `FORGE_WORKSPACE_ROOT` confinement and symlink checks, Bearer auth, rate limiting, and `/metrics`. | Live GitHub Actions CI passes on [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (`ruff`, `mypy --strict`, `pytest -m "not slow"`, `forge ablate --limit 4`, 0 annotations); external third-party PR usage of `action.yml` is not yet benchmarked. |

## Attribution, Citation & License

Built and maintained by **Varun Sahu** ([@varunvs7692](https://github.com/varunvs7692)). Licensed under the **[Apache License, Version 2.0](LICENSE)** (see [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff); earlier releases `<= v0.4.1` were distributed under MIT, and `>= v0.4.2` are licensed under Apache-2.0).

If Forge Agent helps your team or research, please keep attribution intact and feel free to embed this optional badge:

```markdown
[![Powered by Forge Agent](https://img.shields.io/badge/powered%20by-Forge%20Agent-0ea5e9)](https://github.com/varunvs7692/forge-agent)
```

```bibtex
@software{sahu2026forgeagent,
  author  = {Sahu, Varun},
  title   = {Forge Agent},
  year    = {2026--2027},
  version = {0.4.2},
  url     = {https://github.com/varunvs7692/forge-agent}
}
```

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and [`SECURITY.md`](SECURITY.md).
