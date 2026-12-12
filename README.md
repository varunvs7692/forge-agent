# Forge Agent (`v0.3.0`) — Polyglot Code Intelligence CLI, IDE MCP Tool & Coding Pipeline

![Live Forge Agent OTel Waterfall, Syntax Diff & Tree-sitter Console](docs/console_agents.png)

An installable **Developer Tool, IDE MCP Server, and Multi-Agent Coding Evaluation Pipeline** built in async Python without heavyweight orchestration wrappers. Plug it into **Cursor, Claude Desktop, VS Code, or Antigravity** (or run from any terminal via `forge`) for **Polyglot Tree-sitter + NetworkX PageRank RepoMaps (`Python/JS/TS/TSX`)**, **Hybrid RRF + BGE/MS-MARCO Bug Localization**, **Static Security & McCabe Complexity Audits (`forge audit --strict`)**, **Sandboxed Git-Worktree Patch Verification**, **Bearer Auth + Rate-Limit + Prometheus `/metrics`**, **OpenTelemetry Tracing**, and **Real `SWE-bench_Lite` + `SecBench` Benchmarks**.

## Use as a Standalone CLI & IDE MCP Tool

Install directly from GitHub or run ephemerally with `uvx` against **any local Python/JS/TS repository**:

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
      "args": ["--from", "git+https://github.com/varunvs7692/forge-agent", "forge", "mcp"]
    }
  }
}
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
   - Parses Python, JavaScript, and TypeScript/TSX modules via native C-backed **`tree-sitter`** grammars into cross-file dependency graphs ranked by **NetworkX PageRank** (`build_polyglot_pagerank_map`, e.g. `43 files / 294 cross-file edges`) plus Python `ast` 2-hop upstream caller impact radius ([`call_graph.py`](src/forge_agent/retrieval/call_graph.py)).
   - Fuses **Okapi BM25** + **TF-IDF/SVD** via **Reciprocal Rank Fusion ($k=60$)** + Tree-sitter PageRank, or enables pretrained **`BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2`** neural reranking (`RetrievalMode.NEURAL_RERANK`).
   - Packs highest-signal code strictly within `max_context_tokens`.
2. **Defense-in-Depth Sandbox, AST Critic & Security Benchmark (`SecBench`)** ([`sandbox/`](src/forge_agent/sandbox), [`security_eval.py`](src/forge_agent/evals/security_eval.py)):
   - Workspace path confinement blocking traversal (`..`), absolute paths, and secret files (`.env`, `.pem`, `.key`, `.git/`).
   - Strict command allowlisting (`pytest`, `python -m pytest/unittest`, `ruff check`, `mypy`) rejecting shell chaining (`&&`, `|`, `;`).
   - Pre-apply Python `ast.parse` syntax validation, AST cyclomatic complexity & anti-pattern checks ([`ast_critic.py`](src/forge_agent/sandbox/ast_critic.py)), test-file tamper prevention, secret scanning, and `LocalWorktreeSandbox` or hardened `DockerSandbox`.
   - `forge sec-eval` verifies **10/10 (100.0%)** adversarial prompt-injection and escape attacks blocked.
3. **Human-in-the-Loop (HITL) Approval Gate** ([`hitl.py`](src/forge_agent/sandbox/hitl.py)):
   - Pauses execution via async queue (UI/API) or interactive CLI prompt whenever patch blast radius or risk score exceeds policy thresholds.
4. **OpenTelemetry Observability & Failure Taxonomy** ([`observability/`](src/forge_agent/observability)):
   - Emits hierarchical OTel spans (`orchestrator -> planner/retriever/author/critic -> tool`) capturing per-step `prompt_tokens`, `completion_tokens`, `cost_usd`, latency, and failure codes (`context_miss`, `syntax_error`, `test_failure`, `hitl_rejected`, `guardrail_blocked`, `budget_exceeded`).
   - Persists runs, spans, and ablation reports to SQLite + JSONL, streamed live over SSE to the web console, and optionally exports spans to **Jaeger / OTLP** (`FORGE_OTLP_ENDPOINT`).
5. **Resilient Multi-Provider Layer** ([`providers/`](src/forge_agent/providers)):
   - Supports OpenAI-compatible (`/chat/completions` — OpenAI, Gemini compat, Ollama, vLLM), Anthropic (`/v1/messages`), local HuggingFace **`SmolLM2-135M-Instruct`** tool calling (`FORGE_PROVIDER=local_hf` in [`hf_provider.py`](src/forge_agent/providers/hf_provider.py)), and deterministic `replay-solver-v1` for CI ablations.
   - Exponential jittered retries on 429/5xx + sliding-threshold `CircuitBreaker`.
6. **MCP Server, Best-of-N Swarm, MCTS UCB1 Tree Search & Live `SWE-bench_Lite`** ([`mcp_server.py`](src/forge_agent/mcp_server.py), [`tree_search.py`](src/forge_agent/agents/tree_search.py), [`swebench.py`](src/forge_agent/evals/swebench.py)):
   - Exposes `forge_repo_map`, `forge_impact_analysis`, `forge_hybrid_search`, `forge_safe_read`, and non-destructive `forge_verify_patch` over `FastMCP` stdio transport (`forge mcp`).
   - `AgentMode.MCTS_TREE_SEARCH` explores candidate patches across hybrid/neural/BM25 nodes via **UCB1 selection**, expanding child branches with sandbox stderr reflexion traces when tests fail.
   - `forge swebench-lite` / `/api/swebench-lite` pulls verified `princeton-nlp/SWE-bench_Lite` instances directly from HuggingFace (`astropy__astropy-12907`, `astropy__astropy-14182`, `astropy__astropy-14365`).
   - `forge swebench-localize` / `/api/swebench-localize` treeless-clones real GitHub repositories at each task `base_commit`, indexes the checked-out source, and reports Recall@1, Recall@5, MRR, and latency by retrieval mode.

## Measured 4-Arm Ablation Benchmark (`forge-bench-v1`, 12 Multi-File Tasks)

Executed via `python -m forge_agent.cli ablate --concurrency 6 --out BENCHMARK.md` using the offline deterministic reference harness (`replay-solver-v1`, mini-tier cost table) across 12 verified-failing Python bugfix repositories:

| Architecture Arm | Pass@1 | Resolved | Mean Cost | Cost / Solved | p50 (ms) | p95 (ms) | Mean Tokens | Mean Steps | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Single-Agent (Grep) | 58.3% | 7/12 | $0.00055 | $0.00094 | 4645.1 | 4854.3 | 3054 | 4.5 | test_failure:5 |
| Multi-Agent (BM25 + Critic) | 100.0% | 12/12 | $0.00063 | $0.00063 | 9982.1 | 12254.0 | 3376 | 4.5 | none |
| Multi-Agent (Hybrid, No Critic) | 83.3% | 10/12 | $0.00053 | $0.00063 | 10072.5 | 11293.1 | 2774 | 4.0 | test_failure:2 |
| Multi-Agent Full (Hybrid + Critic) | 100.0% | 12/12 | $0.00063 | $0.00063 | 12151.2 | 15091.8 | 3376 | 4.5 | none |

### Honest Analysis of Results
- **Why Single-Agent lagged (`58.3%`, `$0.00094 / solved`)**: Even though raw per-run spend was lowest (`$0.00055`), grep-only file discovery lacked AST symbol context and baseline tracebacks, missing 5/12 tasks and making effective cost **per solved task 49% higher** than the multi-agent pipeline.
- **Impact of the Critic Repair Loop (`83.3% -> 100.0%`)**: Disabling the Critic reduced token spend (`2774 vs 3376`), but failed the 2 multi-step edge-case tasks (`task_08_currency_ledger` remainder-penny distribution and `task_12_circuit_breaker` half-open reset), yielding identical Cost/Solved (`$0.00063`) with 16.7% lower reliability.
- **Note on Offline vs Frontier Evaluation**: `replay-solver-v1` verifies pipeline mechanics, context flow, critic repair, and guardrails deterministically at zero API cost. Set `FORGE_PROVIDER=openai` (or `anthropic`) and pass `--swebench <lite.jsonl>` to benchmark frontier models on external repositories.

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

## Quickstart

```bash
cd forge-agent

# 1. Lint (`ruff`), strict typecheck (`mypy`), diagnostics, and full test suite (`pytest -v`)
ruff check src tests
mypy src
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
| End-to-end sandboxed agent loop, MCTS UCB1 reflexion, Best-of-N swarm, HITL gating, OTel spans, and `SecBench` (**10/10** attacks blocked). | A full 300-task `SWE-bench_Lite` patch-generation pass rate with a frontier API model (`Claude Haiku` / `GPT-4o-mini`); the 12-task ablation ran against offline `replay-solver-v1` (plus `SmolLM2-135M` local HF provider tests). |
| Real polyglot `tree-sitter` + PageRank RepoMap and real cloned `pallets/flask` localization (`100% R@5`, `0.528 MRR`) without mocks. | Live hardened Docker (`--network=none`) container execution or live Jaeger OTLP ingestion (`Docker Desktop` daemon was offline on this host). |
| Standalone `forge` CLI (`locate`, `audit --strict`, `mcp-config`), 7-tool MCP server, Bearer auth, rate limiting, and `/metrics`. | Hosted GitHub Actions workflow execution (CI spec sits in [`ci/github-actions.yml`](ci/github-actions.yml) with `@pytest.mark.slow` filtering until `workflow` token scope is granted). |
