# Real LLM Evaluation (`forge-bench-v1`, 12 Tasks x 3 Seeds)

- **Provider / Endpoint:** `openai` (`gemini-3.5-flash-lite` @ `https://generativelanguage.googleapis.com/v1beta/openai/`) — *explicit --provider=openai*
- **Agent Mode:** `single_agent` (`36` runs, `max_steps=6`, `temp=0.2`)
- **Offline Deterministic Reference (`replay-solver-v1`):** Labeled strictly as **CI mechanics test** (verifies orchestrator, HITL, and sandbox mechanics).

## Per-Seed Summary

| Seed | Resolved | Pass@1 | Mean Tokens | Mean Cost (USD) | p50 Latency (ms) |
|---:|---:|---:|---:|---:|---:|
| 42 | 9/12 | 75.0% | 7087.1 | $0.000845 | 25587.25 |
| 43 | 10/12 | 83.3% | 7199.7 | $0.000858 | 26297.01 |
| 44 | 9/12 | 75.0% | 7114.0 | $0.000849 | 25427.53 |
| **Mean (3 seeds)** | **28/36** | **77.8%** | **7133.6** | **$0.000851** | **25537.14** |

## Failure Mode Breakdown (Non-Resolved Runs)

| Failure Mode | Count | Share of Runs |
|---|---:|---:|
| `context_miss` | 0 | 0.0% |
| `test_failure` | 8 | 22.2% |
| `syntax_error` | 0 | 0.0% |
| `budget_exceeded` | 0 | 0.0% |
| `guardrail_blocked` | 0 | 0.0% |
| `tool_misuse` | 0 | 0.0% |
| `provider_error` | 0 | 0.0% |

## Per-Task Consistency Across Seeds

| Task ID | Solved | Mean Tokens | p50 Latency (ms) | Primary Failure Mode |
|---|---:|---:|---:|---|
| `task_01_pagination` | 2/3 | 7738.0 | 25391.36 | `test_failure` |
| `task_02_token_bucket` | 3/3 | 6983.3 | 25386.81 | `none` |
| `task_03_lru_cache` | 3/3 | 7821.0 | 25254.24 | `none` |
| `task_04_hmac_webhook` | 3/3 | 7197.0 | 25190.11 | `none` |
| `task_05_async_semaphore` | 3/3 | 7245.7 | 25767.9 | `none` |
| `task_06_sql_filter` | 3/3 | 6554.7 | 26608.68 | `none` |
| `task_07_retry_policy` | 3/3 | 6804.0 | 25084.75 | `none` |
| `task_08_currency_ledger` | 0/3 | 6309.3 | 27255.12 | `test_failure` |
| `task_09_dag_topo` | 3/3 | 8167.3 | 25553.26 | `none` |
| `task_10_json_patch` | 2/3 | 7882.0 | 26731.99 | `test_failure` |
| `task_11_chunk_splitter` | 0/3 | 6172.0 | 25276.87 | `test_failure` |
| `task_12_circuit_breaker` | 3/3 | 6728.7 | 25463.7 | `none` |

## Honest Evaluation Notes

- Executed against live endpoint `https://generativelanguage.googleapis.com/v1beta/openai/` (`gemini-3.5-flash-lite`).
- Cost column reflects modeled token-tier estimates from `pricing.py` (actual Google AI Studio free-tier bill = `$0.00`).
