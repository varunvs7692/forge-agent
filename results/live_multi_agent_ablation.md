# Real LLM Evaluation (`forge-bench-v1`, 12 Tasks x 1 Seeds)

- **Provider / Endpoint:** `openai` (`gemini-3.5-flash-lite` @ `https://generativelanguage.googleapis.com/v1beta/openai/`) — *explicit --provider=openai*
- **Agent Mode:** `multi_agent` (`12` runs, `max_steps=8`, `temp=0.2`)
- **Offline Deterministic Reference (`replay-solver-v1`):** Labeled strictly as **CI mechanics test** (verifies orchestrator, HITL, and sandbox mechanics).

## Per-Seed Summary

| Seed | Resolved | Pass@1 | Mean Tokens | Mean Cost (USD) | p50 Latency (ms) |
|---:|---:|---:|---:|---:|---:|
| 42 | 12/12 | 100.0% | 11984.6 | $0.001472 | 33750.54 |
| **Mean (1 seeds)** | **12/12** | **100.0%** | **11984.6** | **$0.001472** | **33750.54** |

## Failure Mode Breakdown (Non-Resolved Runs)

| Failure Mode | Count | Share of Runs |
|---|---:|---:|
| `context_miss` | 0 | 0.0% |
| `test_failure` | 0 | 0.0% |
| `syntax_error` | 0 | 0.0% |
| `budget_exceeded` | 0 | 0.0% |
| `guardrail_blocked` | 0 | 0.0% |
| `tool_misuse` | 0 | 0.0% |
| `provider_error` | 0 | 0.0% |

## Per-Task Consistency Across Seeds

| Task ID | Solved | Mean Tokens | p50 Latency (ms) | Primary Failure Mode |
|---|---:|---:|---:|---|
| `task_01_pagination` | 1/1 | 13910.0 | 34863.7 | `none` |
| `task_02_token_bucket` | 1/1 | 8065.0 | 25033.35 | `none` |
| `task_03_lru_cache` | 1/1 | 15111.0 | 37829.07 | `none` |
| `task_04_hmac_webhook` | 1/1 | 14907.0 | 32637.38 | `none` |
| `task_05_async_semaphore` | 1/1 | 9001.0 | 29616.18 | `none` |
| `task_06_sql_filter` | 1/1 | 13501.0 | 36234.48 | `none` |
| `task_07_retry_policy` | 1/1 | 10348.0 | 32602.8 | `none` |
| `task_08_currency_ledger` | 1/1 | 12673.0 | 36457.23 | `none` |
| `task_09_dag_topo` | 1/1 | 12191.0 | 32009.77 | `none` |
| `task_10_json_patch` | 1/1 | 5052.0 | 21638.37 | `none` |
| `task_11_chunk_splitter` | 1/1 | 12938.0 | 36023.87 | `none` |
| `task_12_circuit_breaker` | 1/1 | 16118.0 | 35751.74 | `none` |

## Honest Evaluation Notes

- Executed against live endpoint `https://generativelanguage.googleapis.com/v1beta/openai/` (`gemini-3.5-flash-lite`).
- Cost column reflects modeled token-tier estimates from `pricing.py` (actual Google AI Studio free-tier bill = `$0.00`).
