# Real LLM Evaluation (`forge-bench-v1`, 12 Tasks x 3 Seeds)

- **Provider Executed:** `local_hf` (`HuggingFaceTB/SmolLM2-135M-Instruct`) — *explicit --provider=local_hf*
- **Runs Executed:** `36` (`12` tasks x `3` seeds, `max_steps=3`, `temp=0.35`)
- **Offline Deterministic Reference (`replay-solver-v1`):** Labeled strictly as **CI mechanics test** (verifies orchestrator, HITL, and sandbox mechanics).

## Per-Seed Summary

| Seed | Resolved | Pass@1 | Mean Tokens | Mean Cost (USD) | p50 Latency (ms) |
|---:|---:|---:|---:|---:|---:|
| 42 | 0/12 | 0.0% | 258.1 | $0.000079 | 7023.19 |
| 43 | 0/12 | 0.0% | 238.4 | $0.000067 | 6942.6 |
| 44 | 0/12 | 0.0% | 244.5 | $0.000071 | 6952.76 |
| **Mean (3 seeds)** | **0/36** | **0.0%** | **247.0** | **$0.000072** | **6978.59** |

## Failure Mode Breakdown (Non-Resolved Runs)

| Failure Mode | Count | Share of Runs |
|---|---:|---:|
| `context_miss` | 0 | 0.0% |
| `test_failure` | 36 | 100.0% |
| `syntax_error` | 0 | 0.0% |
| `budget_exceeded` | 0 | 0.0% |
| `guardrail_blocked` | 0 | 0.0% |
| `tool_misuse` | 0 | 0.0% |
| `provider_error` | 0 | 0.0% |

## Honest Evaluation Notes

- `OPENAI_API_KEY` set: `False` | `ANTHROPIC_API_KEY` set: `False`.
- To benchmark frontier models (`GPT-4o-mini` / `Claude Haiku`), set `FORGE_PROVIDER=anthropic` (or `openai`) with an API key and re-run.
