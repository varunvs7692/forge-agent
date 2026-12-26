# Ablation Benchmark Report (`forge-bench-v1`)

- **Report ID:** `ablate_14ffc7f69f`
- **Model / Solver:** `replay-solver-v1`
- **Generated:** `2026-12-11T10:56:26.263823+00:00`

> **Note:** Offline deterministic CI mechanics test (`replay-solver-v1`), not a live LLM evaluation. See [`results/real_llm.md`](results/real_llm.md) and [`results/live_multi_agent_ablation.md`](results/live_multi_agent_ablation.md) for live model evaluations.

| Architecture Arm | Pass@1 | Resolved | Mean Cost | Cost / Solved | p50 (ms) | p95 (ms) | Mean Tokens | Mean Steps | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Single-Agent (Grep) | 58.3% | 7/12 | $0.00055 | $0.00094 | 4645.1 | 4854.3 | 3054 | 4.5 | test_failure:5 |
| Multi-Agent (BM25 + Critic) | 100.0% | 12/12 | $0.00063 | $0.00063 | 9982.1 | 12254.0 | 3376 | 4.5 | none |
| Multi-Agent (Hybrid, No Critic) | 83.3% | 10/12 | $0.00053 | $0.00063 | 10072.5 | 11293.1 | 2774 | 4.0 | test_failure:2 |
| Multi-Agent Full (Hybrid + Critic) | 100.0% | 12/12 | $0.00063 | $0.00063 | 12151.2 | 15091.8 | 3376 | 4.5 | none |
