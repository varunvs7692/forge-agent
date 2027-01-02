# Changelog

All notable changes to **Forge Agent** are documented in this file based on tagged releases and git history.

## [Unreleased]

### Added
- Go (`.go`), Rust (`.rs`), and Java (`.java`) Tree-sitter grammars in `retrieval/treesitter_map.py`, `HybridCodeRetriever`, and `audit_workspace` (`_TEXT_CODE_SUFFIXES`), with unit tests in `tests/test_treesitter_polyglot.py`.
- Non-empty SARIF v2.1.0 fixture (`tests/fixtures/sarif_sample/insecure.py`, `tests/fixtures/sample_audit.sarif`), GitHub Code Scanning `upload-sarif` contract tests, and a CI `dogfood-action` non-empty SARIF assertion step.
- `.github/ISSUE_TEMPLATE/good_first_issue.yml`, `.github/CODEOWNERS`, and a curated Good First Issues list in `CONTRIBUTING.md`.

### Changed
- Modularized `cli.py` (extracted `cli_evals.py`), `providers/replay_provider.py` (extracted `replay_rules.py`), and `research/verifier.py` (extracted `verifier_features.py`), keeping all modules `<= 350` lines with full symbol re-exports.
- Updated `CONTRIBUTING.md` and `.github/pull_request_template.md` with cross-platform cache-free `mypy` instructions.

## [0.5.0] - 2027-01-02

### Changed
- Migrated `forge_agent.mcp_server` from `mcp.server.fastmcp.FastMCP` (`mcp<2`) to `mcp.server.MCPServer` (`mcp>=2.0.0,<3.0.0`) with `CallToolResult` test extraction compatibility.
- Added single-pass `--sarif-output <path>` option to `forge audit` and updated `action.yml` to invoke `forge audit` once when both JSON summary and SARIF output are requested.
- Split `src/forge_agent/api/app.py` into `api/schemas.py`, `api/state.py`, and `api/app.py` (with full symbol re-exports) and extracted research CLI subcommands into `cli_research.py`.

### Fixed
- Ordered `best_of_n` candidate selection by `(results[i].resolved, results[i].score)` when `verifier is None` so passing patches with `>2000` changed lines always outrank failing patches.

## [0.4.2] - 2027-01-01

### Changed
- Upgraded license from MIT to **Apache License, Version 2.0** (added `NOTICE`, `CITATION.cff`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and issue/PR templates). Prior releases (`<= v0.4.1`) remain MIT-licensed.
- Aligned BibTeX year (`2026--2027`) and release metadata with `LICENSE` and `NOTICE`.
- Added subtle upstream attribution link footer to `action.yml` summaries and README BibTeX / badge snippets.

### Security
- Fixed CodeQL `py/incomplete-url-substring-sanitization` in `scripts/eval_real_llm.py` using strict `urlparse().hostname` matching.
- Fixed CodeQL `py/path-injection` in `src/forge_agent/api/app.py` (`_resolve_confined_dir`) using canonical `os.path.realpath` + prefix boundary checks.
- Added `.github/dependabot.yml` and `.github/workflows/codeql.yml` (Python; `0` open alerts).

## [0.4.1] - 2026-12-30

### Fixed
- Hardened `best_of_n` verifier scoring, SARIF URI/line normalization, and CLI `--output` error handling (`556354d`).

## [0.4.0] - 2026-12-30

### Added
- Pure SARIF v2.1.0 audit formatter (`forge_agent.sandbox.sarif`), CLI `--format [table|json|sarif]` and `--output <path>`.
- Optional `sarif-output` input/output on `action.yml` (dogfooded in CI).
- Optional `verifier: LearnedPatchVerifier | None = None` tie-breaking and span metadata in `run_best_of_n_swarm`.
- `SECURITY.md` vulnerability reporting policy and gated OIDC PyPI workflow (`.github/workflows/release.yml`).

## [0.3.0] - 2026-12-12

### Added
- Standalone `forge` CLI (`locate`, `audit`, `mcp-config`), 7-tool MCP server, and `os.walk` pruning.
