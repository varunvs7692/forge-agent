# Changelog

All notable changes to **Forge Agent** are documented in this file based on tagged releases and git history.

## [Unreleased]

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
