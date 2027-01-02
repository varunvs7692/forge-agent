# Contributing to Forge Agent

Thank you for contributing to Forge Agent!

## Local Setup

```bash
git clone https://github.com/varunvs7692/forge-agent.git
cd forge-agent
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Verification Checklist

Run these checks before opening a pull request (using `PYTHONDONTWRITEBYTECODE=1` and a temporary mypy cache directory to keep the working tree clean):

```bash
PYTHONDONTWRITEBYTECODE=1 ruff check --no-cache src tests
# Linux/macOS:
mypy --no-incremental --cache-dir=/tmp/mypy_forge src tests
# Windows PowerShell:
# mypy --no-incremental --cache-dir="$env:TEMP\mypy_forge" src tests
PYTHONDONTWRITEBYTECODE=1 pytest -m "not slow" -p no:cacheprovider -q
forge audit src --strict
```

## Good First Issues

Looking for a first contribution? These scoped starter tasks are ready to pick up using the [Good First Issue](.github/ISSUE_TEMPLATE/good_first_issue.yml) template:

1. **Additional Tree-sitter language grammars** — Add C/C++, C#, or Ruby parsers in `src/forge_agent/retrieval/treesitter_map.py`, `_TEXT_CODE_SUFFIXES` in `toolkit.py`, and `allowed_suffixes` in `hybrid_retriever.py` with unit tests.
2. **SARIF rule metadata enrichment** — Expand `_RULE_DESCRIPTIONS` and help URIs in `src/forge_agent/sandbox/sarif.py` with remediation guidance for each audit rule.
3. **MCP client config targets** — Add new IDE/editor targets (e.g., Windsurf, Zed, Cline) to `generate_mcp_client_config()` in `src/forge_agent/toolkit.py`.
4. **New sandbox security probes** — Add adversarial path/command/AST bypass scenarios to `src/forge_agent/evals/security_eval.py` (`SecBench`).

## Pull Request Guidelines

- Keep changes focused, typed (`mypy --strict`), and covered by tests.
- Do not add hardcoded credentials, fabricated benchmark results, or breaking CLI/API changes without discussion.
- For security vulnerabilities, **do not** open a public issue — follow [`SECURITY.md`](SECURITY.md).
- By submitting a pull request, you agree that your contribution will be licensed under the repository's [Apache License 2.0](LICENSE), with attribution preserved in git history.
