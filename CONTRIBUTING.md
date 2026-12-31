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

Run these checks before opening a pull request:

```bash
ruff check --no-cache src tests
mypy --no-incremental --cache-dir=NUL src tests
pytest -m "not slow" -q
forge audit src --strict
```

## Pull Request Guidelines

- Keep changes focused, typed (`mypy --strict`), and covered by tests.
- Do not add hardcoded credentials, fabricated benchmark results, or breaking CLI/API changes without discussion.
- For security vulnerabilities, **do not** open a public issue — follow [`SECURITY.md`](SECURITY.md).
- By submitting a pull request, you agree that your contribution will be licensed under the repository's [Apache License 2.0](LICENSE), with attribution preserved in git history.
