## Summary
-

## Verification
- [ ] `ruff check --no-cache src tests`
- [ ] `mypy --no-incremental --cache-dir=/tmp/mypy_forge src tests` (or `$env:TEMP\mypy_forge` on Windows)
- [ ] `pytest -m "not slow" -p no:cacheprovider -q`
- [ ] `forge audit src --strict`

## Checklist
- [ ] Non-breaking or explicitly documented
- [ ] No secrets or hardcoded credentials
- [ ] Tests added/updated for behavioral changes
