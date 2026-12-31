## Summary
-

## Verification
- [ ] `ruff check --no-cache src tests`
- [ ] `mypy --no-incremental --cache-dir=NUL src tests`
- [ ] `pytest -m "not slow" -q`
- [ ] `forge audit src --strict`

## Checklist
- [ ] Non-breaking or explicitly documented
- [ ] No secrets or hardcoded credentials
- [ ] Tests added/updated for behavioral changes
