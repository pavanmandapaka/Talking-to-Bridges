# Talking to Bridges — Bug-Hunter Plugin Rules

- Never run `git commit` or `git push`.
- Never mutate files in `data/`.
- Follow the `bug-hunter` skill: triage failing tests/logs/diffs first, audit across all 5 lenses (concurrency, memory/resources, state sync, API/math edge cases, security), prove every bug with a failing test before fixing, and verify frontend UI via Playwright MCP or `e2e_frontend_audit.py`.
