# Talking to Bridges — Workspace Agent Rules (`AGENTS.md`)

## Hard Repository Constraints
1. **NO GIT COMMITS OR PUSHES:** Operate strictly on the local working tree unless the user explicitly asks to commit or push.
2. **PROTECT `data/`:** Never modify, overwrite, or delete original sensor recordings or baseline artifacts under `data/`. Always mount `data/` read-only in sandboxes and use temporary fixtures/directories (`tests/fixtures/` or `tempfile`) for tests.
3. **PRESERVE PHYSICS & INTERFACES:** Keep `NOMINAL_FS_HZ = 300.0` spectral calibration (`analysis/features.py`) and existing FastAPI response contracts intact.

## Bug-Hunting Workflow (Mandatory When Fixing Bugs)
Activate the `bug-hunter` skill (`.agents/plugins/ttb-bug-hunter/skills/bug-hunter/SKILL.md`) or `.github/agents/bug-hunter.agent.md` whenever investigating bugs, regressions, runtime crashes, or security issues:

1. **Triage First:** Check `pytest` failures, `reports/bug_hunter/latest_audit.md`, runtime logs, and `git status` / `git diff` first. Prioritize crashes, data corruption, broken audio/API flows, and security flaws over minor formatting.
2. **Multi-Angle Audit:** Evaluate changes across 5 lenses: concurrency/race conditions, memory/resource leaks, frontend-backend state sync, unhandled API/file edge cases, and security/input validation.
3. **Proof-of-Bug First:** Write and execute a failing reproduction test (e.g., `pytest` test case or reproduction script) that demonstrates the bug **before** implementing the fix, then re-run to confirm it passes.
4. **Verify Frontend & Runtime:** Use Playwright (`e2e_frontend_audit.py` or Playwright/Chrome DevTools MCP) for UI changes on the original voice agent (`/ui`) and FastAPI `TestClient` / `curl` for backend endpoints.
