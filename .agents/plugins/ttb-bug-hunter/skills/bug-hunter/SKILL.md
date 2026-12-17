---
name: bug-hunter
description: >-
  Systematic bug-hunting workflow for Talking to Bridges. Use when asked to hunt bugs,
  audit code, triage failing tests or logs, verify frontend DOM/console/network behavior
  with Playwright, run static/security analysis, or write proof-of-bug reproduction tests
  before fixing issues.
---

# Bug-Hunter Skill (`Talking to Bridges`)

## 1. Triage Criteria (Start Here)
Run the automated triage & static/runtime audit script first:

```bash
python .agents/plugins/ttb-bug-hunter/skills/bug-hunter/scripts/run_bug_audit.py
```

Review [reports/bug_hunter/latest_audit.md](../../../../reports/bug_hunter/latest_audit.md) and prioritize findings:
1. **P0 — Crashes & Security:** Unhandled FastAPI 500s, path traversal in file uploads, unsafe HTML/XSS injection, `eval`/`exec`/`shell=True`, leaked credentials, `data/` mutation risks.
2. **P1 — Core Pipeline Breakage:** Broken `/upload`, `/api/chat`, `/analyze_csv`, `/transcribe`, `/speak`, audio/TTS playback blocks, NaN/ZeroDivision in `analysis/features.py` or ML inference.
3. **P2 — Concurrency, State & Resource Leaks:** Race conditions in `GideonSpeechQueue` / `MediaRecorder` / `vector_store`, leaked `MediaStream` tracks or temp files, stuck UI states (`listening`/`thinking`/`speaking`).
4. **P3 — Minor Styling & Linter Hygiene.**

## 2. Multi-Angle Code Auditing
Inspect target code across **five explicit lenses**:
- **Concurrency / Race Conditions:** Sync blocking inside `async def` FastAPI routes; concurrent FAISS reads/writes; overlapping browser fetch & audio playback callbacks.
- **Memory & Resource Leaks:** Unclosed file streams, growing buffers, unreleased `AudioContext` / `MediaStream` tracks.
- **State Management:** Frontend state (`activeDocId`, voice state machine, chart dropdowns) vs backend state; fallback behavior when Groq/TTS/mic fails.
- **API & Signal Edge Cases:** Corrupt/empty CSV/XLSX/PDF files, missing sensor columns, zero-std division in Z-score, invalid axis names.
- **Security & Silent Bugs:** Path traversal (`Path(upload.filename).name`), `innerHTML` sinks, bare `except:`, wildcard CORS + credentials.

## 3. Proof-of-Bug Requirement
Before changing production code:
1. Write a failing `pytest` test or minimal reproduction script demonstrating the bug.
2. Run `pytest <repro_test>` and confirm it fails for the exact bug reason.
3. Apply the fix.
4. Re-run `pytest` and confirm green pass.

## 4. Frontend Eyes (Browser MCP + Playwright E2E)
Run the automated Playwright DOM/console/network verification against the original voice agent (`/ui`):

```bash
python .agents/plugins/ttb-bug-hunter/skills/bug-hunter/scripts/e2e_frontend_audit.py
```

Also use the `playwright` MCP tools (configured in `mcp_config.json`) or the installed `chrome-devtools-plugin` for interactive DOM/network debugging.

## 5. Docker Sandbox & Inner Systems
To execute tests and `curl` probes inside an isolated container with `data/` mounted read-only:

```bash
docker compose -f docker-compose.bug-hunter.yml run --rm bug-hunter
```
