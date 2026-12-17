"""Unified Bug-Hunter Triage, Static Security Scan & Runtime Audit Runner.

Collects:
1. Git working tree status & diff summary (read-only; never commits/pushes).
2. Automated pytest test suite results and failure tracebacks.
3. Static analysis (flake8 critical checks, mypy type checks).
4. Python AST silent-bug & security scanner across backend modules.
5. FastAPI TestClient runtime edge-case probes (without touching data/).

Writes reports/bug_hunter/latest_audit.json and reports/bug_hunter/latest_audit.md.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

def _find_repo_root(start: Path) -> Path:
    for parent in start.parents:
        if (parent / "app").is_dir() and (parent / "tests").is_dir():
            return parent
    return start.parents[6]


REPO_ROOT = _find_repo_root(Path(__file__).resolve())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REPORT_DIR = REPO_ROOT / "reports" / "bug_hunter"
SCAN_DIRS = ["app", "analysis", "llm", "rag", "speech", "ui"]


def _run_cmd(cmd: List[str], timeout: int = 120) -> Dict[str, Any]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        return {
            "cmd": " ".join(cmd),
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {"cmd": " ".join(cmd), "returncode": -1, "stdout": "", "stderr": str(exc)}


def _scan_ast_security() -> List[Dict[str, Any]]:
    """Scan Python modules for common silent bugs and security smells."""
    findings: List[Dict[str, Any]] = []
    for rel_dir in SCAN_DIRS:
        base = REPO_ROOT / rel_dir
        if not base.exists():
            continue
        for py_file in sorted(base.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel_path = str(py_file.relative_to(REPO_ROOT)).replace("\\", "/")
            try:
                source = py_file.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=rel_path)
            except SyntaxError as exc:
                findings.append(
                    {"severity": "P0", "rule": "SYNTAX_ERROR", "file": rel_path, "line": exc.lineno or 0, "detail": str(exc)}
                )
                continue

            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler) and node.type is None:
                    findings.append(
                        {"severity": "P2", "rule": "BARE_EXCEPT", "file": rel_path, "line": node.lineno, "detail": "Bare 'except:' swallows KeyboardInterrupt/SystemExit."}
                    )
                if isinstance(node, ast.Call):
                    fn_name = ""
                    if isinstance(node.func, ast.Name):
                        fn_name = node.func.id
                    elif isinstance(node.func, ast.Attribute):
                        fn_name = node.func.attr

                    if fn_name in ("eval", "exec"):
                        findings.append(
                            {"severity": "P0", "rule": "DYNAMIC_CODE_EXEC", "file": rel_path, "line": node.lineno, "detail": f"Call to '{fn_name}()' flagged for code injection review."}
                        )
                    if fn_name in ("run", "Popen", "call") and any(
                        kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                        for kw in node.keywords
                    ):
                        findings.append(
                            {"severity": "P0", "rule": "SUBPROCESS_SHELL_TRUE", "file": rel_path, "line": node.lineno, "detail": "subprocess invoked with shell=True."}
                        )
                    if fn_name == "load" and isinstance(node.func, ast.Attribute):
                        owner = getattr(node.func.value, "id", "")
                        if owner == "pickle":
                            findings.append(
                                {"severity": "P1", "rule": "UNSAFE_PICKLE_LOAD", "file": rel_path, "line": node.lineno, "detail": "pickle.load() on untrusted input can execute arbitrary code."}
                            )
    return findings


def _probe_runtime_api() -> List[Dict[str, Any]]:
    """Run safe in-process FastAPI TestClient edge-case checks without mutating data/."""
    results: List[Dict[str, Any]] = []
    try:
        from fastapi.testclient import TestClient
        from app.main import app

        client = TestClient(app)
        probes = [
            ("GET /health", lambda: client.get("/health"), 200),
            ("GET /ui", lambda: client.get("/ui"), 200),
            ("GET /api/tools", lambda: client.get("/api/tools"), 200),
            ("POST /upload unsupported ext", lambda: client.post("/upload", files={"file": ("evil.exe", b"MZ", "application/octet-stream")}), 400),
            ("POST /chat empty payload", lambda: client.post("/chat", json={"message": ""}), (400, 422)),
            ("POST /speak empty payload", lambda: client.post("/speak", json={"message": "   "}), (400, 422)),
        ]
        for label, call_fn, expected in probes:
            resp = call_fn()
            ok = resp.status_code in expected if isinstance(expected, tuple) else resp.status_code == expected
            results.append({"probe": label, "status": resp.status_code, "expected": expected, "ok": ok})
    except Exception as exc:
        results.append({"probe": "TestClient init", "status": -1, "expected": 200, "ok": False, "error": str(exc)})
    return results


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()

    git_status = _run_cmd(["git", "status", "--short"])
    git_diff = _run_cmd(["git", "diff", "--stat"])
    pytest_res = _run_cmd([sys.executable, "-m", "pytest", "tests", "-q", "--tb=short"], timeout=180)
    flake8_res = _run_cmd([sys.executable, "-m", "flake8", *SCAN_DIRS, "--select=E9,F63,F7,F82", "--show-source"])
    mypy_res = _run_cmd([sys.executable, "-m", "mypy", "app", "analysis", "--ignore-missing-imports", "--follow-imports=skip", "--no-error-summary"])
    ast_findings = _scan_ast_security()
    runtime_probes = _probe_runtime_api()

    report: Dict[str, Any] = {
        "timestamp_utc": ts,
        "git_status": git_status,
        "git_diff_stat": git_diff,
        "pytest": pytest_res,
        "flake8_critical": flake8_res,
        "mypy": mypy_res,
        "ast_security_findings": ast_findings,
        "runtime_probes": runtime_probes,
    }

    json_path = REPORT_DIR / "latest_audit.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Talking to Bridges — Bug-Hunter Audit Report",
        f"- **Generated (UTC):** {ts}",
        f"- **Pytest Exit Code:** {pytest_res['returncode']}",
        f"- **Flake8 Critical (E9,F63,F7,F82) Exit Code:** {flake8_res['returncode']}",
        f"- **Mypy Exit Code:** {mypy_res['returncode']}",
        f"- **AST Security/Reliability Findings:** {len(ast_findings)}",
        "",
        "## 1. Runtime API Probes",
    ]
    for p in runtime_probes:
        badge = "PASS" if p["ok"] else "FAIL"
        md_lines.append(f"- [{badge}] `{p['probe']}` -> HTTP `{p['status']}` (expected `{p['expected']}`)")

    md_lines.extend(["", "## 2. AST Static Security & Silent-Bug Scan"])
    if not ast_findings:
        md_lines.append("- No critical AST findings.")
    else:
        for f in ast_findings:
            md_lines.append(f"- **[{f['severity']}] {f['rule']}** `{f['file']}:{f['line']}` — {f['detail']}")

    md_lines.extend(
        [
            "",
            "## 3. Pytest Summary",
            "```text",
            (pytest_res["stdout"] or pytest_res["stderr"])[-4000:],
            "```",
            "",
            "## 4. Flake8 Critical Issues",
            "```text",
            (flake8_res["stdout"] or flake8_res["stderr"] or "Clean")[-2000:],
            "```",
            "",
            "## 5. Mypy Output",
            "```text",
            (mypy_res["stdout"] or mypy_res["stderr"] or "Clean")[-2000:],
            "```",
        ]
    )

    md_path = REPORT_DIR / "latest_audit.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {md_path} and {json_path}")
    print(f"Pytest={pytest_res['returncode']} Flake8={flake8_res['returncode']} Mypy={mypy_res['returncode']} AST_Findings={len(ast_findings)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
