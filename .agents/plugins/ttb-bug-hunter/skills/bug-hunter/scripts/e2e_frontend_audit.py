"""Automated Playwright E2E Frontend Audit for Talking to Bridges (/ui Voice Agent).

Inspects live DOM layout, console errors, uncaught JS page errors, failed network
requests, avatar 4-state transitions, and XSS markdown escaping on /ui, saving
JSON traces and screenshots under reports/bug_hunter/.

Supports both:
- Live HTTP server (`--url http://127.0.0.1:8000` or spawned uvicorn when sockets are allowed)
- In-process FastAPI ASGI bridge (`http://ttb.local`) automatically when local TCP sockets are sandbox-blocked.
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.request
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


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(base_url: str, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.4)
    return False


def _attach_asgi_bridge(context, host_origin: str = "http://ttb.local", tmp_dir: Path | None = None):
    """Route browser requests for host_origin directly through FastAPI TestClient."""
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    from app.main import app
    from app.api import routes
    from rag.retrieval import VectorRetriever
    from rag.vector_store import FAISSVectorStore

    patches = []
    if tmp_dir is not None:
        vdb_path = tmp_dir / "vdb"
        vstore = FAISSVectorStore(db_dir=vdb_path)
        retr = VectorRetriever(embedding_service=routes.embedding_service, vector_store=vstore)
        patches = [
            patch.object(routes.settings, "VECTOR_DB_PATH", str(vdb_path)),
            patch.object(routes, "vector_store", vstore),
            patch.object(routes, "retriever", retr),
            patch.object(routes, "DOCUMENTS_DIR", tmp_dir / "docs"),
            patch("app.api.routes.generate_speech", side_effect=RuntimeError("TTS bypassed in E2E")),
        ]
        for p in patches:
            p.start()

    client = TestClient(app)

    def handle_route(route):
        req = route.request
        url = req.url
        if not url.startswith(host_origin):
            route.continue_()
            return
        path = url[len(host_origin):] or "/"
        headers = {k: v for k, v in req.headers.items() if k.lower() not in ("host", "content-length")}
        body = req.post_data_buffer
        resp = client.request(req.method, path, headers=headers, content=body)
        resp_headers = {
            k: v
            for k, v in resp.headers.items()
            if k.lower() not in ("content-encoding", "transfer-encoding", "content-length")
        }
        route.fulfill(status=resp.status_code, headers=resp_headers, body=resp.content)

    context.route(f"{host_origin}/**", handle_route)
    return client, patches


def _audit_voice_ui(page, base_url: str, sample_csv: Path | None = None) -> Dict[str, Any]:
    console_errors: List[str] = []
    console_warnings: List[str] = []
    page_errors: List[str] = []
    failed_requests: List[Dict[str, Any]] = []
    http_errors: List[Dict[str, Any]] = []

    def on_console(msg):
        if msg.type == "error":
            console_errors.append(msg.text)
        elif msg.type == "warning":
            console_warnings.append(msg.text)

    page.on("console", on_console)
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "requestfailed",
        lambda req: failed_requests.append(
            {"url": req.url, "method": req.method, "failure": str(req.failure)}
        ),
    )
    page.on(
        "response",
        lambda res: http_errors.append({"url": res.url, "status": res.status})
        if res.status >= 400
        else None,
    )

    page.goto(f"{base_url}/ui", wait_until="domcontentloaded", timeout=20000)
    page.wait_for_timeout(800)

    layout = page.evaluate(
        """() => ({
            innerWidth: window.innerWidth,
            scrollWidth: document.documentElement.scrollWidth,
            innerHeight: window.innerHeight,
            scrollHeight: document.documentElement.scrollHeight,
            title: document.title
        })"""
    )

    checks = page.evaluate(
        """() => {
            const avatar = document.getElementById('avatar');
            const orb = document.getElementById('orb');
            const fileInput = document.getElementById('file-upload');
            const statusEl = document.getElementById('status');
            const chatLog = document.getElementById('chat-log');
            const xssSafe = typeof formatMarkdown === 'function'
                ? (() => {
                    const out = formatMarkdown('<img src=x onerror=alert(1)> **bold**');
                    return !out.includes('<img') && out.includes('&lt;img') && out.includes('<strong>bold</strong>');
                })()
                : false;

            const statesObserved = [];
            const initState = typeof window.avatarState === 'function' ? window.avatarState().state : null;
            statesObserved.push(initState);

            orb.className = 'orb listening';
            return new Promise(resolve => {
                setTimeout(() => {
                    statesObserved.push(window.avatarState().state);
                    orb.className = 'orb thinking';
                    setTimeout(() => {
                        statesObserved.push(window.avatarState().state);
                        orb.className = 'orb';
                        setTimeout(() => {
                            statesObserved.push(window.avatarState().state);
                            resolve({
                                has_avatar: Boolean(avatar),
                                avatar_visible: avatar ? avatar.getBoundingClientRect().width > 0 : false,
                                has_orb: Boolean(orb),
                                has_file_upload: Boolean(fileInput),
                                has_status_el: Boolean(statusEl),
                                has_chat_log: Boolean(chatLog),
                                has_avatarSpeak_hook: typeof window.avatarSpeak === 'function',
                                has_avatarState_hook: typeof window.avatarState === 'function',
                                markdown_escapes_html: xssSafe,
                                state_transitions: statesObserved,
                                state_transitions_valid:
                                    statesObserved[0] === 'idle' &&
                                    statesObserved[1] === 'listening' &&
                                    statesObserved[2] === 'thinking' &&
                                    statesObserved[3] === 'idle',
                            });
                        }, 50);
                    }, 50);
                }, 50);
            });
        }"""
    )

    # Exercise CSV upload + X/Y column population + /analyze_csv chart flow
    upload_flow_ok = False
    chart_flow_ok = False
    if sample_csv is not None and sample_csv.exists():
        csv_text = sample_csv.read_text(encoding="utf-8")
        page.evaluate(
            """([name, text]) => {
                const input = document.getElementById('file-upload');
                const dt = new DataTransfer();
                dt.items.add(new File([text], name, { type: 'text/csv' }));
                input.files = dt.files;
                input.dispatchEvent(new Event('change', { bubbles: true }));
            }""",
            [sample_csv.name, csv_text],
        )
        page.wait_for_function(
            "() => (document.getElementById('upload-status')?.innerText || '').includes('FAISS')",
            timeout=25000,
        )
        upload_flow_ok = page.evaluate(
            """() => {
                const xVal = document.getElementById('x-axis-select')?.value;
                const yVal = document.getElementById('y-axis-select')?.value;
                return xVal === 'Relative_Time_Sec' && yVal === 'Sensor_1';
            }"""
        )
        # Ensure Plotly is defined if external CDN was blocked in isolated environment
        page.evaluate(
            "() => { if (typeof window.Plotly === 'undefined') { window.Plotly = { newPlot: () => {} }; } }"
        )
        page.click('button[onclick="generateChart()"]')
        page.wait_for_function(
            "() => (document.getElementById('status')?.innerText || '').includes('Chart generated')",
            timeout=15000,
        )
        chart_flow_ok = page.evaluate(
            """() => {
                const logText = document.getElementById('chat-log')?.innerText || '';
                const hasPlotDiv = document.querySelector('[id^="plot-"]') !== null;
                return hasPlotDiv && logText.includes('Sensor_1') && logText.includes('System:');
            }"""
        )
    checks["upload_flow_ok"] = upload_flow_ok
    checks["chart_flow_ok"] = chart_flow_ok

    shot_path = REPORT_DIR / "e2e_ui.png"
    page.screenshot(path=str(shot_path), full_page=False)

    return {
        "route": "/ui",
        "title": layout.get("title"),
        "horizontal_overflow_px": max(0, layout["scrollWidth"] - layout["innerWidth"]),
        "layout": layout,
        "checks": checks,
        "console_errors": console_errors,
        "console_warnings_count": len(console_warnings),
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "http_errors": http_errors,
        "screenshot": str(shot_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Playwright E2E audit for Talking to Bridges original Voice UI (/ui).")
    parser.add_argument("--url", help="Existing running base URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--inprocess", action="store_true", help="Force FastAPI ASGI bridge without opening TCP sockets")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    server_proc = None
    base_url = args.url
    use_asgi_bridge = args.inprocess

    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        print(f"ERROR: Playwright is not installed: {exc}", file=sys.stderr)
        return 2

    try:
        if not base_url and not use_asgi_bridge:
            try:
                port = _find_free_port()
                candidate_url = f"http://127.0.0.1:{port}"
                server_proc = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                if _wait_for_health(candidate_url, timeout=18.0):
                    base_url = candidate_url
                else:
                    server_proc.terminate()
                    server_proc = None
                    use_asgi_bridge = True
            except Exception:
                use_asgi_bridge = True

        if use_asgi_bridge:
            base_url = "http://ttb.local"

        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            sample_csv = tmp_dir / "e2e_bridge.csv"
            sample_csv.write_text(
                "Relative_Time_Sec,Sensor_1,Sensor_2\n0.0,0.10,0.20\n0.1,0.18,0.25\n0.2,0.12,0.21\n",
                encoding="utf-8",
            )
            bridge_patches = []
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(viewport={"width": 1440, "height": 900})
                if use_asgi_bridge:
                    _, bridge_patches = _attach_asgi_bridge(context, base_url, tmp_dir=tmp_dir)

                try:
                    page_ui = context.new_page()
                    ui_report = _audit_voice_ui(page_ui, base_url, sample_csv=sample_csv)
                finally:
                    for pt in bridge_patches:
                        pt.stop()
                    browser.close()

        summary = {
            "mode": "asgi_bridge" if use_asgi_bridge else "live_http",
            "base_url": base_url,
            "routes": [ui_report],
        }
        out_json = REPORT_DIR / "e2e_frontend_audit.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved E2E frontend audit ({summary['mode']}) to {out_json}")

        critical_failures = 0
        for rep in summary["routes"]:
            print(
                f"[{rep['route']}] page_errors={len(rep['page_errors'])} "
                f"console_errors={len(rep['console_errors'])} "
                f"http_errors={len(rep['http_errors'])} "
                f"overflow={rep['horizontal_overflow_px']}px "
                f"checks={rep['checks']}"
            )
            if (
                rep["page_errors"]
                or any(e["status"] >= 500 for e in rep["http_errors"])
                or not rep["checks"].get("state_transitions_valid")
                or not rep["checks"].get("markdown_escapes_html")
                or not rep["checks"].get("upload_flow_ok")
                or not rep["checks"].get("chart_flow_ok")
            ):
                critical_failures += 1
        return 1 if critical_failures else 0
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
