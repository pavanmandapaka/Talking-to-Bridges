"""Proof-of-bug regression tests for live website (/ui) & backend runtime failures."""
from __future__ import annotations

import asyncio
import io
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from analysis.dispatcher import ToolDispatcher
from app.api import routes
from app.main import app
from app.services.llm_service import GroqLLMService, GroqServiceError
from rag.retrieval import VectorRetriever
from rag.vector_store import FAISSVectorStore


@pytest.fixture
def isolated_env(tmp_path):
    """Run API routes against an isolated FAISS store & documents dir."""
    vdb_path = tmp_path / "vdb"
    vstore = FAISSVectorStore(db_dir=vdb_path)
    retr = VectorRetriever(embedding_service=routes.embedding_service, vector_store=vstore)
    routes._uploaded_documents.clear()
    with (
        patch.object(routes.settings, "VECTOR_DB_PATH", str(vdb_path)),
        patch.object(routes, "vector_store", vstore),
        patch.object(routes, "retriever", retr),
        patch.object(routes, "DOCUMENTS_DIR", tmp_path / "docs"),
    ):
        yield TestClient(app)
    routes._uploaded_documents.clear()


def test_llm_service_uses_reasoning_budget_and_parses_token_errors():
    """Reasoning models must not starve content on max_tokens=1024 and must surface clear token errors."""
    captured_payloads = []

    class FakeResp:
        def __init__(self, status_code, data):
            self.status_code = status_code
            self._data = data
            self.text = str(data)
            self.headers = {}

        def json(self):
            return self._data

    async def fake_post(url, headers=None, json=None):
        captured_payloads.append(json)
        return FakeResp(
            200,
            {"choices": [{"message": {"content": "Summary ready."}}]},
        )

    async def fake_post_413(url, headers=None, json=None):
        return FakeResp(
            413,
            {
                "error": {
                    "message": "Request too large for model `openai/gpt-oss-20b`: Limit 8000, Requested 10500.",
                    "type": "tokens",
                }
            },
        )

    async def _run():
        service = GroqLLMService(api_key="test-key", model="openai/gpt-oss-20b")
        with patch("httpx.AsyncClient.post", side_effect=fake_post):
            out = await service.generate([{"role": "user", "content": "Hi"}])

        assert out == "Summary ready."
        assert captured_payloads[0]["max_tokens"] >= 2048
        assert captured_payloads[0].get("reasoning_effort") == "low"

        with patch("httpx.AsyncClient.post", side_effect=fake_post_413):
            with pytest.raises(GroqServiceError) as exc_info:
                await service.generate([{"role": "user", "content": "Hi"}])
        assert "Request too large for model" in str(exc_info.value)

    asyncio.run(_run())


def test_summary_lexical_and_chat_context_budget_are_capped(isolated_env):
    """Summary queries must not dump dozens of full chunks or exceed TPM-safe context budgets."""
    routes._uploaded_documents["doc-big"] = [
        routes.ChunkResponse(
            text=(f"Bridge uploaded Sensor_1 data reading row {i}: " + ("0.1234 " * 120)),
            source_file="big_bridge.csv",
            page_number=i + 1,
            chunk_id=f"doc-big_c{i}",
        )
        for i in range(40)
    ]

    summary_results = routes._lexical_document_results("summarize the uploaded bridge data", limit=3)
    assert 0 < len(summary_results) <= 4

    captured_messages = []

    async def fake_generate(messages):
        captured_messages.extend(messages)
        return "Concise bridge summary."

    with (
        patch.object(routes.retriever, "retrieve", side_effect=RuntimeError("skip faiss")),
        patch.object(routes.llm_service, "generate", side_effect=fake_generate),
    ):
        resp = isolated_env.post(
            "/api/chat",
            json={"message": "summarize the uploaded bridge data", "chat_history": []},
        )

    assert resp.status_code == 200
    total_chars = sum(len(m["content"]) for m in captured_messages)
    assert total_chars <= 7000


def test_dispatcher_extracts_spaced_sensor_column_instead_of_time():
    """Queries like 'sensor 1' or 'sensor 2' must bind Sensor_1/Sensor_2, not Relative_Time_Sec."""
    df = pd.DataFrame(
        {
            "Relative_Time_Sec": [0.0, 0.1, 0.2, 0.3, 0.4],
            "Sensor_1": [0.1, 0.2, 0.15, 0.9, 0.1],
            "Sensor_2": [0.3, 0.35, 0.4, 0.32, 0.31],
        }
    )
    disp = ToolDispatcher()

    anom = disp.detect_and_dispatch("what are the anomalies in sensor 1", df)
    assert anom is not None and anom.status == "success"
    assert anom.data["metric"] == "Sensor_1"

    stats = disp.detect_and_dispatch("what is the summary statistics of sensor 2", df)
    assert stats is not None and stats.status == "success"
    assert stats.data["metric"] == "Sensor_2"


def test_chat_uses_requested_or_latest_uploaded_document(isolated_env):
    """/api/chat must target request.document_id or the most recently uploaded dataset, not index 0."""
    doc_a = b"Some bridge maintenance note PDF/text content."
    r1 = isolated_env.post("/upload", files={"file": ("notes.txt", io.BytesIO(doc_a), "text/plain")})
    assert r1.status_code == 200

    csv_b = b"Relative_Time_Sec,Sensor_1,Sensor_2\n0.0,0.5,1.2\n0.1,0.6,1.3\n0.2,0.55,1.25\n"
    r2 = isolated_env.post("/upload", files={"file": ("bridge_b.csv", io.BytesIO(csv_b), "text/csv")})
    assert r2.status_code == 200
    doc_b_id = r2.json()["document_id"]

    with patch.object(routes.llm_service, "generate", new=AsyncMock(return_value="Mean of Sensor_1 is 0.55.")):
        resp = isolated_env.post(
            "/api/chat",
            json={
                "message": "what is the summary statistics of sensor 1",
                "document_id": doc_b_id,
                "chat_history": [],
            },
        )
    assert resp.status_code == 200

    # Even without explicit document_id, latest uploaded CSV should be preferred over earlier txt
    captured = []

    async def capture(messages):
        captured.extend(messages)
        return "Latest CSV used."

    with patch.object(routes.llm_service, "generate", side_effect=capture):
        resp2 = isolated_env.post(
            "/api/chat",
            json={"message": "what is the summary statistics of sensor 2", "chat_history": []},
        )
    assert resp2.status_code == 200
    joined = "\n".join(m["content"] for m in captured)
    assert "Sensor_2" in joined
    assert "Mean: 1.25" in joined


def test_analyze_csv_survives_tts_failure_and_avoids_nan_speech(isolated_env):
    """/analyze_csv must return chart + explanation even if TTS raises, and avoid 'nan' speech."""
    csv_ok = b"Relative_Time_Sec,Sensor_1\n0.0,0.1\n0.1,0.2\n"
    with patch("app.api.routes.generate_speech", side_effect=RuntimeError("TTS unavailable")):
        resp = isolated_env.post(
            "/analyze_csv",
            files={"file": ("test.csv", io.BytesIO(csv_ok), "text/csv")},
            data={"time_col": "Relative_Time_Sec", "val_col": "Sensor_1"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["fig_json"] != "{}"
    assert body["audio_base64"] == ""

    spoken_calls = []

    def capture_tts(txt):
        spoken_calls.append(txt)
        return ("", "")

    csv_non_numeric = b"Relative_Time_Sec,Sensor_1\n0.0,ok\n0.1,bad\n"
    with patch("app.api.routes.generate_speech", side_effect=capture_tts):
        resp2 = isolated_env.post(
            "/analyze_csv",
            files={"file": ("bad.csv", io.BytesIO(csv_non_numeric), "text/csv")},
            data={"time_col": "Relative_Time_Sec", "val_col": "Sensor_1"},
        )
    assert resp2.status_code == 200
    assert spoken_calls and "nan" not in spoken_calls[0].lower()


def test_voice_ui_clean_chat_payload_error_handling_and_cleanup():
    """voice_ui.html must not pollute queries with activeDocContext, must handle backend errors & audio fallbacks."""
    html_path = Path(__file__).resolve().parent.parent / "frontend" / "voice_ui.html"
    html = html_path.read_text(encoding="utf-8")

    # 1. Must NOT append activeDocContext (which injects "document" / columns into query)
    assert "text + (activeDocContext" not in html
    assert "document_id: activeDocId" in html

    # 2. Backend HTTPException uses {"error": {"message": ...}} - generateChart must read it
    assert "data.error?.message || data.detail" in html

    # 3. Chart audio path must fall back to browser speechSynthesis and revoke blob URLs
    assert "URL.revokeObjectURL" in html
    assert html.count("window.avatarSpeakText") >= 3  # definition + processAudio + generateChart

    # 4. stopSystem must clean up silenceTimer and audioContext, and play() must catch rejections
    assert "clearTimeout(silenceTimer)" in html
    assert "micAudioContext" in html

    # 5. Text must reveal synchronized with sentence-pipelined speech instead of dumping before /speak
    assert "speakAndPrintSynced" in html
    assert "splitIntoSentences" in html
    assert html.count("avatarSpeak(currentAudio)") == 2
    assert html.index("fetchSentenceSpeech(sentences[0])") < html.index("className = 'ai-msg'")


def test_tts_defaults_to_local_piper_when_unset(monkeypatch):
    """When TTS_ENGINE is not explicitly set, default must be local 'piper' (not 403-failing 'edge')."""
    import importlib
    from app.services import tts_service

    monkeypatch.delenv("TTS_ENGINE", raising=False)
    importlib.reload(tts_service)
    assert tts_service.DEFAULT_TTS_ENGINE == "piper"


def test_concise_default_vs_elaboration_prompts_and_no_100pct():
    """Answers must default to concise 1-2 sentences unless elaboration is requested, and avoid '100 percent'."""
    import importlib
    dispatcher_mod = importlib.import_module("analysis.dispatcher")
    from rag.prompts import SYSTEM_PROMPT

    assert "1 to 2" in SYSTEM_PROMPT
    assert "elaborate" in SYSTEM_PROMPT.lower()
    assert "1 to 2" in dispatcher_mod._ANSWER_GUIDE
    assert "elaborate" in dispatcher_mod._ANSWER_GUIDE.lower()

    summary = dispatcher_mod._model_result_summary(
        {
            "status": "ok",
            "model_available": True,
            "condition": "Damaged",
            "condition_confidence": 0.9998,
            "severity_mm": 1,
            "severity_confidence": 0.50,
            "severity_label": "low (1 mm crack)",
            "top_parameters": [],
            "baseline_comparison": {"overall_flag": "moderate", "summary": "Mode 2 shifted."},
        }
    )
    assert "100 percent" not in summary
    assert "99 percent" in summary


def test_stt_service_uses_english_domain_prompt_and_preserves_ext(isolated_env, tmp_path, monkeypatch):
    """STT must use Groq Whisper with language='en' + SHM prompt, filter silence hallucinations, and keep .webm."""
    from app.services import stt_service

    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    wav_file = tmp_path / "clip.webm"
    wav_file.write_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 500)

    captured_calls = []

    class FakeHttpResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    def fake_post(url, headers=None, data=None, files=None, timeout=None):
        captured_calls.append({"url": url, "data": data, "files": files})
        return FakeHttpResp(
            200,
            {
                "text": "What is the current condition of the bridge?",
                "segments": [{"no_speech_prob": 0.05}],
            },
        )

    with patch("httpx.post", side_effect=fake_post):
        out = stt_service.transcribe(str(wav_file))

    assert out == "What is the current condition of the bridge?"
    assert captured_calls[0]["data"]["language"] == "en"
    assert "whisper-large-v3-turbo" in captured_calls[0]["data"]["model"]
    assert "prompt" in captured_calls[0]["data"]

    # High no_speech_prob hallucination ("Thank you.") must be suppressed as silence
    def fake_silence(url, headers=None, data=None, files=None, timeout=None):
        return FakeHttpResp(200, {"text": "Thank you.", "segments": [{"no_speech_prob": 0.92}]})

    with patch("httpx.post", side_effect=fake_silence):
        assert stt_service.transcribe(str(wav_file)) == ""

    # /transcribe route must preserve .webm extension passed to run_stt
    seen_paths = []

    def fake_run_stt(path):
        seen_paths.append(path)
        return "elaborate on that"

    with patch("app.api.routes.run_stt", side_effect=fake_run_stt):
        resp = isolated_env.post("/transcribe", files={"audio": ("mic.webm", io.BytesIO(b"webmbytes"), "audio/webm")})
    assert resp.status_code == 200
    assert seen_paths and seen_paths[0].endswith(".webm")


def test_voice_ui_passes_chat_history_mime_and_text_input():
    """voice_ui.html must track chatHistory for elaboration, use real recorder mimeType, and provide typed input."""
    html_path = Path(__file__).resolve().parent.parent / "frontend" / "voice_ui.html"
    html = html_path.read_text(encoding="utf-8")

    assert "chatHistory" in html
    assert "chat_history:" in html
    assert "mediaRecorder?.mimeType" in html or "mediaRecorder.mimeType" in html
    assert 'id="text-query-input"' in html


def test_reload_clears_uploaded_documents_and_embeddings_and_serves_root(isolated_env, tmp_path):
    """Reloading /ui or calling /api/session/reset must wipe prior uploaded docs/embeddings without touching original files."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    preserved = docs_dir / "original_data_keep.csv"
    preserved.write_text("Relative_Time_Sec,Sensor_1\n0,1.0\n", encoding="utf-8")

    csv_up = b"Relative_Time_Sec,Sensor_1\n0.0,0.5\n0.1,0.6\n"
    up = isolated_env.post("/upload", files={"file": ("session_test.csv", io.BytesIO(csv_up), "text/csv")})
    assert up.status_code == 200
    assert len(routes._uploaded_documents) == 1
    assert routes.vector_store.total_vectors > 0

    # Simulating browser reload of /ui must clear session docs, FAISS vectors, and session-uploaded files
    reload_resp = isolated_env.get("/ui")
    assert reload_resp.status_code == 200
    assert len(routes._uploaded_documents) == 0
    assert routes.vector_store.total_vectors == 0
    assert routes.vector_store.metadata == []
    assert preserved.exists()
    assert not any("session_test.csv" in p.name for p in docs_dir.iterdir())

    # Explicit reset endpoint + root redirect + favicon
    reset_resp = isolated_env.post("/api/session/reset")
    assert reset_resp.status_code == 200
    root_resp = isolated_env.get("/", follow_redirects=False)
    assert root_resp.status_code in (302, 307)
    assert "/ui" in root_resp.headers.get("location", "")
    fav_resp = isolated_env.get("/favicon.ico")
    assert fav_resp.status_code == 204


def test_voice_ui_converts_scattergl_to_svg_scatter_and_handles_reload_aborts():
    """voice_ui.html must convert scattergl -> scatter so plots never blank out on stop/scroll, and ignore reload aborts."""
    html_path = Path(__file__).resolve().parent.parent / "frontend" / "voice_ui.html"
    html = html_path.read_text(encoding="utf-8")

    assert "scattergl" in html
    assert "renderPlotlyChart" in html
    assert "AbortError" in html or "isPageUnloading" in html


def test_plot_frequency_bars_is_proper_line_graph_and_unclipped():
    """Frequency comparison must render a proper scatter line + healthy safe-band curve graph (not bars)."""
    from analysis.charts import plot_frequency_bars
    from rag.prompts import SYSTEM_PROMPT

    deviations = [
        {"feature": "f1_hz", "value": 7.56, "healthy_typical": 7.63, "healthy_spread": 0.15, "change_percent": -0.8, "score": -0.5},
        {"feature": "f2_hz", "value": 39.85, "healthy_typical": 37.87, "healthy_spread": 0.45, "change_percent": 5.2, "score": 4.4},
        {"feature": "f3_hz", "value": 126.36, "healthy_typical": 126.52, "healthy_spread": 2.0, "change_percent": -0.1, "score": -0.08},
    ]
    fig = plot_frequency_bars(deviations)
    assert not any(t.type == "bar" for t in fig.data)
    scatter_traces = [t for t in fig.data if t.type == "scatter"]
    assert len(scatter_traces) >= 2
    ann_text = " ".join(a.text or "" for a in (fig.layout.annotations or []))
    assert "Normal" in ann_text and "Shifted" in ann_text and "Hz" in ann_text
    assert (fig.layout.margin.t or 0) >= 70
    assert (fig.layout.margin.b or 0) >= 60
    assert "never say" in SYSTEM_PROMPT.lower() or "rendered directly" in SYSTEM_PROMPT.lower()


def test_voice_ui_applies_dark_chart_theme_and_adaptive_height():
    """voice_ui.html must render Plotly charts with dark background, generous bottom margin, and adaptive height."""
    html_path = Path(__file__).resolve().parent.parent / "frontend" / "voice_ui.html"
    html = html_path.read_text(encoding="utf-8")

    assert "paper_bgcolor" in html
    assert "plot_bgcolor" in html
    assert "rawLayout.height" in html or "figObj?.layout?.height" in html
    assert "Math.max(68, Number(baseMargin.b)" in html


def test_stt_dedupes_whisper_repetition_loops():
    """Groq Whisper repetition loops ('X. X. X.') must collapse to a single utterance."""
    from app.services import stt_service

    assert stt_service._dedupe_repetitions("Graph is not a good thing. Graph is not a good thing. Graph is not a good thing.") == "Graph is not a good thing."
    assert stt_service._dedupe_repetitions("What is the condition? Elaborate on Mode 2.") == "What is the condition? Elaborate on Mode 2."
