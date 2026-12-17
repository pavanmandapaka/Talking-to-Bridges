"""Proof-of-bug reproduction tests for bugs uncovered by Bug-Hunter audit."""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from analysis.tools import ToolExecutionError, handle_summary_statistics
from app.services.llm_service import GroqLLMService, GroqServiceError


def test_list_models_raises_groq_service_error_on_500():
    """Bug 1: GrokServiceError typo raised NameError instead of GroqServiceError."""
    service = GroqLLMService(api_key="test-key")
    mock_resp = MagicMock(status_code=500)
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.get.return_value = mock_resp

    with patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(GroqServiceError):
            asyncio.run(service.list_models())


def test_summary_statistics_all_nan_raises_structured_tool_error():
    """Bug 2: ToolExecutionError raised with 1 arg caused TypeError on all-NaN numeric series."""
    df = pd.DataFrame({"Sensor_1": [float("nan"), float("nan")]})
    nan_series = pd.Series([float("nan"), float("nan")])
    with patch("analysis.tools.data_access.get_numeric_series", return_value=nan_series):
        with pytest.raises(ToolExecutionError) as exc_info:
            handle_summary_statistics({"metric": "Sensor_1"}, df=df)
    assert exc_info.value.error_type == "DATA_UNAVAILABLE"


def test_voice_ui_escapes_user_transcript_and_has_speech_fallback():
    """Bug 3 & 4: /ui user transcript must escape HTML and support local speechSynthesis fallback."""
    html = (Path(__file__).resolve().parent.parent / "frontend" / "voice_ui.html").read_text(
        encoding="utf-8"
    )
    assert "<b>YOU:</b> ${text}" not in html
    assert "formatMarkdown(text)" in html
    assert "speechSynthesis" in html
