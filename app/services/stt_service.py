import os
from pathlib import Path
import re
import threading

import httpx

# Fix for OpenMP duplicate library error on Windows/Anaconda
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None

_model = None
_device = None
_lock = threading.Lock()

# Domain vocabulary prompt significantly improves English transcription accuracy for SHM terms
_SHM_STT_PROMPT = (
    "Structural health monitoring of bridges: Sensor 1, Sensor 2, Sensor 3, Sensor 4, Sensor 5, "
    "natural frequency, Hertz, mode 1, mode 2, damaged, undamaged, severity, crack depth, "
    "baseline comparison, cantilever beam, summarize, elaborate, plot graph."
)


def _load(device: str):
    """Load the Whisper model on the given device ("cuda" or "cpu")."""
    global _model, _device
    if WhisperModel is None:
        raise RuntimeError("faster-whisper is not installed. Please install faster-whisper to use speech-to-text.")
    model_size = os.getenv("STT_MODEL", "base.en")
    if device == "cuda":
        _model = WhisperModel(model_size, device="cuda", compute_type="float16")
    else:
        _model = WhisperModel(model_size, device="cpu", compute_type="int8")
    _device = device
    return _model


def get_model():
    """Lazy-load the model on first use (GPU if possible, otherwise CPU)."""
    if _model is None:
        print("Loading Speech-to-Text Model (faster-whisper)...")
        try:
            _load("cuda")
        except Exception as e:
            print(f"GPU load failed ({e}). Falling back to CPU...")
            _load("cpu")
    return _model


def _run(model, audio_file_path: str) -> str:
    # NOTE: `segments` is a lazy generator - the real work (and any CUDA/cuBLAS/cuDNN
    # error on Windows) happens while it is consumed, so it must be consumed in here.
    segments, _info = model.transcribe(
        audio_file_path,
        language="en",
        initial_prompt=_SHM_STT_PROMPT,
        beam_size=5,
        vad_filter=True,
    )
    return _dedupe_repetitions(" ".join(segment.text.strip() for segment in segments).strip())


def _dedupe_repetitions(text: str) -> str:
    """Collapse consecutive duplicate sentences caused by Whisper repetition loops."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    deduped: list[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if deduped and deduped[-1].lower() == p.lower():
            continue
        deduped.append(p)
    return " ".join(deduped)


def _transcribe_groq(audio_file_path: str) -> str:
    """Transcribe speech using Groq Whisper large-v3-turbo for higher English accuracy."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not configured")

    base_url = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    filename = Path(audio_file_path).name or "mic.webm"
    with open(audio_file_path, "rb") as audio_file:
        response = httpx.post(
            f"{base_url}/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            data={
                "model": "whisper-large-v3-turbo",
                "language": "en",
                "temperature": "0.0",
                "response_format": "verbose_json",
                "prompt": _SHM_STT_PROMPT,
            },
            files={"file": (filename, audio_file, "application/octet-stream")},
            timeout=20.0,
        )
    if response.status_code != 200:
        raise RuntimeError(f"Groq Whisper error {response.status_code}: {response.text}")

    payload = response.json()
    segments = payload.get("segments") or []
    if segments and all(float(seg.get("no_speech_prob", 0.0)) > 0.75 for seg in segments):
        return ""
    return _dedupe_repetitions(payload.get("text") or "")


def transcribe(audio_file_path):
    """What goes in: audio file path. What comes out: the spoken text ("" if silence)."""
    if not os.path.exists(audio_file_path):
        raise FileNotFoundError(f"Audio file not found: {audio_file_path}")

    if os.getenv("GROQ_API_KEY", "").strip():
        try:
            return _transcribe_groq(audio_file_path)
        except Exception as exc:
            print(f"Groq Whisper failed ({exc}). Falling back to local faster-whisper...")

    with _lock:
        model = get_model()
        try:
            return _run(model, audio_file_path)
        except Exception as e:
            if _device == "cuda":
                print(f"GPU transcription failed ({e}). Retrying on CPU...")
                return _run(_load("cpu"), audio_file_path)
            raise


# Quick test if you run this file directly
if __name__ == "__main__":
    test_audio = "speech/sample_test_audio.wav"
    if os.path.exists(test_audio):
        print("Result:", transcribe(test_audio))
    else:
        print(f"Could not find {test_audio}")
