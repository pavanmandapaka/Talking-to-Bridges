from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import reset_session_context, router as api_router, vector_store
from app.core.config import settings
from app.core.logging_config import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    import asyncio
    logger.info("Starting Talking to Bridges API Server")
    logger.info(f"Groq Target URL: {settings.GROQ_BASE_URL}")
    logger.info(f"Groq Target Model: {settings.GROQ_MODEL}")
    # Load persistent vector database if available
    loaded = vector_store.load()
    if loaded:
        logger.info(f"Vector store loaded with {vector_store.total_vectors} chunks")
    else:
        logger.info("Vector store initialized (empty)")

    # Warm up local Piper voice model in the background so first spoken reply starts fast
    preload_task = None
    onnx_path = Path(__file__).resolve().parent / "services" / "en_US-lessac-high.onnx"
    if onnx_path.exists():
        from app.services.tts_service import DEFAULT_TTS_ENGINE, get_piper_voice
        if DEFAULT_TTS_ENGINE == "piper":
            preload_task = asyncio.create_task(asyncio.to_thread(get_piper_voice))

    yield
    if preload_task and not preload_task.done():
        preload_task.cancel()
    logger.info("Shutting down Talking to Bridges API Server")


app = FastAPI(
    title="Talking to Bridges API",
    description="An LLM-Based Intelligent Interface for Structural Health Monitoring",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)

_VOICE_UI = Path(__file__).resolve().parent.parent / "frontend" / "voice_ui.html"


@app.get("/", include_in_schema=False)
async def root_redirect():
    """Redirect bare root URL straight to the voice agent UI."""
    return RedirectResponse(url="/ui", status_code=307)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Avoid spurious 404 noise for browser favicon requests."""
    return Response(status_code=204)


@app.get("/ui", include_in_schema=False)
@app.get("/ui/voice_ui.html", include_in_schema=False)
async def voice_ui():
    """Serve the hands-free voice page from the same origin as the API, resetting prior session context."""
    reset_session_context()
    if not _VOICE_UI.exists():
        return JSONResponse(status_code=404, content={"error": {"message": "voice_ui.html not found", "type": "NotFound"}})
    return FileResponse(_VOICE_UI, headers={"Cache-Control": "no-store, max-age=0"})


_GIDEON_UI = Path(__file__).resolve().parent.parent / "frontend" / "gideon_prototype.html"


_GIDEON_AVATAR = Path(__file__).resolve().parent.parent / "frontend" / "gideon_avatar.jpg"


@app.get("/gideon", include_in_schema=False)
@app.get("/ui/gideon", include_in_schema=False)
async def gideon_ui():
    """Serve the Gideon holographic prototype."""
    if not _GIDEON_UI.exists():
        return JSONResponse(status_code=404, content={"error": {"message": "gideon_prototype.html not found", "type": "NotFound"}})
    return FileResponse(_GIDEON_UI)


@app.get("/gideon_avatar.jpg", include_in_schema=False)
@app.get("/frontend/gideon_avatar.jpg", include_in_schema=False)
async def gideon_avatar():
    """Serve the Gideon holographic avatar image."""
    if not _GIDEON_AVATAR.exists():
        return JSONResponse(status_code=404, content={"error": {"message": "gideon_avatar.jpg not found", "type": "NotFound"}})
    return FileResponse(_GIDEON_AVATAR, media_type="image/jpeg")


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"message": str(exc.detail), "type": "HTTPException"}},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"error": {"message": "Invalid request parameters", "details": exc.errors(), "type": "ValidationError"}},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled application error")
    return JSONResponse(
        status_code=500,
        content={"error": {"message": "Internal server error", "type": "InternalError"}},
    )

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=True,
    )
