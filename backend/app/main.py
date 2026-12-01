"""FastAPI application entry point for VERITRACE AI."""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.core.config import settings
from app.core.logging import get_logger
from app.database.db import init_db
from app.api.routes import router

logger = get_logger(__name__)


async def _warmup_models():
    """Pre-load embedding and NLI models in the background so first request is fast."""
    try:
        from app.ml.embeddings import EmbeddingService
        from app.ml.nli_classifier import NLIClassifier
        await asyncio.to_thread(EmbeddingService.get_instance)
        await asyncio.to_thread(NLIClassifier.get_instance)
        logger.info("ML models pre-warmed successfully")
    except Exception as e:
        logger.debug(f"Background model warmup skipped: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize Database and pre-warm ML models in background
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    await init_db()
    warmup_task = asyncio.create_task(_warmup_models())
    yield
    # Shutdown
    if not warmup_task.done():
        warmup_task.cancel()
    logger.info(f"Shutting down {settings.APP_NAME}")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Autonomous Intelligence for News Verification & Evidence Tracing",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API endpoints
app.include_router(router)


FRONTEND_INDEX = Path(__file__).resolve().parents[2] / "frontend" / "index.html"


@app.get("/", include_in_schema=False)
async def serve_frontend():
    if FRONTEND_INDEX.exists():
        return FileResponse(FRONTEND_INDEX)
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "online",
        "docs": "/docs",
    }


@app.get("/api/info")
async def api_info():
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "online",
        "docs": "/docs",
    }
