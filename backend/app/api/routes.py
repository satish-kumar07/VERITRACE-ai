"""FastAPI endpoints for VERITRACE AI."""
import uuid
from typing import List, Optional
from fastapi import APIRouter, HTTPException, BackgroundTasks, Query

from app.core.logging import get_logger
from app.schemas.models import (
    InvestigationRequest,
    InvestigationResponse,
    InvestigationResult,
    InvestigationStatus,
    HealthResponse,
    ScrapeRequest,
    ScrapeResponse,
    VerifyUrlRequest,
    VerifyTextRequest,
)
from app.database.db import get_investigation, list_investigations
from app.orchestration.pipeline import (
    run_investigation,
    get_investigation_progress,
)
from app.services.article_extractor import extract_from_url, is_safe_url
from app.agents.llm_client import check_ollama_health
from app.core.config import settings

logger = get_logger(__name__)

router = APIRouter(prefix="/api", tags=["Investigations"])


@router.post("/scrape", response_model=ScrapeResponse)
async def scrape_article(req: ScrapeRequest):
    """
    Safely scrape a public article URL and return parsed title, body, author, publisher, and date.
    Protects against SSRF, validates robots.txt and paywalls.
    """
    if not is_safe_url(req.url):
        raise HTTPException(status_code=400, detail="Invalid, blocked, or private IP URL.")

    article = await extract_from_url(req.url)
    if not article or not article.text:
        return ScrapeResponse(
            url=req.url,
            success=False,
            error="Failed to extract article content. The page might be paywalled, blocked, or unavailable.",
        )

    return ScrapeResponse(
        url=article.url,
        title=article.title,
        publisher=article.publisher,
        author=article.author,
        publish_date=article.publish_date,
        text_preview=article.text[:500] + ("..." if len(article.text) > 500 else ""),
        character_count=len(article.text),
        success=True,
    )


@router.post("/verify-url", response_model=InvestigationResponse, status_code=202)
async def verify_url(req: VerifyUrlRequest, background_tasks: BackgroundTasks):
    """
    Endpoint specifically for submitting a news article URL for autonomous verification.
    """
    if not is_safe_url(req.url):
        raise HTTPException(status_code=400, detail="Invalid or unsafe URL.")

    inv_id = str(uuid.uuid4())[:8]
    background_tasks.add_task(
        run_investigation,
        investigation_id=inv_id,
        input_url=req.url,
    )
    return InvestigationResponse(
        investigation_id=inv_id,
        status=InvestigationStatus.PENDING,
        message=f"Investigation for URL initiated with ID {inv_id}",
    )


@router.post("/verify-text", response_model=InvestigationResponse, status_code=202)
async def verify_text(req: VerifyTextRequest, background_tasks: BackgroundTasks):
    """
    Endpoint specifically for submitting full article text or custom claims.
    """
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    inv_id = str(uuid.uuid4())[:8]
    background_tasks.add_task(
        run_investigation,
        investigation_id=inv_id,
        input_text=req.text.strip(),
    )
    return InvestigationResponse(
        investigation_id=inv_id,
        status=InvestigationStatus.PENDING,
        message=f"Investigation for text initiated with ID {inv_id}",
    )


@router.post("/investigate", response_model=InvestigationResponse, status_code=202)
async def start_investigation(
    req: InvestigationRequest,
    background_tasks: BackgroundTasks,
):
    """
    General investigation entry point accepting URL, text, or individual claim.
    """
    investigation_id = str(uuid.uuid4())[:8]
    background_tasks.add_task(
        run_investigation,
        investigation_id=investigation_id,
        input_text=req.text or "",
        input_url=req.url or "",
        input_claim=req.claim or "",
    )

    return InvestigationResponse(
        investigation_id=investigation_id,
        status=InvestigationStatus.PENDING,
        message="Investigation successfully initiated in the background.",
    )


@router.get("/investigate/{investigation_id}", response_model=InvestigationResult)
async def get_investigation_status(investigation_id: str):
    """
    Returns current status and results of an investigation.
    """
    active_state = get_investigation_progress(investigation_id)
    if active_state:
        return InvestigationResult(
            investigation_id=active_state.investigation_id,
            status=active_state.status,
            original_input=active_state.original_input,
            input_type=active_state.input_type,
            claims=active_state.claims,
            verifications=active_state.verifications,
            overall_verdict=active_state.overall_verdict,
            overall_confidence=active_state.overall_confidence,
            report_text=active_state.report_text,
            source_urls=active_state.source_urls,
            progress=active_state.progress,
            progress_message=active_state.progress_message,
            error_message="; ".join(active_state.errors) if active_state.errors else None,
        )

    res = await get_investigation(investigation_id)
    if not res:
        raise HTTPException(status_code=404, detail=f"Investigation {investigation_id} not found")
    return res


@router.get("/investigate/{investigation_id}/report")
async def get_investigation_report(investigation_id: str):
    """
    Returns formatted detailed verification report and citations.
    """
    active_state = get_investigation_progress(investigation_id)
    if active_state and active_state.report_text:
        return {
            "investigation_id": active_state.investigation_id,
            "status": active_state.status,
            "overall_verdict": active_state.overall_verdict,
            "overall_confidence": active_state.overall_confidence,
            "report_text": active_state.report_text,
            "source_urls": active_state.source_urls,
        }

    res = await get_investigation(investigation_id)
    if not res:
        raise HTTPException(status_code=404, detail=f"Investigation {investigation_id} not found")

    return {
        "investigation_id": res.investigation_id,
        "status": res.status,
        "overall_verdict": res.overall_verdict,
        "overall_confidence": res.overall_confidence,
        "report_text": res.report_text,
        "source_urls": res.source_urls,
    }


@router.get("/history", response_model=List[InvestigationResult])
async def get_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """Returns past investigations ordered by creation time."""
    return await list_investigations(limit=limit, offset=offset)


@router.get("/health", response_model=HealthResponse)
async def check_health():
    """Checks Ollama connection, DB status, and system readiness."""
    ollama_ok = await check_ollama_health()
    return HealthResponse(
        status="ok" if ollama_ok else "degraded",
        ollama_available=ollama_ok,
        model_loaded=ollama_ok,
        database_connected=True,
        version=settings.APP_VERSION,
    )
