"""Investigation pipeline – orchestrates all VERITRACE agents.

Implements a sequential state-graph pipeline that:

1. Extracts / normalises the user-supplied input (URL, plain text, or
   single claim).
2. Decomposes the text into atomic factual claims via the LLM-powered
   claim extractor.
3. Generates diverse search queries for every claim.
4. Executes web searches and retrieves source articles.
5. Chunks articles and builds a FAISS evidence-retrieval index.
6. Classifies evidence ↔ claim relationships with the NLI model.
7. Assesses source credibility.
8. Computes per-claim verdicts and an overall article-level verdict.
9. Generates a human-readable investigation report.

Progress is tracked in-memory (``_active_investigations``) and
persisted to the database so that callers can poll status.
"""
import asyncio
from datetime import datetime
from typing import Dict, Optional

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.models import (
    AtomicClaim,
    InvestigationStatus,
    PipelineState,
    Verdict,
)
from app.agents.claim_extractor import extract_claims
from app.agents.query_generator import generate_queries
from app.agents.evidence_analyzer import (
    classify_evidence,
    compute_overall_verdict,
    compute_verdict,
)
from app.ml.evidence_retrieval import EvidenceRetriever, chunk_article
from app.ml.credibility import assess_all_sources
from app.services.search import search_and_extract, deduplicate_articles
from app.services.article_extractor import extract_from_url
from app.services.report_generator import generate_report
from app.database.db import update_investigation_status, save_investigation

logger = get_logger(__name__)

# In-memory store for real-time progress tracking.
_active_investigations: Dict[str, PipelineState] = {}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def get_investigation_progress(
    investigation_id: str,
) -> Optional[PipelineState]:
    """Return the current pipeline state for *investigation_id*, or
    ``None`` if no such investigation is tracked in memory."""
    return _active_investigations.get(investigation_id)


async def _update_progress(
    state: PipelineState,
    status: InvestigationStatus,
    progress: float,
    message: str,
) -> None:
    """Persist progress both in-memory and in the database."""
    state.status = status
    state.progress = progress
    state.progress_message = message
    _active_investigations[state.investigation_id] = state
    try:
        await update_investigation_status(
            state.investigation_id, status.value, progress, message
        )
    except Exception as e:
        logger.warning(f"Failed to update DB progress: {e}")


# ------------------------------------------------------------------
# Pipeline steps
# ------------------------------------------------------------------

async def step_extract_input(state: PipelineState) -> PipelineState:
    """Step 1 – Extract article text from the user-supplied input."""
    await _update_progress(
        state, InvestigationStatus.IN_PROGRESS, 0.05, "Processing input..."
    )

    if state.input_type == "url":
        article = await extract_from_url(state.original_input)
        if article and article.text:
            state.article_text = article.text
        else:
            state.errors.append(
                f"Failed to extract content from URL: {state.original_input}"
            )
            state.article_text = state.original_input
    elif state.input_type == "claim":
        state.article_text = state.original_input
    else:  # plain text
        state.article_text = state.original_input

    return state


async def step_extract_claims(state: PipelineState) -> PipelineState:
    """Step 2 – Decompose text into atomic factual claims."""
    await _update_progress(
        state,
        InvestigationStatus.EXTRACTING_CLAIMS,
        0.10,
        "Extracting claims...",
    )

    if state.input_type == "claim":
        # Single claim input – wrap it directly
        state.claims = [
            AtomicClaim(
                text=state.article_text,
                original_claim=state.article_text,
            )
        ]
    else:
        claims = await extract_claims(state.article_text)
        state.claims = claims

    if not state.claims:
        state.errors.append("No verifiable claims found in the input.")
        # Create a single claim from the input as fallback
        state.claims = [
            AtomicClaim(
                text=state.article_text[:500],
                original_claim=state.article_text[:500],
            )
        ]

    logger.info(f"Extracted {len(state.claims)} claims")
    return state


async def step_generate_queries(state: PipelineState) -> PipelineState:
    """Step 3 – Generate search queries for every claim."""
    await _update_progress(
        state,
        InvestigationStatus.RESEARCHING,
        0.20,
        "Generating search queries...",
    )

    all_queries = []
    for claim in state.claims:
        queries = await generate_queries(claim)
        all_queries.extend(queries)

    state.search_queries = all_queries
    logger.info(f"Generated {len(all_queries)} search queries")
    return state


async def step_web_research(state: PipelineState) -> PipelineState:
    """Step 4 – Execute web searches concurrently and retrieve source articles."""
    await _update_progress(
        state, InvestigationStatus.RESEARCHING, 0.30, "Searching the web concurrently..."
    )

    # Deduplicate queries by normalized text to avoid redundant searches
    seen_q = set()
    unique_queries = []
    for q in state.search_queries:
        norm = q.query_text.strip().lower()
        if norm and norm not in seen_q:
            seen_q.add(norm)
            unique_queries.append(q)

    total_queries = len(unique_queries)
    if total_queries == 0:
        return state

    query_sem = asyncio.Semaphore(4)
    scrape_sem = asyncio.Semaphore(8)
    scraped_cache: Dict[str, Optional[object]] = {}
    completed = 0

    async def _run_query(query):
        nonlocal completed
        async with query_sem:
            try:
                articles = await search_and_extract(
                    query.query_text,
                    max_results=settings.SEARCH_MAX_RESULTS,
                    extract_content=True,
                    scraped_cache=scraped_cache,
                    scrape_semaphore=scrape_sem,
                )
                return articles
            except Exception as e:
                logger.warning(f"Search failed for query '{query.query_text}': {e}")
                state.errors.append(f"Search failed: {query.query_text[:50]}")
                return []
            finally:
                completed += 1
                progress = 0.30 + (0.20 * (completed / max(total_queries, 1)))
                await _update_progress(
                    state,
                    InvestigationStatus.RESEARCHING,
                    progress,
                    f"Researched {completed}/{total_queries}: {query.query_text[:40]}...",
                )

    results = await asyncio.gather(*[_run_query(q) for q in unique_queries])
    all_articles = [a for batch in results for a in batch]

    # Deduplicate articles
    state.source_articles = await deduplicate_articles(all_articles)
    state.source_urls = list(
        set(a.url for a in state.source_articles if a.url != "user-input")
    )

    logger.info(f"Retrieved {len(state.source_articles)} unique articles")
    return state


async def step_evidence_retrieval(state: PipelineState) -> PipelineState:
    """Step 5 – Chunk articles and build a FAISS evidence index."""
    await _update_progress(
        state,
        InvestigationStatus.ANALYZING,
        0.55,
        "Building evidence index...",
    )

    def _build_and_retrieve():
        all_chunks = []
        for article in state.source_articles:
            all_chunks.extend(chunk_article(article))
        if not all_chunks:
            return []
        retriever = EvidenceRetriever()
        retriever.build_index(all_chunks)
        all_evidence = []
        for claim in state.claims:
            all_evidence.extend(
                retriever.retrieve_for_claim(
                    claim.text,
                    claim.id,
                    top_k=settings.MAX_EVIDENCE_PER_CLAIM,
                )
            )
        return all_evidence

    all_evidence = await asyncio.to_thread(_build_and_retrieve)
    if not all_evidence:
        state.errors.append(
            "No evidence chunks could be created from retrieved articles."
        )
        return state

    state.evidence_chunks = all_evidence
    logger.info(f"Retrieved {len(all_evidence)} evidence chunks")
    return state


async def step_classify_evidence(state: PipelineState) -> PipelineState:
    """Step 6 – Classify evidence using the NLI model."""
    await _update_progress(
        state,
        InvestigationStatus.ANALYZING,
        0.65,
        "Classifying evidence...",
    )

    def _classify_all():
        classified = []
        for claim in state.claims:
            claim_evidence = [
                e for e in state.evidence_chunks if e.claim_id == claim.id
            ]
            if claim_evidence:
                classified.extend(classify_evidence(claim, claim_evidence))
        return classified

    classified = await asyncio.to_thread(_classify_all)
    state.evidence_chunks = classified
    logger.info(f"Classified {len(classified)} evidence chunks")
    return state


async def step_assess_sources(state: PipelineState) -> PipelineState:
    """Step 7 – Assess source credibility."""
    await _update_progress(
        state,
        InvestigationStatus.ANALYZING,
        0.75,
        "Assessing source credibility...",
    )

    state.source_credibilities = assess_all_sources(state.source_articles)
    return state


async def step_verify_claims(state: PipelineState) -> PipelineState:
    """Step 8 – Compute verdicts for each claim."""
    await _update_progress(
        state,
        InvestigationStatus.ANALYZING,
        0.80,
        "Computing verdicts...",
    )

    verifications = []
    for claim in state.claims:
        claim_evidence = [
            e for e in state.evidence_chunks if e.claim_id == claim.id
        ]
        verification = compute_verdict(
            claim, claim_evidence, state.source_credibilities
        )
        verifications.append(verification)

    state.verifications = verifications

    # Compute article-level overall verdict
    state.overall_verdict, state.overall_confidence = (
        compute_overall_verdict(verifications)
    )

    logger.info(
        f"Overall verdict: {state.overall_verdict}, "
        f"confidence: {state.overall_confidence:.2f}"
    )
    return state


async def step_generate_report(state: PipelineState) -> PipelineState:
    """Step 9 – Generate the investigation report."""
    await _update_progress(
        state,
        InvestigationStatus.GENERATING_REPORT,
        0.90,
        "Generating report...",
    )

    state.report_text = await generate_report(state)
    return state


# ------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------

async def run_investigation(
    investigation_id: str,
    input_text: str = "",
    input_url: str = "",
    input_claim: str = "",
) -> PipelineState:
    """Run the full investigation pipeline end-to-end.

    Exactly one of *input_text*, *input_url*, or *input_claim* should be
    provided.  The function returns the final :class:`PipelineState`
    with all verdicts and the generated report.
    """

    # Determine input type
    if input_url:
        input_type = "url"
        original_input = input_url
    elif input_claim:
        input_type = "claim"
        original_input = input_claim
    else:
        input_type = "text"
        original_input = input_text

    state = PipelineState(
        investigation_id=investigation_id,
        original_input=original_input,
        input_type=input_type,
    )

    _active_investigations[investigation_id] = state

    try:
        # Execute pipeline steps sequentially
        steps = [
            step_extract_input,
            step_extract_claims,
            step_generate_queries,
            step_web_research,
            step_evidence_retrieval,
            step_classify_evidence,
            step_assess_sources,
            step_verify_claims,
            step_generate_report,
        ]

        for step_fn in steps:
            state = await step_fn(state)

        # Mark investigation as completed
        state.status = InvestigationStatus.COMPLETED
        state.progress = 1.0
        state.progress_message = "Investigation complete"
        _active_investigations[investigation_id] = state

        # Persist to database
        from app.schemas.models import InvestigationResult

        result = InvestigationResult(
            investigation_id=state.investigation_id,
            status=state.status,
            original_input=state.original_input,
            input_type=state.input_type,
            claims=state.claims,
            verifications=state.verifications,
            overall_verdict=state.overall_verdict,
            overall_confidence=state.overall_confidence,
            report_text=state.report_text,
            source_urls=state.source_urls,
            completed_at=datetime.utcnow(),
        )
        await save_investigation(result)

        logger.info(f"Investigation {investigation_id} completed successfully")
        return state

    except Exception as e:
        logger.error(f"Investigation {investigation_id} failed: {e}")
        state.status = InvestigationStatus.FAILED
        state.errors.append(str(e))
        state.progress_message = f"Failed: {e}"
        _active_investigations[investigation_id] = state

        try:
            await update_investigation_status(
                investigation_id,
                InvestigationStatus.FAILED.value,
                state.progress,
                f"Failed: {e}",
                error=str(e),
            )
        except Exception:
            pass

        return state
