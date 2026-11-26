"""Search Query Generation Agent - Generates targeted search queries without waiting on Ollama."""
import re
from typing import List
from app.core.logging import get_logger
from app.agents.llm_client import call_ollama_json
from app.schemas.models import AtomicClaim, SearchQuery
from app.core.config import settings

logger = get_logger(__name__)


async def generate_queries(claim: AtomicClaim) -> List[SearchQuery]:
    """Generate high-precision search queries instantly."""
    # If claim already has search queries extracted, use them directly
    if claim.search_queries:
        return [
            SearchQuery(claim_id=claim.id, query_text=q[:100], query_type="general")
            for q in claim.search_queries[:settings.MAX_SEARCH_QUERIES_PER_CLAIM]
        ]

    # Synthesize concise, high-yield search queries
    clean_text = claim.text.strip().replace('"', '').replace("'", "")
    clean_text = re.sub(r'\s+', ' ', clean_text)

    queries: List[SearchQuery] = []

    words = [w for w in clean_text.split() if len(w) > 3 and w.lower() not in (
        "that", "with", "this", "from", "were", "been", "have", "about", "which", "their", "there"
    )]
    short_keyword_phrase = " ".join(words[:6])

    if short_keyword_phrase:
        queries.append(SearchQuery(
            claim_id=claim.id,
            query_text=f"fact check {short_keyword_phrase}",
            query_type="contradicting",
        ))

    if claim.entities:
        entity_q = " ".join(claim.entities[:3])
        queries.append(SearchQuery(
            claim_id=claim.id,
            query_text=f"{entity_q} fact check",
            query_type="general",
        ))

    queries.append(SearchQuery(
        claim_id=claim.id,
        query_text=short_keyword_phrase if short_keyword_phrase else clean_text[:60],
        query_type="supporting",
    ))

    return queries[:settings.MAX_SEARCH_QUERIES_PER_CLAIM]
