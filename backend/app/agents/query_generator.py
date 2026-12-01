"""Search Query Generation Agent - Generates targeted search queries without waiting on Ollama."""
import re
from typing import List
from app.core.logging import get_logger
from app.agents.llm_client import call_ollama_json
from app.schemas.models import AtomicClaim, SearchQuery
from app.core.config import settings

logger = get_logger(__name__)


async def generate_queries(claim: AtomicClaim) -> List[SearchQuery]:
    """Generate high-precision search queries preserving named entities and numbers."""
    if claim.search_queries:
        return [
            SearchQuery(claim_id=claim.id, query_text=q[:100], query_type="general")
            for q in claim.search_queries[:settings.MAX_SEARCH_QUERIES_PER_CLAIM]
        ]

    clean_text = claim.text.strip().replace('"', '').replace("'", "")
    clean_text = re.sub(r'\s+', ' ', clean_text)

    stop_words = {
        "that", "with", "this", "from", "were", "been", "have", "about",
        "which", "their", "there", "former", "after", "before", "under",
        "over", "into", "while", "where", "when", "what", "will", "would",
    }

    # Extract proper-noun entities if not already populated on the claim
    entities = list(claim.entities) if claim.entities else re.findall(r'\b[A-Z][a-zA-Z0-9-]+(?:\s+[A-Z][a-zA-Z0-9-]+)*', clean_text)
    entity_tokens = []
    for ent in entities:
        for tok in ent.split():
            if tok not in entity_tokens and tok.lower() not in stop_words:
                entity_tokens.append(tok)

    # Prioritize numbers + capitalized entities + remaining content words
    numbers = re.findall(r'\b\d+(?:[.,-]\d+)?(?:-\w+)?\b', clean_text)
    content_words = [
        w.strip(".,;:!?()") for w in clean_text.split()
        if len(w.strip(".,;:!?()")) > 3 and w.lower() not in stop_words
    ]

    prioritized: List[str] = []
    for tok in entity_tokens + numbers + content_words:
        clean_tok = tok.strip(".,;:!?()")
        if clean_tok and clean_tok.lower() not in {p.lower() for p in prioritized}:
            prioritized.append(clean_tok)

    direct_query = " ".join(prioritized[:7]) or clean_text[:70]
    fact_check_core = " ".join(prioritized[:5]) or direct_query

    queries: List[SearchQuery] = [
        SearchQuery(
            claim_id=claim.id,
            query_text=direct_query,
            query_type="supporting",
        ),
        SearchQuery(
            claim_id=claim.id,
            query_text=f"{fact_check_core} fact check",
            query_type="contradicting",
        ),
    ]

    return queries[:settings.MAX_SEARCH_QUERIES_PER_CLAIM]
