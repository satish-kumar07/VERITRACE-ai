"""Claim extraction agent - filters purely for verifiable factual statements with high precision."""
import json
import re
from typing import List
from app.core.logging import get_logger
from app.agents.llm_client import call_ollama_json, sanitize_input
from app.schemas.models import AtomicClaim, ClaimType
from app.core.config import settings

logger = get_logger(__name__)

CLAIM_EXTRACTION_SYSTEM = """You are a rigorous senior fact-checking intelligence analyst.
Your task is to extract PURELY FACTUAL, INDEPENDENTLY VERIFIABLE claims from the provided text.

Strict Verification Rules:
1. Extract ONLY concrete factual assertions (names, actions, quotes, dates, scientific claims, policy announcements, statistics).
2. Completely IGNORE:
   - Editorial remarks, conversational fillers, and narrative transitions (e.g. 'To verify the authenticity', 'This led us to a full-length panel', 'At the 58:39 mark').
   - Subjective opinions, personal musings, predictions, and rhetorical questions.
3. Keep claims concise, standalone, and atomic. A third party must be able to verify it with an encyclopedia or primary document.
4. Extract named entities (people, orgs), dates, and locations accurately.
5. Return strictly valid JSON only."""

CLAIM_EXTRACTION_PROMPT = """Extract the core, high-stakes factual claims from this text.

TEXT:
{text}

Return JSON with this structure:
{{
    "claims": [
        {{
            "text": "Precise factual assertion (e.g. 'Samir V Kamat stated that Agni-6 development utilizes cow urine.')",
            "original_claim": "Source sentence",
            "claim_type": "FACTUAL",
            "category": "defence / politics / science / health / general",
            "entities": ["entity1", "entity2"],
            "dates": ["date1"],
            "locations": ["location1"],
            "organizations": ["org1"],
            "search_queries": ["concise search query 1", "fact check query 2"]
        }}
    ]
}}

Extract ONLY the top 3 to 6 most critical verifiable claims. No fluff, no metadata commentary."""


# Boilerplate phrases and investigative narrative markers to strictly filter out
FILTER_OUT_PHRASES = [
    "fact check",
    "to verify",
    "we conducted",
    "this led us",
    "video clip purportedly",
    "circulated on social media",
    "poses a question",
    "at the mark",
    "the audience wants to ask",
    "an analysis by",
    "as reported by",
    "click here to read",
    "subscribe now",
    "for more details",
    "photo credit",
    "source:",
]


def is_valid_factual_claim(text: str) -> bool:
    """Rigorous heuristic filter ensuring claims are strictly verifiable facts, not article scaffolding."""
    t_lower = text.lower().strip()

    if len(t_lower) < 30 or len(t_lower) > 300:
        return False

    # Filter out investigative narration / scaffolding sentences
    for phrase in FILTER_OUT_PHRASES:
        if phrase in t_lower:
            return False

    # Must contain at least one uppercase entity or specific verb/number
    words = text.split()
    capitalized = [w for w in words[1:] if w and w[0].isupper()]
    has_digit = any(c.isdigit() for c in text)

    # Must have either identifiable named entities or quantifiable figures
    if not capitalized and not has_digit:
        return False

    return True


async def extract_claims(text: str) -> List[AtomicClaim]:
    """Extract strictly verified factual claims from text."""
    sanitized = sanitize_input(text)

    prompt = CLAIM_EXTRACTION_PROMPT.format(
        text=sanitized[:6000],
    )

    try:
        result = await call_ollama_json(prompt, system=CLAIM_EXTRACTION_SYSTEM)
        claims = []
        raw_claims = result.get("claims", result.get("items", []))

        if isinstance(raw_claims, list):
            for item in raw_claims:
                if isinstance(item, dict) and item.get("text"):
                    txt = item["text"].strip()
                    if is_valid_factual_claim(txt):
                        claims.append(AtomicClaim(
                            text=txt,
                            original_claim=item.get("original_claim", txt),
                            claim_type=ClaimType.FACTUAL,
                            category=item.get("category", "general"),
                            entities=item.get("entities", []),
                            dates=item.get("dates", []),
                            locations=item.get("locations", []),
                            organizations=item.get("organizations", []),
                            search_queries=item.get("search_queries", []),
                        ))

        if claims:
            logger.info(f"Extracted {len(claims)} pure factual claims via LLM")
            return claims[:6]

    except Exception as e:
        logger.warning(f"LLM claim extraction unavailable ({e}); engaging precision rule-based filter.")

    return _fallback_extract(text)


def _fallback_extract(text: str) -> List[AtomicClaim]:
    """Precision rule-based factual claim extractor."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    claims = []

    for sent in sentences:
        sent = sent.strip().replace("\n", " ")
        if not is_valid_factual_claim(sent):
            continue

        words = sent.split()
        capitalized = [w.strip(",.;:()\"'") for w in words[1:] if w and w[0].isupper() and len(w) > 2]
        dates = re.findall(r'\b(?:19|20)\d{2}\b', sent)

        claims.append(AtomicClaim(
            text=sent,
            original_claim=sent,
            claim_type=ClaimType.FACTUAL,
            category="general",
            entities=capitalized[:4],
            dates=dates,
            search_queries=[f"fact check {' '.join(capitalized[:3])}", sent[:90]],
        ))

        if len(claims) >= 5:
            break

    # If completely filtered out, take the single most informative sentence
    if not claims and sentences:
        best_sentence = max(sentences, key=len).strip()
        claims.append(AtomicClaim(
            text=best_sentence[:200],
            original_claim=best_sentence[:200],
            claim_type=ClaimType.FACTUAL,
            category="general",
        ))

    return claims
