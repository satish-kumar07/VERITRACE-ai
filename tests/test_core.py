"""Unit & Integration tests for VERITRACE AI core modules."""
import pytest
import asyncio
import os
import sys

# Add backend to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.schemas.models import (
    AtomicClaim,
    ClaimType,
    EvidenceChunk,
    EvidenceRelation,
    Verdict,
    InvestigationStatus,
    SourceArticle,
)
from app.ml.credibility import _classify_source_type, _calculate_recency_score, assess_source
from app.ml.evidence_retrieval import chunk_article
from app.agents.evidence_analyzer import compute_overall_verdict, compute_verdict
from app.services.article_extractor import is_safe_url as _is_safe_url


def test_schema_models():
    claim = AtomicClaim(text="Earth orbits the Sun", claim_type=ClaimType.FACTUAL)
    assert claim.claim_type == ClaimType.FACTUAL
    assert len(claim.id) > 0


def test_ssrf_safety():
    assert _is_safe_url("https://www.bbc.com/news") is True
    assert _is_safe_url("http://127.0.0.1:8000/secret") is False
    assert _is_safe_url("http://localhost:8080") is False
    assert _is_safe_url("file:///etc/passwd") is False


def test_source_credibility_heuristic():
    assert _classify_source_type("https://www.who.int/news/item") == "international_org"
    assert _classify_source_type("https://myrandomblog.wordpress.com") == "blog"
    assert _classify_source_type("https://twitter.com/user/status") == "social_media"

    art = SourceArticle(url="https://www.who.int/reports", title="Global Report", text="Health data")
    cred = assess_source(art, [art])
    assert cred.credibility_score > 0.5


def test_chunk_article():
    art = SourceArticle(
        url="https://example.com/test",
        title="Sample",
        text="Sentence one is about science. Sentence two discusses AI models and facts. Sentence three wraps up.",
    )
    chunks = chunk_article(art, chunk_size=10, overlap=2)
    assert len(chunks) >= 1
    assert all(c.source_url == art.url for c in chunks)


def test_overall_verdict_computation():
    from app.schemas.models import ClaimVerification

    verifs = [
        ClaimVerification(
            claim_text="Claim A",
            verdict=Verdict.TRUE,
            confidence=0.9,
        ),
        ClaimVerification(
            claim_text="Claim B",
            verdict=Verdict.MOSTLY_TRUE,
            confidence=0.85,
        ),
    ]
    ov, conf = compute_overall_verdict(verifs)
    assert ov in (Verdict.TRUE, Verdict.MOSTLY_TRUE)
    assert conf > 0.7
