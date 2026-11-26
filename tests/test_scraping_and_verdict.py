"""Integration test verifying website scraping, safety, and URL verification endpoints."""
import asyncio
import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.services.article_extractor import is_safe_url, extract_from_url, extract_from_text, is_private_ip
from app.agents.evidence_analyzer import compute_overall_verdict
from app.schemas.models import ClaimVerification, Verdict


def test_ssrf_and_private_ip_blocking():
    # Loopbacks and private networks must be blocked
    assert is_private_ip("127.0.0.1") is True
    assert is_private_ip("10.0.0.1") is True
    assert is_private_ip("192.168.1.1") is True
    assert is_private_ip("172.16.0.1") is True
    assert is_private_ip("8.8.8.8") is False

    assert is_safe_url("http://127.0.0.1:8000/api") is False
    assert is_safe_url("http://localhost:8080") is False
    assert is_safe_url("file:///C:/Windows/win.ini") is False
    assert is_safe_url("javascript:alert(1)") is False


def test_article_text_wrapper():
    async def _test():
        art = await extract_from_text("NASA confirmed that Voyager 1 has resumed transmitting science data.")
        assert art.publisher == "user-input"
        assert "Voyager 1" in art.text
    asyncio.run(_test())


def test_significance_weighted_article_verdict():
    # If 1 of 2 claims is outright FALSE, the article verdict should reflect FALSE / MOSTLY_FALSE
    verifs = [
        ClaimVerification(
            claim_text="Major headline: Aliens landed in Times Square",
            verdict=Verdict.FALSE,
            confidence=0.95,
        ),
        ClaimVerification(
            claim_text="Secondary detail: Times Square is in New York City",
            verdict=Verdict.TRUE,
            confidence=0.90,
        ),
    ]
    overall, conf = compute_overall_verdict(verifs)
    # A central false claim invalidates the news piece
    assert overall in (Verdict.FALSE, Verdict.MOSTLY_FALSE)
