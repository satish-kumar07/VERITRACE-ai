"""Source credibility assessment.

Provides heuristic credibility scoring for source articles based on domain
reputation, source type classification, recency, and cross-source
corroboration.  Scores are **not** calibrated probabilities — they are
ordinal indicators meant to inform downstream verdict synthesis.
"""

from datetime import datetime
from typing import Dict, List
from urllib.parse import urlparse

from app.core.logging import get_logger
from app.schemas.models import SourceArticle, SourceCredibility

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Source-type classification data
# ---------------------------------------------------------------------------

# Mapping from domain substrings / suffixes → human-readable type labels.
KNOWN_SOURCE_TYPES: Dict[str, str] = {
    ".gov": "government",
    ".edu": "academic",
    ".ac.": "academic",
    ".org": "organization",
    "reuters.com": "wire_service",
    "apnews.com": "wire_service",
    "bbc.com": "established_news",
    "bbc.co.uk": "established_news",
    "nytimes.com": "established_news",
    "washingtonpost.com": "established_news",
    "theguardian.com": "established_news",
    "aljazeera.com": "established_news",
    "pbs.org": "established_news",
    "npr.org": "established_news",
    "who.int": "international_org",
    "un.org": "international_org",
    "worldbank.org": "international_org",
    "arxiv.org": "academic_preprint",
    "nature.com": "academic_journal",
    "science.org": "academic_journal",
    "wikipedia.org": "encyclopedia",
}

_BLOG_INDICATORS: List[str] = [
    "blog",
    "medium.com",
    "substack.com",
    "wordpress.com",
    "blogspot.com",
]

_SOCIAL_INDICATORS: List[str] = [
    "twitter.com",
    "x.com",
    "facebook.com",
    "reddit.com",
    "tiktok.com",
    "instagram.com",
    "youtube.com",
]

# Base credibility scores per source type (heuristic, not calibrated).
_BASE_SCORES: Dict[str, float] = {
    "government": 0.75,
    "academic": 0.75,
    "academic_journal": 0.80,
    "international_org": 0.75,
    "wire_service": 0.70,
    "established_news": 0.65,
    "organization": 0.55,
    "encyclopedia": 0.50,
    "academic_preprint": 0.55,
    "blog": 0.30,
    "social_media": 0.20,
    "unknown": 0.40,
}

# Primary-source types (original data / authoritative body).
_PRIMARY_TYPES = frozenset(
    {"government", "academic", "international_org", "academic_journal"}
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_domain(url: str) -> str:
    """Extract a normalised domain from *url* (strips ``www.`` prefix)."""
    try:
        parsed = urlparse(url)
        return parsed.netloc.lower().replace("www.", "")
    except Exception:
        return ""


def _classify_source_type(url: str) -> str:
    """Return a human-readable source-type label for *url*."""
    domain = _get_domain(url)

    for pattern, stype in KNOWN_SOURCE_TYPES.items():
        if pattern in domain or domain.endswith(pattern):
            return stype

    for indicator in _BLOG_INDICATORS:
        if indicator in domain:
            return "blog"

    for indicator in _SOCIAL_INDICATORS:
        if indicator in domain:
            return "social_media"

    return "unknown"


def _calculate_recency_score(publish_date: str) -> float:
    """Return a ``[0, 1]`` score reflecting how recent *publish_date* is.

    Unknown or unparseable dates receive a conservative ``0.3``.
    """
    if not publish_date:
        return 0.3

    _FORMATS = [
        "%Y-%m-%d",
        "%Y-%m-%dT%H:%M:%S",
        "%B %d, %Y",
        "%d %B %Y",
        "%Y/%m/%d",
    ]

    try:
        pub_dt = None
        for fmt in _FORMATS:
            try:
                pub_dt = datetime.strptime(publish_date.strip()[:19], fmt)
                break
            except ValueError:
                continue

        if pub_dt is None:
            return 0.3

        days_old = max((datetime.utcnow() - pub_dt).days, 0)

        if days_old <= 1:
            return 1.0
        elif days_old <= 7:
            return 0.9
        elif days_old <= 30:
            return 0.8
        elif days_old <= 90:
            return 0.6
        elif days_old <= 365:
            return 0.4
        else:
            return 0.2
    except Exception:
        return 0.3


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def assess_source(
    article: SourceArticle,
    all_articles: List[SourceArticle],
) -> SourceCredibility:
    """Assess the credibility of a single *article*.

    Parameters
    ----------
    article:
        The article to score.
    all_articles:
        The full set of articles collected for the current claim.  Used to
        measure cross-source corroboration (how many *distinct* domains
        besides *article*'s own domain are present).

    Returns
    -------
    A :class:`SourceCredibility` instance with all assessment fields
    populated.
    """
    domain = _get_domain(article.url)
    source_type = _classify_source_type(article.url)
    recency = _calculate_recency_score(article.publish_date)

    # Corroboration: count distinct domains that are *not* this article's domain.
    other_domains = {
        _get_domain(other.url)
        for other in all_articles
        if _get_domain(other.url) and _get_domain(other.url) != domain
    }
    corroboration = len(other_domains)

    is_primary = source_type in _PRIMARY_TYPES

    # Composite score ---------------------------------------------------
    base = _BASE_SCORES.get(source_type, 0.40)
    corr_bonus = min(corroboration * 0.03, 0.15)  # up to +0.15
    recency_bonus = recency * 0.10
    score = min(base + corr_bonus + recency_bonus, 1.0)

    # Human-readable explanation ----------------------------------------
    recency_label = (
        "recent" if recency > 0.7 else ("older" if recency < 0.4 else "moderate")
    )
    explanation_parts = [
        f"Source type: {source_type}",
        f"Domain: {domain}",
        f"{'Primary' if is_primary else 'Secondary'} source",
        f"Recency: {recency_label}",
        f"Corroborated by {corroboration} other source(s)",
    ]
    explanation = ". ".join(explanation_parts)

    return SourceCredibility(
        url=article.url,
        domain=domain,
        source_type=source_type,
        is_primary=is_primary,
        recency_score=recency,
        corroboration_count=corroboration,
        credibility_score=score,
        explanation=explanation,
    )


def assess_all_sources(
    articles: List[SourceArticle],
) -> List[SourceCredibility]:
    """Assess credibility for every article in *articles*.

    Each article's score takes the full list into account for corroboration.
    """
    return [assess_source(article, articles) for article in articles]
