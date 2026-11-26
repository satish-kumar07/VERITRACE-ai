"""Web search service with DuckDuckGo (ddgs) and SerpAPI support."""
import asyncio
from typing import List, Optional
from urllib.parse import urlparse

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.models import SourceArticle
from app.services.article_extractor import extract_from_url, is_safe_url

logger = get_logger(__name__)


class SearchProvider:
    """Base search provider interface."""

    async def search(self, query: str, max_results: int = 10) -> List[dict]:
        raise NotImplementedError


class DuckDuckGoProvider(SearchProvider):
    """DuckDuckGo search using ddgs / duckduckgo-search."""

    async def search(self, query: str, max_results: int = 10) -> List[dict]:
        results = []
        # Attempt ddgs first, fallback to duckduckgo_search
        try:
            try:
                from ddgs import DDGS
            except ImportError:
                from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results):
                    results.append(
                        {
                            "url": r.get("href", "") or r.get("link", ""),
                            "title": r.get("title", ""),
                            "snippet": r.get("body", "") or r.get("snippet", ""),
                        }
                    )
            return results
        except Exception as e:
            logger.error(f"DuckDuckGo search error for '{query}': {e}")
            return []


class SerpAPIProvider(SearchProvider):
    """SerpAPI search provider."""

    async def search(self, query: str, max_results: int = 10) -> List[dict]:
        if not settings.SERPAPI_KEY:
            logger.warning("SerpAPI key not configured")
            return []
        try:
            import httpx

            async with httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT) as client:
                resp = await client.get(
                    "https://serpapi.com/search",
                    params={
                        "q": query,
                        "api_key": settings.SERPAPI_KEY,
                        "num": max_results,
                        "engine": "google",
                    },
                )
                data = resp.json()
                results = []
                for r in data.get("organic_results", []):
                    results.append(
                        {
                            "url": r.get("link", ""),
                            "title": r.get("title", ""),
                            "snippet": r.get("snippet", ""),
                        }
                    )
                return results
        except Exception as e:
            logger.error(f"SerpAPI search error: {e}")
            return []


def get_search_provider() -> SearchProvider:
    """Get configured search provider."""
    name = settings.SEARCH_PROVIDER.lower()
    if name == "serpapi" and settings.SERPAPI_KEY:
        return SerpAPIProvider()
    return DuckDuckGoProvider()


async def search_and_extract(
    query: str,
    max_results: Optional[int] = None,
    extract_content: bool = True,
) -> List[SourceArticle]:
    """Search the web and extract content from results."""
    if max_results is None:
        max_results = settings.SEARCH_MAX_RESULTS

    provider = get_search_provider()
    logger.info(f"Searching: '{query}' (max {max_results} results)")

    search_results = await provider.search(query, max_results)
    if not search_results:
        logger.warning(f"No search results for: '{query}'")
        return []

    articles: List[SourceArticle] = []
    seen_urls: set = set()

    for result in search_results:
        url = result.get("url", "")
        if not url or url in seen_urls or not is_safe_url(url):
            continue
        seen_urls.add(url)

        if extract_content:
            article = await extract_from_url(url)
            if article and article.text:
                articles.append(article)
            elif result.get("snippet"):
                articles.append(
                    SourceArticle(
                        url=url,
                        title=result.get("title", ""),
                        publisher=urlparse(url).netloc.replace("www.", ""),
                        text=result.get("snippet", ""),
                    )
                )
        else:
            articles.append(
                SourceArticle(
                    url=url,
                    title=result.get("title", ""),
                    publisher=urlparse(url).netloc.replace("www.", ""),
                    text=result.get("snippet", ""),
                )
            )

    logger.info(f"Retrieved {len(articles)} articles for query: '{query}'")
    return articles


async def deduplicate_articles(
    articles: List[SourceArticle],
) -> List[SourceArticle]:
    """Remove duplicate articles based on normalised URL."""
    if not articles:
        return []

    seen: set = set()
    unique: List[SourceArticle] = []
    for article in articles:
        domain = urlparse(article.url).netloc.replace("www.", "")
        path = urlparse(article.url).path.rstrip("/")
        key = f"{domain}{path}"
        if key not in seen:
            seen.add(key)
            unique.append(article)
    return unique
