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

    @staticmethod
    def _sync_search(query: str, max_results: int) -> List[dict]:
        results = []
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

    async def search(self, query: str, max_results: int = 10) -> List[dict]:
        for attempt in range(2):
            try:
                res = await asyncio.to_thread(self._sync_search, query, max_results)
                if res:
                    return res
            except Exception as e:
                if attempt == 0:
                    logger.debug(f"DuckDuckGo attempt 1 failed for '{query}': {e}; retrying...")
                    await asyncio.sleep(0.3)
                else:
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
    scraped_cache: Optional[dict] = None,
    scrape_semaphore: Optional[asyncio.Semaphore] = None,
) -> List[SourceArticle]:
    """Search the web and concurrently extract content from results."""
    if max_results is None:
        max_results = settings.SEARCH_MAX_RESULTS

    provider = get_search_provider()
    logger.info(f"Searching: '{query}' (max {max_results} results)")

    search_results = await provider.search(query, max_results)
    if not search_results:
        logger.warning(f"No search results for: '{query}'")
        return []

    filtered_results = []
    seen_urls: set = set()
    for result in search_results:
        url = result.get("url", "")
        if not url or url in seen_urls or not is_safe_url(url):
            continue
        seen_urls.add(url)
        filtered_results.append(result)

    if not extract_content:
        return [
            SourceArticle(
                url=r["url"],
                title=r.get("title", ""),
                publisher=urlparse(r["url"]).netloc.replace("www.", ""),
                text=r.get("snippet", ""),
            )
            for r in filtered_results
        ]

    sem = scrape_semaphore or asyncio.Semaphore(8)

    async def _fetch_one(result: dict) -> Optional[SourceArticle]:
        url = result["url"]
        if scraped_cache is not None and url in scraped_cache:
            return scraped_cache[url]

        async with sem:
            if scraped_cache is not None and url in scraped_cache:
                return scraped_cache[url]
            article = await extract_from_url(url, use_playwright_fallback=False)
            if not (article and article.text):
                if result.get("snippet"):
                    article = SourceArticle(
                        url=url,
                        title=result.get("title", ""),
                        publisher=urlparse(url).netloc.replace("www.", ""),
                        text=result.get("snippet", ""),
                    )
                else:
                    article = None
            if scraped_cache is not None:
                scraped_cache[url] = article
            return article

    fetched = await asyncio.gather(*[_fetch_one(r) for r in filtered_results], return_exceptions=True)
    articles = [a for a in fetched if isinstance(a, SourceArticle)]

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
