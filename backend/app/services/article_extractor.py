"""Enhanced Article extraction from URLs with SSRF protection, robots.txt check, paywall detection, and Playwright fallback."""
import asyncio
import re
import socket
from datetime import datetime
from typing import List, Optional
from urllib.parse import urlparse, urljoin
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.models import SourceArticle

logger = get_logger(__name__)

# Security: Blocked URL schemes and IP ranges
BLOCKED_SCHEMES = {"file", "ftp", "data", "javascript", "gopher", "mailto", "ssh"}
MAX_CONTENT_BYTES = 5 * 1024 * 1024  # 5 MB limit to prevent zip bombs/OOM

# In-memory caches for DNS safety and robots.txt to avoid repeated blocking lookups
_dns_safety_cache: dict[str, bool] = {}
_robots_cache: dict[str, Optional[RobotFileParser]] = {}

# Common Paywall / Access Denied Indicators
PAYWALL_INDICATORS = [
    "subscribe to read",
    "subscription required",
    "sign in to continue reading",
    "members-only story",
    "you have reached your limit of free articles",
    "this article is for subscribers only",
    "access denied",
    "please enable cookies and reload the page",
    "verify you are human",
]


def is_private_ip(ip_str: str) -> bool:
    """Check if an IP address belongs to a private, loopback, or link-local range."""
    import ipaddress
    try:
        ip = ipaddress.ip_address(ip_str)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
        )
    except ValueError:
        return True


def is_safe_url(url: str) -> bool:
    """Validate URL safety: scheme check and DNS resolution to prevent SSRF."""
    try:
        parsed = urlparse(url)
        if not parsed.scheme or parsed.scheme.lower() not in ("http", "https"):
            logger.warning(f"Rejected invalid URL scheme: {url}")
            return False

        hostname = parsed.hostname
        if not hostname:
            return False

        if hostname.lower() in ("localhost", "127.0.0.1", "::1"):
            return False

        if hostname.lower() in _dns_safety_cache:
            return _dns_safety_cache[hostname.lower()]

        # Resolve hostname to IPv4/IPv6 and check for private networks
        try:
            addr_info = socket.getaddrinfo(hostname, None)
            for item in addr_info:
                ip_addr = item[4][0]
                if is_private_ip(ip_addr):
                    logger.warning(f"SSRF defense: Blocked private IP {ip_addr} for {hostname}")
                    _dns_safety_cache[hostname.lower()] = False
                    return False
        except socket.gaierror:
            # If DNS cannot be resolved, reject URL
            logger.warning(f"Could not resolve host: {hostname}")
            _dns_safety_cache[hostname.lower()] = False
            return False

        _dns_safety_cache[hostname.lower()] = True
        return True
    except Exception as e:
        logger.error(f"URL validation error: {e}")
        return False


async def can_fetch_robots(url: str, user_agent: str = "VeriTraceBot/1.0") -> bool:
    """Respect robots.txt asynchronously with domain caching and fast timeout."""
    try:
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()
        if netloc in _robots_cache:
            rp = _robots_cache[netloc]
            return True if rp is None else rp.can_fetch(user_agent, url)

        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        rp = RobotFileParser()
        try:
            async with httpx.AsyncClient(timeout=1.5, follow_redirects=True) as client:
                resp = await client.get(robots_url)
                if resp.status_code == 200 and resp.text:
                    rp.parse(resp.text.splitlines())
                    _robots_cache[netloc] = rp
                    return rp.can_fetch(user_agent, url)
        except Exception:
            pass
        _robots_cache[netloc] = None
        return True
    except Exception:
        return True


def detect_paywall(html_text: str, extracted_text: str) -> bool:
    """Detect if the page is behind a paywall, gate, or CAPTCHA."""
    lower_html = html_text.lower()
    lower_text = extracted_text.lower()

    if len(lower_text) < 250:
        for indicator in PAYWALL_INDICATORS:
            if indicator in lower_html or indicator in lower_text:
                return True
    return False


async def try_playwright_extraction(url: str) -> Optional[str]:
    """Optional Playwright fallback for JavaScript-rendered SPAs."""
    try:
        from playwright.async_api import async_playwright
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
            page = await context.new_page()
            await page.goto(url, wait_until="networkidle", timeout=15000)
            content = await page.content()
            await browser.close()
            return content
    except ImportError:
        logger.debug("Playwright not installed; skipping JS-rendered browser fallback.")
        return None
    except Exception as e:
        logger.debug(f"Playwright rendering failed for {url}: {e}")
        return None


async def extract_from_url(url: str, use_playwright_fallback: bool = True) -> Optional[SourceArticle]:
    """
    Safely extract article title, body, author, publisher, date, canonical URL,
    and metadata links using Trafilatura with BeautifulSoup & optional Playwright fallbacks.
    """
    if not is_safe_url(url):
        logger.warning(f"Blocked unsafe URL: {url}")
        return None

    if not await can_fetch_robots(url):
        logger.warning(f"Robots.txt disallows scraping for {url}")
        return None

    raw_html = ""
    canonical_url = url
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
    }

    # Fetch with HTTPX enforcing fast timeout, redirect validation and content-size limit
    try:
        timeout = httpx.Timeout(float(settings.REQUEST_TIMEOUT), connect=3.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, max_redirects=5) as client:
            resp = await client.get(url, headers=headers)
            # Re-check canonical/redirected URL for SSRF
            if not is_safe_url(str(resp.url)):
                logger.warning(f"Redirected to unsafe URL: {resp.url}")
                return None
            canonical_url = str(resp.url)

            # Enforce max content bytes limit
            if len(resp.content) > MAX_CONTENT_BYTES:
                logger.warning(f"Content too large ({len(resp.content)} bytes): {url}")
                return None

            raw_html = resp.text
    except Exception as e:
        if use_playwright_fallback:
            logger.warning(f"HTTPX fetch failed for {url}: {e}. Trying Playwright...")
            raw_html = await try_playwright_extraction(url) or ""
        else:
            logger.debug(f"HTTPX fetch failed for {url}: {e}")

    if not raw_html:
        logger.warning(f"Failed to fetch content from: {url}")
        return None

    # Step 1: Single-pass Trafilatura Extraction (Primary)
    article_text = ""
    title = ""
    author = ""
    publish_date = ""
    publisher = urlparse(canonical_url).netloc.replace("www.", "")

    try:
        import trafilatura
        doc = trafilatura.bare_extraction(
            raw_html,
            url=canonical_url,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
            as_dict=True,
        )
        if isinstance(doc, dict):
            article_text = (doc.get("text") or "").strip()
            title = (doc.get("title") or "").strip()
            author = (doc.get("author") or "").strip()
            publish_date = (doc.get("date") or "").strip()
    except Exception as e:
        logger.debug(f"Trafilatura extraction exception: {e}")

    # Step 2: BeautifulSoup Fallback only if text or title is missing
    if not article_text or len(article_text) < 150 or not title:
        soup = BeautifulSoup(raw_html, "html.parser")

        canon_link = soup.find("link", rel="canonical")
        if canon_link and canon_link.get("href"):
            canonical_url = urljoin(canonical_url, canon_link["href"])

        if not title:
            og_title = soup.find("meta", property="og:title")
            twitter_title = soup.find("meta", property="twitter:title")
            if og_title and og_title.get("content"):
                title = og_title["content"].strip()
            elif twitter_title and twitter_title.get("content"):
                title = twitter_title["content"].strip()
            elif soup.title:
                title = soup.title.get_text(strip=True)

        if not author:
            for meta in soup.find_all("meta"):
                name = (meta.get("name", "") or meta.get("property", "")).lower()
                if "author" in name and meta.get("content"):
                    author = meta["content"].strip()
                    break

        if not publish_date:
            for meta in soup.find_all("meta"):
                name = (meta.get("name", "") or meta.get("property", "")).lower()
                if any(k in name for k in ("date", "published", "time")) and meta.get("content"):
                    publish_date = meta["content"].strip()
                    break

        if not article_text or len(article_text) < 150:
            paragraphs = [p.get_text(strip=True) for p in soup.find_all("p")]
            body_candidate = "\n\n".join(p for p in paragraphs if len(p) > 30)
            if len(body_candidate) > len(article_text):
                article_text = body_candidate

    # Check for Paywall or Access Restriction
    is_gated = detect_paywall(raw_html, article_text)
    if is_gated and len(article_text) < 200:
        logger.warning(f"Paywall or gate detected on {canonical_url}. Returning partial text with paywall warning.")

    return SourceArticle(
        url=canonical_url,
        title=title or publisher,
        publisher=publisher,
        author=author,
        publish_date=publish_date,
        text=article_text,
        fetch_timestamp=datetime.utcnow(),
    )


async def extract_from_text(text: str) -> SourceArticle:
    """Wrap raw text as a SourceArticle."""
    lines = text.strip().split("\n")
    title = lines[0][:100] if lines else "User-provided text"
    return SourceArticle(
        url="user-input",
        title=title,
        publisher="user-input",
        text=text,
    )
