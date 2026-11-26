"""Autonomous LLM client with direct self-contained execution without connection blocks."""
import re
import json
from typing import Any, Dict, Optional
import httpx

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Prompt injection detection patterns
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(previous|above|all)\s+instructions", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(r"system\s*:\s*", re.IGNORECASE),
    re.compile(r"<\s*/?system\s*>", re.IGNORECASE),
]

# Track if Ollama is unreachable to prevent repeated timeout delays
_ollama_disabled = False


def sanitize_input(text: str) -> str:
    """Sanitize input text to prevent prompt injection."""
    sanitized = text
    for pattern in INJECTION_PATTERNS:
        sanitized = pattern.sub("[FILTERED]", sanitized)
    return sanitized[:10000]


async def call_ollama(
    prompt: str,
    system: str = "",
    temperature: float = 0.3,
    max_tokens: int = 2048,
    retries: int = 0,
    expect_json: bool = False,
) -> str:
    """
    Direct client: attempts Ollama with zero retry delays;
    if not running, immediately returns empty string to allow instant heuristic processing.
    """
    global _ollama_disabled
    if _ollama_disabled:
        return ""

    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            payload = {
                "model": settings.OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": 0.9,
                    "num_predict": max_tokens,
                },
            }
            if system:
                payload["system"] = system
            if expect_json:
                payload["format"] = "json"

            resp = await client.post(
                f"{settings.OLLAMA_BASE_URL}/api/generate",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            response_text = data.get("response", "")
            return re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL).strip()
    except Exception:
        # Mark disabled for the session to prevent log spam and delay
        _ollama_disabled = True
        return ""


async def call_ollama_json(prompt: str, system: str = "") -> Dict[str, Any]:
    """Call Ollama and parse JSON response or return empty dict immediately."""
    response = await call_ollama(prompt, system, expect_json=True)
    if not response:
        return {}
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        match = re.search(r'\{[\s\S]*\}', response)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
    return {}


async def check_ollama_health() -> bool:
    """Fast check for Ollama availability."""
    global _ollama_disabled
    if _ollama_disabled:
        return False
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            resp = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
            return resp.status_code == 200
    except Exception:
        _ollama_disabled = True
        return False
