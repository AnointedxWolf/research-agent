"""
Four research tools available to the agent loop in main.py.

Each function is called by name when Claude emits a tool_use block.
All are async; synchronous third-party calls use asyncio.to_thread() so
they don't block FastAPI's event loop.

Tool surface:
  search_wikipedia(query)           -- OpenSearch API, fast title+snippet list
  get_wikipedia_article(title)      -- Extract API, full plain text (capped 8 000 chars)
  web_search(query, max_results=5)  -- DuckDuckGo DDGS, returns error str on failure
  fetch_url(url)                    -- httpx GET, 50 KB cap, BS4 text strip
"""

import asyncio
import re

import httpx
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

# ── Wikipedia ─────────────────────────────────────────────────────────────────

WIKI_SEARCH_URL  = "https://en.wikipedia.org/w/api.php"
WIKI_EXTRACT_URL = "https://en.wikipedia.org/w/api.php"
ARTICLE_CAP      = 8_000   # characters — enough for synthesis, not a memory hog

# Wikipedia's API requires a descriptive User-Agent per their API etiquette policy.
# Requests without one get 403 Forbidden.
WIKI_HEADERS = {
    "User-Agent": "AIResearchAgent/1.0 (portfolio project; contact@example.com) httpx/python"
}


async def search_wikipedia(query: str) -> list[dict]:
    """Return up to 5 Wikipedia titles + snippets matching *query*.

    Uses the OpenSearch API — same endpoint that powers the Wikipedia search bar.
    Returns a list of {"title": str, "snippet": str} dicts.
    On any failure, returns an error dict so the agent can adapt.
    """
    params = {
        "action":   "opensearch",
        "search":   query,
        "limit":    5,
        "format":   "json",
        "namespace": 0,
    }
    try:
        async with httpx.AsyncClient(timeout=10, headers=WIKI_HEADERS) as client:
            resp = await client.get(WIKI_SEARCH_URL, params=params)
            resp.raise_for_status()
        data = resp.json()
        # OpenSearch format: [query, [titles], [descriptions], [urls]]
        titles       = data[1] if len(data) > 1 else []
        descriptions = data[2] if len(data) > 2 else []
        return [
            {"title": t, "snippet": d}
            for t, d in zip(titles, descriptions)
        ]
    except Exception as exc:
        return [{"error": f"Wikipedia search failed: {exc}"}]


async def get_wikipedia_article(title: str) -> dict:
    """Fetch the plain-text extract of a Wikipedia article by exact title.

    Uses the TextExtracts API with explaintext=true — returns clean prose,
    not wikitext markup. Capped at ARTICLE_CAP chars to keep the agent context
    from exploding on long articles like "History of the Roman Empire".
    """
    params = {
        "action":      "query",
        "prop":        "extracts",
        "explaintext": True,
        "titles":      title,
        "format":      "json",
        "exlimit":     1,
    }
    try:
        async with httpx.AsyncClient(timeout=15, headers=WIKI_HEADERS) as client:
            resp = await client.get(WIKI_EXTRACT_URL, params=params)
            resp.raise_for_status()
        data  = resp.json()
        pages = data.get("query", {}).get("pages", {})
        page  = next(iter(pages.values()))
        if "missing" in page:
            return {"error": f"Wikipedia article not found: {title!r}"}
        text = page.get("extract", "") or ""
        truncated = len(text) > ARTICLE_CAP
        return {
            "title":     page.get("title", title),
            "text":      text[:ARTICLE_CAP],
            "truncated": truncated,
        }
    except Exception as exc:
        return {"error": f"Wikipedia article fetch failed: {exc}"}


# ── DuckDuckGo web search ─────────────────────────────────────────────────────

async def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Search the web via DuckDuckGo and return up to *max_results* results.

    DuckDuckGo's library is synchronous, so it runs in a thread to avoid
    blocking the event loop. The DDG API can rate-limit or time out — on any
    failure this returns a list with a single error dict so the agent can
    try a rephrased query or fall back to Wikipedia rather than crashing.

    Returns: list of {"title": str, "url": str, "body": str}
    """
    def _sync_search():
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=max_results))

    try:
        results = await asyncio.to_thread(_sync_search)
        return [
            {"title": r.get("title", ""), "url": r.get("href", ""), "body": r.get("body", "")}
            for r in results
        ]
    except Exception as exc:
        return [{"error": f"DuckDuckGo search failed: {exc}. Try rephrasing or use Wikipedia."}]


# ── URL fetch + clean ─────────────────────────────────────────────────────────

FETCH_SIZE_CAP = 50_000   # bytes — stop reading after this to avoid huge pages
_URL_PATTERN   = re.compile(r"^https?://", re.IGNORECASE)

# Tags that are structural/noisy, not content
_STRIP_TAGS = {"script", "style", "nav", "header", "footer", "aside", "noscript"}


async def fetch_url(url: str) -> dict:
    """Fetch a URL and return stripped plain text (50 KB cap).

    Safety guardrails:
      - http/https only — rejects file://, data://, etc.
      - 10-second timeout so a slow host can't stall the agent loop
      - 50 KB read cap — large pages are truncated before parsing
      - script/style/nav/header/footer stripped by BeautifulSoup before returning text

    Returns: {"url": str, "text": str, "truncated": bool}
          or {"error": str}
    """
    if not _URL_PATTERN.match(url):
        return {"error": f"fetch_url only supports http/https URLs. Got: {url!r}"}

    try:
        async with httpx.AsyncClient(timeout=10, follow_redirects=True) as client:
            async with client.stream("GET", url) as resp:
                resp.raise_for_status()
                chunks = []
                total  = 0
                async for chunk in resp.aiter_bytes(chunk_size=4096):
                    chunks.append(chunk)
                    total += len(chunk)
                    if total >= FETCH_SIZE_CAP:
                        break
                raw = b"".join(chunks)
        truncated = total >= FETCH_SIZE_CAP
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup.find_all(_STRIP_TAGS):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        # Collapse runs of blank lines to single blank line
        text = re.sub(r"\n{3,}", "\n\n", text)
        return {"url": url, "text": text[:FETCH_SIZE_CAP], "truncated": truncated}
    except httpx.TimeoutException:
        return {"error": f"fetch_url timed out after 10s: {url}"}
    except httpx.HTTPStatusError as exc:
        return {"error": f"fetch_url got HTTP {exc.response.status_code}: {url}"}
    except Exception as exc:
        return {"error": f"fetch_url failed: {exc}"}


# ── Tool schema for Claude ────────────────────────────────────────────────────
# These dicts are passed as the `tools` parameter to client.messages.create().
# Claude reads the descriptions and input_schema to decide when and how to call each tool.

TOOLS = [
    {
        "name": "search_wikipedia",
        "description": (
            "Search Wikipedia for articles matching a query. Returns up to 5 titles and snippets. "
            "PREFERRED first step — Wikipedia is the most reliable source. "
            "Use this to find exact article titles before calling get_wikipedia_article."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_wikipedia_article",
        "description": (
            "Fetch the full plain-text content of a Wikipedia article by exact title. "
            "Use the title from search_wikipedia results to ensure a match. "
            "Returns up to 8 000 characters of article text."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Exact Wikipedia article title."},
            },
            "required": ["title"],
        },
    },
    {
        "name": "web_search",
        "description": (
            "Search the web via DuckDuckGo. Use for current events, recent data, or topics "
            "not well covered on Wikipedia. DuckDuckGo can be flaky — if it fails, "
            "try a rephrased query or fall back to Wikipedia. "
            "Returns titles, URLs, and short body snippets."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query":       {"type": "string",  "description": "Search query string."},
                "max_results": {"type": "integer", "description": "Max results (default 5, max 10)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_url",
        "description": (
            "Fetch and extract the plain text from a specific URL. "
            "Use this after web_search to read the full content of a promising result. "
            "http/https only. Returns up to 50 KB of cleaned text."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full http/https URL to fetch."},
            },
            "required": ["url"],
        },
    },
]

# Dispatch table — maps tool name → async function
TOOL_DISPATCH: dict = {
    "search_wikipedia":    search_wikipedia,
    "get_wikipedia_article": get_wikipedia_article,
    "web_search":          web_search,
    "fetch_url":           fetch_url,
}
