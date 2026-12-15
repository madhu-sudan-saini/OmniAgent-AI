"""Tavily web search tool wrapper."""

from __future__ import annotations

import logging
from typing import Any

from config.settings import Settings

logger = logging.getLogger(__name__)


class WebSearchTool:
    """Performs web search via Tavily when configured."""

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def enabled(self) -> bool:
        return bool(self.settings.tavily_api_key)

    def search(self, query: str, max_results: int = 5) -> dict[str, Any]:
        """Search the web and return normalized results.

        Args:
            query: Search query.
            max_results: Maximum number of results.

        Returns:
            Dict with `results` list and metadata. Never raises for common API errors.
        """
        if not query.strip():
            return {"ok": False, "error": "Empty search query.", "results": []}
        if not self.enabled:
            return {
                "ok": False,
                "error": "TAVILY_API_KEY is not configured; web search skipped.",
                "results": [],
            }

        try:
            from tavily import TavilyClient
        except Exception as exc:  # pragma: no cover
            return {"ok": False, "error": f"Tavily client unavailable: {exc}", "results": []}

        try:
            client = TavilyClient(api_key=self.settings.tavily_api_key)
            response = client.search(
                query=query,
                max_results=max_results,
                include_answer=True,
                search_depth="advanced",
            )
            normalized: list[dict[str, str]] = []
            for item in response.get("results", []) or []:
                normalized.append(
                    {
                        "title": str(item.get("title", "")).strip(),
                        "url": str(item.get("url", "")).strip(),
                        "content": str(item.get("content", "")).strip(),
                        "score": str(item.get("score", "")),
                    }
                )
            return {
                "ok": True,
                "query": query,
                "answer": str(response.get("answer", "") or "").strip(),
                "results": normalized,
            }
        except Exception as exc:
            logger.exception("Web search failed")
            return {"ok": False, "error": f"Web search failed: {exc}", "results": []}


def format_search_results(search_response: dict[str, Any], limit: int = 5) -> str:
    """Format search results into a prompt-friendly string."""
    if not search_response.get("ok"):
        return f"Web search unavailable: {search_response.get('error', 'unknown error')}"
    lines: list[str] = []
    answer = search_response.get("answer")
    if answer:
        lines.append(f"Tavily summary: {answer}")
    for i, item in enumerate(search_response.get("results", [])[:limit], start=1):
        title = item.get("title") or "(no title)"
        url = item.get("url") or ""
        content = (item.get("content") or "").strip().replace("\n", " ")
        if len(content) > 500:
            content = content[:500] + "..."
        lines.append(f"[{i}] {title}\nURL: {url}\nSnippet: {content}")
    return "\n\n".join(lines) if lines else "No web results found."
