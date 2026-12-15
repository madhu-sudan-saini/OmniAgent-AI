"""Research agent: gathers web/document evidence for the task."""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import AgentState, ResearchOutput
from services.llm_service import LLMService
from tools.document_tool import build_document_evidence
from tools.web_search import WebSearchTool, format_search_results
from utils.helpers import truncate_text, utc_now_iso

logger = logging.getLogger(__name__)


RESEARCH_SYSTEM_PROMPT = """You are the Research Agent in OmniAgent AI.
Your job is to gather and synthesize evidence for the user's request.

Responsibilities:
- Use provided web search results and/or document evidence.
- Extract key facts relevant to the request.
- Note uncertainties and gaps.
- Provide source-aware findings.
- Do NOT fabricate sources or facts not present in evidence.
- If evidence is missing, say so clearly.

Return structured output only.
"""


def research_node(state: AgentState, llm_service: LLMService, web_search_tool: WebSearchTool) -> AgentState:
    """LangGraph node: collect and summarize research evidence."""
    logger.info("Research agent running")
    request = state.get("user_request", "").strip()
    task_type = state.get("task_type", "general")
    document_text = state.get("document_text", "")
    requires_research = bool(state.get("requires_research"))

    search_response = {"ok": False, "error": "Web search not requested.", "results": []}
    if requires_research:
        search_response = web_search_tool.search(request, max_results=5)

    web_evidence = format_search_results(search_response)
    doc_evidence = build_document_evidence(document_text, request) if document_text else "No uploaded document evidence."

    prompt = (
        f"Task type: {task_type}\n"
        f"User request:\n{request}\n\n"
        f"Web search evidence:\n{web_evidence}\n\n"
        f"Document evidence:\n{doc_evidence}\n\n"
        "Synthesize findings for the Execution Agent."
    )

    sources = []
    for item in search_response.get("results", [])[:5]:
        sources.append({"title": item.get("title", ""), "url": item.get("url", "")})

    try:
        result = llm_service.invoke_structured(
            [SystemMessage(content=RESEARCH_SYSTEM_PROMPT), HumanMessage(content=prompt)],
            ResearchOutput,
            temperature=0.1,
        )
        # Merge real sources (do not trust model-invented URLs)
        result.sources = sources or result.sources
        if not search_response.get("ok") and requires_research:
            gap_msg = f"Web search not used: {search_response.get('error')}"
            if gap_msg not in result.gaps:
                result.gaps.append(gap_msg)
    except Exception as exc:
        logger.warning("Research LLM failed, using fallback summary: %s", exc)
        summary_parts = []
        if search_response.get("ok"):
            summary_parts.append("Web search results were retrieved but LLM synthesis failed.")
            summary_parts.append(web_evidence)
        elif requires_research:
            summary_parts.append(f"Web search unavailable: {search_response.get('error')}")
        if document_text:
            summary_parts.append("Document evidence (excerpt):")
            summary_parts.append(truncate_text(doc_evidence, 2000))
        if not summary_parts:
            summary_parts.append("No external research evidence was collected.")
        result = ResearchOutput(
            summary="\n".join(summary_parts),
            key_findings=[],
            sources=sources,
            evidence=[truncate_text(web_evidence, 1500)] if search_response.get("ok") else [],
            gaps=[str(exc)],
        )
        err = list(state.get("errors", []))
        err.append(f"Research fallback used: {exc}")
        state["errors"] = err

    notes = format_research_notes(result)
    agent_outputs = dict(state.get("agent_outputs", {}))
    agent_outputs["research"] = result.model_dump()

    events = list(state.get("agent_events", []))
    events.append(
        {
            "agent": "Research",
            "status": "completed",
            "message": f"Collected {len(result.sources)} source(s) and {len(result.key_findings)} finding(s).",
            "timestamp": utc_now_iso(),
        }
    )

    return {
        **state,
        "research_output": result.model_dump(),
        "research_notes": notes,
        "sources": result.sources,
        "next_agent": "execution",
        "status": "researched",
        "agent_outputs": agent_outputs,
        "agent_events": events,
    }


def format_research_notes(result: ResearchOutput) -> str:
    """Render research output for downstream agents."""
    lines: list[str] = []
    if result.summary:
        lines.append("Summary:\n" + result.summary.strip())
    if result.key_findings:
        lines.append("\nKey findings:")
        for f in result.key_findings:
            lines.append(f"- {f}")
    if result.sources:
        lines.append("\nSources:")
        for s in result.sources:
            title = s.get("title") or "Source"
            url = s.get("url") or ""
            lines.append(f"- {title} {(' - ' + url) if url else ''}".strip())
    if result.gaps:
        lines.append("\nGaps / cautions:")
        for g in result.gaps:
            lines.append(f"- {g}")
    return "\n".join(lines).strip() or "No research notes."
