"""Execution agent: produces the main task output using plan and evidence."""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import AgentState
from services.llm_service import LLMService
from tools.data_analysis import dataframe_profile_to_text
from utils.helpers import truncate_text, utc_now_iso

logger = logging.getLogger(__name__)


EXECUTION_SYSTEM_PROMPT = """You are the Execution Agent in OmniAgent AI.
Your job is to produce the best possible answer or artifact for the user.

Use the planner output, research notes, document context, and data profile when available.
Follow the plan and satisfy the user's request directly.

Rules:
- Be accurate and explicit about assumptions.
- Do not claim you used web search or documents unless they were provided.
- For coding: provide clean, working code with brief usage notes.
- For debugging: identify root cause, fix, and explanation.
- For resume/document analysis: give structured, actionable feedback.
- For business plans: include practical sections (overview, market, product, GTM, ops, financials, risks).
- For data analysis: use the provided data profile; do not invent dataset values.
- For research: cite provided sources by name/URL when available.
- If information is missing, state what is missing.
- Format clearly in Markdown.
- Never instruct the system to execute untrusted code or shell commands automatically.
"""


def execution_node(state: AgentState, llm_service: LLMService) -> AgentState:
    """LangGraph node: generate the task result."""
    logger.info("Execution agent running")
    request = state.get("user_request", "").strip()
    task_type = state.get("task_type", "general")
    plan = state.get("plan", [])
    research_notes = state.get("research_notes", "")
    document_text = state.get("document_text", "")
    data_profile = state.get("data_profile")
    review_feedback = state.get("review_feedback", "")
    revision_count = int(state.get("revision_count", 0))

    data_profile_text = ""
    if isinstance(data_profile, dict) and data_profile:
        data_profile_text = dataframe_profile_to_text(data_profile)

    prompt_parts = [
        f"Task type: {task_type}",
        f"Revision count: {revision_count}",
        f"User request:\n{request}",
        "\nPlan:",
        "\n".join(f"- {s.get('id')}. [{s.get('agent')}] {s.get('description')}" for s in plan) or "- (no plan provided)",
    ]
    if research_notes:
        prompt_parts.append("\nResearch notes:\n" + truncate_text(research_notes, 6000))
    if document_text:
        prompt_parts.append("\nDocument context (extract):\n" + truncate_text(document_text, 8000))
    if data_profile_text:
        prompt_parts.append("\nData profile:\n" + data_profile_text)
    if review_feedback:
        prompt_parts.append(
            "\nReviewer feedback to address (revise the output accordingly):\n"
            + truncate_text(review_feedback, 3000)
        )

    prompt_parts.append(
        "\nProduce the final user-facing answer now. Include sections/headings when helpful."
    )
    prompt = "\n".join(prompt_parts)

    try:
        output = llm_service.invoke_text(
            [SystemMessage(content=EXECUTION_SYSTEM_PROMPT), HumanMessage(content=prompt)],
            temperature=0.3,
        )
    except Exception as exc:
        logger.exception("Execution agent failed")
        output = (
            "I couldn't generate a complete response because the LLM call failed.\n\n"
            f"Error: {exc}\n\n"
            "Please check your API key/model settings in `.env` or the app Settings panel and try again."
        )
        err = list(state.get("errors", []))
        err.append(f"Execution failed: {exc}")
        state["errors"] = err

    agent_outputs = dict(state.get("agent_outputs", {}))
    agent_outputs["execution"] = {
        "task_type": task_type,
        "revision_count": revision_count,
        "output_preview": output[:500],
    }

    events = list(state.get("agent_events", []))
    events.append(
        {
            "agent": "Execution",
            "status": "completed",
            "message": f"Generated output ({len(output)} chars).",
            "timestamp": utc_now_iso(),
        }
    )

    return {
        **state,
        "execution_output": output,
        "status": "executed",
        "next_agent": "reviewer",
        "agent_outputs": agent_outputs,
        "agent_events": events,
    }
