"""Reviewer agent: validates execution output and routes revisions if needed."""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import AgentState, ReviewOutput
from services.llm_service import LLMService
from utils.helpers import truncate_text, utc_now_iso

logger = logging.getLogger(__name__)


REVIEWER_SYSTEM_PROMPT = """You are the Reviewer Agent in OmniAgent AI.
Your job is to critically evaluate the Execution Agent's output.

Check for:
- Relevance to the user's request
- Completeness against the plan/subtasks
- Factual consistency with provided research/document/data context
- Clarity and formatting
- Obvious mistakes, missing steps, or unsupported claims

Rules:
- Approve when the answer is good enough for the user.
- If revision is needed, specify concrete required fixes.
- Route to 'research' only if missing evidence is the main issue and research is appropriate.
- Route to 'execution' for quality/completeness/formatting fixes.
- Route to 'end' when approved or when no meaningful fix is possible.
- Be strict but practical. Do not demand perfection.
Return structured output only.
"""


def _heuristic_review(state: AgentState) -> ReviewOutput:
    """Fallback review if LLM review fails."""
    output = (state.get("execution_output") or "").strip()
    request = (state.get("user_request") or "").strip()
    issues = []
    if not output:
        issues.append("Execution output is empty.")
    if len(output) < 80 and len(request) > 40:
        issues.append("Output is too short for the request.")
    if "error" in output.lower() and "llm call failed" in output.lower():
        issues.append("Execution reported an LLM failure.")
    approved = len(issues) == 0
    return ReviewOutput(
        approved=approved,
        score=8 if approved else 4,
        issues=issues,
        required_fixes=["Regenerate a complete answer addressing the request."] if issues else [],
        final_feedback="Looks acceptable." if approved else "Needs another pass.",
        route_to="end" if approved else "execution",
    )


def reviewer_node(state: AgentState, llm_service: LLMService) -> AgentState:
    """LangGraph node: review output and decide next route."""
    logger.info("Reviewer agent running")
    request = state.get("user_request", "")
    plan = state.get("plan", [])
    research_notes = state.get("research_notes", "")
    execution_output = state.get("execution_output", "")
    document_text = state.get("document_text", "")
    revision_count = int(state.get("revision_count", 0))
    max_revisions = int(state.get("max_revisions", 2))

    prompt = (
        f"User request:\n{request}\n\n"
        f"Plan:\n{plan}\n\n"
        f"Research notes:\n{truncate_text(research_notes, 4000) or '(none)'}\n\n"
        f"Document context present: {bool(document_text)}\n"
        f"Revision count: {revision_count} / max {max_revisions}\n\n"
        f"Execution output:\n{truncate_text(execution_output, 12000)}\n\n"
        "Review this output."
    )

    try:
        result = llm_service.invoke_structured(
            [SystemMessage(content=REVIEWER_SYSTEM_PROMPT), HumanMessage(content=prompt)],
            ReviewOutput,
            temperature=0.1,
        )
    except Exception as exc:
        logger.warning("Reviewer LLM failed, using heuristic review: %s", exc)
        result = _heuristic_review(state)
        err = list(state.get("errors", []))
        err.append(f"Reviewer fallback used: {exc}")
        state["errors"] = err

    # Enforce revision limit
    if not result.approved and revision_count >= max_revisions:
        result.approved = True
        result.route_to = "end"
        result.final_feedback = (
            (result.final_feedback + " ").strip()
            + "Revision limit reached; returning best available answer."
        ).strip()

    # Guard invalid routes
    if result.route_to not in {"planner", "research", "execution", "end"}:
        result.route_to = "execution" if not result.approved else "end"

    next_agent = "end" if result.approved or result.route_to == "end" else result.route_to
    if next_agent == "research" and not state.get("requires_research"):
        # No research configured/requested; send back to execution instead.
        next_agent = "execution"

    # Increment revision count when sending back for another pass.
    new_revision_count = revision_count
    if next_agent in {"planner", "research", "execution"} and not result.approved:
        new_revision_count = revision_count + 1

    agent_outputs = dict(state.get("agent_outputs", {}))
    agent_outputs["reviewer"] = result.model_dump()

    events = list(state.get("agent_events", []))
    status = "approved" if result.approved else "revision_requested"
    events.append(
        {
            "agent": "Reviewer",
            "status": status,
            "message": result.final_feedback or ("Approved." if result.approved else "Revision requested."),
            "timestamp": utc_now_iso(),
        }
    )

    final_response = state.get("final_response", "")
    if result.approved:
        final_response = state.get("execution_output", "")

    return {
        **state,
        "review_output": result.model_dump(),
        "review_feedback": "\n".join(result.required_fixes) or result.final_feedback,
        "approved": bool(result.approved),
        "revision_count": new_revision_count,
        "next_agent": next_agent,
        "status": "approved" if result.approved else "needs_revision",
        "agent_outputs": agent_outputs,
        "agent_events": events,
        "final_response": final_response,
    }
