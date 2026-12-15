"""LangGraph workflow assembly for OmniAgent AI."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from agents.execution_agent import execution_node
from agents.planner_agent import planner_node
from agents.research_agent import research_node
from agents.reviewer_agent import reviewer_node
from config.settings import Settings
from graph.routing import route_after_planner, route_after_review
from graph.state import AgentState
from services.llm_service import LLMService
from tools.web_search import WebSearchTool
from utils.helpers import utc_now_iso

logger = logging.getLogger(__name__)


def _safe_node(name: str, func):
    """Wrap a node to capture unexpected exceptions into state."""

    def wrapper(state: AgentState) -> AgentState:
        try:
            return func(state)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Node %s crashed", name)
            errors = list(state.get("errors", []))
            errors.append(f"{name} node error: {exc}")
            events = list(state.get("agent_events", []))
            events.append(
                {
                    "agent": name.capitalize(),
                    "status": "error",
                    "message": str(exc),
                    "timestamp": utc_now_iso(),
                }
            )
            # Fail safe: if execution/reviewer crashes, end with best message.
            final = state.get("final_response") or state.get("execution_output") or (
                f"The {name} agent encountered an error: {exc}"
            )
            return {
                **state,
                "errors": errors,
                "agent_events": events,
                "status": "error",
                "next_agent": "end",
                "approved": True if name == "reviewer" else state.get("approved", False),
                "final_response": final,
            }

    return wrapper


def build_workflow(settings: Settings, checkpointer: Any | None = None):
    """Build and compile the OmniAgent LangGraph workflow.

    Args:
        settings: Application settings.
        checkpointer: Optional LangGraph checkpointer. Defaults to MemorySaver.

    Returns:
        Compiled LangGraph app.
    """
    llm_service = LLMService(settings)
    web_search_tool = WebSearchTool(settings)

    graph = StateGraph(AgentState)

    graph.add_node("planner", _safe_node("planner", lambda s: planner_node(s, llm_service)))
    graph.add_node(
        "research",
        _safe_node("research", lambda s: research_node(s, llm_service, web_search_tool)),
    )
    graph.add_node("execution", _safe_node("execution", lambda s: execution_node(s, llm_service)))
    graph.add_node("reviewer", _safe_node("reviewer", lambda s: reviewer_node(s, llm_service)))

    graph.set_entry_point("planner")

    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {"research": "research", "execution": "execution"},
    )
    graph.add_edge("research", "execution")
    graph.add_edge("execution", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "planner": "planner",
            "research": "research",
            "execution": "execution",
            "end": END,
        },
    )

    compiled = graph.compile(checkpointer=checkpointer or MemorySaver())
    logger.info("Workflow compiled")
    return compiled


def run_workflow(
    *,
    settings: Settings,
    app: Any,
    user_request: str,
    task_type: str = "auto",
    conversation_history: list[dict[str, str]] | None = None,
    uploaded_files: list[dict[str, Any]] | None = None,
    document_text: str = "",
    data_profile: dict[str, Any] | None = None,
    thread_id: str = "default",
) -> AgentState:
    """Run the workflow and return the final state."""
    history = conversation_history or []
    history_text = "\n".join(
        f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history[-6:]
    )

    initial_state: AgentState = {
        "user_request": user_request,
        "task_type": "general" if task_type == "auto" else task_type,  # planner may override
        "conversation_history": history,
        "chat_history_text": history_text,
        "uploaded_files": uploaded_files or [],
        "document_text": document_text,
        "data_profile": data_profile or {},
        "plan": [],
        "subtasks": [],
        "research_notes": "",
        "sources": [],
        "execution_output": "",
        "review_feedback": "",
        "approved": False,
        "revision_count": 0,
        "max_revisions": settings.max_revisions,
        "status": "started",
        "errors": [],
        "agent_events": [
            {
                "agent": "System",
                "status": "started",
                "message": "Workflow started.",
                "timestamp": utc_now_iso(),
            }
        ],
        "agent_outputs": {},
        "final_response": "",
    }

    config = {"configurable": {"thread_id": thread_id}}
    final_state: AgentState = app.invoke(initial_state, config=config)

    # Ensure final response is populated
    if not final_state.get("final_response"):
        final_state["final_response"] = final_state.get("execution_output", "") or "No response generated."
    if not final_state.get("approved"):
        # If we ended due to limit/error, still return best effort.
        final_state["approved"] = bool(final_state.get("execution_output"))
    return final_state
