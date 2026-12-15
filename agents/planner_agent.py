"""Planner agent: analyzes the request and produces an execution plan."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import AgentState, PlannerOutput
from services.llm_service import LLMService
from utils.helpers import utc_now_iso

logger = logging.getLogger(__name__)


PLANNER_SYSTEM_PROMPT = """You are the Planner Agent in OmniAgent AI, a multi-agent system.
Your job is to analyze the user's request and produce a precise execution plan.

Responsibilities:
- Identify task_type (research, coding, debugging, resume_analysis, document_analysis, business_plan, content_writing, data_analysis, general).
- Assess complexity (simple, moderate, complex).
- Break complex work into clear subtasks.
- Decide whether research, document evidence, or data analysis is needed.
- Choose which agents/tools are needed.
- Do NOT solve the task yourself. Only plan.

Rules:
- If the user asks for current/latest/web information, set requires_research=true.
- If uploaded document text is provided and the request references it, set requires_documents=true.
- If CSV/data profile is provided or the user asks for data analysis, set requires_data_analysis=true.
- Keep plan actionable and minimal.
- selected_agents should usually include planner, execution, reviewer and include research when needed.
- Return structured output only.
"""


def _heuristic_plan(state: AgentState) -> PlannerOutput:
    """Fallback plan when LLM planning fails."""
    request = (state.get("user_request") or "").lower()
    has_doc = bool(state.get("document_text"))
    has_data = bool(state.get("data_profile"))
    requires_research = any(k in request for k in ["latest", "current", "news", "trend", "research", "compare", "who is", "what is"])
    task_type = "general"
    if has_data or any(k in request for k in ["csv", "data", "chart", "trend", "analy"]):
        task_type = "data_analysis"
    elif has_doc and any(k in request for k in ["resume", "cv"]):
        task_type = "resume_analysis"
    elif has_doc or "pdf" in request or "document" in request:
        task_type = "document_analysis"
    elif any(k in request for k in ["bug", "error", "debug", "traceback"]):
        task_type = "debugging"
    elif any(k in request for k in ["code", "function", "script", "api", "implement"]):
        task_type = "coding"
    elif any(k in request for k in ["business plan", "startup", "go-to-market", "gtm"]):
        task_type = "business_plan"
    elif any(k in request for k in ["blog", "post", "article", "content", "write"]):
        task_type = "content_writing"
    elif requires_research:
        task_type = "research"

    plan = []
    step_id = 1
    if requires_research:
        plan.append({"id": step_id, "description": "Gather relevant web information and sources.", "agent": "research", "tool": "web_search"})
        step_id += 1
    plan.append({"id": step_id, "description": "Produce the requested output using available context.", "agent": "execution", "tool": "none"})
    step_id += 1
    plan.append({"id": step_id, "description": "Review output for correctness and completeness.", "agent": "reviewer", "tool": "none"})

    selected = ["planner"] + (["research"] if requires_research else []) + ["execution", "reviewer"]
    return PlannerOutput(
        task_type=task_type,  # type: ignore[arg-type]
        complexity="moderate" if len(plan) > 2 else "simple",
        requires_research=requires_research,
        requires_documents=has_doc,
        requires_data_analysis=has_data,
        plan=[p for p in plan],  # type: ignore[list-item]
        subtasks=[p["description"] for p in plan],
        selected_agents=selected,
        notes="Fallback heuristic plan used.",
    )


def planner_node(state: AgentState, llm_service: LLMService) -> AgentState:
    """LangGraph node: create a structured plan."""
    logger.info("Planner agent running")
    request = state.get("user_request", "").strip()
    doc_present = bool(state.get("document_text"))
    data_present = bool(state.get("data_profile"))
    history = state.get("chat_history_text", "")

    prompt = (
        f"User request:\n{request}\n\n"
        f"Uploaded document present: {doc_present}\n"
        f"Data profile present: {data_present}\n"
        f"Conversation context (recent):\n{history or '(none)'}\n\n"
        "Create the plan."
    )

    try:
        result = llm_service.invoke_structured(
            [SystemMessage(content=PLANNER_SYSTEM_PROMPT), HumanMessage(content=prompt)],
            PlannerOutput,
            temperature=0.1,
        )
    except Exception as exc:
        logger.warning("Planner LLM failed, using heuristic plan: %s", exc)
        result = _heuristic_plan(state)
        err = list(state.get("errors", []))
        err.append(f"Planner fallback used: {exc}")
        state["errors"] = err

    # Ensure required downstream steps exist
    plan_dicts = [step.model_dump() for step in result.plan]
    if not any(s.get("agent") == "execution" for s in plan_dicts):
        plan_dicts.append({"id": len(plan_dicts) + 1, "description": "Execute the task.", "agent": "execution", "tool": "none"})
    if not any(s.get("agent") == "reviewer" for s in plan_dicts):
        plan_dicts.append({"id": len(plan_dicts) + 1, "description": "Review the final output.", "agent": "reviewer", "tool": "none"})

    agent_outputs = dict(state.get("agent_outputs", {}))
    agent_outputs["planner"] = result.model_dump()

    events = list(state.get("agent_events", []))
    events.append(
        {
            "agent": "Planner",
            "status": "completed",
            "message": f"Planned {len(plan_dicts)} step(s) for task_type={result.task_type}.",
            "timestamp": utc_now_iso(),
        }
    )

    return {
        **state,
        "task_type": result.task_type,
        "planner_output": result.model_dump(),
        "plan": plan_dicts,
        "subtasks": result.subtasks or [p["description"] for p in plan_dicts],
        "requires_research": bool(result.requires_research),
        "requires_data_analysis": bool(result.requires_data_analysis),
        "next_agent": "research" if result.requires_research else "execution",
        "status": "planned",
        "agent_outputs": agent_outputs,
        "agent_events": events,
    }
