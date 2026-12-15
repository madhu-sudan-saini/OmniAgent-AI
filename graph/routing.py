"""Routing functions for the LangGraph workflow."""

from __future__ import annotations

from graph.state import AgentState


def route_after_planner(state: AgentState) -> str:
    """Route from planner to research or execution."""
    if state.get("requires_research"):
        return "research"
    return "execution"


def route_after_review(state: AgentState) -> str:
    """Route from reviewer to next node or end."""
    if state.get("approved"):
        return "end"
    next_agent = state.get("next_agent", "end")
    if next_agent in {"planner", "research", "execution"}:
        # Safety: don't loop forever
        if int(state.get("revision_count", 0)) > int(state.get("max_revisions", 2)):
            return "end"
        return next_agent
    return "end"
