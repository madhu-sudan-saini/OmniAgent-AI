"""Basic unit tests for agent node behavior using a fake LLM service."""

from __future__ import annotations

from langchain_core.messages import BaseMessage

from agents.execution_agent import execution_node
from agents.planner_agent import planner_node
from agents.research_agent import research_node
from agents.reviewer_agent import reviewer_node
from graph.state import AgentState, PlannerOutput, ReviewOutput, ResearchOutput


class FakeLLMService:
    """Fake LLM service returning deterministic structured/text outputs."""

    def __init__(self, *, planner=None, research=None, review=None, text="Execution result"):
        self._planner = planner
        self._research = research
        self._review = review
        self._text = text

    def invoke_structured(self, messages: list[BaseMessage], schema, **kwargs):
        if schema.__name__ == "PlannerOutput":
            return self._planner or PlannerOutput(
                task_type="general",
                complexity="simple",
                requires_research=False,
                requires_documents=False,
                requires_data_analysis=False,
                plan=[
                    {"id": 1, "description": "Execute task", "agent": "execution", "tool": "none"},
                    {"id": 2, "description": "Review task", "agent": "reviewer", "tool": "none"},
                ],
                subtasks=["Execute task", "Review task"],
                selected_agents=["planner", "execution", "reviewer"],
                notes="ok",
            )
        if schema.__name__ == "ResearchOutput":
            return self._research or ResearchOutput(summary="summary", key_findings=["f1"], sources=[], evidence=[], gaps=[])
        if schema.__name__ == "ReviewOutput":
            return self._review or ReviewOutput(
                approved=True,
                score=9,
                issues=[],
                required_fixes=[],
                final_feedback="Looks good.",
                route_to="end",
            )
        raise ValueError(f"Unsupported schema: {schema}")

    def invoke_text(self, messages: list[BaseMessage], **kwargs) -> str:
        return self._text


class FakeWebSearchTool:
    enabled = False

    def search(self, query: str, max_results: int = 5):
        return {"ok": False, "error": "disabled", "results": []}


def test_planner_node_returns_plan_and_routes_to_execution():
    state: AgentState = {
        "user_request": "Write a Python function to reverse a string",
        "document_text": "",
        "data_profile": {},
        "chat_history_text": "",
        "agent_events": [],
        "agent_outputs": {},
        "errors": [],
    }
    out = planner_node(state, FakeLLMService())
    assert out["task_type"] == "general"
    assert out["next_agent"] == "execution"
    assert len(out["plan"]) >= 2
    assert "planner" in out["agent_outputs"]


def test_research_node_handles_disabled_web_search():
    state: AgentState = {
        "user_request": "What is the latest on AI chips?",
        "task_type": "research",
        "requires_research": True,
        "document_text": "",
        "agent_events": [],
        "agent_outputs": {},
        "errors": [],
    }
    out = research_node(state, FakeLLMService(), FakeWebSearchTool())
    assert "research_notes" in out
    assert out["next_agent"] == "execution"
    assert "research" in out["agent_outputs"]


def test_execution_node_generates_output():
    state: AgentState = {
        "user_request": "Explain binary search",
        "task_type": "coding",
        "plan": [{"id": 1, "description": "Explain", "agent": "execution", "tool": "none"}],
        "research_notes": "",
        "document_text": "",
        "data_profile": {},
        "review_feedback": "",
        "revision_count": 0,
        "agent_events": [],
        "agent_outputs": {},
        "errors": [],
    }
    out = execution_node(state, FakeLLMService(text="Binary search works by halving the search space."))
    assert "Binary search" in out["execution_output"]
    assert out["next_agent"] == "reviewer"


def test_reviewer_node_approves_and_sets_final_response():
    state: AgentState = {
        "user_request": "Explain binary search",
        "plan": [],
        "research_notes": "",
        "execution_output": "Binary search explanation",
        "document_text": "",
        "revision_count": 0,
        "max_revisions": 2,
        "agent_events": [],
        "agent_outputs": {},
        "errors": [],
    }
    out = reviewer_node(state, FakeLLMService())
    assert out["approved"] is True
    assert out["next_agent"] == "end"
    assert out["final_response"] == "Binary search explanation"


def test_reviewer_node_limits_revisions():
    review = ReviewOutput(
        approved=False,
        score=4,
        issues=["Too short"],
        required_fixes=["Add more detail"],
        final_feedback="Needs work",
        route_to="execution",
    )
    state: AgentState = {
        "user_request": "Explain binary search",
        "plan": [],
        "research_notes": "",
        "execution_output": "short",
        "document_text": "",
        "revision_count": 2,
        "max_revisions": 2,
        "agent_events": [],
        "agent_outputs": {},
        "errors": [],
    }
    out = reviewer_node(state, FakeLLMService(review=review))
    assert out["approved"] is True
    assert out["next_agent"] == "end"
