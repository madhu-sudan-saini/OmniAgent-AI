"""Tests for workflow routing and graph assembly."""

from __future__ import annotations

from langchain_core.messages import BaseMessage

from graph.routing import route_after_planner, route_after_review
from graph.workflow import build_workflow, run_workflow
from graph.state import PlannerOutput, ResearchOutput, ReviewOutput
from config.settings import Settings


class FakeLLMService:
    """Deterministic fake LLM service used to build a workflow without API calls."""

    def __init__(self):
        self.calls = []

    def invoke_structured(self, messages: list[BaseMessage], schema, **kwargs):
        self.calls.append(schema.__name__)
        if schema.__name__ == "PlannerOutput":
            return PlannerOutput(
                task_type="research",
                complexity="moderate",
                requires_research=True,
                requires_documents=False,
                requires_data_analysis=False,
                plan=[
                    {"id": 1, "description": "Research topic", "agent": "research", "tool": "web_search"},
                    {"id": 2, "description": "Write answer", "agent": "execution", "tool": "none"},
                    {"id": 3, "description": "Review answer", "agent": "reviewer", "tool": "none"},
                ],
                subtasks=["Research topic", "Write answer", "Review answer"],
                selected_agents=["planner", "research", "execution", "reviewer"],
                notes="test",
            )
        if schema.__name__ == "ResearchOutput":
            return ResearchOutput(
                summary="Research summary",
                key_findings=["Finding 1"],
                sources=[{"title": "Example", "url": "https://example.com"}],
                evidence=["Evidence"],
                gaps=[],
            )
        if schema.__name__ == "ReviewOutput":
            return ReviewOutput(
                approved=True,
                score=9,
                issues=[],
                required_fixes=[],
                final_feedback="Approved",
                route_to="end",
            )
        raise ValueError(schema.__name__)

    def invoke_text(self, messages: list[BaseMessage], **kwargs) -> str:
        return "Final researched answer."


def test_route_after_planner():
    assert route_after_planner({"requires_research": True}) == "research"
    assert route_after_planner({"requires_research": False}) == "execution"


def test_route_after_review():
    assert route_after_review({"approved": True}) == "end"
    assert route_after_review({"approved": False, "next_agent": "execution", "revision_count": 0, "max_revisions": 2}) == "execution"
    assert route_after_review({"approved": False, "next_agent": "execution", "revision_count": 3, "max_revisions": 2}) == "end"


def test_build_and_run_workflow_with_monkeypatch(monkeypatch):
    # Patch LLMService and WebSearchTool used inside graph.workflow
    import graph.workflow as wf

    class DummyWebSearchTool:
        def __init__(self, settings):
            self.settings = settings
            self.enabled = False

        def search(self, query: str, max_results: int = 5):
            return {"ok": False, "error": "disabled in test", "results": []}

    monkeypatch.setattr(wf, "LLMService", lambda settings: FakeLLMService())
    monkeypatch.setattr(wf, "WebSearchTool", DummyWebSearchTool)

    settings = Settings(llm_provider="ollama", ollama_base_url="http://localhost:11434", ollama_model="llama3.2")
    app = build_workflow(settings)

    final_state = run_workflow(
        settings=settings,
        app=app,
        user_request="Research something",
        task_type="auto",
        conversation_history=[],
        uploaded_files=[],
        document_text="",
        data_profile=None,
        thread_id="test-thread",
    )

    assert final_state["approved"] is True
    assert final_state["final_response"] == "Final researched answer."
    assert final_state["next_agent"] == "end"
    assert "planner" in final_state["agent_outputs"]
    assert "reviewer" in final_state["agent_outputs"]
