"""Shared LangGraph state definitions for OmniAgent AI."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


TaskType = Literal[
    "research",
    "coding",
    "debugging",
    "resume_analysis",
    "document_analysis",
    "business_plan",
    "content_writing",
    "data_analysis",
    "general",
]


class PlanStep(BaseModel):
    """A single planned step."""

    id: int
    description: str
    agent: Literal["research", "execution", "reviewer"]
    tool: str = "none"


class PlannerOutput(BaseModel):
    """Structured output produced by the planner agent."""

    task_type: TaskType = "general"
    complexity: Literal["simple", "moderate", "complex"] = "simple"
    requires_research: bool = False
    requires_documents: bool = False
    requires_data_analysis: bool = False
    plan: list[PlanStep] = Field(default_factory=list)
    subtasks: list[str] = Field(default_factory=list)
    selected_agents: list[str] = Field(default_factory=lambda: ["planner", "execution", "reviewer"])
    notes: str = ""


class ResearchOutput(BaseModel):
    """Structured output produced by the research agent."""

    summary: str = ""
    key_findings: list[str] = Field(default_factory=list)
    sources: list[dict[str, str]] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class ReviewOutput(BaseModel):
    """Structured output produced by the reviewer agent."""

    approved: bool = False
    score: int = Field(default=0, ge=0, le=10)
    issues: list[str] = Field(default_factory=list)
    required_fixes: list[str] = Field(default_factory=list)
    final_feedback: str = ""
    route_to: Literal["planner", "research", "execution", "end"] = "end"


class AgentEvent(TypedDict, total=False):
    """Trace event for UI timeline."""

    agent: str
    status: str
    message: str
    timestamp: str


class AgentState(TypedDict, total=False):
    """Shared state passed through the LangGraph workflow."""

    # Input
    user_request: str
    task_type: TaskType
    conversation_history: list[dict[str, str]]
    uploaded_files: list[dict[str, Any]]
    document_text: str
    data_profile: dict[str, Any]
    chat_history_text: str

    # Planner
    plan: list[dict[str, Any]]
    planner_output: dict[str, Any]
    subtasks: list[str]
    requires_research: bool
    requires_data_analysis: bool

    # Research
    research_notes: str
    research_output: dict[str, Any]
    sources: list[dict[str, str]]

    # Execution
    execution_output: str
    execution_artifacts: dict[str, Any]

    # Review
    review_feedback: str
    review_output: dict[str, Any]
    approved: bool
    revision_count: int
    max_revisions: int

    # Routing / control
    next_agent: str
    status: str
    errors: list[str]
    agent_events: list[AgentEvent]
    agent_outputs: dict[str, Any]
    final_response: str
