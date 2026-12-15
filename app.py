"""Streamlit frontend for OmniAgent AI."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from typing import Any

import streamlit as st

from config.settings import Settings
from services.document_service import DocumentService
from tools.data_analysis import dataframe_profile_to_text, load_dataframe_from_bytes, profile_dataframe
from utils.helpers import format_bytes, setup_logging, truncate_text

# Configure logging once
setup_logging()
logger = logging.getLogger(__name__)

APP_TITLE = "OmniAgent AI"
APP_TAGLINE = "Universal Multi-Agent Intelligence System"


def init_session_state() -> None:
    """Initialize Streamlit session state."""
    defaults = {
        "thread_id": str(uuid.uuid4()),
        "messages": [],  # chat messages: {role, content, meta}
        "agent_events": [],
        "agent_outputs": {},
        "latest_state": {},
        "workflow_app": None,
        "workflow_signature": None,
        "uploaded_context": {"files": [], "document_text": "", "data_profile": None, "data_profile_text": ""},
        "busy": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def build_runtime_settings(
    *,
    provider: str,
    model: str,
    temperature: float,
    max_revisions: int,
    tavily_key: str,
    groq_key: str,
    openai_key: str,
    openai_base_url: str,
    ollama_base_url: str,
) -> Settings:
    """Create a Settings object using UI overrides with .env fallback."""
    base = Settings()
    updates: dict[str, Any] = {
        "llm_provider": provider,
        "temperature": float(temperature),
        "max_revisions": int(max_revisions),
    }
    if tavily_key:
        updates["tavily_api_key"] = tavily_key.strip()

    if provider == "groq":
        updates["groq_model"] = model.strip() or base.groq_model
        if groq_key:
            updates["groq_api_key"] = groq_key.strip()
    elif provider == "openai":
        updates["openai_model"] = model.strip() or base.openai_model
        if openai_key:
            updates["openai_api_key"] = openai_key.strip()
        if openai_base_url:
            updates["openai_base_url"] = openai_base_url.strip()
    elif provider == "ollama":
        updates["ollama_model"] = model.strip() or base.ollama_model
        if ollama_base_url:
            updates["ollama_base_url"] = ollama_base_url.strip()

    return base.model_copy(update=updates)


def get_workflow_app(settings: Settings):
    """Return cached compiled workflow app, recompiling when config changes."""
    from graph.workflow import build_workflow

    signature = json.dumps(
        {
            "provider": settings.llm_provider,
            "groq_model": settings.groq_model,
            "openai_model": settings.openai_model,
            "ollama_model": settings.ollama_model,
            "openai_base_url": settings.openai_base_url,
            "ollama_base_url": settings.ollama_base_url,
            "max_revisions": settings.max_revisions,
            "temperature": settings.temperature,
            # include presence of keys (not values) so key entry triggers rebuild
            "has_groq": bool(settings.groq_api_key),
            "has_openai": bool(settings.openai_api_key),
            "has_tavily": bool(settings.tavily_api_key),
        },
        sort_keys=True,
    )
    if st.session_state.workflow_app is None or st.session_state.workflow_signature != signature:
        st.session_state.workflow_app = build_workflow(settings)
        st.session_state.workflow_signature = signature
    return st.session_state.workflow_app


def render_sidebar(settings: Settings) -> dict[str, Any]:
    """Render sidebar controls and return UI config."""
    with st.sidebar:
        st.markdown(f"## {APP_TITLE}")
        st.caption(APP_TAGLINE)
        st.divider()

        page = st.radio("Navigation", ["Chat", "Agent Timeline", "About"], index=0)

        st.subheader("LLM Settings")
        provider = st.selectbox(
            "Provider",
            options=["groq", "openai", "ollama"],
            index=["groq", "openai", "ollama"].index(settings.llm_provider)
            if settings.llm_provider in ["groq", "openai", "ollama"]
            else 0,
        )

        default_model = {
            "groq": settings.groq_model,
            "openai": settings.openai_model,
            "ollama": settings.ollama_model,
        }[provider]
        model = st.text_input("Model", value=default_model, help="Model name for the selected provider.")

        temperature = st.slider("Temperature", 0.0, 1.0, float(settings.temperature), 0.05)
        max_revisions = st.slider("Max review revisions", 0, 5, int(settings.max_revisions), 1)

        with st.expander("API Keys / Endpoints (optional overrides)", expanded=False):
            groq_key = st.text_input("GROQ_API_KEY", type="password", value="")
            openai_key = st.text_input("OPENAI_API_KEY", type="password", value="")
            openai_base_url = st.text_input("OPENAI_BASE_URL", value=settings.openai_base_url)
            ollama_base_url = st.text_input("OLLAMA_BASE_URL", value=settings.ollama_base_url)
            tavily_key = st.text_input("TAVILY_API_KEY", type="password", value="")
            st.caption("Keys entered here are used only for this session and are not saved to disk.")

        st.subheader("Task Options")
        task_type = st.selectbox(
            "Task type",
            [
                "auto",
                "research",
                "coding",
                "debugging",
                "resume_analysis",
                "document_analysis",
                "business_plan",
                "content_writing",
                "data_analysis",
                "general",
            ],
            index=0,
        )

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("New Chat", use_container_width=True):
                st.session_state.thread_id = str(uuid.uuid4())
                st.session_state.messages = []
                st.session_state.agent_events = []
                st.session_state.agent_outputs = {}
                st.session_state.latest_state = {}
                st.session_state.uploaded_context = {
                    "files": [],
                    "document_text": "",
                    "data_profile": None,
                    "data_profile_text": "",
                }
                st.rerun()
        with col2:
            if st.button("Clear Outputs", use_container_width=True):
                st.session_state.agent_events = []
                st.session_state.agent_outputs = {}
                st.session_state.latest_state = {}
                st.rerun()

        st.caption(f"Thread: `{st.session_state.thread_id[:8]}`")
        st.caption("Tip: configure `.env` for persistent API keys.")

    return {
        "page": page,
        "provider": provider,
        "model": model,
        "temperature": temperature,
        "max_revisions": max_revisions,
        "groq_key": groq_key,
        "openai_key": openai_key,
        "openai_base_url": openai_base_url,
        "ollama_base_url": ollama_base_url,
        "tavily_key": tavily_key,
        "task_type": task_type,
    }


def render_agent_status(agent_outputs: dict[str, Any], agent_events: list[dict[str, Any]], busy: bool) -> None:
    """Render the four agent status cards."""
    status_map = {
        "Planner": "idle",
        "Research": "idle",
        "Execution": "idle",
        "Reviewer": "idle",
    }
    # infer from events
    for ev in agent_events:
        agent = ev.get("agent")
        if agent in status_map:
            status_map[agent] = ev.get("status", status_map[agent])

    # if busy and no completion yet, mark next plausible as running
    if busy:
        for name in ["Planner", "Research", "Execution", "Reviewer"]:
            if status_map[name] == "idle":
                status_map[name] = "running"
                break

    icons = {
        "idle": "⚪",
        "running": "🟡",
        "completed": "🟢",
        "approved": "🟢",
        "revision_requested": "🟠",
        "error": "🔴",
        "started": "🟡",
    }
    cols = st.columns(4)
    names = ["Planner", "Research", "Execution", "Reviewer"]
    for col, name in zip(cols, names):
        stt = status_map.get(name, "idle")
        with col:
            st.metric(label=f"{icons.get(stt, '⚪')} {name}", value=stt.replace("_", " ").title())


def process_uploads(uploaded_files: list[Any], settings: Settings) -> dict[str, Any]:
    """Validate and extract uploaded files into context."""
    if not uploaded_files:
        return {"files": [], "document_text": "", "data_profile": None, "data_profile_text": ""}

    doc_service = DocumentService(settings)
    extracted_files: list[dict[str, Any]] = []
    errors: list[str] = []
    data_profile = None
    data_profile_text = ""

    for uf in uploaded_files:
        name = uf.name
        data = uf.getvalue()
        try:
            doc_service.validate_upload(name, len(data))
            text = doc_service.extract_text(name, data)
            extracted_files.append(
                {
                    "name": name,
                    "size": len(data),
                    "text": text,
                    "char_count": len(text),
                }
            )
            # Build data profile for first CSV
            if name.lower().endswith(".csv") and data_profile is None:
                try:
                    df = load_dataframe_from_bytes(data, name)
                    data_profile = profile_dataframe(df)
                    data_profile["source_file"] = name
                    data_profile_text = dataframe_profile_to_text(data_profile)
                except Exception as exc:
                    errors.append(f"CSV profile error for {name}: {exc}")
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    document_text = doc_service.build_document_context(extracted_files)
    return {
        "files": extracted_files,
        "document_text": document_text,
        "data_profile": data_profile,
        "data_profile_text": data_profile_text,
        "errors": errors,
    }


def render_file_upload(settings: Settings) -> None:
    """Render file uploader and process files."""
    st.subheader("Document / Data Upload")
    uploads = st.file_uploader(
        "Upload PDF, TXT, DOCX, or CSV",
        type=["pdf", "txt", "md", "docx", "csv"],
        accept_multiple_files=True,
        help=f"Max {settings.max_upload_mb} MB per file.",
    )
    if uploads:
        with st.spinner("Processing uploaded files..."):
            context = process_uploads(uploads, settings)
        st.session_state.uploaded_context = context
        if context.get("errors"):
            for err in context["errors"]:
                st.error(err)
        if context["files"]:
            st.success(f"Loaded {len(context['files'])} file(s).")
            for f in context["files"]:
                st.caption(f"- {f['name']} ({format_bytes(f['size'])}, {f['char_count']} chars extracted)")
        if context.get("data_profile_text"):
            with st.expander("CSV Data Profile", expanded=False):
                st.code(context["data_profile_text"])
    else:
        # Keep existing context but allow user to clear by removing uploads
        if st.session_state.uploaded_context.get("files"):
            st.info("Using previously loaded files in this session. Remove uploads to clear.")
            if st.button("Clear uploaded context"):
                st.session_state.uploaded_context = {"files": [], "document_text": "", "data_profile": None, "data_profile_text": ""}
                st.rerun()


def render_chat_page(runtime_settings: Settings, ui: dict[str, Any]) -> None:
    """Main chat interface."""
    st.markdown(f"# {APP_TITLE}")
    st.caption("Four-agent LangGraph system for research, coding, document analysis, business planning, content, and data tasks.")

    # Status cards
    render_agent_status(
        st.session_state.agent_outputs,
        st.session_state.agent_events,
        st.session_state.busy,
    )

    # Upload area
    with st.expander("Upload files (PDF/TXT/DOCX/CSV)", expanded=bool(st.session_state.uploaded_context.get("files"))):
        render_file_upload(runtime_settings)

    # Conversation
    st.subheader("Chat")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Describe your task...")
    if prompt:
        handle_user_prompt(prompt, runtime_settings, ui)

    # Latest response actions
    latest = st.session_state.latest_state
    if latest.get("final_response"):
        st.divider()
        st.subheader("Final Combined Answer")
        st.markdown(latest["final_response"])
        render_download_buttons(latest["final_response"])

        with st.expander("Individual Agent Outputs", expanded=False):
            render_agent_outputs(latest.get("agent_outputs", {}))


def handle_user_prompt(prompt: str, settings: Settings, ui: dict[str, Any]) -> None:
    """Run the workflow for a user prompt and update session state."""
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Planner → Research → Execution → Reviewer running..."):
            st.session_state.busy = True
            try:
                # Validate provider config before running
                settings.validate_provider_config()

                app = get_workflow_app(settings)
                from graph.workflow import run_workflow

                context = st.session_state.uploaded_context
                result_state = run_workflow(
                    settings=settings,
                    app=app,
                    user_request=prompt,
                    task_type=ui["task_type"],
                    conversation_history=st.session_state.messages,
                    uploaded_files=context.get("files", []),
                    document_text=context.get("document_text", ""),
                    data_profile=context.get("data_profile"),
                    thread_id=st.session_state.thread_id,
                )

                st.session_state.latest_state = result_state
                st.session_state.agent_events = result_state.get("agent_events", [])
                st.session_state.agent_outputs = result_state.get("agent_outputs", {})

                final_response = result_state.get("final_response") or "No response generated."
                st.markdown(final_response)

                # Show warnings/errors (non-sensitive)
                errors = result_state.get("errors", [])
                if errors:
                    with st.expander("Warnings / Non-fatal errors"):
                        for err in errors:
                            st.warning(err)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": final_response,
                        "meta": {
                            "approved": result_state.get("approved"),
                            "task_type": result_state.get("task_type"),
                        },
                    }
                )
            except ValueError as exc:
                msg = f"Configuration error: {exc}"
                st.error(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})
            except Exception as exc:
                logger.exception("Workflow run failed")
                msg = (
                    "The workflow failed to run. Please verify your model/API configuration and try again.\n\n"
                    f"Details: {exc}"
                )
                st.error(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})
            finally:
                st.session_state.busy = False


def render_download_buttons(text: str) -> None:
    """Render TXT/Markdown download buttons for final response."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download as Markdown",
            data=text.encode("utf-8"),
            file_name=f"omniagent_response_{ts}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with col2:
        st.download_button(
            "Download as TXT",
            data=text.encode("utf-8"),
            file_name=f"omniagent_response_{ts}.txt",
            mime="text/plain",
            use_container_width=True,
        )


def render_agent_outputs(agent_outputs: dict[str, Any]) -> None:
    """Render per-agent outputs."""
    if not agent_outputs:
        st.info("No agent outputs yet.")
        return

    for name in ["planner", "research", "execution", "reviewer"]:
        if name not in agent_outputs:
            continue
        with st.expander(name.capitalize(), expanded=(name == "reviewer")):
            payload = agent_outputs[name]
            if isinstance(payload, (dict, list)):
                st.json(payload)
            else:
                st.write(payload)


def render_timeline_page() -> None:
    """Render execution timeline and state details."""
    st.markdown("# Agent Execution Timeline")
    events = st.session_state.agent_events
    if not events:
        st.info("No events yet. Run a task from the Chat page.")
        return

    for ev in events:
        ts = ev.get("timestamp", "")
        agent = ev.get("agent", "Unknown")
        status = ev.get("status", "")
        message = ev.get("message", "")
        st.markdown(f"- **{ts}** | **{agent}** | `{status}` — {message}")

    st.divider()
    st.subheader("Latest Agent Outputs")
    render_agent_outputs(st.session_state.agent_outputs)

    latest = st.session_state.latest_state
    if latest:
        with st.expander("Raw Workflow State (debug)"):
            # Avoid dumping huge document text twice
            safe_state = dict(latest)
            if safe_state.get("document_text"):
                safe_state["document_text"] = truncate_text(str(safe_state["document_text"]), 2000)
            st.json(safe_state, expanded=False)


def render_about_page() -> None:
    """Render static about/help content."""
    st.markdown("# About OmniAgent AI")
    st.markdown(
        """
**OmniAgent AI** is a LangGraph-powered multi-agent system with four specialized agents:

- **Planner**: understands the request, classifies task type, and creates a plan.
- **Research**: gathers web/document evidence (Tavily + uploaded files).
- **Execution**: produces the answer (code, analysis, plan, content, etc.).
- **Reviewer**: checks quality and routes revisions when needed.

### Supported tasks
- Research and question answering
- Code generation and debugging
- Resume and document analysis
- Business plan generation
- Content writing
- CSV/data analysis and summarization

### Safety notes
- API keys are loaded from environment variables or session-only UI inputs.
- The app does **not** execute generated code automatically.
- Web research is only used when Tavily is configured and requested/relevant.
        """
    )
    st.markdown("### Quick Start")
    st.code(
        """# PowerShell (Windows 11)
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env with your keys
streamlit run app.py""",
        language="powershell",
    )


def main() -> None:
    """App entrypoint."""
    st.set_page_config(page_title=APP_TITLE, page_icon="🤖", layout="wide")
    init_session_state()

    base_settings = Settings()
    ui = render_sidebar(base_settings)
    runtime_settings = build_runtime_settings(
        provider=ui["provider"],
        model=ui["model"],
        temperature=ui["temperature"],
        max_revisions=ui["max_revisions"],
        tavily_key=ui["tavily_key"],
        groq_key=ui["groq_key"],
        openai_key=ui["openai_key"],
        openai_base_url=ui["openai_base_url"],
        ollama_base_url=ui["ollama_base_url"],
    )

    page = ui["page"]
    if page == "Chat":
        render_chat_page(runtime_settings, ui)
    elif page == "Agent Timeline":
        render_timeline_page()
    else:
        render_about_page()


if __name__ == "__main__":
    main()
