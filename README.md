# OmniAgent AI — Universal Multi-Agent Intelligence System

OmniAgent AI is a production-style, modular multi-agent application built with **LangGraph**, **LangChain**, and **Streamlit**. It uses four specialized agents (Planner, Research, Execution, Reviewer) to solve general-purpose tasks with structured planning, optional research, tool-assisted analysis, and review loops.

## Features

- **4-agent LangGraph workflow**
  - **Planner Agent**: classifies task, builds plan, selects agents/tools
  - **Research Agent**: web research (Tavily) + document evidence synthesis
  - **Execution Agent**: generates the final answer/artifact
  - **Reviewer Agent**: validates quality and routes revisions (with max loop limit)
- **General-purpose task support**
  - Research & Q&A
  - Code generation & debugging
  - Resume/document analysis (PDF/TXT/DOCX)
  - Business plan generation
  - Content writing
  - CSV data analysis & summarization
- **Streamlit dashboard**
  - Chat interface + conversation history
  - File uploads (PDF/TXT/MD/DOCX/CSV)
  - Agent status indicators and execution timeline
  - Per-agent outputs and final combined answer
  - Download responses as `.md` and `.txt`
  - Session-only API/model settings overrides
- **Engineering quality**
  - Modular architecture
  - Typed shared state + Pydantic structured outputs
  - Logging and graceful error handling
  - Configurable revision limits and upload limits
  - Basic unit tests for agents and routing/workflow

## Architecture

### Agent Workflow (LangGraph)

```mermaid
flowchart TD
    A[User Request + Files] --> P[Planner Agent]
    P -->|requires_research=true| R[Research Agent]
    P -->|requires_research=false| E[Execution Agent]
    R --> E
    E --> V[Reviewer Agent]
    V -->|approved| F[Final Response in Streamlit]
    V -->|needs revision: execution| E
    V -->|needs revision: research| R
    V -->|needs revision: planner| P
```

### Project Structure

```text
OmniAgent-AI/
├── agents/
│   ├── __init__.py
│   ├── planner_agent.py
│   ├── research_agent.py
│   ├── execution_agent.py
│   └── reviewer_agent.py
├── graph/
│   ├── __init__.py
│   ├── state.py
│   ├── workflow.py
│   └── routing.py
├── tools/
│   ├── __init__.py
│   ├── web_search.py
│   ├── document_tool.py
│   └── data_analysis.py
├── services/
│   ├── __init__.py
│   ├── llm_service.py
│   └── document_service.py
├── config/
│   ├── __init__.py
│   └── settings.py
├── utils/
│   ├── __init__.py
│   └── helpers.py
├── tests/
│   ├── __init__.py
│   ├── test_agents.py
│   └── test_workflow.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Requirements

- Windows 11 (also works on Linux/macOS)
- Python 3.11+
- One LLM provider:
  - **Groq** (recommended) OR
  - **OpenAI-compatible API** OR
  - **Ollama** (local)
- Optional: Tavily API key for web research

## Setup (Windows 11 PowerShell)

```powershell
# 1) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3) Create your .env file
Copy-Item .env.example .env

# 4) Edit .env and add your API key(s)
notepad .env

# 5) Run tests
pytest -q

# 6) Launch the Streamlit app
streamlit run app.py
```

## Environment Configuration

Copy `.env.example` to `.env` and configure:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

# Optional OpenAI-compatible provider
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
OPENAI_BASE_URL=https://api.openai.com/v1

# Optional local Ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2

# Optional web search
TAVILY_API_KEY=your_tavily_api_key_here
```

### Provider Notes

- **Groq**: fastest way to get started (set `GROQ_API_KEY`)
- **OpenAI-compatible**: set `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL`
- **Ollama**: install Ollama locally and pull a model (example: `ollama pull llama3.2`)

If no valid provider credentials are configured, the app shows a clear configuration error instead of pretending to work.

## Usage Examples

### 1. Research + summary
- Prompt: `Research the latest trends in agentic AI frameworks and summarize key differences.`
- Enable Tavily (`TAVILY_API_KEY`) for live web research.

### 2. Code generation
- Prompt: `Write a Python FastAPI endpoint for file uploads with validation and tests.`

### 3. Debugging
- Prompt: `This traceback happens in my pandas script... explain the root cause and fix it.`

### 4. Resume analysis (PDF/DOCX/TXT)
- Upload a resume and ask: `Review this resume for a backend Python role and suggest improvements.`

### 5. CSV data analysis
- Upload a CSV and ask: `Analyze this dataset, highlight trends, anomalies, and actionable insights.`

### 6. Business plan / content writing
- Prompt: `Create a business plan for an AI tutoring startup targeting college students.`

## How It Works (Runtime)

1. User submits a prompt (and optional files) in Streamlit.
2. **Planner Agent** creates a structured plan and decides if research is needed.
3. **Research Agent** (conditional) gathers Tavily results and/or document evidence.
4. **Execution Agent** generates the response using plan + context + data profile.
5. **Reviewer Agent** validates the output:
   - approves and returns final answer, or
   - routes back to Execution/Research/Planner for revision (up to `MAX_REVISIONS`)
6. Streamlit displays agent statuses, timeline, outputs, and downloadable final result.

## Safety & Reliability Notes

- No hardcoded secrets; keys come from `.env` or session-only UI inputs.
- Uploaded files are validated by extension and size (`MAX_UPLOAD_MB`).
- Web search failures are handled gracefully (the app continues with available context).
- The system does **not** execute generated code automatically.
- Reviewer loop is capped by `MAX_REVISIONS` to prevent infinite cycles.
- Logs avoid printing secret values.

## Testing

Run all tests:

```powershell
pytest -q
```

Included tests cover:
- Planner/research/execution/reviewer node behavior (fake LLM)
- Routing logic
- Workflow build + end-to-end run with patched fake services

## Screenshots (Suggested for Documentation)

Add screenshots to a `docs/screenshots/` folder (optional) and reference them here:

- `docs/screenshots/chat-dashboard.png` — main chat + agent status cards
- `docs/screenshots/timeline.png` — agent execution timeline
- `docs/screenshots/file-analysis.png` — document/CSV analysis example

Example markdown:

```md
![Chat Dashboard](docs/screenshots/chat-dashboard.png)
![Agent Timeline](docs/screenshots/timeline.png)
```

## Troubleshooting

- **`GROQ_API_KEY is missing`**
  - Set it in `.env` or enter it in the app sidebar (session-only).
- **Web search unavailable**
  - Set `TAVILY_API_KEY`. The app will still work without web search.
- **DOCX extraction error**
  - Install/ensure `python-docx` is available (or upload PDF/TXT).
- **Ollama errors**
  - Confirm Ollama is running and the model is pulled locally.

## Future Enhancements (Optional)

- Persistent ChromaDB ingestion per uploaded document set
- Authentication and multi-user session storage
- Tool-specific agents (SQL/code interpreter sandbox)
- Streaming token output in Streamlit
- Export full conversation transcripts

## License

Add your preferred license (MIT/Apache-2.0/etc.) before publishing.
