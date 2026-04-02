# Agentic Sustainability Assistant

This project is a demo-ready sustainable recommendation system for a final-year project. It now supports both:

- `baseline` mode: recommendation agent only
- `multi_agent` mode: planner-led dynamic routing over recommendation, ethical, and explainability specialists with shared memory and MCP-style tools

## Current Architecture

- `orchestrator/`
  - typed session state, planner decisions, dynamic execution loop, and safety fallbacks
- `agents/`
  - autonomous shared-tool LLM agents with JSON contracts and shared state
- `mcp_server/`
  - local MCP-style tool registry, metadata, and structured tool invocation
- `mcp_client/`
  - shared client used by all agents
- `rag/`
  - retriever plus a curated offline ingestion pipeline and structured JSONL corpus
- `experiments/`
  - scenario generation, metrics, and benchmark runner
- `app/`
  - Streamlit UI with free-text input, jury mode, and comparison tab

## What The System Does

- parses flexible natural-language input into a structured sustainability profile
- dynamically plans the next action instead of following a fixed pipeline
- dynamically chooses tools from one shared MCP-style registry
- retrieves domain-aligned sustainability knowledge
- generates a recommendation with Ollama/Mistral compatibility
- critiques the recommendation with an ethical agent
- revises weak or inaccessible advice when needed
- explains the final result with user-facing and technical traces
- retrieves and stores user memory for continuity across sessions
- logs tool calls, timing, severity, and structured JSON payloads
- maintains short-term working memory plus persistent long-term user memory

## Key Demo Features

- shared MCP tool space across all agents
- LLM planner orchestrator with bounded dynamic routing
- dynamic tool usage instead of one fixed tool per agent
- RAG with curated trusted-source summaries
- weather and transport context
- CO2 savings and cost tradeoff estimates
- jury mode with tool traces and JSON logs
- baseline vs multi-agent comparison
- benchmark pipeline for at least 50 scenarios

## Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the UI:

```bash
streamlit run app/streamlit_app.py
```

Run the benchmark:

```bash
python experiments/run_benchmark.py
```

Run tests:

```bash
pytest
```

## Important Notes

- Ollama is expected at `http://localhost:11434`
- default generation model is `mistral`
- if online weather is unavailable, the system falls back to a rule-based local weather context
- the RAG ingestion pipeline is intentionally offline-first for demo reliability and academic defensibility

## Suggested Next Steps

- add richer local/open-data transport sources
- refine agent prompts to reduce fallback frequency
- expand benchmark reporting and export tables for the report
- add more integration tests around jury mode and comparison metrics
