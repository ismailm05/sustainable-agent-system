# LLM-Driven Sustainability Agent

This project is a research-oriented sustainability agent system built around one strong LLM controller, dynamic tool selection from tool descriptions, real external APIs, trusted retrieval, LLM-generated recommendation synthesis, live action tracing in Streamlit, and Firebase Realtime Database persistence.

## What It Does

- uses an LLM controller to decide what evidence to gather next
- shows the controller's tool calls and tool results live in Streamlit
- resolves real locations through OpenWeather geocoding
- fetches live weather from OpenWeather
- compares mobility routes with openrouteservice when a destination is provided
- fetches live electricity carbon intensity from Electricity Maps
- fetches recent public reporting from NewsAPI
- retrieves trusted local evidence from the curated RAG corpus
- calls an internal LLM synthesis tool to generate and compare candidate actions after evidence collection
- stores decision history, evidence provenance, and user feedback in Firebase Realtime Database

## Architecture

- `app/`
  - Streamlit live agent dashboard
- `pipeline/`
  - top-level orchestration and feedback entrypoints
- `agents/`
  - single LLM controller agent with dynamic tool calls
- `mcp_server/`
  - real external and internal tools exposed through one MCP-compatible gateway
- `services/`
  - LLM recommendation synthesis and decision-package assembly
- `rag/`
  - trusted local evidence store

## Required Environment Variables

Live external tools:

- `OPENWEATHER_API_KEY`
- `OPENROUTESERVICE_API_KEY`
- `ELECTRICITYMAPS_API_KEY`
- `NEWSAPI_API_KEY`

LLM controller:

- `OLLAMA_URL`
- `OLLAMA_MODEL`
- `OLLAMA_AGENT_MODEL`
- `OLLAMA_TIMEOUT_SECONDS` optional, defaults to `90`

Firebase Realtime Database:

- `FIREBASE_DATABASE_URL`
- `FIREBASE_SERVICE_ACCOUNT_PATH`

Alternative to `FIREBASE_SERVICE_ACCOUNT_PATH`:

- `FIREBASE_SERVICE_ACCOUNT_JSON`

If `FIREBASE_SERVICE_ACCOUNT_PATH` is not set, the code also checks for a local `firebase-service-account.json` file in the project root.

## Using a `.env` File

You can keep all keys in a local `.env` file in the project root.

1. Copy `.env.example` to `.env`
2. Replace the placeholder values with your real keys
3. Run the app normally

The Streamlit app loads `.env` automatically on startup.

## Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the UI:

```bash
streamlit run app/streamlit_app.py
```

Run tests:

```bash
.venv\Scripts\python.exe -m pytest -q tests
```

## Notes

- The controller is intentionally LLM-driven. It is expected to fail fast if Ollama is unavailable instead of pretending to be agentic without an LLM.
- The system does not fabricate fallback weather, news, route, or grid data.
- Firebase Admin SDK setup for Realtime Database:
  - https://firebase.google.com/docs/admin/setup
  - https://firebase.google.com/docs/database/admin/start
