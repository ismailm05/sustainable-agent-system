# GreenStep Personal Agent

GreenStep helps people choose greener habits that fit their daily routines. The Streamlit dashboard shows which tools the agent calls, what evidence it finds and how it uses feedback from earlier recommendations.

For example, try a fictional commute in Tunis. Ask how to reduce the impact of a 12 km car journey while keeping the trip affordable. Provide a destination to compare routes, then record whether the suggestion was practical.

## Try the data offline

From the repository root, run the following command with Python 3.11 or newer. These checks use only the standard library and need no API keys.

```bash
python -m unittest discover -s tests -v
```

The tests check the six sample scenarios in [scenarios.json](experiments/scenarios.json) and verify that the [curated notes](rag/ingest/trusted_sources.json) reproduce the bundled retrieval corpus. The notes are short summaries, not verbatim publications. After editing them, run `python -m rag.ingest.build_index` to regenerate `rag/knowledge_chunks.jsonl`.

## Run the dashboard locally

1. Install [Ollama](https://ollama.com/) and start it locally. Run `ollama pull mistral` to download the default model.
2. Create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.
3. Run `python -m pip install -r requirements.txt`.
4. Copy `.env.example` to `.env`. Configure your own [Firebase Realtime Database](https://firebase.google.com/docs/database/admin/start) for registration, login and history. Set the database URL and the path to a [service account key](https://firebase.google.com/docs/admin/setup) stored outside the repository. Supply API keys for the live services listed below.
5. Run `python -m streamlit run app/streamlit_app.py` and register a test account. The first retrieval may download the embedding model.

### Privacy

Use a dedicated development database and fictional profiles for demonstrations. The application stores account data, profiles, decisions and feedback in Firebase. Live tools can send locations and search terms to external providers. Keep your environment files, service account credentials and local database exports private.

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

## Troubleshooting

- If the controller times out, check that Ollama is running and that `ollama list` includes the configured model.
- If registration fails, check the Firebase database URL and the service account path.
- If a live tool returns no data, check its API key, quota and geographic coverage.
