# LLM-Driven Sustainability Agent

This project is a sustainability agent system built around one strong LLM controller, dynamic tool selection from tool descriptions, real external APIs, trusted retrieval, LLM-generated recommendation synthesis, live action tracing in Streamlit, and Firebase Realtime Database persistence.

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

CPU-Only Setup Guide (No GPU)
The original project was designed to run with a local Ollama instance and a GPU. On CPU-only machines, the local LLM times out because the agent's multi-step prompts grow too large for CPU inference. This section documents all changes and steps required to run the project on a standard laptop.
Changes Made From the Original Version
1. LLM Backend — Switched from Ollama to Groq API
File changed: mcp_server/toolkit/llm.py
The _request_ollama function was replaced with a call to the Groq free API, which runs llama-3.1-8b-instant on dedicated AI hardware. This is ~100x faster than CPU-based Ollama inference and eliminates all timeout issues.
Get a free Groq API key at: https://console.groq.com
Add to your .env:
GROQ_API_KEY=your_groq_api_key
OLLAMA_MODEL=llama-3.1-8b-instant
OLLAMA_AGENT_MODEL=llama-3.1-8b-instant
2. Retry Logic Added for Rate Limits
The Groq free tier limits requests per minute. A retry mechanism was added to _request_ollama that automatically waits 30 seconds and retries up to 3 times when a 429 rate-limit error is received.
3. Missing File — rag/ingest/trusted_sources.json
This file is not included in the repository. Without it the RAG index build script crashes. Create it manually before first run:
bashpython -c "open('rag/ingest/trusted_sources.json', 'w', encoding='utf-8').write('[]')"
4. Agent Max Steps
max_steps in agents/recommendation_agent.py was reduced from 8 to 4 to reduce the number of Groq API calls per run and avoid hitting rate limits on the free tier.

Required Steps After Cloning
Run these once before starting the app for the first time:
Step 1 — Install dependencies:
bashpip install -r requirements.txt
Step 2 — Create the missing trusted sources file:
bashpython -c "open('rag/ingest/trusted_sources.json', 'w', encoding='utf-8').write('[]')"
Step 3 — Build the RAG index:
bashpython -m rag.ingest.build_index
Step 4 — Verify Firebase connection:
bashpython -c "
from dotenv import load_dotenv
load_dotenv()
from mcp_server.toolkit.shared import get_db_reference
get_db_reference('test').get()
print('Firebase OK')
"
Step 5 — Run the full diagnostic to confirm everything works:
bashpython debug_run.py
All 4 steps in debug_run.py must pass before running the app.

Starting the App (Windows)
Every time you open a new terminal session:
bash# Step 1 - Unlock PowerShell script execution for this session:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

# Step 2 - Activate the virtual environment:
.venv\Scripts\Activate.ps1

# Step 3 - Run the app:
streamlit run app/streamlit_app.py
Open your browser at: http://localhost:8501

Troubleshooting
Environment variables not updating after editing .env
PowerShell terminal sessions cache environment variables in memory. If you edit .env and the old value still loads, kill the terminal completely and open a fresh one. To verify what value is actually being used:
bashpython -c "from dotenv import load_dotenv; load_dotenv(); import os; print(os.getenv('OLLAMA_MODEL'))"
429 Too Many Requests from Groq
The free tier allows approximately 30 requests per minute. Wait at least 60 seconds between agent runs. The retry logic in llm.py handles transient rate limits automatically.
Groq API key not loading
If you get a Missing GROQ_API_KEY error, confirm the key is in .env with no quotes and no spaces:
GROQ_API_KEY=gsk_your_key_here
Then verify it loads correctly:
bashpython -c "from dotenv import load_dotenv; load_dotenv(); import os; print(os.getenv('GROQ_API_KEY')[:10])"
RAG index empty or missing
If retrieval returns no results, rebuild the index:
bashpython -m rag.ingest.build_index

Diagnostic Files
Two diagnostic scripts are included in the project root:
check.py — Full system health check. Verifies API keys, required files, Chroma store, Firebase connection, and model settings:
bashpython check.py
debug_run.py — Step-by-step agent pipeline test. Tests raw LLM call, JSON parsing, tool loading, and a single agent prompt:
bashpython debug_run.py
Expected output when everything is working:
Step 1 - Testing raw Ollama call... Raw Ollama: OK in 0.8s
Step 2 - Testing JSON parsing... Parsed: {'test': 'ok'}
Step 3 - Testing tool list... Tools available: 12
Step 4 - Testing single agent prompt... Agent prompt: OK in 0.7s
All steps passed!

Groq Free Tier Limits
LimitValueRequests per minute~30Requests per day~14,400Tokens per minute~6,000CostFree
For higher limits, upgrade at https://console.groq.com

