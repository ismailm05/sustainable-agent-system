import os
from pathlib import Path
from dotenv import load_dotenv
 
load_dotenv()
 
print("=== API KEYS ===")
print("OPENWEATHER:     ", "SET" if os.getenv("OPENWEATHER_API_KEY") else "MISSING")
print("OPENROUTESERVICE:", "SET" if os.getenv("OPENROUTESERVICE_API_KEY") else "MISSING")
print("ELECTRICITYMAPS: ", "SET" if os.getenv("ELECTRICITYMAPS_API_KEY") else "MISSING")
print("NEWSAPI:         ", "SET" if os.getenv("NEWSAPI_API_KEY") else "MISSING")
print("FIREBASE_URL:    ", "SET" if os.getenv("FIREBASE_DATABASE_URL") else "MISSING")
print("GROQ_API_KEY:    ", "SET" if os.getenv("GROQ_API_KEY") else "MISSING")
 
print("\n=== REQUIRED FILES ===")
files = [
    "rag/knowledge_base.txt",
    "rag/knowledge_chunks.jsonl",
    "rag/ingest/trusted_sources.json",
    "firebase-service-account.json",
    ".env",
    "app/streamlit_app.py",
    "agents/recommendation_agent.py",
    "pipeline/controller.py",
    "mcp_server/server.py",
]
for f in files:
    p = Path(f)
    status = "OK" if p.exists() else "MISSING"
    size = p.stat().st_size if p.exists() else 0
    print(status, f, size, "bytes")
 
print("\n=== CHROMA ===")
chroma = Path("rag/chroma_store")
print("exists:", chroma.exists())
if chroma.exists():
    print("files:", len(list(chroma.rglob("*"))))
 
print("\n=== FIREBASE ===")
try:
    from mcp_server.toolkit.shared import get_db_reference
    get_db_reference("test").get()
    print("Firebase: CONNECTED")
except Exception as e:
    print("Firebase ERROR:", e)
 
print("\n=== LLM SETTINGS ===")
print("MODEL:  ", os.getenv("OLLAMA_MODEL", "NOT SET"))
print("TIMEOUT:", os.getenv("OLLAMA_TIMEOUT_SECONDS", "NOT SET"))
print("GROQ:   ", "CONFIGURED" if os.getenv("GROQ_API_KEY") else "NOT CONFIGURED")