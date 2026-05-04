import os
import time
from dotenv import load_dotenv
 
load_dotenv()
 
print("Step 1 - Testing raw LLM call...")
start = time.time()
from mcp_server.toolkit.llm import _request_ollama, _parse_ollama_response, OLLAMA_MODEL
result = _request_ollama('Reply with this exact JSON: {"test": "ok"}', model=OLLAMA_MODEL)
print(f"Raw LLM: OK in {time.time()-start:.1f}s")
print("Response:", result.get("response", "")[:100])
 
print("\nStep 2 - Testing JSON parsing...")
parsed = _parse_ollama_response(result)
print("Parsed:", parsed)
 
print("\nStep 3 - Testing tool list...")
from mcp_client.client import LocalMCPClient
client = LocalMCPClient()
tools = client.list_tools()
print(f"Tools available: {len(tools)}")
for t in tools:
    print(" -", t["name"])
 
print("\nStep 4 - Testing single agent prompt...")
start = time.time()
from mcp_server.toolkit.llm import call_llm_json
result2 = call_llm_json(
    'Return this exact JSON only: {"decision": "call_tools", "thought": "test", '
    '"tool_calls": [], "confidence": 0.5, "observation_summary": "", '
    '"missing_information": [], "final": null}',
    model=OLLAMA_MODEL,
)
print(f"Agent prompt: OK in {time.time()-start:.1f}s")
print("Result:", result2)
 
print("\nAll steps passed!")