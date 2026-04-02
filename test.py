import sys
from orchestrator.orchestrator import run_pipeline

profile = {"name": "Test User", "preferences": ["low cost", "easy"]}
context = "mobility"

try:
    print("Testing multi_agent mode...")
    result = run_pipeline(profile, context, mode="multi_agent", log_decision=False)
    explain = result.get("explainability", {})
    if isinstance(explain, dict):
        text = explain.get("user_explanation", "")
    else:
        text = getattr(explain, "user_explanation", "")
    print("Multi-agent Explanation:", text)
    print("Agent traces:", len(result.get("agent_traces", [])))
    print("Fallback triggered?", result.get("fallback_triggered"))
    print("Early reroutes:", [t for t in result.get("orchestrator_trace", []) if "early_reroute" in str(t)])
except Exception as e:
    print("Error in multi_agent:", repr(e))

