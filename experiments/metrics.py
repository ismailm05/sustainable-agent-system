"""
Evaluation script for the multi‑agent sustainable recommendation system (v2).

This script loads a set of scenarios, runs the orchestrator pipeline for each one and
computes aggregate metrics. Metrics include:
    - Average Sustainability Score (ASS): mean of the sustainability scores across recommendations.
    - Average Total Footprint (ATF): mean of the total estimated carbon footprint across profiles.
    - Ethical Intervention Frequency (EIF): fraction of recommendations that triggered a warning.
The script can be run from the project root:

    python experiments/metrics.py
"""

import os
import sys
import json
from typing import Any, Dict, List


def load_scenarios(path: str) -> List[Dict[str, Any]]:
    """
    Load scenarios from a JSON file.
    Each scenario contains a 'profile' object and a 'context'.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    # Ensure project root is on path for imports
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from orchestrator.orchestrator import run_pipeline  # noqa: E402

    # Compute path to scenarios file relative to this script
    scenarios_path = os.path.join(os.path.dirname(__file__), "scenarios.json")
    scenarios = load_scenarios(scenarios_path)
    total_sustainability = 0.0
    total_footprint = 0.0
    count = 0
    ethical_warnings = 0

    for scenario in scenarios:
        profile = scenario["profile"]
        context = scenario["context"]
        result = run_pipeline(profile, context)
        # Sustainability score from recommendation
        sustainability = result["recommendation"].get("sustainability_score", 0.0)
        total_sustainability += sustainability
        # Total footprint from footprint analysis
        fp_total = result["footprint"].get("total", 0.0)
        total_footprint += fp_total
        count += 1
        # Ethical check
        ethics = result["ethics"]
        if ethics.get("status") == "warning":
            ethical_warnings += 1

    average_sustainability = total_sustainability / count if count else 0.0
    average_footprint = total_footprint / count if count else 0.0
    eif = ethical_warnings / count if count else 0.0

    print(f"Average Sustainability Score (ASS): {average_sustainability:.4f}")
    print(f"Average Total Footprint (ATF): {average_footprint:.4f}")
    print(f"Ethical Intervention Frequency (EIF): {eif:.4f}")


if __name__ == "__main__":
    main()
