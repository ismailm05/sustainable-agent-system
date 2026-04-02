"""Benchmark runner for baseline vs multi-agent comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from experiments.generate_scenarios import generate_scenarios
from experiments.metrics import aggregate_metrics
from orchestrator.orchestrator import run_pipeline


def run_benchmark() -> Dict[str, Any]:
    """Run generated scenarios through both systems and aggregate metrics."""

    scenarios = generate_scenarios()
    baseline_results: List[Dict[str, Any]] = []
    final_results: List[Dict[str, Any]] = []

    for scenario in scenarios:
        baseline_results.append(
            run_pipeline(
                scenario["profile"],
                scenario["context"],
                raw_input=scenario["raw_input"],
                mode="baseline",
                log_decision=False,
            )
        )
        final_results.append(
            run_pipeline(
                scenario["profile"],
                scenario["context"],
                raw_input=scenario["raw_input"],
                mode="multi_agent",
                log_decision=False,
            )
        )

    summary = {
        "scenario_count": len(scenarios),
        "baseline": aggregate_metrics(baseline_results),
        "multi_agent": aggregate_metrics(final_results),
    }
    output_path = Path(__file__).resolve().parent / "benchmark_results.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
