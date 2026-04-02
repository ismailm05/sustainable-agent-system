"""Scenario generation for benchmark and jury-ready evaluation."""

from __future__ import annotations

from typing import Any, Dict, List


def generate_scenarios(minimum: int = 50) -> List[Dict[str, Any]]:
    """Generate diverse sustainability scenarios for benchmarking."""

    locations = ["Tunis", "Sfax", "Sousse", "Rural North", "Suburban Tunis"]
    transports = ["car", "public_transport", "bike", "walking"]
    streaming_levels = ["sd", "hd", "4k"]
    energy_levels = ["low", "medium", "high"]
    contexts = ["mobility", "digital", "energy"]

    scenarios: List[Dict[str, Any]] = []
    index = 0
    for location in locations:
        for context in contexts:
            for transport in transports:
                streaming = streaming_levels[index % len(streaming_levels)]
                energy_use = energy_levels[(index // 2) % len(energy_levels)]
                mobility_aid = index % 7 == 0
                budget_sensitivity = "high" if index % 4 == 0 else "medium"
                text = (
                    f"I live in {location}, usually use {transport}, stream in {streaming}, "
                    f"my energy use is {energy_use}, and I want greener habits."
                )
                if mobility_aid:
                    text += " I have mobility constraints."
                if budget_sensitivity == "high":
                    text += " I also care a lot about saving money."

                scenarios.append(
                    {
                        "id": f"scenario_{index:03d}",
                        "context": context,
                        "raw_input": text,
                        "profile": {
                            "transport": transport,
                            "location": location,
                            "commute_distance_km": 4 + (index % 18),
                            "streaming": streaming,
                            "energy_use": energy_use,
                            "mobility_aid": mobility_aid,
                            "budget_sensitivity": budget_sensitivity,
                            "comfort_preference": "medium" if index % 3 else "high",
                            "openness_to_change": "low" if index % 5 == 0 else "medium",
                            "preferred_notification_style": "gentle",
                        },
                        "tags": _scenario_tags(context, mobility_aid, streaming, energy_use, location),
                    }
                )
                index += 1

    return scenarios[: max(minimum, 50)]


def _scenario_tags(
    context: str,
    mobility_aid: bool,
    streaming: str,
    energy_use: str,
    location: str,
) -> List[str]:
    tags = [context]
    if mobility_aid:
        tags.append("accessibility")
    if streaming == "4k":
        tags.append("heavy_streaming")
    if energy_use == "high":
        tags.append("high_energy")
    if "rural" in location.lower():
        tags.append("low_transport_options")
    return tags
