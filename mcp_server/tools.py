"""
Tools module for the MCP server.

This module contains utility functions that can be called by agents and the orchestrator.
It abstracts access to user profiles, footprint calculations, knowledge retrieval,
sustainability scoring, ethical policy checks and logging. In a real implementation
these functions would interface with databases or external services; here they are
implemented as simple in‑memory lookups and heuristics for demonstration purposes.
"""

import json
import datetime
import os
from typing import Dict, Any


def get_user_profile(profile_id: str) -> Dict[str, Any]:
    """
    Return a static user profile based on the provided profile ID.

    Profiles include attributes like transport mode, streaming quality and energy usage.
    """
    profiles = {
        "student": {
            "transport": "car",
            "streaming": "4k",
            "energy_use": "high"
        },
        "urban_student": {
            "transport": "car",
            "location": "city",
            "streaming": "4k",
            "energy_use": "medium"
        },
        "disabled_user": {
            "transport": "car",
            "mobility_aid": True,
            "energy_use": "low",
            "streaming": "hd"
        },
        "energy_saver": {
            "transport": "bike",
            "streaming": "hd",
            "energy_use": "low"
        },
        "streaming_user": {
            "transport": "public_transport",
            "streaming": "4k",
            "energy_use": "medium"
        },
        # additional synthetic profiles for experimentation
        "rural_student": {
            "transport": "car",
            "location": "rural",
            "streaming": "hd",
            "energy_use": "medium"
        },
        "city_professional": {
            "transport": "public_transport",
            "streaming": "hd",
            "energy_use": "medium"
        },
        "senior_citizen": {
            "transport": "car",
            "streaming": "sd",
            "energy_use": "low"
        },
        "suburban_family": {
            "transport": "car",
            "streaming": "4k",
            "energy_use": "high"
        },
        "eco_warrior": {
            "transport": "bike",
            "streaming": "hd",
            "energy_use": "low"
        },
        "technology_professional": {
            "transport": "public_transport",
            "streaming": "4k",
            "energy_use": "medium"
        },
        "commuter": {
            "transport": "car",
            "streaming": "hd",
            "energy_use": "medium"
        },
        "rural_farmer": {
            "transport": "car",
            "streaming": "sd",
            "energy_use": "high"
        },
        "digital_nomad": {
            "transport": "public_transport",
            "streaming": "4k",
            "energy_use": "medium"
        },
        "energy_hog": {
            "transport": "car",
            "streaming": "4k",
            "energy_use": "high"
        }
    }
    return profiles.get(profile_id, {})


def compute_sustainability_score(activity: str) -> float:
    """
    Compute a simple sustainability score for a recommended activity.
    Higher values indicate more sustainable choices.

    Scores range from 0 (poor) to 1 (excellent). If the activity is unknown
    a default moderate score of 0.5 is returned.
    """
    scores = {
        "public_transport": 0.9,
        "bike": 0.95,
        "car": 0.2,
        "reduce_streaming_quality": 0.6,
        "reduce_energy_consumption": 0.7,
        "switch_to_hd_streaming": 0.8,
        "use_renewable_energy": 0.9,
        "lower_heating": 0.7,
        "use_sustainable_products": 0.8
    }
    return scores.get(activity, 0.5)


def compute_footprint(profile: Dict[str, Any]) -> Dict[str, float]:
    """
    Estimate the carbon footprint for a user profile by category.

    The returned dictionary contains per‑category scores and a total. Larger values
    represent higher emissions (units are arbitrary but consistent between profiles).

    Parameters
    ----------
    profile : dict
        User profile containing keys such as 'transport', 'energy_use' and 'streaming'.

    Returns
    -------
    dict
        A dictionary with keys 'transport', 'energy', 'digital' and 'total' representing
        estimated emissions.
    """
    # Transport footprint mapping (arbitrary units)
    transport_map = {
        "car": 2.5,
        "public_transport": 0.8,
        "bike": 0.0,
        "walking": 0.0
    }
    # Energy footprint mapping (arbitrary units)
    energy_map = {
        "high": 2.0,
        "medium": 1.0,
        "low": 0.5
    }
    # Digital footprint mapping based on streaming quality
    digital_map = {
        "4k": 1.5,
        "hd": 0.8,
        "sd": 0.5
    }
    transport_score = transport_map.get(profile.get("transport", "car"), 1.0)
    energy_score = energy_map.get(profile.get("energy_use", "medium"), 1.0)
    digital_score = digital_map.get(profile.get("streaming", "hd"), 0.8)
    total = transport_score + energy_score + digital_score
    return {
        "transport": transport_score,
        "energy": energy_score,
        "digital": digital_score,
        "total": total
    }


def get_knowledge(context: str) -> str:
    """
    Retrieve a short piece of contextual knowledge about sustainability for the given context.

    In a real system this would query a knowledge base or external API. Here we return
    hard‑coded informative statements to guide the recommendation and explanation.
    """
    knowledge_base = {
        "mobility": (
            "Using public transport or active mobility options like cycling greatly reduces per‑capita carbon emissions. "
            "Private cars typically emit significantly more CO₂ per passenger, even when accounting for modern engine efficiency."
        ),
        "energy": (
            "Switching to renewable energy sources and reducing overall consumption are key actions for reducing household carbon footprints. "
            "Small changes, such as turning off unused appliances and lowering heating, accumulate over time."
        ),
        "digital": (
            "Streaming video at lower resolutions reduces data transfer and the energy demand of data centres. "
            "Choosing HD instead of 4K can cut the associated emissions by almost half without greatly impacting viewing quality."
        ),
        "general": (
            "Adopting sustainable habits across mobility, energy and digital consumption can significantly lower your environmental impact."
        )
    }
    return knowledge_base.get(context, knowledge_base["general"])


def policy_constraints(recommendation: Dict[str, Any]) -> Dict[str, str]:
    """
    Check a recommendation for basic ethical policy violations.

    If the recommendation text contains imperative language such as "must",
    we flag it as manipulative. This simple check can be extended to enforce
    fairness, safety or other constraints.

    Parameters
    ----------
    recommendation : dict
        Recommendation object containing a 'recommendation' string.

    Returns
    -------
    dict
        A status dictionary with either {"status": "ok"} or {"status": "warning", "reason": ...}.
    """
    text = recommendation.get("recommendation", "")
    if "must" in text.lower():
        return {
            "status": "warning",
            "reason": "possible manipulation detected"
        }
    return {"status": "ok"}


def log_decision(data: Dict[str, Any]) -> None:
    """
    Append a recommendation event to the logs/decisions.json file with a timestamp.

    Each line in the file is a JSON object containing the decision result and metadata.

    Parameters
    ----------
    data : dict
        The result dictionary returned by the orchestrator pipeline. It will be augmented
        with a timestamp field before being logged.
    """
    # Determine logs directory relative to this file
    base_dir = os.path.dirname(os.path.dirname(__file__))
    logs_dir = os.path.join(base_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    file_path = os.path.join(logs_dir, "decisions.json")
    data_with_time = dict(data)
    data_with_time["timestamp"] = datetime.datetime.now().isoformat()
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data_with_time) + "\n")