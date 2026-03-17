"""
Recommendation Agent

This agent generates context‑aware sustainable recommendations by considering the
user profile, their estimated carbon footprint and relevant sustainability knowledge.
It returns a structured recommendation object with rationale and confidence.
"""

from typing import Dict, Any
from mcp_server.tools import compute_sustainability_score


def recommendation_agent(
    profile: Dict[str, Any],
    footprint: Dict[str, float],
    knowledge: str,
    context: str
) -> Dict[str, Any]:
    """
    Generate a sustainable recommendation.

    Parameters
    ----------
    profile : dict
        The user profile information.
    footprint : dict
        Estimated carbon footprint by category.
    knowledge : str
        Contextual sustainability knowledge.
    context : str
        High‑level domain ('mobility', 'energy', 'digital', etc.).

    Returns
    -------
    dict
        A recommendation object with keys:
            - recommendation: str
            - reasoning: str
            - expected_environmental_benefit: str
            - confidence_score: float
            - activity: str
            - sustainability_score: float
    """
    rec = {
        "recommendation": "",
        "reasoning": "",
        "expected_environmental_benefit": "",
        "confidence_score": 0.0,
        "activity": ""
    }
    # Mobility context
    if context == "mobility":
        transport = profile.get("transport", "car")
        if transport == "car":
            rec["recommendation"] = "Use public transport instead of your personal car"
            rec["activity"] = "public_transport"
            rec["confidence_score"] = 0.85
        elif transport == "bike":
            rec["recommendation"] = "Continue using your bike for mobility"
            rec["activity"] = "bike"
            rec["confidence_score"] = 0.9
        else:
            rec["recommendation"] = "Prefer public transport or active mobility options"
            rec["activity"] = "public_transport"
            rec["confidence_score"] = 0.75
        # Reasoning combines knowledge and footprint insight
        rec["reasoning"] = (
            f"{knowledge} Your current transport footprint is {footprint['transport']:.1f} (arbitrary units). "
            f"Choosing {rec['activity']} will lower this portion of your footprint considerably."
        )
        rec["expected_environmental_benefit"] = "Lower transport emissions through shared or active mobility"

    # Energy context
    elif context == "energy":
        energy_use = profile.get("energy_use", "medium")
        if energy_use == "high":
            rec["recommendation"] = "Reduce your household energy consumption by turning off unused appliances"
            rec["activity"] = "reduce_energy_consumption"
            rec["confidence_score"] = 0.8
            benefit = "reduced electricity demand and fossil fuel usage"
        elif energy_use == "medium":
            rec["recommendation"] = "Switch to renewable energy sources if available"
            rec["activity"] = "use_renewable_energy"
            rec["confidence_score"] = 0.75
            benefit = "lower greenhouse gas emissions by sourcing clean energy"
        else:
            rec["recommendation"] = "Continue practicing energy saving habits"
            rec["activity"] = "reduce_energy_consumption"
            rec["confidence_score"] = 0.65
            benefit = "maintained low energy consumption"
        rec["reasoning"] = (
            f"{knowledge} Your current household energy footprint is {footprint['energy']:.1f}. "
            f"{rec['recommendation']} will help lower or sustain this footprint."
        )
        rec["expected_environmental_benefit"] = benefit

    # Digital context
    elif context == "digital":
        streaming = profile.get("streaming", "hd")
        if streaming == "4k":
            rec["recommendation"] = "Reduce your streaming quality from 4K to HD"
            rec["activity"] = "reduce_streaming_quality"
            rec["confidence_score"] = 0.8
            benefit = "reduced bandwidth usage and energy consumption at data centres"
        elif streaming == "hd":
            rec["recommendation"] = "Continue streaming in HD instead of 4K"
            rec["activity"] = "switch_to_hd_streaming"
            rec["confidence_score"] = 0.7
            benefit = "balanced viewing quality and lower data demand"
        else:
            rec["recommendation"] = "Consider streaming at lower resolutions when possible"
            rec["activity"] = "reduce_streaming_quality"
            rec["confidence_score"] = 0.6
            benefit = "lower energy usage for streaming services"
        rec["reasoning"] = (
            f"{knowledge} Your current digital footprint is {footprint['digital']:.1f}. "
            f"{rec['recommendation']} will reduce this portion of your footprint."
        )
        rec["expected_environmental_benefit"] = benefit

    else:
        # Unknown context fallback
        rec["recommendation"] = "No recommendation available for this context"
        rec["reasoning"] = "The system does not recognise the provided context."
        rec["expected_environmental_benefit"] = ""
        rec["confidence_score"] = 0.0
        rec["activity"] = ""

    # Attach sustainability score
    if rec["activity"]:
        rec["sustainability_score"] = compute_sustainability_score(rec["activity"])
    else:
        rec["sustainability_score"] = 0.0
    return rec