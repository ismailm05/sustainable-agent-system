"""
Orchestrator

This module defines the main pipeline that coordinates the multi‑agent system.
It sequences calls to the various agents and tools, constructs the final response
and logs each decision for auditing and evaluation purposes.
"""

from typing import Dict, Any

from agents.user_profile_agent import user_profile_agent
from agents.footprint_agent import footprint_agent
from agents.knowledge_agent import knowledge_agent
from agents.recommendation_agent import recommendation_agent
from agents.ethical_agent import ethical_agent
from agents.explainability_motivation_agent import explainability_motivation_agent
from mcp_server.tools import log_decision


def run_pipeline(profile_id: str, context: str) -> Dict[str, Any]:
    """
    Execute the recommendation pipeline.

    The pipeline performs the following steps:
        1. Retrieve the user profile.
        2. Compute the user’s footprint.
        3. Retrieve contextual knowledge for the given context.
        4. Generate a recommendation.
        5. Perform an ethical check on the recommendation.
        6. Generate an explanation and motivational message.
        7. Log the decision.

    Parameters
    ----------
    profile_id : str
        Identifier of the user profile to use.
    context : str
        The domain of the recommendation ('mobility', 'energy', 'digital', etc.).

    Returns
    -------
    dict
        A composite result containing profile, footprint, knowledge, recommendation, ethics
        and explanation information.
    """
    profile = user_profile_agent(profile_id)
    footprint = footprint_agent(profile)
    knowledge = knowledge_agent(context)
    rec = recommendation_agent(profile, footprint, knowledge, context)
    ethics = ethical_agent(rec)
    expmot = explainability_motivation_agent(rec, footprint, knowledge, ethics)
    result = {
        "profile_id": profile_id,
        "context": context,
        "profile": profile,
        "footprint": footprint,
        "knowledge": knowledge,
        "recommendation": rec,
        "ethics": ethics,
        "explanation": expmot["explanation"],
        "motivation": expmot["motivation"],
    }
    # Log decision for auditing/analysis
    log_decision(result)
    return result