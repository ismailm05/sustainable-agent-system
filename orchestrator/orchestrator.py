"""Pipeline orchestration for the intelligent sustainability system."""

from typing import Any, Dict

from agents.ethical_agent import ethical_agent
from agents.explainability_motivation_agent import explainability_motivation_agent
from agents.footprint_agent import footprint_agent
from agents.knowledge_agent import knowledge_agent
from agents.recommendation_agent import recommendation_agent
from agents.user_profile_agent import user_profile_agent
from mcp_server.server import mcp_log_decision


def run_pipeline(profile: Dict[str, Any], context: str) -> Dict[str, Any]:
    """Execute the recommendation pipeline."""

    profile = user_profile_agent(profile)
    footprint = footprint_agent(profile)
    knowledge = knowledge_agent(context, profile=profile)
    recommendation = recommendation_agent(profile, footprint, knowledge, context)
    ethics = ethical_agent(recommendation)
    explanation_bundle = explainability_motivation_agent(
        recommendation, footprint, knowledge, ethics
    )
    result = {
        "profile_id": "custom_user_input",
        "context": context,
        "profile": profile,
        "footprint": footprint,
        "knowledge": knowledge,
        "external_data": recommendation.get("external_data", {}),
        "recommendation": recommendation,
        "ethics": ethics,
        "explanation": explanation_bundle["explanation"],
        "motivation": explanation_bundle["motivation"],
    }
    mcp_log_decision(result)
    return result
