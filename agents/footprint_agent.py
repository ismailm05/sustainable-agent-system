"""
Footprint Agent

This agent computes the carbon footprint of a user profile. It uses the
`compute_footprint` tool from the MCP server to estimate emissions by category
and returns a dictionary with per‑category and total values.
"""

from typing import Dict, Any
from mcp_server.tools import compute_footprint


def footprint_agent(profile: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute the carbon footprint for a given user profile.

    Parameters
    ----------
    profile : dict
        The user profile information.

    Returns
    -------
    dict
        A dictionary with keys 'transport', 'energy', 'digital' and 'total'.
    """
    return compute_footprint(profile)