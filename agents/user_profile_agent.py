"""
User Profile Agent

This agent retrieves and (in a real system) could update user profiles. It
serves as a thin wrapper around the MCP tool `get_user_profile` to maintain
a consistent agent interface.
"""

from typing import Dict, Any
from mcp_server.tools import get_user_profile


def user_profile_agent(profile_id: str) -> Dict[str, Any]:
    """
    Retrieve a user profile by ID.

    Parameters
    ----------
    profile_id : str
        The identifier of the user profile to retrieve.

    Returns
    -------
    dict
        A dictionary representing the user's profile.
    """
    return get_user_profile(profile_id)