"""
Knowledge Agent

This agent retrieves contextual sustainability knowledge for a given context.
It wraps the MCP tool `get_knowledge` and could be extended to perform
complex retrievals using RAG techniques.
"""

from mcp_server.tools import get_knowledge


def knowledge_agent(context: str) -> str:
    """
    Retrieve contextual knowledge for the given context.

    Parameters
    ----------
    context : str
        The high‑level domain ('mobility', 'energy', 'digital', etc.).

    Returns
    -------
    str
        An informative string with sustainability facts relevant to the context.
    """
    return get_knowledge(context)