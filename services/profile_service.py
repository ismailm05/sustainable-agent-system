"""Profile normalization and footprint services.

These are internal application services, not agent-facing tools.
"""

from __future__ import annotations

from typing import Any, Dict

from mcp_server import tools as tool_impl


def normalize_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize incoming profile data into the internal schema."""

    return tool_impl.normalize_user_profile(profile)


def compute_footprint(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a deterministic footprint summary for a normalized profile."""

    return tool_impl.compute_footprint(profile)

