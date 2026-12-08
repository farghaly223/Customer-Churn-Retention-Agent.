"""Shared helpers for tool result envelopes."""

from typing import Any


def success(tool: str, data: Any) -> dict:
    """Return a successful tool result in the format the agent expects."""
    return {"ok": True, "tool": tool, "data": data, "error": None}


def failure(
    tool: str,
    code: str,
    message: str,
    details: Any = None,
) -> dict:
    """Return a failed tool result without pretending the tool succeeded."""
    return {
        "ok": False,
        "tool": tool,
        "data": None,
        "error": {"code": code, "message": message, "details": details},
    }
