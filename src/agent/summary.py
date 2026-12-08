"""Deterministic summaries used when the iteration limit is reached."""

import json
from typing import Any

from src.agent.constants import clamp_max_iterations


def _short_json(value: Any, limit: int = 900) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def build_cached_tool_response(tool_name: str, result: dict[str, Any], prior_iteration: int) -> str:
    """Explain that an identical successful tool call was reused, not repeated."""
    return (
        f"I did not repeat the identical {tool_name} call because a successful "
        f"result from iteration {prior_iteration} is already available. "
        f"Stored result: {_short_json(result.get('data'))}. "
        "This answer is based on that actual tool result."
    )


def build_recovery_response(state: dict, error: Exception) -> str:
    """Return a grounded answer when the LLM decision is invalid after a tool succeeded."""
    findings = []
    for result in state.get("tool_results") or []:
        if result.get("ok"):
            findings.append(
                f"- {result.get('tool')}: {_short_json(result.get('data'))}"
            )

    lines = [
        "The language model returned an invalid decision after useful tool results "
        "had already been obtained.",
        f"LLM decision error: {error}",
        "Actual results already obtained:",
    ]
    lines.extend(findings)
    lines.append("No tool was rerun and no result was invented.")
    return "\n".join(lines)


def build_limit_response(state: dict) -> str:
    """Explain exactly what was obtained and what remains unresolved."""
    max_iterations = clamp_max_iterations(state.get("max_iterations"))
    tool_results = state.get("tool_results") or []
    tools_used: list[str] = []
    findings: list[str] = []
    errors: list[str] = []

    for result in tool_results:
        tool = result.get("tool", "unknown")
        if tool not in tools_used:
            tools_used.append(tool)
        if result.get("ok"):
            findings.append(f"- {tool}: {_short_json(result.get('data'))}")
        else:
            error = result.get("error") or {}
            errors.append(
                f"- {tool}: {error.get('code', 'error')} - "
                f"{error.get('message', 'no message')}"
            )

    lines = [
        f"I reached the {max_iterations}-iteration limit before completing the task.",
    ]
    if findings:
        lines.append("What was successfully obtained:")
        lines.extend(findings)
    if errors:
        lines.append("Errors:")
        lines.extend(errors)
    if not tool_results:
        lines.append("No tool results were obtained before the limit was reached.")
    lines.append("Tools used: " + (", ".join(tools_used) if tools_used else "none"))
    lines.append(
        "Unresolved: the task did not reach a complete final answer within the "
        "five-iteration limit. Do not assume any value that is not shown above."
    )
    return "\n".join(lines)
