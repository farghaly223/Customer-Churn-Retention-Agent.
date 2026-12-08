"""Pure conditional-routing functions used by the LangGraph graph."""

from src.agent.constants import clamp_max_iterations


def route_after_llm(state: dict) -> str:
    """Send tool decisions to the tool node; everything else ends the turn."""
    if state.get("status") == "error":
        return "end"
    if state.get("selected_action") == "call_tool":
        return "tools"
    return "end"


def route_after_tool(state: dict) -> str:
    """Return to the LLM until the five-iteration limit is reached."""
    iteration = int(state.get("iteration", 0))
    max_iterations = clamp_max_iterations(state.get("max_iterations"))
    return "limit_finalizer" if iteration >= max_iterations else "llm"
