"""LangGraph state for one retention-agent task."""

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """Mutable state shared by the LangGraph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    request: str
    customer_data: dict[str, Any]
    tool_results: list[dict[str, Any]]
    iteration: int
    max_iterations: int
    selected_action: str | None
    last_decision: dict[str, Any] | None
    last_tool_call_id: str | None
    last_tool_result: dict[str, Any] | None
    pending_question: str | None
    final_response: str | None
    status: str
    errors: list[dict[str, Any]]
    iteration_logs: list[dict[str, Any]]
    log_path: str | None
    task_id: str | None
