"""Streamlit/UI entrypoint connecting `app.py` to the LangGraph retention agent."""

from __future__ import annotations

import os
import uuid
from typing import Any

from src.agent.constants import clamp_max_iterations
from src.env import load_env
from src.main import _extract_customer_json


def _message_text(message: Any) -> str:
    """Extract plain text from a LangChain message object or dict."""
    if isinstance(message, dict):
        content = message.get("content", "")
    else:
        content = getattr(message, "content", "")

    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or item))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip() if content is not None else ""


def _is_ai_message(message: Any) -> bool:
    if isinstance(message, dict):
        return str(message.get("role") or message.get("type") or "").lower() in {"ai", "assistant"}
    msg_type = getattr(message, "type", None)
    if msg_type is not None:
        return str(msg_type).lower() == "ai"
    return message.__class__.__name__ == "AIMessage"


def _extract_answer(state: dict[str, Any]) -> str:
    """Select the user-facing answer from final_response, pending_question, or AI messages."""
    for key in ("final_response", "pending_question"):
        value = state.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    for message in reversed(state.get("messages") or []):
        if _is_ai_message(message):
            text = _message_text(message)
            if text:
                return text

    if state.get("status") == "error":
        return "The agent encountered an error and could not complete the request."
    return "No grounded response was produced by the agent."


def _map_status(state: dict[str, Any]) -> str:
    """Map LangGraph AgentState status to the UI status contract."""
    raw_status = state.get("status")
    selected_action = state.get("selected_action")
    logs = state.get("iteration_logs") or []

    if raw_status == "error" or selected_action == "error":
        return "error"

    limit_ran = selected_action == "limit_finalizer" or any(
        log.get("event") == "limit_finalizer" or log.get("selected_action") == "limit_finalizer"
        for log in logs
    )
    if limit_ran:
        return "max_iterations"

    return "finished"


def _format_tool_result(result: dict[str, Any]) -> Any:
    if result.get("ok"):
        return result.get("data")
    if result.get("error") is not None:
        return {"error": result.get("error")}
    return result


def _build_iterations(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Build UI-friendly iteration steps from iteration_logs and tool_results."""
    logs = state.get("iteration_logs") or []
    tool_results = list(state.get("tool_results") or [])
    tool_result_index = 0
    iterations: list[dict[str, Any]] = []

    for index, log in enumerate(logs, start=1):
        selected_action = log.get("selected_action")
        event = log.get("event")
        tool_name = log.get("tool_name")

        if selected_action == "call_tool" and tool_name:
            action = str(tool_name)
        else:
            action = str(selected_action or event or "unknown")

        tool_output = log.get("tool_output")
        matched_result: dict[str, Any] | None = None
        if selected_action == "call_tool":
            if tool_result_index < len(tool_results):
                matched_result = tool_results[tool_result_index]
                tool_result_index += 1

        if tool_output is None:
            if log.get("error") is not None:
                tool_output = {"error": log.get("error")}
            elif matched_result is not None:
                tool_output = _format_tool_result(matched_result)

        reasoning = log.get("reasoning")
        if reasoning is None:
            reasoning = ""

        iterations.append(
            {
                "iteration": log.get("iteration", index),
                "reasoning": str(reasoning),
                "action": action,
                "tool_input": log.get("tool_input"),
                "tool_output": tool_output,
            }
        )

    return iterations


def _build_initial_state(message: str) -> dict[str, Any]:
    """Build a fresh AgentState dictionary for one UI turn."""
    max_iterations = clamp_max_iterations(os.getenv("MAX_ITERATIONS", "5"))
    extracted_customer = _extract_customer_json(message) or {}

    try:
        from langchain_core.messages import HumanMessage

        human_message: Any = HumanMessage(content=message, id=uuid.uuid4().hex)
    except ImportError:
        human_message = {"role": "human", "content": message}

    return {
        "messages": [human_message],
        "customer_data": dict(extracted_customer),
        "tool_results": [],
        "iteration": 0,
        "max_iterations": max_iterations,
        "selected_action": None,
        "last_decision": None,
        "last_tool_call_id": None,
        "last_tool_result": None,
        "pending_question": None,
        "final_response": None,
        "status": "running",
        "errors": [],
        "iteration_logs": [],
        "log_path": None,
        "task_id": uuid.uuid4().hex,
    }


def run_agent(message: str, *, graph: Any = None) -> dict[str, Any]:
    """Run one request through the LangGraph retention agent for the Streamlit UI."""
    if not isinstance(message, str) or not message.strip():
        return {
            "answer": "Please enter a customer question or JSON payload.",
            "status": "error",
            "iterations": [],
        }

    text = message.strip()
    try:
        load_env()
        compiled_graph = graph
        if compiled_graph is None:
            from src.agent.graph import build_default_graph

            compiled_graph = build_default_graph()

        initial_state = _build_initial_state(text)
        result = compiled_graph.invoke(initial_state, config={"recursion_limit": 40})
        if not isinstance(result, dict):
            raise TypeError(f"Expected dict state from graph.invoke, got {type(result).__name__}.")

        return {
            "answer": _extract_answer(result),
            "status": _map_status(result),
            "iterations": _build_iterations(result),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "answer": f"Could not run the retention agent: {exc}",
            "status": "error",
            "iterations": [],
        }
