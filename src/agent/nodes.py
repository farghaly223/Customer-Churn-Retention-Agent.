"""Node logic and LangGraph node factories for the retention agent."""

import json
import uuid
from typing import Any, Callable

from src.agent.constants import clamp_max_iterations
from src.agent.decision import AgentDecision
from src.agent.summary import (
    build_cached_tool_response,
    build_limit_response,
    build_recovery_response,
)
from src.tools.common import failure


def _lists(state: dict) -> tuple[list[dict], list[dict], list[dict]]:
    return (
        list(state.get("iteration_logs") or []),
        list(state.get("errors") or []),
        list(state.get("tool_results") or []),
    )


def _canonical_arguments(value: Any) -> str:
    return json.dumps(
        value or {},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def _find_successful_tool_call(
    state: dict,
    tool_name: str,
    tool_args: dict[str, Any],
) -> dict[str, Any] | None:
    """Find an identical successful call already recorded in the iteration logs."""
    wanted = _canonical_arguments(tool_args)
    for log in reversed(state.get("iteration_logs") or []):
        if (
            log.get("event") == "llm_decision"
            and log.get("selected_action") == "call_tool"
            and log.get("tool_ok") is True
            and log.get("tool_name") == tool_name
            and _canonical_arguments(log.get("tool_input")) == wanted
        ):
            return log
    return None


def apply_llm_decision(
    state: dict,
    decision: AgentDecision | None = None,
    error: Exception | None = None,
) -> dict:
    """Apply one LLM decision to the state without creating message objects.

    Keeping this logic separate from LangChain messages makes the iteration
    counting, missing-information path, and logging directly testable.
    """
    current_iteration = int(state.get("iteration", 0))
    max_iterations = clamp_max_iterations(state.get("max_iterations"))
    if current_iteration >= max_iterations:
        return apply_limit_finalizer(state)

    iteration = current_iteration + 1
    logs, errors, _ = _lists(state)
    customer_data = dict(state.get("customer_data") or {})

    if error is not None:
        message = f"I could not obtain a valid decision from the language model: {error}"
        logs.append(
            {
                "iteration": iteration,
                "event": "llm_decision",
                "selected_action": "error",
                "reasoning": "",
                "tool_name": None,
                "tool_input": None,
                "tool_output": None,
                "error": {"code": "llm_error", "message": str(error)},
                "final_response": message,
            }
        )
        errors.append(
            {
                "iteration": iteration,
                "tool": "llm",
                "error": {"code": "llm_error", "message": str(error)},
            }
        )
        return {
            "iteration": iteration,
            "selected_action": "error",
            "status": "error",
            "last_decision": None,
            "last_tool_call_id": None,
            "customer_data": customer_data,
            "pending_question": None,
            "final_response": message,
            "iteration_logs": logs,
            "errors": errors,
        }

    if decision is None:
        return apply_llm_decision(state, error=ValueError("No decision was returned."))
    if isinstance(decision, dict):
        decision = AgentDecision(**decision)

    if decision.customer_data:
        customer_data.update(decision.customer_data)

    if decision.action == "call_tool":
        tool_args = dict(decision.tool_args)
        if decision.tool_name == "predict_churn":
            supplied = tool_args.get("customer_data")
            if supplied is None:
                supplied = {}
            if isinstance(supplied, dict):
                tool_args["customer_data"] = {**customer_data, **supplied}

        duplicate = _find_successful_tool_call(state, decision.tool_name, tool_args)
        if duplicate is not None:
            response = build_cached_tool_response(
                decision.tool_name,
                {"data": duplicate.get("tool_output")},
                int(duplicate.get("iteration", 0)),
            )
            logs.append(
                {
                    "iteration": iteration,
                    "event": "llm_decision",
                    "selected_action": "duplicate_tool_call",
                    "reasoning": decision.reasoning,
                    "tool_name": decision.tool_name,
                    "tool_input": tool_args,
                    "tool_output": duplicate.get("tool_output"),
                    "tool_ok": True,
                    "error": None,
                    "duplicate_of_iteration": duplicate.get("iteration"),
                    "final_response": response,
                }
            )
            return {
                "iteration": iteration,
                "selected_action": "duplicate_tool_call",
                "status": "final",
                "last_decision": decision.to_dict(),
                "last_tool_call_id": None,
                "customer_data": customer_data,
                "tool_results": list(state.get("tool_results") or []),
                "pending_question": None,
                "final_response": response,
                "iteration_logs": logs,
                "errors": errors,
            }

        tool_call_id = uuid.uuid4().hex
        last_decision = decision.to_dict()
        last_decision["tool_args"] = tool_args
        last_decision["tool_call_id"] = tool_call_id
        logs.append(
            {
                "iteration": iteration,
                "event": "llm_decision",
                "selected_action": "call_tool",
                "reasoning": decision.reasoning,
                "tool_name": decision.tool_name,
                "tool_input": tool_args,
                "tool_output": None,
                "error": None,
            }
        )
        return {
            "iteration": iteration,
            "selected_action": "call_tool",
            "status": "running",
            "last_decision": last_decision,
            "last_tool_call_id": tool_call_id,
            "customer_data": customer_data,
            "pending_question": None,
            "final_response": None,
            "iteration_logs": logs,
            "errors": errors,
        }

    if decision.action == "ask_user":
        logs.append(
            {
                "iteration": iteration,
                "event": "llm_decision",
                "selected_action": "ask_user",
                "reasoning": decision.reasoning,
                "tool_name": None,
                "tool_input": None,
                "tool_output": None,
                "error": None,
                "question": decision.question,
            }
        )
        return {
            "iteration": iteration,
            "selected_action": "ask_user",
            "status": "awaiting_user",
            "last_decision": decision.to_dict(),
            "last_tool_call_id": None,
            "customer_data": customer_data,
            "pending_question": decision.question,
            "final_response": None,
            "iteration_logs": logs,
            "errors": errors,
        }

    if decision.action == "final_answer":
        logs.append(
            {
                "iteration": iteration,
                "event": "llm_decision",
                "selected_action": "final_answer",
                "reasoning": decision.reasoning,
                "tool_name": None,
                "tool_input": None,
                "tool_output": None,
                "error": None,
                "final_response": decision.answer,
            }
        )
        return {
            "iteration": iteration,
            "selected_action": "final_answer",
            "status": "final",
            "last_decision": decision.to_dict(),
            "last_tool_call_id": None,
            "customer_data": customer_data,
            "pending_question": None,
            "final_response": decision.answer,
            "iteration_logs": logs,
            "errors": errors,
        }

    return apply_llm_decision(state, error=ValueError(f"Unknown action: {decision.action!r}"))


def apply_tool_result(state: dict, result: dict) -> dict:
    """Attach one tool result to the current iteration and update its log."""
    if not isinstance(result, dict):
        result = failure("unknown", "tool_exception", "The tool returned a non-dictionary result.")

    iteration = int(state.get("iteration", 0))
    logs, errors, tool_results = _lists(state)
    tool_name = result.get("tool") or (state.get("last_decision") or {}).get("tool_name") or "unknown"

    if not result.get("ok"):
        errors.append(
            {
                "iteration": iteration,
                "tool": tool_name,
                "error": result.get("error"),
            }
        )

    for log in reversed(logs):
        if (
            log.get("iteration") == iteration
            and log.get("event") == "llm_decision"
            and log.get("selected_action") == "call_tool"
        ):
            log["tool_output"] = result.get("data") if result.get("ok") else None
            log["tool_ok"] = bool(result.get("ok"))
            log["error"] = result.get("error")
            break

    tool_results.append(result)
    return {
        "iteration": iteration,
        "selected_action": "tool_result",
        "status": "running",
        "tool_results": tool_results,
        "last_tool_result": result,
        "iteration_logs": logs,
        "errors": errors,
    }


def apply_llm_failure(state: dict, error: Exception) -> dict:
    """Recover from an invalid LLM decision when a successful result already exists."""
    has_successful_result = any(
        result.get("ok") for result in state.get("tool_results") or []
    )
    if not has_successful_result:
        return apply_llm_decision(state, error=error)

    current_iteration = int(state.get("iteration", 0))
    max_iterations = clamp_max_iterations(state.get("max_iterations"))
    if current_iteration >= max_iterations:
        return apply_limit_finalizer(state)

    iteration = current_iteration + 1
    logs, errors, _ = _lists(state)
    response = build_recovery_response(state, error)
    error_record = {"code": "llm_decision_invalid", "message": str(error)}
    logs.append(
        {
            "iteration": iteration,
            "event": "llm_decision",
            "selected_action": "fallback_final",
            "reasoning": "Recovered from an invalid LLM decision using stored results.",
            "tool_name": None,
            "tool_input": None,
            "tool_output": None,
            "error": error_record,
            "final_response": response,
        }
    )
    errors.append(
        {
            "iteration": iteration,
            "tool": "llm",
            "error": {
                "code": "llm_decision_invalid_recovered",
                "message": str(error),
            },
        }
    )
    return {
        "iteration": iteration,
        "selected_action": "fallback_final",
        "status": "final",
        "last_decision": None,
        "last_tool_call_id": None,
        "customer_data": dict(state.get("customer_data") or {}),
        "pending_question": None,
        "final_response": response,
        "iteration_logs": logs,
        "errors": errors,
    }


def apply_limit_finalizer(state: dict) -> dict:
    """Produce a grounded final answer without another LLM call."""
    iteration = int(state.get("iteration", 0))
    logs, errors, _ = _lists(state)
    response = build_limit_response(state)
    logs.append(
        {
            "iteration": iteration,
            "event": "limit_finalizer",
            "selected_action": "limit_finalizer",
            "reasoning": "The maximum iteration limit was reached.",
            "tool_name": None,
            "tool_input": None,
            "tool_output": None,
            "error": None,
            "final_response": response,
        }
    )
    return {
        "iteration": iteration,
        "selected_action": "limit_finalizer",
        "status": "final",
        "pending_question": None,
        "final_response": response,
        "iteration_logs": logs,
        "errors": errors,
        "last_tool_call_id": None,
    }


def _ai_message_for_update(update: dict, state: dict):
    from langchain_core.messages import AIMessage

    action = update.get("selected_action")
    if action == "call_tool":
        decision = update.get("last_decision") or {}
        return AIMessage(
            content=json.dumps(decision, ensure_ascii=False, default=str),
            tool_calls=[
                {
                    "name": decision.get("tool_name"),
                    "args": decision.get("tool_args") or {},
                    "id": decision.get("tool_call_id"),
                }
            ],
        )
    if action == "ask_user":
        return AIMessage(content=update.get("pending_question") or "Please provide more information.")
    if action in {
        "final_answer",
        "duplicate_tool_call",
        "fallback_final",
        "limit_finalizer",
        "error",
    }:
        return AIMessage(content=update.get("final_response") or "The agent could not continue.")
    return AIMessage(content="The agent could not continue.")


def make_llm_node(planner) -> Callable[[dict], dict]:
    """Create the LangGraph LLM node around a planner."""

    def llm_node(state: dict) -> dict:
        current = int(state.get("iteration", 0))
        max_iterations = clamp_max_iterations(state.get("max_iterations"))
        if current >= max_iterations:
            update = apply_limit_finalizer(state)
        else:
            try:
                decision = planner.decide(state.get("messages", []), state)
                update = apply_llm_decision(state, decision)
            except Exception as exc:
                update = apply_llm_failure(state, exc)
        return {**update, "messages": [_ai_message_for_update(update, state)]}

    return llm_node


def make_tool_node(execute_tool_fn) -> Callable[[dict], dict]:
    """Create the LangGraph tool node around the injected executor."""

    def tool_node(state: dict) -> dict:
        decision = state.get("last_decision") or {}
        tool_name = decision.get("tool_name")
        tool_args = decision.get("tool_args") or {}
        try:
            result = execute_tool_fn(tool_name, tool_args)
        except Exception as exc:
            result = failure(
                tool_name or "unknown",
                "tool_exception",
                f"The tool failed unexpectedly: {exc}",
                {"exception_type": type(exc).__name__},
            )
        update = apply_tool_result(state, result)

        from langchain_core.messages import ToolMessage

        tool_call_id = (
            state.get("last_tool_call_id")
            or (decision.get("tool_call_id"))
            or uuid.uuid4().hex
        )
        message = ToolMessage(
            content=json.dumps(result, ensure_ascii=False, default=str),
            tool_call_id=tool_call_id,
        )
        return {**update, "messages": [message]}

    return tool_node


def make_limit_node() -> Callable[[dict], dict]:
    """Create the deterministic finalizer node."""

    def limit_node(state: dict) -> dict:
        update = apply_limit_finalizer(state)
        from langchain_core.messages import AIMessage

        return {
            **update,
            "messages": [AIMessage(content=update.get("final_response") or "")],
        }

    return limit_node
