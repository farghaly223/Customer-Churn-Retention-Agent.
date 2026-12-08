"""Node logic and LangGraph node factories for the retention agent."""

import json
import uuid
from typing import Any, Callable

from src.agent.constants import clamp_max_iterations
from src.agent.decision import AgentDecision, DecisionParseError, validate_decision
from src.agent.summary import (
    build_final_response,
    build_limit_response,
    build_recovery_response,
    customer_reference,
    missing_prediction_fields,
    request_text,
    requested_tools,
)
from src.tools.common import failure


def _lists(state: dict) -> tuple[list[dict], list[dict], list[dict]]:
    return (
        [dict(log) for log in state.get("iteration_logs") or []],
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


def _find_completed_tool_call(
    state: dict,
    tool_name: str,
    tool_args: dict[str, Any],
) -> dict[str, Any] | None:
    """Find an identical executed call, including a recorded failure."""
    wanted = _canonical_arguments(tool_args)
    for log in reversed(state.get("iteration_logs") or []):
        if (
            log.get("event") == "llm_decision"
            and log.get("selected_action") == "call_tool"
            and isinstance(log.get("tool_ok"), bool)
            and log.get("tool_name") == tool_name
            and _canonical_arguments(log.get("tool_input")) == wanted
        ):
            return log
    return None


def _decision_error(error: Exception, code: str) -> dict[str, str]:
    if isinstance(error, DecisionParseError):
        message = str(error)
    else:
        message = "The language model could not produce a decision."
    return {"code": code, "message": message, "exception_type": type(error).__name__}


def _pending_lookup(state: dict, requested: set[str]) -> AgentDecision | None:
    """Recover an explicitly requested lookup when its real inputs are available."""
    pending = requested - {result.get("tool") for result in state.get("tool_results") or []}
    if not pending:
        return None
    customer_id = customer_reference(state)
    request = request_text(state)
    arguments = (
        ("predict_churn", {} if state.get("customer_data") and not missing_prediction_fields(state) else None),
        ("query_retention_graph", {"customer_id": customer_id} if customer_id else None),
        ("search_retention_documents", {"query": request.split("{", 1)[0].strip()} if request else None),
    )
    for tool, args in arguments:
        if tool in pending and args is not None:
            return AgentDecision(
                action="call_tool", tool_name=tool, tool_args=args,
                reasoning="The user requested this lookup and supplied the necessary input.",
            )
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
        record = _decision_error(error, "llm_error")
        message = (
            "I could not obtain a valid decision from the language model.\n\n"
            + build_final_response(state)
        )
        logs.append(
            {
                "iteration": iteration,
                "event": "llm_decision",
                "selected_action": "error",
                "reasoning": "",
                "tool_name": None,
                "tool_input": None,
                "tool_output": None,
                "error": record,
                "final_response": message,
            }
        )
        errors.append(
            {
                "iteration": iteration,
                "tool": "llm",
                "error": record,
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

    try:
        payload = decision.to_dict() if isinstance(decision, AgentDecision) else decision
        decision = validate_decision(payload)
    except DecisionParseError as exc:
        return apply_llm_failure(state, exc)

    results = state.get("tool_results") or []
    requested = requested_tools(state)
    lookup = _pending_lookup(state, requested)
    if lookup and (decision.action != "call_tool" or decision.tool_name not in requested):
        decision = lookup
    elif (
        decision.action == "call_tool"
        and requested
        and decision.tool_name not in requested
        and requested <= {result.get("tool") for result in results}
    ):
        decision = AgentDecision(action="final_answer", answer="The results are ready.")
    predicting = decision.action == "call_tool" and decision.tool_name == "predict_churn"
    if predicting or "predict_churn" in requested:
        fields = missing_prediction_fields(state)
    else:
        fields = []
    if predicting and fields and lookup and lookup.tool_name != "predict_churn":
        decision = lookup
        predicting = False
    if fields and (predicting or decision.action in {"ask_user", "final_answer"}):
        decision = AgentDecision(action="ask_user", reasoning="Required ML inputs are missing.")
    elif decision.action == "ask_user" and requested and requested <= {
        result.get("tool") for result in results if result.get("ok") is True
    }:
        decision = AgentDecision(action="final_answer", answer="The results are ready.")

    if decision.action == "call_tool":
        tool_args = dict(decision.tool_args)
        if decision.tool_name == "predict_churn":
            tool_args["customer_data"] = customer_data
        if decision.tool_name == "query_retention_graph" and "query_retention_graph" in requested:
            customer_id = customer_reference(state)
            if customer_id:
                segment = tool_args.get("segment")
                tool_args = {"customer_id": customer_id}
                if isinstance(segment, str) and segment.lower() in request_text(state).lower():
                    tool_args["segment"] = segment
        if decision.tool_name == "search_retention_documents" and not tool_args.get("query"):
            if lookup and lookup.tool_name == "search_retention_documents":
                tool_args.update(lookup.tool_args)

        duplicate = _find_completed_tool_call(state, decision.tool_name, tool_args)
        if duplicate is not None:
            response = build_final_response(state, missing_fields=fields)
            logs.append(
                {
                    "iteration": iteration,
                    "event": "llm_decision",
                    "selected_action": "duplicate_tool_call",
                    "reasoning": decision.reasoning,
                    "tool_name": decision.tool_name,
                    "tool_input": tool_args,
                    "tool_output": duplicate.get("tool_output"),
                    "tool_ok": duplicate["tool_ok"],
                    "error": duplicate.get("error"),
                    "duplicate_of_iteration": duplicate.get("iteration"),
                    "final_response": response,
                }
            )
            return {
                "iteration": iteration,
                "selected_action": "duplicate_tool_call",
                "status": "awaiting_user" if fields else "final",
                "last_decision": decision.to_dict(),
                "last_tool_call_id": None,
                "customer_data": customer_data,
                "tool_results": list(state.get("tool_results") or []),
                "pending_question": response if fields else None,
                "final_response": None if fields else response,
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
                "tool_call_id": tool_call_id,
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
        question = build_final_response(
            state, question=decision.question or "", missing_fields=fields,
        )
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
                "question": question,
            }
        )
        return {
            "iteration": iteration,
            "selected_action": "ask_user",
            "status": "awaiting_user",
            "last_decision": decision.to_dict(),
            "last_tool_call_id": None,
            "customer_data": customer_data,
            "pending_question": question,
            "final_response": None,
            "iteration_logs": logs,
            "errors": errors,
        }

    if decision.action == "final_answer":
        response = build_final_response(state, answer=decision.answer)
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
                "final_response": response,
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
            "final_response": response,
            "iteration_logs": logs,
            "errors": errors,
        }

def apply_tool_result(state: dict, result: dict) -> dict:
    """Attach one tool result to the current iteration and update its log."""
    expected = (state.get("last_decision") or {}).get("tool_name")
    if not isinstance(result, dict) or not (
        isinstance(result.get("tool"), str)
        and (expected is None or result["tool"] == expected)
        and (
            (result.get("ok") is True and isinstance(result.get("data"), dict) and result.get("error") is None)
            or (result.get("ok") is False and result.get("data") is None and isinstance(result.get("error"), dict))
        )
    ):
        result = failure(
            expected or "unknown", "invalid_tool_result",
            "The tool returned an invalid result.",
        )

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
    """Recover with an available lookup or render the work already completed."""
    current_iteration = int(state.get("iteration", 0))
    max_iterations = clamp_max_iterations(state.get("max_iterations"))
    if current_iteration >= max_iterations:
        return apply_limit_finalizer(state)

    requested = requested_tools(state)
    lookup = _pending_lookup(state, requested)
    if lookup:
        update = apply_llm_decision(state, lookup)
        record = _decision_error(error, "llm_decision_invalid_recovered")
        update["iteration_logs"][-1]["decision_error"] = record
        update["errors"].append({"iteration": update["iteration"], "tool": "llm", "error": record})
        return update

    has_successful_result = any(
        result.get("ok") is True for result in state.get("tool_results") or []
    )
    fields = missing_prediction_fields(state) if "predict_churn" in requested else []
    if not has_successful_result and not fields:
        return apply_llm_decision(state, error=error)

    iteration = current_iteration + 1
    logs, errors, _ = _lists(state)
    response = build_recovery_response(state)
    error_record = _decision_error(error, "llm_decision_invalid")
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
            "error": {**error_record, "code": "llm_decision_invalid_recovered"},
        }
    )
    return {
        "iteration": iteration,
        "selected_action": "fallback_final",
        "status": "awaiting_user" if fields else "final",
        "last_decision": None,
        "last_tool_call_id": None,
        "customer_data": dict(state.get("customer_data") or {}),
        "pending_question": response if fields else None,
        "final_response": None if fields else response,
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


def _ai_message_for_update(update: dict):
    from langchain_core.messages import AIMessage

    action = update.get("selected_action")
    if action == "call_tool":
        decision = update.get("last_decision") or {}
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": decision.get("tool_name"),
                    "args": decision.get("tool_args") or {},
                    "id": decision.get("tool_call_id"),
                }
            ],
        )
    if update.get("status") == "awaiting_user":
        decision = update.get("last_decision") or {}
        return AIMessage(content=decision.get("question") or "Please provide the missing customer features as JSON.")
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
        return {**update, "messages": [_ai_message_for_update(update)]}

    return llm_node


def make_tool_node(execute_tool_fn) -> Callable[[dict], dict]:
    """Create the LangGraph tool node around the injected executor."""

    def tool_node(state: dict) -> dict:
        decision = state.get("last_decision") or {}
        tool_name = decision.get("tool_name")
        tool_args = decision.get("tool_args") or {}
        try:
            fields = missing_prediction_fields(state) if tool_name == "predict_churn" else []
            if fields:
                result = failure(
                    tool_name, "missing_ml_fields",
                    "A user-supplied feature record is required for prediction.",
                    {"missing_fields": fields},
                )
            else:
                result = execute_tool_fn(tool_name, tool_args)
        except Exception as exc:
            result = failure(
                tool_name or "unknown",
                "tool_exception",
                "The tool failed unexpectedly.",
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
            content=json.dumps(update["last_tool_result"], ensure_ascii=False, default=str),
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
