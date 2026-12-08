"""Parsing and validation for the LLM's explicit agent decision."""

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any


ALLOWED_ACTIONS = {"call_tool", "ask_user", "final_answer"}
ALLOWED_TOOLS = {
    "predict_churn",
    "search_retention_documents",
    "query_retention_graph",
}
_ACTION_ALIASES = {
    "tool_call": "call_tool",
    "use_tool": "call_tool",
    "final": "final_answer",
    "answer": "final_answer",
    "clarify": "ask_user",
    "question": "ask_user",
}
_TOOL_ALIASES = {name.lower(): name for name in ALLOWED_TOOLS}
_TOOL_ARGUMENT_KEYS = {
    "predict_churn": ("customer_data",),
    "search_retention_documents": ("query", "k"),
    "query_retention_graph": (
        "customer_id",
        "segment",
        "plan",
        "contract",
        "tenure",
        "monthly_charges",
    ),
}


@dataclass
class AgentDecision:
    """One explicit decision made by the LLM."""

    action: str
    reasoning: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    customer_data: dict[str, Any] | None = None
    question: str | None = None
    answer: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_json_object(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The LLM response was empty; expected a JSON decision object.")

    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        raise ValueError("The LLM response does not contain a JSON object.")

    try:
        payload, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    except json.JSONDecodeError as exc:
        raise ValueError(f"The LLM response contains invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("The LLM decision must be a JSON object.")
    return payload


def _normalise_action(payload: dict[str, Any]) -> str:
    raw_action = payload.get("action")
    if isinstance(raw_action, str) and raw_action.strip():
        action = raw_action.strip().lower()
        return _ACTION_ALIASES.get(action, action)

    if payload.get("tool_name") or payload.get("tool") or payload.get("name"):
        return "call_tool"
    if payload.get("question"):
        return "ask_user"
    if payload.get("answer") or payload.get("response") or payload.get("final_answer"):
        return "final_answer"
    return ""


def parse_decision(text: str) -> AgentDecision:
    """Parse and validate one LLM decision."""
    payload = _extract_json_object(text)
    action = _normalise_action(payload)
    if action not in ALLOWED_ACTIONS:
        raise ValueError(
            f"Invalid action {action!r}. Expected one of {sorted(ALLOWED_ACTIONS)}."
        )

    reasoning_value = payload.get("reasoning") or ""
    reasoning = reasoning_value if isinstance(reasoning_value, str) else str(reasoning_value)

    customer_data = payload.get("customer_data")
    if customer_data is not None and not isinstance(customer_data, dict):
        raise ValueError("customer_data must be a JSON object when provided.")

    if action == "call_tool":
        raw_tool_name = (
            payload.get("tool_name")
            or payload.get("tool")
            or payload.get("name")
        )
        if not isinstance(raw_tool_name, str) or not raw_tool_name.strip():
            raise ValueError("call_tool decisions require a non-empty tool_name.")
        stripped_name = raw_tool_name.strip()
        tool_name = _TOOL_ALIASES.get(stripped_name.lower(), stripped_name)
        if tool_name not in ALLOWED_TOOLS:
            raise ValueError(
                f"Unknown tool {tool_name!r}. Expected one of {sorted(ALLOWED_TOOLS)}."
            )
        tool_args = payload.get("tool_args", payload.get("arguments"))
        if tool_args is None:
            tool_args = {
                key: payload[key]
                for key in _TOOL_ARGUMENT_KEYS[tool_name]
                if key in payload
            }
        if not isinstance(tool_args, dict):
            raise ValueError("call_tool decisions require tool_args as a JSON object.")
        return AgentDecision(
            action=action,
            reasoning=reasoning,
            tool_name=tool_name,
            tool_args=tool_args,
            customer_data=customer_data,
        )

    if action == "ask_user":
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("ask_user decisions require a non-empty question.")
        return AgentDecision(
            action=action,
            reasoning=reasoning,
            customer_data=customer_data,
            question=question.strip(),
        )

    answer = payload.get("answer") or payload.get("response") or payload.get("final_answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("final_answer decisions require a non-empty answer.")
    return AgentDecision(
        action=action,
        reasoning=reasoning,
        customer_data=customer_data,
        answer=answer.strip(),
    )
