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
    "return_answer": "final_answer",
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
_CODE_FENCE = re.compile(r"\x60{3}(?:json)?\s*(.*?)\x60{3}", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA = re.compile(r'("(?:\\.|[^"\\])*")|,(?=\s*[\]}])', re.DOTALL)


class DecisionParseError(ValueError):
    """A planner response could not be read as one valid decision."""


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
        raise DecisionParseError("The LLM response was empty.")

    cleaned = text.strip().lstrip("\ufeff")
    fenced = _CODE_FENCE.search(cleaned)
    if fenced and "{" not in cleaned[:fenced.start()]:
        cleaned = fenced.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if cleaned.startswith("[") or start < 0 or end < start:
        raise DecisionParseError("Expected one JSON decision object.")

    candidate = cleaned[start:end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        repaired = _TRAILING_COMMA.sub(lambda match: match[1] or "", candidate)
    try:
        return json.loads(repaired, strict=False)
    except json.JSONDecodeError as exc:
        raise DecisionParseError(
            f"Invalid decision JSON at line {exc.lineno}, column {exc.colno}."
        ) from exc


def _normalise_action(payload: dict[str, Any]) -> str:
    raw_action = payload.get("action")
    if raw_action is not None:
        if not isinstance(raw_action, str):
            return ""
        action = re.sub(r"[\s-]+", "_", raw_action.strip().lower())
        return _ACTION_ALIASES.get(action, action)

    candidates = [
        action
        for action, fields in (
            ("call_tool", ("tool_name", "tool", "name")),
            ("ask_user", ("question",)),
            ("final_answer", ("answer", "response", "final_answer")),
        )
        if any(payload.get(field) for field in fields)
    ]
    return candidates[0] if len(candidates) == 1 else ""


def parse_decision(text: str) -> AgentDecision:
    """Parse and validate one LLM decision."""
    return validate_decision(_extract_json_object(text))


def validate_decision(payload: dict[str, Any]) -> AgentDecision:
    """Validate a JSON decision or a decision submitted by an injected planner."""
    if not isinstance(payload, dict):
        raise DecisionParseError("The LLM decision must be a JSON object.")
    action = _normalise_action(payload)
    if action not in ALLOWED_ACTIONS:
        raise DecisionParseError(
            "Invalid action. Use call_tool, ask_user, or final_answer."
        )

    reasoning_value = payload.get("reasoning") or ""
    reasoning = reasoning_value if isinstance(reasoning_value, str) else str(reasoning_value)

    customer_data = payload.get("customer_data")
    if customer_data is not None and not isinstance(customer_data, dict):
        raise DecisionParseError("customer_data must be a JSON object when provided.")

    if action == "call_tool":
        raw_tool_name = (
            payload.get("tool_name")
            or payload.get("tool")
            or payload.get("name")
        )
        if not isinstance(raw_tool_name, str) or not raw_tool_name.strip():
            raise DecisionParseError("call_tool decisions require a non-empty tool_name.")
        stripped_name = raw_tool_name.strip()
        tool_name = _TOOL_ALIASES.get(stripped_name.lower(), stripped_name)
        if tool_name not in ALLOWED_TOOLS:
            raise DecisionParseError("Unknown tool. Select one of the three registered tools.")
        tool_args = payload.get("tool_args", payload.get("arguments"))
        if tool_args is None:
            tool_args = {
                key: payload[key]
                for key in _TOOL_ARGUMENT_KEYS[tool_name]
                if key in payload
            }
        if not isinstance(tool_args, dict):
            raise DecisionParseError("call_tool decisions require tool_args as a JSON object.")
        if tool_args.keys() - set(_TOOL_ARGUMENT_KEYS[tool_name]):
            raise DecisionParseError("tool_args contains an unexpected argument for this tool.")
        supplied = tool_args.get("customer_data")
        if supplied is not None and not isinstance(supplied, dict):
            raise DecisionParseError("predict_churn customer_data must be a JSON object.")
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
            raise DecisionParseError("ask_user decisions require a non-empty question.")
        return AgentDecision(
            action=action,
            reasoning=reasoning,
            customer_data=customer_data,
            question=question.strip(),
        )

    answer = payload.get("answer") or payload.get("response") or payload.get("final_answer")
    if not isinstance(answer, str) or not answer.strip():
        raise DecisionParseError("final_answer decisions require a non-empty answer.")
    answer = answer.strip()
    fenced = _CODE_FENCE.fullmatch(answer)
    candidate = fenced[1].strip() if fenced else answer
    if candidate.startswith(("{", "[")):
        try:
            nested = json.loads(candidate)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(nested, (dict, list)):
                raise DecisionParseError("The answer must be readable text or Markdown.")
    return AgentDecision(
        action=action,
        reasoning=reasoning,
        customer_data=customer_data,
        answer=answer,
    )
