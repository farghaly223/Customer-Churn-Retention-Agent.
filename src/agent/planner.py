"""LLM planner using Ollama's OpenAI-compatible endpoint or OpenAI."""

import json
import os
from typing import Any

from src.agent.constants import clamp_max_iterations
from src.agent.decision import AgentDecision, parse_decision
from src.agent.prompts import build_system_prompt
from src.agent.summary import missing_prediction_fields, requested_tools
from src.env import load_env


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM provider is not installed or configured."""


def create_llm():
    """Create a configurable ChatOpenAI client.

    Ollama exposes an OpenAI-compatible endpoint at
    http://localhost:11434/v1, so the same client works for local Ollama and
    hosted OpenAI-compatible providers.
    """
    load_env()
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    model = os.getenv("LLM_MODEL", "qwen2.5:7b").strip()
    try:
        temperature = float(os.getenv("LLM_TEMPERATURE", "0"))
    except ValueError:
        temperature = 0.0

    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise LLMConfigurationError(
            "The LLM client needs langchain-openai. Install Phase 2 dependencies "
            "with: pip install -r requirements.txt"
        ) from exc

    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_retries": 0,
    }
    if provider == "ollama":
        kwargs["base_url"] = os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434/v1",
        )
        kwargs["api_key"] = os.getenv("OLLAMA_API_KEY", "ollama")
    elif provider in {"openai", "openai_compatible"}:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise LLMConfigurationError(
                "OPENAI_API_KEY is not set. Add it to .env or use LLM_PROVIDER=ollama."
            )
        kwargs["api_key"] = api_key
        base_url = os.getenv("OPENAI_BASE_URL")
        if base_url:
            kwargs["base_url"] = base_url
    else:
        raise LLMConfigurationError(
            "Unknown LLM provider. Use 'ollama', 'openai', or "
            "'openai_compatible'."
        )

    try:
        return ChatOpenAI(**kwargs)
    except Exception as exc:
        raise LLMConfigurationError(
            "Could not create the LLM client. Check the provider configuration."
        ) from exc


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or item))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _message_role(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("role") or message.get("type") or "message")
    return str(getattr(message, "type", None) or message.__class__.__name__)


def _message_text(message: Any) -> str:
    if isinstance(message, dict):
        content = message.get("content", "")
    else:
        content = getattr(message, "content", "")
    return _content_text(content)


def _format_messages(messages: list[Any]) -> str:
    conversation = []
    for message in messages:
        role = _message_role(message).lower()
        tool_calls = message.get("tool_calls") if isinstance(message, dict) else getattr(message, "tool_calls", None)
        if role in {"human", "user", "ai", "assistant"} and not tool_calls:
            conversation.append(f"{role.upper()}: {_message_text(message)}")
    return "\n\n".join(conversation) or "(no conversation yet)"


def _completed_tool_calls(state: dict) -> list[dict[str, Any]]:
    """Attach argument and iteration metadata to each stored tool result."""
    attempts = [
        log for log in state.get("iteration_logs") or []
        if log.get("selected_action") == "call_tool" and isinstance(log.get("tool_ok"), bool)
    ]
    completed = []
    for index, result in enumerate(state.get("tool_results") or []):
        log = attempts[index] if index < len(attempts) else {}
        completed.append({
            "iteration": log.get("iteration"),
            "arguments": log.get("tool_input"),
            **result,
        })
    return completed


def _state_context(state: dict) -> str:
    current = int(state.get("iteration", 0))
    maximum = clamp_max_iterations(state.get("max_iterations"))
    next_iteration = min(current + 1, maximum)
    customer_data = state.get("customer_data") or {}
    completed_calls = _completed_tool_calls(state)
    lines = [
        f"Current iteration: {next_iteration} of {maximum}.",
        f"User-supplied customer data: {json.dumps(customer_data, ensure_ascii=False, default=str)}",
        "Completed tool calls (latest last): "
        + json.dumps(completed_calls, ensure_ascii=False, default=str),
    ]
    if completed_calls:
        lines.append("Do not call the same tool again with identical arguments.")
    if "predict_churn" in requested_tools(state):
        fields = missing_prediction_fields(state)
        if fields:
            lines.append("Churn prediction requires more user-supplied features: " + ", ".join(fields))
    if next_iteration >= maximum:
        lines.append("This is the last allowed iteration. Return final_answer, not another tool call.")
    return "## Current state\n" + "\n".join(lines)


class LLMPlanner:
    """Ask one chat model for an explicit JSON decision."""

    def __init__(self, llm, system_prompt: str | None = None):
        self.llm = llm
        self.system_prompt = system_prompt or build_system_prompt()

    def decide(self, messages: list[Any], state: dict) -> AgentDecision:
        human_content = (
            _state_context(state)
            + "\n\n## Conversation\n"
            + _format_messages(messages)
            + "\n\nReturn only the JSON decision object now."
        )
        from langchain_core.messages import HumanMessage, SystemMessage

        request = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=human_content),
        ]
        response = self.llm.invoke(request)
        content = getattr(response, "content", response)
        return parse_decision(_content_text(content))
