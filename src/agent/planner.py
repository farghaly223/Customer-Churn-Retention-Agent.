"""LLM planner using Ollama's OpenAI-compatible endpoint or OpenAI."""

import json
import os
from typing import Any

from src.agent.constants import clamp_max_iterations
from src.agent.decision import AgentDecision, parse_decision
from src.agent.prompts import build_system_prompt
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
            f"Unknown LLM_PROVIDER={provider!r}. Use 'ollama', 'openai', or "
            "'openai_compatible'."
        )

    try:
        return ChatOpenAI(**kwargs)
    except Exception as exc:
        raise LLMConfigurationError(
            f"Could not create the LLM client for provider {provider!r}: {exc}"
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
    if not messages:
        return "(no conversation yet)"
    return "\n\n".join(
        f"{_message_role(message).upper()}: {_message_text(message)}"
        for message in messages
    )


def _completed_tool_calls(state: dict) -> list[dict[str, Any]]:
    """Summarise completed tool calls so a small model can see what already ran."""
    completed = []
    for log in state.get("iteration_logs") or []:
        if log.get("event") != "llm_decision" or log.get("selected_action") != "call_tool":
            continue
        completed.append(
            {
                "iteration": log.get("iteration"),
                "tool": log.get("tool_name"),
                "arguments": log.get("tool_input"),
                "ok": log.get("tool_ok"),
                "result": log.get("tool_output"),
                "error": log.get("error"),
            }
        )
    return completed


def _state_context(state: dict) -> str:
    current = int(state.get("iteration", 0))
    maximum = clamp_max_iterations(state.get("max_iterations"))
    next_iteration = min(current + 1, maximum)
    customer_data = state.get("customer_data") or {}
    last_result = state.get("last_tool_result")
    completed_calls = _completed_tool_calls(state)
    lines = [
        f"Current iteration: {next_iteration} of {maximum}.",
        f"Known customer data: {json.dumps(customer_data, ensure_ascii=False, default=str)}",
        f"Last tool result: {json.dumps(last_result, ensure_ascii=False, default=str)}",
        "Completed tool calls: "
        + json.dumps(completed_calls, ensure_ascii=False, default=str),
    ]
    if any(call.get("ok") is True for call in completed_calls):
        lines.append(
            "A successful tool result already exists. If it answers the request, "
            "return final_answer. Do not call the same tool with identical arguments again."
        )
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
