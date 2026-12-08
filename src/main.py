"""Command-line chat interface for the Customer Churn Retention Agent."""

import argparse
import importlib.util
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from src.agent.constants import clamp_max_iterations
from src.env import PROJECT_ROOT, load_env


HELP_TEXT = """
Commands:
  /demo    Load the model metadata example plus demo graph customer CUST-1002
  /state   Show the current task state
  /reset   Clear conversation and task state
  /help    Show this help
  /quit    Exit

You can paste a JSON customer object in any message. Example:
  {"tenure": 2, "MonthlyCharges": 70.7, "Contract": "Month-to-month", ...}

The agent can ask for missing fields. Do not provide invented values.
""".strip()


def _short(value: Any, limit: int = 260) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _extract_customer_json(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _max_iterations() -> int:
    return clamp_max_iterations(os.getenv("MAX_ITERATIONS", "5"))


def _ollama_root(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root.rstrip("/")


def _llm_hint() -> str:
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        model = os.getenv("LLM_MODEL", "qwen2.5:7b")
        return (
            "The Ollama request failed. Start it with `ollama serve`, then pull "
            f"the configured model with `ollama pull {model}`. Expected endpoint: "
            f"{_ollama_root(base_url)}"
        )
    return (
        "The hosted LLM request failed. Check OPENAI_API_KEY, LLM_MODEL, and "
        "OPENAI_BASE_URL in .env."
    )


def _print_iteration_logs(logs: list[dict], start: int = 0) -> None:
    for log in logs[start:]:
        iteration = log.get("iteration")
        event = log.get("event")
        action = log.get("selected_action")
        if event == "limit_finalizer":
            print(f"  [iteration {iteration}] limit finalizer reached")
            continue

        print(f"  [iteration {iteration}] action={action}")
        if log.get("reasoning"):
            print(f"    reasoning: {log['reasoning']}")
        if log.get("tool_name"):
            print(f"    tool: {log['tool_name']}")
            print(f"    input: {_short(log.get('tool_input'))}")
            if log.get("tool_output") is not None:
                print(f"    output: {_short(log.get('tool_output'))}")
        if log.get("error"):
            print(f"    error: {_short(log.get('error'))}")
        if log.get("decision_error"):
            print(f"    recovered planner error: {_short(log['decision_error'])}")
        if log.get("question"):
            print(f"    question: {log['question']}")
        if log.get("final_response"):
            print(f"    response: {_short(log['final_response'])}")


def _write_session_logs(path: Path, logs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for log in logs:
            handle.write(json.dumps(log, ensure_ascii=False, default=str) + "\n")


def _check_status() -> dict[str, Any]:
    load_env()
    checks: dict[str, Any] = {}

    try:
        from src.tools.ml_tool import load_metadata, predict_churn_tool

        example = dict(load_metadata()["example_input"])
        example["customerID"] = "CUST-1002"
        checks["ml_model"] = predict_churn_tool(example)
    except Exception as exc:
        checks["ml_model"] = {"ok": False, "error": str(exc)}

    checks["python_packages"] = {
        name: importlib.util.find_spec(name) is not None
        for name in [
            "langgraph",
            "langchain_core",
            "langchain_openai",
            "chromadb",
            "neo4j",
            "dotenv",
        ]
    }
    checks["neo4j_config"] = {
        name: bool(os.getenv(name))
        for name in ["NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"]
    }
    checks["chroma_collection"] = os.getenv("CHROMA_COLLECTION", "retention_documents")

    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    configured_model = os.getenv("LLM_MODEL", "qwen2.5:7b")
    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "ollama")
    configured_embedding_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    try:
        import httpx

        response = httpx.get(_ollama_root(base_url) + "/api/tags", timeout=2.0)
        installed_models = []
        if response.status_code == 200:
            payload = response.json()
            installed_models = [
                str(model.get("name", ""))
                for model in payload.get("models", [])
                if isinstance(model, dict)
            ]
        def _has_model(name: str) -> bool:
            return name in installed_models or (
                ":" not in name and f"{name}:latest" in installed_models
            )

        checks["ollama"] = {
            "reachable": response.status_code == 200,
            "status_code": response.status_code,
            "endpoint": _ollama_root(base_url),
            "installed_models": installed_models,
            "configured_model": configured_model,
            "configured_model_available": _has_model(configured_model),
            "configured_embedding_model": configured_embedding_model,
            "configured_embedding_model_available": (
                embedding_provider != "ollama" or _has_model(configured_embedding_model)
            ),
        }
    except Exception as exc:
        checks["ollama"] = {
            "reachable": False,
            "error": str(exc),
            "endpoint": _ollama_root(base_url),
        }
    return checks


def _reset_task() -> dict[str, Any]:
    return {
        "request": None,
        "iteration": 0,
        "tool_results": [],
        "last_tool_result": None,
        "iteration_logs": [],
        "errors": [],
        "status": None,
        "pending_question": None,
        "final_response": None,
        "task_active": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check configuration and services")
    parser.add_argument("--verbose", action="store_true", help="Show more detail")
    args = parser.parse_args()

    load_env()
    if args.check:
        print(json.dumps(_check_status(), indent=2, default=str))
        return 0

    try:
        from src.agent.graph import build_default_graph
        from src.agent.planner import LLMConfigurationError

        graph = build_default_graph()
    except ImportError as exc:
        print("Phase 2 dependencies are not installed.")
        print(f"Details: {exc}")
        print("Install them with: pip install -r requirements.txt")
        return 1
    except LLMConfigurationError as exc:
        print("The LLM is not configured correctly.")
        print(str(exc))
        return 1

    provider = os.getenv("LLM_PROVIDER", "ollama")
    model = os.getenv("LLM_MODEL", "qwen2.5:7b")
    max_iterations = _max_iterations()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = PROJECT_ROOT / os.getenv("AGENT_LOG_DIR", "logs") / f"agent_session_{timestamp}.jsonl"

    print("Customer Churn Retention Agent")
    print(f"LLM provider: {provider} | model: {model} | max iterations: {max_iterations}")
    print(f"Session log: {log_path}")
    print("Type /help for commands. Type /quit to exit.\n")

    from langchain_core.messages import HumanMessage

    history: list[Any] = []
    customer_data: dict[str, Any] = {}
    task = _reset_task()
    previous_log_count = 0

    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not text:
            continue
        if text.lower() in {"/quit", "quit", "exit"}:
            print("Goodbye.")
            break
        if text.lower() == "/help":
            print(HELP_TEXT)
            continue
        if text.lower() == "/reset":
            history = []
            customer_data = {}
            task = _reset_task()
            previous_log_count = 0
            print("Conversation and task state cleared.")
            continue
        if text.lower() == "/state":
            print(
                json.dumps(
                    {
                        "iteration": task["iteration"],
                        "status": task["status"],
                        "tool_results": task["tool_results"],
                        "customer_data": customer_data,
                        "messages": len(history),
                    },
                    indent=2,
                    default=str,
                )
            )
            continue
        if text.lower() == "/demo":
            from src.tools.ml_tool import load_metadata

            customer_data = dict(load_metadata()["example_input"])
            customer_data["customerID"] = "CUST-1002"
            task = _reset_task()
            previous_log_count = 0
            print("Loaded the model example plus demo graph customer CUST-1002:")
            print(json.dumps(customer_data, indent=2))
            print("Now ask for a prediction, recommendation, or eligibility check.")
            continue

        extracted = _extract_customer_json(text)
        if extracted:
            customer_data.update(extracted)

        human_message = HumanMessage(content=text, id=uuid.uuid4().hex)
        initial_state = {
            "messages": [*history, human_message],
            "request": task.get("request") or text,
            "customer_data": customer_data,
            "tool_results": task["tool_results"],
            "iteration": task["iteration"],
            "max_iterations": max_iterations,
            "selected_action": None,
            "last_decision": None,
            "last_tool_call_id": None,
            "last_tool_result": task["last_tool_result"],
            "pending_question": None,
            "final_response": None,
            "status": "running",
            "errors": task["errors"],
            "iteration_logs": task["iteration_logs"],
            "log_path": str(log_path),
            "task_id": timestamp,
        }

        try:
            result = graph.invoke(initial_state, config={"recursion_limit": 40})
        except Exception as exc:
            print(f"\nAgent invocation failed ({type(exc).__name__}).\n")
            print(_llm_hint())
            continue

        logs = result.get("iteration_logs", [])
        print("\nAgent trace:")
        _print_iteration_logs(logs, start=previous_log_count)
        previous_log_count = len(logs)
        _write_session_logs(log_path, logs)

        history = result.get("messages", history)
        customer_data = result.get("customer_data", customer_data)
        task.update(
            {
                "request": result.get("request") or text,
                "iteration": result.get("iteration", task["iteration"]),
                "tool_results": result.get("tool_results", []),
                "last_tool_result": result.get("last_tool_result"),
                "iteration_logs": logs,
                "errors": result.get("errors", []),
                "status": result.get("status"),
                "pending_question": result.get("pending_question"),
                "final_response": result.get("final_response"),
                "task_active": result.get("status") == "awaiting_user",
            }
        )

        status = result.get("status")
        if status == "awaiting_user":
            print(f"\nAgent: {result.get('pending_question')}\n")
        else:
            print(f"\nAgent: {result.get('final_response')}\n")
            if status == "error" and any(
                (error.get("error") or {}).get("code") == "llm_error"
                for error in result.get("errors", [])
            ):
                print(_llm_hint())
            reset = _reset_task()
            task = {**task, **reset}
            customer_data = {}
            previous_log_count = 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
