"""Generate a clearly-labelled deterministic agent trace for the deliverables.

This does not call an LLM. It uses scripted decisions to demonstrate how tool
results, iteration logs, and a grounded final answer are stored. The ML result
is real; ChromaDB and Neo4j return their real unavailable-service errors.
"""

import json
from pathlib import Path

from src.agent.decision import AgentDecision
from src.agent.nodes import apply_llm_decision, apply_tool_result
from src.tools import execute_tool
from src.tools.ml_tool import load_metadata


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "logs" / "demo_agent_trace.json"


def _merge(state: dict, update: dict) -> dict:
    return {**state, **update}


def _grounded_answer(state: dict) -> str:
    results = state.get("tool_results") or []
    parts = []
    unresolved = []

    for result in results:
        tool = result.get("tool")
        if result.get("ok"):
            if tool == "predict_churn":
                data = result["data"]
                parts.append(
                    "Churn prediction from the saved Random Forest: "
                    f"{data['churn_prediction']} "
                    f"(probability {data['churn_probability']:.4f})."
                )
            else:
                parts.append(f"{tool} returned usable data.")
        else:
            error = result.get("error") or {}
            unresolved.append(
                f"{tool} was unavailable ({error.get('code', 'error')}: "
                f"{error.get('message', 'no message')})."
            )

    if unresolved:
        parts.append("What could not be verified: " + " ".join(unresolved))
        parts.append(
            "This is a partial answer. No retention offer or eligibility result "
            "was invented."
        )
    return " ".join(parts)


def main() -> int:
    example = dict(load_metadata()["example_input"])
    example["customerID"] = "CUST-1002"

    state = {
        "iteration": 0,
        "max_iterations": 5,
        "customer_data": example,
        "tool_results": [],
        "iteration_logs": [],
        "errors": [],
        "selected_action": None,
        "last_decision": None,
        "last_tool_result": None,
        "pending_question": None,
        "final_response": None,
        "status": "running",
    }

    scripted_steps = [
        AgentDecision(
            action="call_tool",
            reasoning="Scripted demo: the request needs a churn risk prediction.",
            tool_name="predict_churn",
            tool_args={"customer_data": example},
        ),
        AgentDecision(
            action="call_tool",
            reasoning="Scripted demo: retrieve retention guidance for the at-risk demo customer.",
            tool_name="search_retention_documents",
            tool_args={
                "query": "retention offers for month-to-month fiber customers",
                "k": 3,
            },
        ),
        AgentDecision(
            action="call_tool",
            reasoning="Scripted demo: check the demo customer's offer eligibility.",
            tool_name="query_retention_graph",
            tool_args={"customer_id": "CUST-1002"},
        ),
    ]

    for decision in scripted_steps:
        state = _merge(state, apply_llm_decision(state, decision))
        result = execute_tool(decision.tool_name, decision.tool_args)
        state = _merge(state, apply_tool_result(state, result))

    answer = _grounded_answer(state)
    state = _merge(
        state,
        apply_llm_decision(
            state,
            AgentDecision(
                action="final_answer",
                reasoning="Scripted demo: summarise only the observed tool results.",
                answer=answer,
            ),
        ),
    )

    payload = {
        "demo_data": True,
        "warning": (
            "Deterministic demonstration only. The planner decisions are scripted; "
            "this is not a live LLM or live LangGraph execution."
        ),
        "sources": {
            "ml_tool": "Real saved Random Forest model through predict_churn_tool.",
            "chroma_tool": "Real tool call; honest error because the index is not built.",
            "neo4j_tool": "Real tool call; honest error because Neo4j is not configured.",
            "planner": "Scripted AgentDecision objects, not an LLM response.",
        },
        "iteration": state["iteration"],
        "status": state["status"],
        "tool_results": state["tool_results"],
        "iteration_logs": state["iteration_logs"],
        "errors": state["errors"],
        "final_response": state["final_response"],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT_PATH}")
    print(f"Iterations: {state['iteration']} | Tools: {len(state['tool_results'])}")
    print(state["final_response"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
