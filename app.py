"""
Customer Churn Retention Agent - Chat GUI (Streamlit)

Run:   streamlit run app.py

The GUI calls ``run_agent(message: str) -> dict`` from ``agent.py``:

    def run_agent(message: str) -> dict:
        return {
            "answer": "final answer text",
            "status": "finished" | "max_iterations" | "error",
            "iterations": [
                {
                    "iteration": 1,
                    "reasoning": "short reasoning (optional)",
                    "action": "predict_churn",  # tool name or 'final_answer' / 'ask_user' / ...
                    "tool_input": {...},
                    "tool_output": {...},
                },
                ...
            ],
        }

If agent.py cannot be imported, the GUI falls back to a MOCK agent so the
interface can still be previewed independently.
"""

import json
import time

import streamlit as st

try:
    from src.agent.constants import MAX_ITERATIONS
except ImportError:
    MAX_ITERATIONS = 5

SAMPLE_CUSTOMER_JSON = json.dumps(
    {
        "SeniorCitizen": 0,
        "gender": "Female",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.7,
        "TotalCharges": 151.65,
    }
)

# ---------------------------------------------------------------------------
# 1) Connect to the real agent (or fall back to a mock)
# ---------------------------------------------------------------------------
try:
    from agent import run_agent

    USING_MOCK = False
except ImportError:
    USING_MOCK = True

    def run_agent(message: str) -> dict:
        """Fake agent used only if agent.py is unavailable."""
        time.sleep(1)
        return {
            "answer": (
                "Based on the tool results: the customer has a high churn risk (85%). "
                "They are eligible for the 'Loyalty 20% Discount' offer for 3 months, "
                "which matches the demo retention policy for long-term customers.\n\n"
                "**Suggested message:** Hi! We value you as a long-term customer and "
                "would like to offer you 20% off for the next 3 months."
            ),
            "status": "finished",
            "iterations": [
                {
                    "iteration": 1,
                    "reasoning": "Need the churn probability first.",
                    "action": "predict_churn",
                    "tool_input": {
                        "customer_data": {
                            "tenure": 24,
                            "MonthlyCharges": 80.0,
                            "Contract": "Month-to-month",
                        }
                    },
                    "tool_output": {"churn_prediction": "Yes", "churn_probability": 0.85},
                },
                {
                    "iteration": 2,
                    "reasoning": "Check which offers the customer is eligible for.",
                    "action": "query_retention_graph",
                    "tool_input": {"customer_id": "CUST-1002", "segment": "At-Risk High-Value"},
                    "tool_output": {"offers": [{"name": "Loyalty 20% Discount", "eligible": "yes"}]},
                },
                {
                    "iteration": 3,
                    "reasoning": "Verify the policy for this offer.",
                    "action": "search_retention_documents",
                    "tool_input": {"query": "discount policy for long-term customers", "k": 4},
                    "tool_output": {"passages": [{"text": "Long-term customers may receive up to 20% for 3 months."}]},
                },
                {
                    "iteration": 4,
                    "reasoning": "Enough information to answer.",
                    "action": "final_answer",
                    "tool_input": None,
                    "tool_output": None,
                },
            ],
        }


def get_response(prompt: str) -> dict:
    """Call the agent safely: the GUI must never crash because of the backend."""
    try:
        result = run_agent(prompt)
        if not isinstance(result, dict) or "answer" not in result:
            raise ValueError("Agent returned an unexpected format.")
        return result
    except Exception as e:  # noqa: BLE001
        return {
            "answer": f"⚠️ Something went wrong while running the agent: {e}",
            "status": "error",
            "iterations": [],
        }


# ---------------------------------------------------------------------------
# 2) Rendering helpers
# ---------------------------------------------------------------------------
STATUS_LABELS = {
    "finished": ("✅ Finished", "success"),
    "max_iterations": (f"⏱️ Stopped: reached the {MAX_ITERATIONS}-iteration limit", "warning"),
    "error": ("❌ Error", "error"),
}

ACTION_DESCRIPTIONS = {
    "predict_churn": "ML Churn Prediction",
    "search_retention_documents": "ChromaDB Retention Policy Search",
    "query_retention_graph": "Neo4j Retention Eligibility Graph",
    "final_answer": "Final Answer",
    "ask_user": "Ask User for Missing Details",
    "duplicate_tool_call": "Cached Tool Result",
    "fallback_final": "Recovered Final Answer",
    "limit_finalizer": "Iteration Limit Summary",
    "error": "Agent Error",
}


def show_data(data):
    """Show dict/list as JSON, anything else as plain code."""
    if isinstance(data, (dict, list)):
        st.json(data, expanded=False)
    else:
        st.code(str(data) if data not in (None, "") else "—")


def _try_parse_json(text: str):
    """Parse pure JSON object text for cleaner chat display, or return None."""
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def render_iterations(iterations: list):
    if not iterations:
        st.caption("No iterations were logged.")
        return
    for it in iterations:
        n = it.get("iteration", "?")
        action = it.get("action", "—")
        label = ACTION_DESCRIPTIONS.get(action)
        action_suffix = f" ({label})" if label else ""
        st.markdown(f"**Iteration {n} / {MAX_ITERATIONS}** — action: `{action}`{action_suffix}")
        if it.get("reasoning"):
            st.caption(f"💭 {it['reasoning']}")
        col_in, col_out = st.columns(2)
        with col_in:
            st.markdown("*Tool input*")
            show_data(it.get("tool_input"))
        with col_out:
            st.markdown("*Tool output*")
            show_data(it.get("tool_output"))
        st.divider()


def render_message(msg: dict):
    with st.chat_message(msg["role"]):
        parsed_json = _try_parse_json(msg["content"]) if msg["role"] == "user" else None
        if parsed_json is not None:
            st.json(parsed_json, expanded=False)
        else:
            st.markdown(msg["content"])
        if msg["role"] == "assistant":
            status = msg.get("status")
            if status in STATUS_LABELS:
                label, kind = STATUS_LABELS[status]
                getattr(st, kind)(label)
            iterations = msg.get("iterations", [])
            with st.expander(f"🔍 Agent iterations log ({len(iterations)})"):
                render_iterations(iterations)


# ---------------------------------------------------------------------------
# 3) Page setup + sidebar
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Churn Retention Agent", page_icon="🤝", layout="centered")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("🤝 Churn Retention Agent")
    st.caption(
        "Uses LangGraph with `predict_churn`, `search_retention_documents`, "
        "and `query_retention_graph`."
    )

    if USING_MOCK:
        st.warning("Running with a MOCK agent (agent.py could not be imported).")

    st.subheader("Try an example")
    examples = [
        (
            "Predict churn for sample customer (JSON)",
            "Predict whether this customer is likely to leave and recommend retention steps.\n"
            + SAMPLE_CUSTOMER_JSON,
        ),
        (
            "What retention offers are available for customers on monthly contracts?",
            "What retention offers are available for customers on monthly contracts?",
        ),
        (
            "What is our policy for discounts to long-term customers?",
            "What is our policy for discounts to long-term customers?",
        ),
        (
            "Check if customer CUST-1002 qualifies for an offer.",
            "Check if customer CUST-1002 qualifies for an offer.",
        ),
    ]
    for idx, (label, payload) in enumerate(examples):
        if st.button(label, key=f"example_btn_{idx}", use_container_width=True):
            st.session_state.pending = payload

    with st.expander("📋 Sample customer JSON"):
        st.code(json.dumps(json.loads(SAMPLE_CUSTOMER_JSON), indent=2), language="json")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# 4) Chat area
# ---------------------------------------------------------------------------
st.title("Customer Churn Retention Assistant")

if not st.session_state.messages:
    st.info(
        "Ask a natural-language question about retention policies or offers, "
        "or paste a customer JSON payload to predict churn."
    )

for m in st.session_state.messages:
    render_message(m)

prompt = (
    st.chat_input("Ask a question or paste customer JSON...")
    or st.session_state.pop("pending", None)
)

if prompt and prompt.strip():
    user_msg = {"role": "user", "content": prompt.strip()}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("Agent is thinking and calling tools..."):
            result = get_response(prompt.strip())

    assistant_msg = {
        "role": "assistant",
        "content": result["answer"],
        "status": result.get("status"),
        "iterations": result.get("iterations", []),
    }
    st.session_state.messages.append(assistant_msg)
    st.rerun()
