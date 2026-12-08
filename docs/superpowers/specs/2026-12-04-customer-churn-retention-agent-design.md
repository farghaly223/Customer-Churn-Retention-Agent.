# Customer Churn Retention Agent — Phase 2 Design

**Date:** 2026-12-04

**Status:** Approved approach (Option A). Product code not written yet.

## Intent

Turn the existing IBM Telco churn classifier into a working LangGraph agent that:

1. Understands a user request in natural language.
2. Chooses only the tools needed for that request.
3. Feeds structured tool results back to the LLM.
4. Stops after a final answer, a request for missing information, or five LLM decision cycles.

The three required tool types are:

- Machine-learning churn prediction.
- ChromaDB semantic retrieval over retention documents.
- Neo4j graph querying for customer, plan, offer, and eligibility relationships.

## Why

The ML component already answers one narrow question: "Will this customer churn?"
The agent must answer the broader questions a retention analyst asks, such as:

- "Is this customer at risk?"
- "What retention offers fit this customer?"
- "What does our policy say about monthly-contract customers?"
- "Does this customer qualify for a particular offer?"

Those questions need different evidence, so the agent must not call all three
tools every time.

## Goals

- Reuse `predict_churn()` without retraining or changing the ML preprocessing.
- Provide one structured result format for every tool.
- Build an explicit LangGraph `StateGraph` with an LLM node, tool node, state,
  conditional edges, and a strict five-iteration limit.
- Make every action and tool result visible in logs.
- Support Ollama as the first local LLM option and keep OpenAI-compatible
  providers configurable.
- Provide a simple command-line chat interface.
- Provide tests for the independent tools, routing logic, and agent loop,
  clearly separating mocked and real integration tests.

## Non-Goals

- Do not retrain or replace the Random Forest model.
- Do not install, populate, or run ChromaDB in this phase.
- Do not install, start, or populate Neo4j in this phase.
- Do not claim that ChromaDB, Neo4j, or Ollama integration tests passed when
  those services were unavailable.
- Do not add a web UI or a production deployment layer.

## Constraints

- Existing ML files under `src/predict.py`, `src/preprocessing.py`, and
  `src/train.py` remain unchanged.
- The agent uses the existing `models/churn_model.joblib` and
  `models/model_metadata.json`.
- All keys and passwords go in `.env`; `.env.example` contains placeholders only.
- The maximum is five LLM decision cycles per task. A tool execution belongs to
  the cycle that selected it.
- Tool failures are returned as structured errors, never replaced with invented
  successful results.
- ChromaDB and Neo4j tool modules must import successfully even when their
  optional dependencies or services are absent. They report an honest error at
  call time.

## Approaches Considered

### Option A — Skeleton-first with live ML and deferred databases (chosen)

Implement the full LangGraph workflow, the ML adapter, and real ChromaDB/Neo4j
tool code paths. Add document files, a Chroma index-building script, a Neo4j
Cypher setup script, and integration-test markers. Do not start or populate the
two databases now.

**Trade-off:** the agent can be demonstrated end-to-end only after the user
installs the dependencies and, optionally, builds the databases. Until then,
those two tools return honest "not configured" errors.

### Option B — Build and populate all databases now

Install ChromaDB and Neo4j, index the documents, load the graph, and run real
integration tests immediately.

**Trade-off:** this requires packages and services that are not available in the
current environment, and the user explicitly asked to defer the databases.

## Design

### Project layout

```text
code/customer_churn_ml/
├── src/
│   ├── predict.py                    unchanged ML prediction function
│   ├── preprocessing.py              unchanged ML preprocessing
│   ├── train.py                      unchanged ML training script
│   ├── tools/
│   │   ├── __init__.py               tool registry and execution entry point
│   │   ├── ml_tool.py                adapter around predict_churn()
│   │   ├── chroma_tool.py            semantic retrieval interface
│   │   └── neo4j_tool.py             graph/eligibility query interface
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── decision.py               AgentDecision dataclass and JSON parser
│   │   ├── state.py                  AgentState TypedDict
│   │   ├── prompts.py                system prompt and tool descriptions
│   │   ├── planner.py                Ollama/OpenAI-compatible JSON planner
│   │   ├── routing.py                pure routing functions
│   │   ├── nodes.py                  LLM node, tool node, limit finalizer
│   │   └── graph.py                  StateGraph construction
│   └── main.py                       command-line chat interface
├── data/
│   └── retention_documents/          clearly labelled demo documents
├── database/
│   └── neo4j_setup.cypher            demo graph schema and sample data
├── scripts/
│   ├── build_chroma_index.py         run later to populate ChromaDB
│   ├── init_neo4j.py                 run later to execute the Cypher setup
│   └── generate_architecture.py      creates architecture.png
├── tests/
│   ├── test_ml_tool.py
│   ├── test_chroma_tool.py
│   ├── test_neo4j_tool.py
│   ├── test_tool_registry.py
│   ├── test_routing.py
│   ├── test_agent_logic.py
│   └── test_agent_graph.py
├── logs/
├── .env.example
├── requirements.txt                  extended with Phase 2 dependencies
└── README.md                         updated with Phase 2 instructions
```

### Tool contract

Every tool returns a JSON-compatible envelope:

```python
{
    "ok": True,
    "tool": "predict_churn",
    "data": {...},
    "error": None,
}
```

On failure:

```python
{
    "ok": False,
    "tool": "predict_churn",
    "data": None,
    "error": {
        "code": "invalid_input",
        "message": "Human-readable explanation.",
        "details": {...},
    },
}
```

The tool registry exposes exactly three business tools:

- `predict_churn`
- `search_retention_documents`
- `query_retention_graph`

### ML tool

`src/tools/ml_tool.py` imports the existing `predict_churn()` directly. It:

- Accepts a `customer_data` dictionary.
- Returns the real prediction and probability when the model succeeds.
- Returns `invalid_input` with `missing_fields` when fields are missing.
- Returns `model_not_found` when the model artifacts are absent.
- Never produces a probability that did not come from the model.

### ChromaDB tool

`src/tools/chroma_tool.py`:

- Loads demo markdown documents and splits them into overlapping chunks.
- Uses a configurable embedding provider (Ollama, OpenAI-compatible, or
  sentence-transformers if installed).
- Reads/writes a persistent Chroma collection only when explicitly asked.
- Returns `dependency_missing` if `chromadb` is not installed.
- Returns `index_not_built` if the collection is absent or empty.
- Returns retrieved passages and metadata when the index exists.

`scripts/build_chroma_index.py` is the only script that creates or refreshes the
index. It is not run as part of Phase 2.

### Neo4j tool

`database/neo4j_setup.cypher` defines demo nodes and relationships for:

- `Customer`
- `Segment`
- `Plan`
- `Offer`
- `EligibilityRule`

Relationships include `BELONGS_TO`, `SUBSCRIBES_TO`, `AVAILABLE_FOR`,
`REQUIRES_PLAN`, and `REQUIRES_RULE`.

`src/tools/neo4j_tool.py`:

- Connects only when called.
- Looks up a customer's segment, plan, contract, tenure, and monthly charge.
- Finds offers available for that segment.
- Evaluates simple eligibility rules and reports `eligible`, `not_eligible`, or
  `unknown` with reasons.
- Returns `neo4j_unavailable`, `dependency_missing`, or
  `configuration_missing` instead of fabricating data.

`scripts/init_neo4j.py` executes the Cypher setup file. It is not run as part of
Phase 2.

### Agent state

The LangGraph state is a `TypedDict` containing:

- `messages`: LangChain message list with the `add_messages` reducer.
- `customer_data`: fields explicitly supplied by the user.
- `tool_results`: structured result envelopes.
- `iteration`: completed/current LLM decision count.
- `max_iterations`: defaults to 5.
- `selected_action`: `call_tool`, `ask_user`, or `final_answer`.
- `last_decision`: the parsed decision object for the current cycle.
- `last_tool_result`: the latest tool envelope.
- `pending_question`: the question to show when the agent needs more data.
- `final_response`: the answer for the user.
- `status`: `running`, `awaiting_user`, `final`, or `error`.
- `errors`: structured or human-readable error records.
- `iteration_logs`: one or more log records per cycle.
- `log_path`: optional JSONL log file for this run.

### LLM decision schema

The LLM returns JSON with this shape:

```json
{
  "action": "call_tool",
  "reasoning": "The user asked for a churn probability.",
  "tool_name": "predict_churn",
  "tool_args": {"customer_data": {"tenure": 2}},
  "customer_data": {"tenure": 2},
  "question": null,
  "answer": null
}
```

Rules:

- `action` must be one of the three allowed values.
- `tool_name` and `tool_args` are required only for `call_tool`.
- `question` is required only for `ask_user`.
- `answer` is required only for `final_answer`.
- `customer_data` contains only values explicitly supplied by the user.

The planner supports Ollama through its OpenAI-compatible endpoint by default,
and can point at OpenAI or another compatible provider through environment
variables. A prompt-based JSON decision is used because it works across local
and hosted models, and the decision schema is easier to explain and test than
provider-specific native tool-call objects.

### LangGraph workflow

```text
START
  │
  ▼
LLM node ── call_tool ──► Tool node
  │                         │
  │                         ├─ iteration < 5 ──► LLM node
  │                         └─ iteration = 5 ──► Limit finalizer ──► END
  ├─ ask_user ─────────────────────────────────────────────────────► END
  ├─ final_answer ─────────────────────────────────────────────────► END
  └─ error ────────────────────────────────────────────────────────► END
```

### Iteration counting

- The LLM node increments `iteration` before making a decision.
- Iteration 1 is the first decision.
- A tool call and its result belong to the iteration that selected it.
- After a tool result, the next LLM decision is the next iteration.
- If iteration 5 selects a tool, the tool still executes; then the deterministic
  limit finalizer summaries the actual results without a sixth LLM call.
- If the LLM asks the user for information, the graph ends in
  `awaiting_user`; the CLI preserves the iteration count and conversation
  history for the next user message.

### Error handling and grounding

- Tool errors are placed in the tool envelope and in the state.
- The LLM sees the error JSON and may ask for different input or produce a
  partial answer.
- The final answer must quote or summarize actual tool results.
- The limit finalizer is deterministic and lists tools used, findings, errors,
  and unresolved items.
- Malformed LLM JSON produces an honest error response, not a fabricated action.

### Logging

Each LLM decision writes a record with:

- iteration number,
- reasoning (if supplied),
- selected action,
- tool name and input,
- tool output or error,
- final response or pending question when available.

Logs live in `logs/agent_session_<timestamp>.jsonl` and are also returned in the
graph state for CLI display.

### CLI

`python -m src.main` starts a chat loop. It:

- Shows the configured provider and model.
- Accepts natural-language requests.
- Accepts pasted JSON customer data and extracts it.
- Shows a concise iteration trace.
- Supports `/demo`, `/reset`, `/help`, and `/quit`.
- Prints exact configuration instructions if Ollama or the LLM package is not
  ready.

### Testing strategy

- Unit tests use the real ML model for valid and invalid customer inputs.
- ChromaDB and Neo4j unit tests verify chunking/configuration and honest error
  envelopes without requiring the services.
- Routing and decision-parsing tests need no LLM or database.
- Agent graph tests use a deterministic fake planner and fake tool executor.
  These prove the loop, early stopping, missing-information path, error path,
  and five-iteration limit without calling an external LLM.
- Real Ollama, ChromaDB, and Neo4j tests are marked as integration tests and
  skipped unless the services are configured. The README states which tests
  were actually run in this environment.

## What Is Left for Later

- Install the Phase 2 Python dependencies.
- Start Ollama, pull a tool-capable chat model, and pull an embedding model.
- Run `scripts/build_chroma_index.py` to create the vector index.
- Run `scripts/init_neo4j.py` or execute `database/neo4j_setup.cypher` in Neo4j.
- Run the real integration tests against those services.
