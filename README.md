# Customer Churn Retention Agent

An LLM-powered retention assistant for a telecom company. It combines:

1. **Machine learning** to predict whether a customer is likely to churn.
2. **ChromaDB semantic retrieval** over demo retention policies, offers, and contact guidance.
3. **Neo4j graph queries** over demo customer segments, plans, offers, and eligibility rules.
4. **LangGraph** to control an agent loop of at most five LLM decisions.

The ML component is complete and uses the IBM Telco Customer Churn dataset.
The LangGraph agent, CLI, tool adapters, demo documents, and setup scripts are
implemented. **ChromaDB and Neo4j are intentionally not populated in this
phase**; their tools return honest errors until the setup scripts are run.

## Status

| Component | Status |
|---|---|
| Random Forest churn model | Complete, saved, and tested with real input |
| ML agent tool (`predict_churn`) | Complete and tested |
| ChromaDB tool (`search_retention_documents`) and demo documents | Complete; build local index with `scripts/build_chroma_index.py` |
| Neo4j tool (`query_retention_graph`) and demo Cypher | Complete; optional for the main ML + ChromaDB demo flow |
| LangGraph state, nodes, routing, five-iteration loop | Implemented and unit-tested |
| Streamlit UI (`app.py`) and LangGraph bridge (`agent.py`) | Implemented and unit-tested |
| CLI and Ollama configuration | Implemented |
| Architecture diagram | Generated at `architecture.png` |
| Live Ollama + ML + CLI flow | Passed with `qwen2.5:3b` |

The agent records completed tool calls and checks them before executing another
tool. If the LLM requests an identical call and a successful result already
exists, the stored result is reused instead of rerunning the tool. If a small
model returns an invalid decision after a useful result exists, the agent
returns a grounded fallback answer rather than inventing a result or crashing.

## Quick Start (Teammate Setup)

From the `code/customer_churn_ml` folder:

```powershell
# 1. Create and activate a Python 3.11/3.12 (or 3.13) virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies (including Streamlit, LangGraph, ChromaDB, ML stack)
pip install -r requirements.txt

# 3. Create your local .env from .env.example
Copy-Item .env.example .env
```

Start Ollama in a separate terminal and pull the configured models:

```powershell
ollama serve
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
# Optional stronger chat model (update LLM_MODEL=qwen2.5:7b in .env if used):
# ollama pull qwen2.5:7b
```

Build the local ChromaDB index over `data/retention_documents/`:

```powershell
python -m scripts.build_chroma_index --reset
```

Check the configuration and run unit tests (no live Ollama/Chroma/Neo4j required for unit tests):

```powershell
python -m src.main --check
python -m unittest discover -s tests -v
```

Launch the Streamlit web UI:

```powershell
streamlit run app.py
```

Or run the terminal CLI chat:

```powershell
python -m src.main
```

The CLI supports:

| Command | Meaning |
|---|---|
| `/demo` | Load the model metadata example plus demo graph customer `CUST-1002` |
| `/state` | Show the current iteration, status, tools, and known customer data |
| `/reset` | Clear the conversation and task state |
| `/help` | Show command help |
| `/quit` | Exit |

Example requests:

```text
Predict whether this customer is likely to leave.
Analyze this customer and recommend a suitable retention offer.
What retention offers are available for customers on monthly contracts?
Check if customer CUST-1002 qualifies for an offer.
```

If the agent needs a missing field, it asks for it and waits. It does not invent
customer values.

## Project Structure

```text
customer_churn_ml/
+-- data/
|   +-- raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
|   +-- processed/telco_churn_clean.csv
|   +-- retention_documents/                 clearly labelled demo documents
|   +-- chroma_db/                           created only when you build the index
+-- database/
|   +-- neo4j_setup.cypher                   demo graph nodes and relationships
+-- models/
|   +-- churn_model.joblib                   preprocessing + Random Forest pipeline
|   +-- model_metadata.json                  feature schema, allowed values, metrics
+-- notebooks/
|   +-- customer_churn_analysis.ipynb        full ML analysis
+-- scripts/
|   +-- build_chroma_index.py                run later to create the vector index
|   +-- init_neo4j.py                        run later to load the demo graph
|   +-- generate_architecture.py             regenerates architecture.png
+-- src/
|   +-- predict.py                           existing predict_churn()
|   +-- preprocessing.py                     existing ML preprocessing
|   +-- train.py                             existing training script
|   +-- env.py                               .env loader
|   +-- main.py                              command-line chat
|   +-- tools/
|   |   +-- ml_tool.py                       ML adapter
|   |   +-- chroma_tool.py                   semantic retrieval
|   |   +-- neo4j_tool.py                    eligibility queries
|   |   +-- embedding.py                     configurable embeddings
|   |   +-- common.py                        tool result envelope
|   +-- agent/
|       +-- state.py                         AgentState TypedDict
|       +-- decision.py                      decision JSON parsing/validation
|       +-- prompts.py                       system prompt and tool descriptions
|       +-- planner.py                       Ollama/OpenAI-compatible planner
|       +-- routing.py                       pure conditional routing
|       +-- nodes.py                         LLM, tool, and limit nodes
|       +-- summary.py                       deterministic five-iteration summary
|       +-- graph.py                         StateGraph construction
+-- tests/
|   +-- test_ml_tool.py
|   +-- test_chroma_tool.py
|   +-- test_neo4j_tool.py
|   +-- test_tool_registry.py
|   +-- test_routing.py
|   +-- test_agent_logic.py
|   +-- test_agent_nodes.py
|   +-- test_planner.py
|   +-- test_agent_graph.py                  real graph tests, skipped without LangGraph
|   +-- test_agent_entrypoint.py             unit tests for agent.py (run_agent)
|   +-- integration/                         real service tests, skipped unless enabled
+-- agent.py                                 LangGraph entrypoint (run_agent) for Streamlit
+-- app.py                                   Streamlit chat GUI (`streamlit run app.py`)
+-- .env.example
+-- .gitignore
+-- architecture.png
+-- requirements.txt
+-- README.md
```

## Architecture

See `architecture.png` for the visual diagram. The workflow is:

```text
START
  |
  v
LLM node -- call_tool --> Tool node
  |                         |
  |                         +-- iteration < 5 --> LLM node
  |                         +-- iteration = 5 --> Limit finalizer --> END
  +-- ask_user ------------------------------------------------> END
  +-- final_answer --------------------------------------------> END
  +-- error ---------------------------------------------------> END
```

The agent does **not** run a fixed ML -> Chroma -> Neo4j sequence. The LLM sees
the request, previous tool results, and the tool descriptions, then chooses one
of three actions:

- `call_tool`: execute exactly one of the three business tools.
- `ask_user`: ask for missing information and wait.
- `final_answer`: answer using the actual tool results.

### Iteration counting

- The LLM node increments the counter before each decision.
- A tool call and its result belong to the iteration that selected it.
- Iteration 1 is the first LLM decision.
- If iteration 5 selects a tool, the tool runs, then a deterministic finalizer
  explains what was obtained and what is unresolved. There is no sixth LLM call.
- Asking the user for information also counts as an iteration. The CLI preserves
  the count while waiting for the next user message.

The code enforces a hard ceiling of five iterations even if `MAX_ITERATIONS` is
set higher.

## The Three Tools

Every tool returns the same JSON-compatible envelope:

```json
{
  "ok": true,
  "tool": "predict_churn",
  "data": {"churn_prediction": "Yes", "churn_probability": 0.8533},
  "error": null
}
```

On failure, `ok` is `false`, `data` is `null`, and `error` contains a code,
message, and optional details. The agent never replaces a failed tool result with
an invented success.

### 1. ML tool

- Adapter: `src/tools/ml_tool.py`
- Reuses `src/predict.py::predict_churn()`
- Returns the real prediction, real probability, model name, and threshold
- Returns missing-field details so the LLM can ask the user
- Does not retrain or change the Random Forest

### 2. ChromaDB tool

- Adapter: `src/tools/chroma_tool.py`
- Demo documents: `data/retention_documents/`
- Functions: `load_documents()`, `split_text()`, `semantic_search()`, `build_index()`
- Index builder: `scripts/build_chroma_index.py`
- If ChromaDB or the index is absent, the tool returns an honest error

### 3. Neo4j tool

- Adapter: `src/tools/neo4j_tool.py`
- Demo graph: `database/neo4j_setup.cypher`
- Nodes: `Customer`, `Segment`, `Plan`, `Offer`, `EligibilityRule`
- Relationships: `BELONGS_TO`, `SUBSCRIBES_TO`, `AVAILABLE_FOR`, `REQUIRES_PLAN`, `REQUIRES_RULE`
- `check_offers()` returns each offer as `eligible: yes`, `no`, or `unknown`, with reasons
- Missing customer values produce `unknown`, never a guessed result

## Configuration

Copy `.env.example` to `.env` and edit it. Never commit real keys.

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:3b
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_API_KEY=ollama
EMBEDDING_PROVIDER=ollama
OLLAMA_EMBED_MODEL=nomic-embed-text
CHROMA_PERSIST_DIR=data/chroma_db
CHROMA_COLLECTION=retention_documents
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=replace-with-your-password
NEO4J_DATABASE=neo4j
MAX_ITERATIONS=5
AGENT_LOG_DIR=logs
```

Ollama is used through its OpenAI-compatible endpoint at `/v1`, so the same
`ChatOpenAI` client can also point at OpenAI or another compatible provider.

Recommended local models:

- Default chat and tool/JSON decisions: `qwen2.5:3b` (fast local setup)
- Optional stronger models for stricter JSON adherence: `qwen2.5:7b` or `llama3.1:8b`
- Embeddings: `nomic-embed-text`

Neo4j is **optional** for the main ML + ChromaDB demo flow: if Neo4j is not running,
`query_retention_graph` returns an honest `neo4j_unavailable` or
`configuration_missing` error without crashing the agent or Streamlit UI.

The model must be able to follow the JSON decision format and support tool or
structured-output style instructions. If it does not, the planner returns an
honest malformed-decision error instead of guessing.

## Build ChromaDB Later

This is deliberately not run automatically:

```powershell
python -m scripts.build_chroma_index --reset
```

The script loads the demo markdown files, chunks them, creates embeddings, and
stores them in `data/chroma_db`. The demo documents visibly state that they are
sample data, not real company policies.

## Build Neo4j Later

1. Start Neo4j and set the `NEO4J_*` variables in `.env`.
2. Run:

```powershell
python -m scripts.init_neo4j
```

The script loads the demo offers and upserts customers from the IBM Telco CSV.
Use an IBM customer ID such as `3655-SNQYZ` for an eligibility check. The
fictional `CUST-1002` record remains available for the `/demo` command.

## Tests

Run the full suite from `code/customer_churn_ml`:

```powershell
python -m unittest discover -s tests -v
```

You can also use pytest if installed:

```powershell
python -m pytest tests -v
```

### Actual result in this environment

```text
Ran 76 tests in 6.022s
OK (skipped=4)
```

Ledger:

- 72 tests passed, including the real LangGraph graph tests.
- 4 real-service tests were skipped in the default run because ChromaDB and
  Neo4j are not built and the live Ollama flag was not enabled.
- A separate live LangGraph + Ollama + Random Forest integration test passed
  with `qwen2.5:3b` (176.514s).
- The exact CLI customer-prediction scenario passed: iteration 1 called
  `predict_churn`, iteration 2 returned `final_answer` with probability 0.7222.

This means:

- The real Random Forest prediction was tested with valid and invalid customer input.
- ChromaDB chunking, demo-document loading, and honest error behavior were tested without a live index.
- Neo4j rule evaluation, offer evaluation, Cypher content, and honest error behavior were tested without a live database.
- Decision parsing, routing, node logic, iteration counting, duplicate-call prevention, malformed-decision recovery, tool-result handling, and the five-iteration summary were tested with real Python logic.
- Full LangGraph execution and the live Ollama + ML path are claimed as passed because they were actually executed.
- ChromaDB and Neo4j live calls are **not** claimed as passed because those services were not built.

Run the real LangGraph graph tests:

```powershell
python -m unittest tests.test_agent_graph -v
```

After building the services, run real integration tests with:

```powershell
$env:RUN_CHROMA_INTEGRATION="1"
$env:RUN_NEO4J_INTEGRATION="1"
$env:RUN_OLLAMA_INTEGRATION="1"
python -m unittest tests.integration.test_real_services -v
```

See `tests/integration/README.md` for details. Mocked agent tests are clearly
separate from real service tests.

## Logging

Every LLM decision records:

- iteration number,
- reasoning,
- selected action,
- tool name and input,
- tool output or error,
- question or final response when applicable.

Logs are kept in the graph state and written to:

```text
logs/agent_session_<timestamp>.jsonl
```

The CLI prints a concise trace after every turn.

For the deliverables, `logs/demo_agent_trace.json` is a clearly labelled
deterministic trace. Its decisions are scripted, not produced by a live LLM, but
its ML output comes from the real saved model and its ChromaDB/Neo4j entries are
the real unavailable-service errors. Regenerate it with:

```powershell
python -m scripts.generate_demo_logs
```

## ML Component Summary

The existing ML component remains unchanged.

| Item | Value |
|---|---|
| Dataset | IBM Telco Customer Churn, 7,043 rows, 21 columns |
| Model | Random Forest pipeline saved as `models/churn_model.joblib` |
| Features | 19 input columns, engineered into 45 model inputs by the pipeline |
| Decision threshold | 0.5 |
| Test recall for churn | 0.794 |
| Test F1 for churn | 0.629 |
| Test ROC-AUC | 0.842 |

The model output is:

```python
{"churn_prediction": "Yes", "churn_probability": 0.8533}
```

The full analysis, plots, and metric discussion are in
`notebooks/customer_churn_analysis.ipynb`.

## Troubleshooting

### `langgraph` or `langchain_core` missing

```powershell
pip install -r requirements.txt
```

If the current Python version causes package issues, use Python 3.11 or 3.12.

### Ollama is not running

```powershell
ollama serve
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

`python -m src.main --check` reports whether your configured chat and embedding
models are installed. For stronger JSON/tool-calling reliability, set
`LLM_MODEL=qwen2.5:7b` in `.env` after pulling `qwen2.5:7b`.

Then confirm the endpoint is reachable:

```powershell
python -m src.main --check
```

### Ollama responds but the model gives malformed JSON

Use a stronger instruction-following model such as `qwen2.5:7b` or
`llama3.1:8b`. The agent reports the malformed response instead of guessing.

### ChromaDB says the index is not built

```powershell
python -m scripts.build_chroma_index --reset
```

### Neo4j says it is unavailable

Start Neo4j, verify `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD`, then run:

```powershell
python -m scripts.init_neo4j
```

The agent will not fabricate eligibility when Neo4j is down.

## Streamlit Web UI

`app.py` connects to `agent.py::run_agent(message)` and supports both natural-language questions and pasted JSON customer payloads:

```powershell
streamlit run app.py
```

The expandable **Agent iterations log** shows each step's reasoning, real tool name (`predict_churn`, `search_retention_documents`, `query_retention_graph`), input, and output.

## Git & GitHub Readiness

`.gitignore` excludes virtual environments (`.venv/`, `venv*/`), `.env`, `__pycache__/`, `.pytest_cache/`, local ChromaDB vector files (`data/chroma_db/`), and session logs (`logs/agent_session_*.jsonl`). Commit `.env.example` and keep `.env` local.

```powershell
git status
git add .
git commit -m "Connect Streamlit UI to LangGraph agent and update setup docs"
```

## Design Documents

- Design: `docs/superpowers/specs/2026-12-04-customer-churn-retention-agent-design.md`
- Implementation plan: `docs/superpowers/plans/2026-12-04-customer-churn-retention-agent.md`

## Notes

- ChromaDB and Neo4j are implemented as independent tools but are not populated in Phase 2.
- All sample retention documents and graph records are demo data.
- The churn model is a predictive estimate, not a causal claim or a guarantee.
- The saved `.joblib` model should be loaded with a compatible scikit-learn version.
