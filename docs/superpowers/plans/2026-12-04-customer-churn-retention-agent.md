# Customer Churn Retention Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a LangGraph retention agent that dynamically uses the existing churn model, a ChromaDB retrieval tool, and a Neo4j eligibility tool, with a strict five-iteration loop and a simple CLI.

**Architecture:** Keep the existing ML project untouched and add a tool layer, an explicit LangGraph `StateGraph`, and a CLI around it. The LLM returns a JSON decision (`call_tool`, `ask_user`, or `final_answer`); the graph routes that decision to the tool node, the user, or the final response. ChromaDB and Neo4j are implemented but not populated in this phase, so they return honest configuration errors until the user builds them later.

**Tech Stack:** Python, LangGraph, LangChain message types, Ollama through its OpenAI-compatible endpoint, optional OpenAI-compatible providers, ChromaDB, Neo4j Python driver, scikit-learn/joblib, matplotlib for the architecture diagram, `unittest`/pytest-compatible tests.

**Spec:** `docs/superpowers/specs/2026-12-04-customer-churn-retention-agent-design.md`

## Global Constraints

- Do not modify `src/predict.py`, `src/preprocessing.py`, `src/train.py`, the model, or the metadata except for import/package scaffolding that does not change ML behavior.
- Exactly three business tools: `predict_churn`, `search_retention_documents`, `query_retention_graph`.
- Every tool returns `{"ok": bool, "tool": str, "data": any, "error": null | {"code": str, "message": str, "details": any}}`.
- Maximum five LLM decision cycles. A tool call belongs to the cycle that selected it.
- The agent must stop early when finished, must not run a fixed ML -> Chroma -> Neo4j sequence, and must not invent missing values, probabilities, offers, eligibility, documents, or sources.
- ChromaDB and Neo4j are not started or populated in this phase.
- `.env.example` contains placeholders only. Never hardcode keys.
- Tests must clearly distinguish mocked agent tests from real integration tests.

## Review Focus

- A request with incomplete customer fields must produce an `ask_user` action, not invented feature values.
- An unavailable ChromaDB/Neo4j/LLM must produce an honest error, not a fake success.
- A malformed LLM response must produce an honest error, not a guessed tool call.
- Iteration 5 must still execute its selected tool, then stop with a deterministic summary and no sixth LLM call.
- Iteration logs must contain the decision, tool name, tool input, tool output, and error for every cycle.

---

### Task 1: Tool Registry and ML Adapter

**Files:**
- Create: `src/__init__.py`
- Create: `src/tools/__init__.py`
- Create: `src/tools/ml_tool.py`
- Create: `tests/__init__.py`
- Create: `tests/test_ml_tool.py`
- Create: `tests/test_tool_registry.py`

**Interfaces:**
- Consumes: `src.predict.predict_churn(customer_data) -> {"churn_prediction": "Yes"|"No", "churn_probability": float}`.
- Produces:
  - `success(tool: str, data: Any) -> dict`
  - `failure(tool: str, code: str, message: str, details: Any = None) -> dict`
  - `predict_churn_tool(customer_data: dict) -> dict`
  - `TOOL_SPECS: list[dict]`
  - `execute_tool(name: str, arguments: dict) -> dict`

- [ ] **Step 1: Write the failing ML and registry tests**

Test `predict_churn_tool` with the metadata example and assert `ok is True`, `data["churn_prediction"] in {"Yes", "No"}`, and `0 <= data["churn_probability"] <= 1`. Test a missing-`tenure` input and assert `ok is False`, `error["code"] == "invalid_input"`, and `"tenure" in error["details"]["missing_fields"]`. Test `execute_tool("unknown", {})` and assert `error["code"] == "unknown_tool"`. Test a non-dict argument and assert `error["code"] == "invalid_tool_arguments"`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest tests.test_ml_tool tests.test_tool_registry -v`
Expected: import failure because the modules do not exist yet.

- [ ] **Step 3: Implement the envelope, ML adapter, and registry**

`src/tools/ml_tool.py` must:

- Import the existing `predict_churn`, `MODEL_PATH`, and `METADATA_PATH` from `src.predict`.
- Read metadata once and return `model_name` and `decision_threshold` with successful predictions.
- Compute missing required fields from `feature_columns` minus `optional_columns` before calling the ML function, and put them in `error.details.missing_fields` when `predict_churn` raises `ValueError`.
- Catch `FileNotFoundError` as `model_not_found` and unexpected exceptions as `tool_exception`.
- Never alter the prediction value or probability.

`src/tools/__init__.py` must define exactly the three tool specs and dispatch only those names. It must catch unexpected tool exceptions and return `tool_exception`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m unittest tests.test_ml_tool tests.test_tool_registry -v`
Expected: PASS.

---

### Task 2: ChromaDB Tool, Demo Documents, and Index-Building Script

**Files:**
- Create: `src/tools/chroma_tool.py`
- Create: `data/retention_documents/README.md`
- Create: `data/retention_documents/01_retention_policy.md`
- Create: `data/retention_documents/02_offers_catalog.md`
- Create: `data/retention_documents/03_eligibility_rules.md`
- Create: `data/retention_documents/04_contact_playbook.md`
- Create: `src/tools/embedding.py`
- Create: `scripts/build_chroma_index.py`
- Create: `tests/test_chroma_tool.py`

**Interfaces:**
- Consumes: the tool envelope from Task 1.
- Produces:
  - `load_documents(docs_dir: Path | None = None) -> list[dict]`
  - `split_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]`
  - `semantic_search(query: str, k: int = 4) -> dict`
  - `build_index(reset: bool = False, docs_dir: Path | None = None) -> dict`
  - `get_embedding_function() -> object` in `src/tools/embedding.py`

- [ ] **Step 1: Write the failing chunking and error tests**

Test that every demo document has `metadata["demo_data"] is True`, that `split_text` returns non-empty chunks no longer than `chunk_size + overlap`, and that `semantic_search("monthly contract offers")` returns `ok is False` with code in `{"dependency_missing", "index_not_built"}` when ChromaDB is unavailable. Do not attempt to build an index in this task.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest tests.test_chroma_tool -v`
Expected: import failure because the module and documents do not exist yet.

- [ ] **Step 3: Implement documents, chunking, embedding factory, and retrieval**

The demo documents must visibly say they are sample/demo data, not real telecom company policies. Use simple front-matter metadata (`title`, `doc_type`, `demo_data: true`). The chunker must split on paragraph boundaries, then hard-split any remaining overlong paragraph. `semantic_search` must lazily import `chromadb`; when the package is missing return `dependency_missing`; when the collection is missing or empty return `index_not_built`; otherwise query and return `{"passages": [{"text", "metadata", "distance"}], "collection": ..., "query": ..., "k": ...}`. `build_index` must be the only function that creates or adds to the collection.

`src/tools/embedding.py` must support:

- `EMBEDDING_PROVIDER=ollama` using `OpenAIEmbeddings` with `OLLAMA_BASE_URL` and `OLLAMA_EMBED_MODEL`.
- `EMBEDDING_PROVIDER=openai` using `OpenAIEmbeddings` with `OPENAI_API_KEY`.
- `EMBEDDING_PROVIDER=sentence_transformers` using an optional local package if installed.
- A clear `configuration_missing` error otherwise.

`scripts/build_chroma_index.py` must provide `--reset` and `--docs-dir` and must not run automatically.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m unittest tests.test_chroma_tool -v`
Expected: PASS for chunking/document tests; the retrieval test passes by observing the honest unavailable/index-not-built error. No ChromaDB is created.

---

### Task 3: Neo4j Tool, Demo Graph, and Setup Script

**Files:**
- Create: `src/tools/neo4j_tool.py`
- Create: `database/neo4j_setup.cypher`
- Create: `scripts/init_neo4j.py`
- Create: `tests/test_neo4j_tool.py`

**Interfaces:**
- Consumes: the tool envelope from Task 1.
- Produces:
  - `check_offers(customer_id: str | None = None, segment: str | None = None, plan: str | None = None, contract: str | None = None, tenure: float | None = None, monthly_charges: float | None = None) -> dict`
  - `query_retention_graph_tool(**kwargs) -> dict`

- [ ] **Step 1: Write the failing configuration/error tests**

Test that a call with no parameters returns `ok is False` and `error["code"] == "missing_parameters"`. Test that a call with `customer_id="CUST-1002"` while Neo4j is unavailable returns `ok is False` with code in `{"dependency_missing", "configuration_missing", "neo4j_unavailable"}`. Parse the Cypher file as text and assert it contains `Customer`, `Segment`, `Plan`, `Offer`, `EligibilityRule`, `BELONGS_TO`, `SUBSCRIBES_TO`, `AVAILABLE_FOR`, `REQUIRES_PLAN`, and `REQUIRES_RULE`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest tests.test_neo4j_tool -v`
Expected: import failure because the module and Cypher file do not exist yet.

- [ ] **Step 3: Implement the demo graph and query function**

The Cypher file must use `MERGE` so it is safe to run more than once. Include at least three customers, three segments, three plans, four offers, and eligibility rules with properties such as `min_tenure_months`, `max_tenure_months`, `allowed_contracts`, `max_monthly_charges`, and `requires_plan_id`. Include one customer `CUST-1002` who is at risk, month-to-month, and eligible for at least one demo offer.

`check_offers` must:

- Lazily import `neo4j` and return `dependency_missing` if absent.
- Return `configuration_missing` if `NEO4J_URI`, `NEO4J_USER`, or `NEO4J_PASSWORD` is missing.
- Connect with `driver.verify_connectivity()` and return `neo4j_unavailable` on connection failure.
- Resolve a customer's segment, plan, contract, tenure, and monthly charge when `customer_id` is supplied.
- Find `Offer` nodes linked to the segment and evaluate linked `EligibilityRule` properties against the available customer fields.
- Return each offer with `eligible` in `{"yes", "no", "unknown"}` and a `reasons` list. Use `unknown` when a required field was not supplied; never guess.
- Return only real query results. Never fabricate offers or eligibility.

`scripts/init_neo4j.py` reads the Cypher file, splits statements on `;`, and executes them with the configured driver. It must not run automatically.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m unittest tests.test_neo4j_tool -v`
Expected: PASS for Cypher content and honest error tests. No Neo4j connection or data is created.

---

### Task 4: Decision Schema, State, Prompts, and Pure Routing

**Files:**
- Create: `src/agent/__init__.py`
- Create: `src/agent/decision.py`
- Create: `src/agent/state.py`
- Create: `src/agent/prompts.py`
- Create: `src/agent/routing.py`
- Create: `tests/test_routing.py`
- Create: `tests/test_agent_logic.py`

**Interfaces:**
- Consumes: `TOOL_SPECS` and the existing ML metadata for schema text.
- Produces:
  - `AgentDecision` dataclass with `action`, `reasoning`, `tool_name`, `tool_args`, `customer_data`, `question`, `answer`.
  - `parse_decision(text: str) -> AgentDecision`
  - `AgentState` `TypedDict` with the fields listed in the design.
  - `route_after_llm(state: dict) -> str` returning `"tools"` or `"end"`.
  - `route_after_tool(state: dict) -> str` returning `"llm"` or `"limit_finalizer"`.
  - `build_system_prompt() -> str`

- [ ] **Step 1: Write the failing routing and parser tests**

Test `parse_decision` with a valid `call_tool` JSON, a valid `ask_user` JSON, a valid `final_answer` JSON, a fenced JSON block, malformed JSON, an unknown action, a missing `tool_name`, and a non-dict `tool_args`. Assert clear `ValueError` messages for invalid cases. Test `route_after_llm` maps `call_tool -> "tools"` and both `ask_user`/`final_answer`/errors to `"end"`. Test `route_after_tool` maps `iteration=4 -> "llm"` and `iteration=5 -> "limit_finalizer"`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest tests.test_routing tests.test_agent_logic -v`
Expected: import failure because the modules do not exist yet.

- [ ] **Step 3: Implement the decision schema, state, prompt, and routing**

`parse_decision` strips markdown fences, extracts the first JSON object, validates the action and required fields, and rejects invented or malformed shapes. `AgentState` imports LangChain message types only in the module that needs them; `routing.py` must remain importable without LangGraph so its tests run in this environment. The system prompt must:

- Describe all three tools and their arguments.
- Include the 19 ML feature names and the allowed categorical values from `model_metadata.json` in compact form.
- Explain when to use ML, ChromaDB, and Neo4j, and that they must not all be called automatically.
- Require exact JSON output and forbid invented values or sources.
- Require `ask_user` when required customer fields are missing.
- Require a final answer grounded in tool results.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m unittest tests.test_routing tests.test_agent_logic -v`
Expected: PASS without LangGraph or any external service.

---

### Task 5: LLM Planner, Nodes, StateGraph, and Mocked Agent Tests

**Files:**
- Create: `src/agent/planner.py`
- Create: `src/agent/nodes.py`
- Create: `src/agent/graph.py`
- Create: `tests/test_agent_graph.py`

**Interfaces:**
- Consumes: `AgentDecision`, `AgentState`, routing functions, `build_system_prompt()`, `execute_tool()`.
- Produces:
  - `create_llm() -> object`
  - `LLMPlanner.decide(messages: list, state: dict) -> AgentDecision`
  - `make_llm_node(planner) -> Callable[[AgentState], dict]`
  - `make_tool_node(execute_tool_fn) -> Callable[[AgentState], dict]`
  - `limit_finalizer(state: AgentState) -> dict`
  - `build_graph(planner, execute_tool_fn) -> CompiledGraph`
  - `build_default_graph() -> CompiledGraph`

- [ ] **Step 1: Write the failing mocked agent tests**

Use a deterministic fake planner and fake tool executor. Test:

1. ML-only request: planner returns `call_tool(predict_churn)` then `final_answer`; assert two iterations, one tool result, and no Chroma/Neo4j call.
2. Multi-tool request: planner returns ML, then Chroma, then final; assert three iterations and two tool results.
3. Missing information: planner returns `ask_user`; assert `status == "awaiting_user"`, `pending_question` is set, and no tool was called.
4. Tool failure: fake executor returns an error envelope; planner then returns a partial final answer; assert the error is in `tool_results` and logs.
5. Iteration limit: planner always returns `call_tool`; assert exactly five iterations, five tool results, `status == "final"`, a final response containing the limit explanation, and exactly five planner calls (no sixth call).
6. Early stop: planner returns `final_answer` on the first decision; assert one iteration and zero tool results.
7. Logs: assert every iteration log contains `iteration`, `selected_action`, `tool_name`, `tool_input`, `tool_output`/`error`, and `reasoning`.

These are mocked graph tests. They do not call Ollama, ChromaDB, or Neo4j.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest tests.test_agent_graph -v`
Expected: import failure or skip because `langgraph`/`langchain_core` are not installed. Record that this environment cannot run these tests yet; do not claim they passed.

- [ ] **Step 3: Implement the planner, nodes, and graph**

The planner builds a chat model from environment variables:

- `LLM_PROVIDER=ollama`: `ChatOpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama", model=LLM_MODEL, temperature=0)`.
- `LLM_PROVIDER=openai` or `openai_compatible`: `ChatOpenAI` with `OPENAI_API_KEY` and optional `OPENAI_BASE_URL`.
- Missing package or configuration raises a clear `LLMConfigurationError` with the exact install/config instruction.

The planner invokes the model with a `SystemMessage` containing the full system prompt and the current iteration/state summary, then parses `response.content` with `parse_decision`. LLM/JSON failures are caught by the LLM node and stored as `status="error"` with an honest final response.

The LLM node:

- Increments `iteration` and refuses to run beyond `max_iterations`.
- Merges `decision.customer_data` into state without inventing fields.
- Forks `customer_data` into `tool_args` for the ML tool when the LLM omitted it but the state has data.
- Appends an `AIMessage` and a `ToolMessage`-compatible call record for `call_tool`.
- Sets `ask_user`, `final_answer`, or `error` state fields and logs each cycle.

The tool node:

- Reads `last_decision`, executes through the injected tool executor, stores the envelope, appends a `ToolMessage` or structured tool-result message, updates the log, and returns the new list state.

The limit finalizer:

- Does not call the LLM.
- Produces a deterministic response listing the tools used, actual findings, errors, and unresolved items.
- Sets `status="final"` and logs the limit event.

The graph wires `START -> llm`, conditional `llm -> tools|END`, conditional `tools -> llm|limit_finalizer`, and `limit_finalizer -> END`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m unittest tests.test_agent_graph -v`
Expected: PASS if LangGraph and LangChain are installed. If they are still absent, report the skip and the exact install command; do not claim a real graph run.

---

### Task 6: CLI, Environment Template, Documentation, Architecture Diagram, and Final Verification

**Files:**
- Create: `src/main.py`
- Create: `.env.example`
- Modify: `requirements.txt`
- Modify: `README.md`
- Create: `scripts/generate_architecture.py`
- Create: `architecture.png`
- Create: `logs/.gitkeep`
- Create: `tests/integration/README.md`

**Interfaces:**
- Consumes: `build_default_graph()` and the state/log structures from Task 5.
- Produces: a runnable `python -m src.main` chat interface and project documentation.

- [ ] **Step 1: Implement the CLI**

The CLI must build the graph once, print the provider/model, accept `/demo`, `/reset`, `/help`, and `/quit`, extract a JSON customer object from user input, run one graph invocation per user message, show a concise iteration trace, and preserve state while the agent awaits missing information. On an LLM connection failure, print the exact Ollama start/pull instructions and exit the current turn without crashing.

- [ ] **Step 2: Add the environment template and dependencies**

`.env.example` must contain only placeholders. `requirements.txt` must preserve the ML dependencies and add compatible ranges for `langgraph`, `langchain-core`, `langchain-openai`, `chromadb`, `neo4j`, `python-dotenv`, `pydantic`, and `pytest`.

- [ ] **Step 3: Update the README and generate the diagram**

The README must explain the architecture, the three tools, the exact Ollama setup (`ollama serve`, `ollama pull qwen2.5:7b`, `ollama pull nomic-embed-text`), `.env` setup, how to run the CLI, how to build ChromaDB and Neo4j later, how the five-iteration limit works, and which tests are mocked versus real. `scripts/generate_architecture.py` must use matplotlib to draw the StateGraph and tool connections and save `architecture.png`.

- [ ] **Step 4: Run all tests and record honest results**

Run: `python -m unittest discover -s tests -v` and, if available, `python -m pytest tests -v`.
Expected: tool/routing tests pass; agent graph tests pass only when LangGraph/LangChain are installed; integration tests skip unless services are configured. Record the actual output in `logs/test_run_<timestamp>.txt` and state clearly in the final message what ran and what was skipped.

- [ ] **Step 5: Run a syntax/import smoke check**

Run: `python -m compileall -q src scripts tests` and `python -m src.main --help` if the dependencies are available. Expected: no syntax errors; the CLI prints configuration guidance rather than crashing when Ollama or optional packages are absent.

---

## Self-Review

- **Spec coverage:** Tasks 1-3 cover the three independent tools and their demo data; Task 4 covers state, decision parsing, prompts, and routing; Task 5 covers the LangGraph loop, early stopping, missing information, tool errors, five-iteration limit, and logging; Task 6 covers the CLI, environment, README, diagram, and test evidence.
- **Type consistency:** Tool names and envelope fields are fixed in Task 1 and reused everywhere. `AgentDecision` field names match the JSON schema and node access patterns. `route_after_llm` and `route_after_tool` return fixed strings used by the graph.
- **Review focus tests:** Missing fields are tested in Task 1 and the mocked `ask_user` test; unavailable tools are tested in Tasks 2-3; malformed LLM output is tested in Task 4; the five-iteration boundary is tested in Task 5; log completeness is tested in Task 5.
- **Environment limit:** LangGraph, LangChain, ChromaDB, and Neo4j are not installed and PyPI is unreachable here, so Tasks 5's graph tests and all real integration tests cannot be honestly reported as passing in this environment.
