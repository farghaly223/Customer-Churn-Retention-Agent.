# Project grading audit

Reviewed both pages of the [Data Science Project Cover Sheet](Data_Science_Project_Cover_Sheet.pdf) against the project on 9 December 2026. Page 1 defines the minimum requirements and deliverables. Page 2 assigns **17 team marks** and **3 individual discussion marks**. The rubric excludes model accuracy, dataset quality, and algorithm selection.

**Meets** indicates sufficient implementation evidence. **Partial** identifies a specific gap in an implemented criterion. The columns count rubric weights. The instructor or TA awards the grades.

| Rubric section | Available marks | Meets | Partial | Assessed in discussion |
| --- | ---: | ---: | ---: | ---: |
| Machine Learning | 3 | 3 | 0 | 0 |
| ChromaDB | 3 | 3 | 0 | 0 |
| Neo4j | 3 | 3 | 0 | 0 |
| LangGraph | 3 | 3 | 0 | 0 |
| Agent Behavior | 3 | 2.5 | 0.5 | 0 |
| Testing & Documentation | 2 | 0.5 | 1.5 | 0 |
| Individual Discussion | 3 | 0 | 0 | 3 |
| **Total** | **20** | **15** | **2** | **3** |

All 19 team criteria have matching code or artifacts. Three have gaps that could affect their marks. The [submission gaps](#submission-gaps) explain what to address.

## 1. Machine Learning (3 marks)

| Graded criterion | Marks | Status | Where it is and what was verified |
| --- | ---: | --- | --- |
| Data preparation and training | 1 | Meets | The raw IBM Telco CSV contains 7,043 records and 21 columns. The preparation code cleans `TotalCharges`, drops the identifier, and separates the 19 features from the `Churn` target. The trainer uses a stratified split, cross-validation on the training data, and a preprocessing and classifier pipeline fitted on the training set. [Raw CSV](data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv) · [Preparation](src/preprocessing.py#L57) · [Training](src/train.py#L137) |
| Saved model and prediction | 1 | Meets | The fitted Random Forest pipeline and metadata are tracked in the repository. I loaded the saved pipeline and predicted `Yes` with probability `0.8533` on the metadata example. [Saved model](models/churn_model.joblib) · [Metadata](models/model_metadata.json) · [Prediction](src/predict.py#L113) |
| Tool integration, inputs and structured output | 1 | Meets | `predict_churn` is registered with the agent. The wrapper checks required and unknown fields and returns the label, probability, model name and threshold in a structured envelope. The registry returned the same `0.8533` on the example and `invalid_input` on incomplete features. [ML wrapper](src/tools/ml_tool.py#L40) · [Tool registry](src/tools/__init__.py#L16) |

## 2. ChromaDB (3 marks)

| Graded criterion | Marks | Status | Where it is and what was verified |
| --- | ---: | --- | --- |
| Document preparation and embeddings | 1 | Meets | Four fictional retention documents cover policy, offers, rules and contact guidance. The loader reads metadata and chunks the text. A fresh build in a temporary directory embedded all eight chunks using the configured local Ollama `nomic-embed-text` model. [Documents](data/retention_documents) · [Loader](src/tools/chroma_tool.py#L53) · [Chunking](src/tools/chroma_tool.py#L108) · [Embeddings](src/tools/embedding.py#L21) |
| Storage | 1 | Meets | The persisted `retention_documents` collection contained eight 768-dimensional vectors, with two source-tagged chunks per document. All eight stored texts matched the current Markdown. A fresh Git checkout can recreate this local index with the builder. [Index builder](scripts/build_chroma_index.py#L16) · [Persistence code](src/tools/chroma_tool.py#L288) · [README setup](README.md#L288) |
| Semantic retrieval tool | 1 | Meets | Live retrieval against both the existing index and a fresh build returned passages with source metadata and distances. The offer catalog ranked first for a question about which plan qualifies for free technical support. `search_retention_documents` exposes the tool to the agent. [Retrieval](src/tools/chroma_tool.py#L199) · [Tool registry](src/tools/__init__.py#L34) |

## 3. Neo4j (3 marks)

| Graded criterion | Marks | Status | Where it is and what was verified |
| --- | ---: | --- | --- |
| Entities and relationships | 1 | Meets | The graph defines customers, plans, offers, segments and eligibility rules. It links them through `SUBSCRIBES_TO`, `AVAILABLE_FOR`, `REQUIRES_PLAN`, `REQUIRES_RULE` and `BELONGS_TO`. The earlier live run matched all 7,043 imported IBM customer IDs and plan links against the CSV. [Graph schema and seed](database/neo4j_setup.cypher) · [Customer and subscription import](scripts/init_neo4j.py#L23) |
| Setup scripts | 1 | Meets | The Python setup script reads `NEO4J_*` settings, runs the seed Cypher and upserts CSV customers. Two earlier runs against a temporary Neo4j instance produced the same counts and preserved unrelated test nodes and their relationship. [Setup entry point](scripts/init_neo4j.py#L109) · [Unique constraints](database/neo4j_setup.cypher#L5) · [README setup](README.md#L300) |
| Graph query tool | 1 | Meets | `query_retention_graph` reads customer, plan and rule relationships and reports `yes`, `no` or `unknown` with reasons. Direct live checks passed earlier for four IBM IDs on temporary Neo4j. The configured endpoint returned `ServiceUnavailable` during this audit, and the compiled agent received a structured `neo4j_unavailable` error. [Queries and eligibility](src/tools/neo4j_tool.py#L165) · [Tool entry point](src/tools/neo4j_tool.py#L261) · [Four-ID live test](tests/integration/test_real_services.py#L24) |

## 4. LangGraph (3 marks)

| Graded criterion | Marks | Status | Where it is and what was verified |
| --- | ---: | --- | --- |
| LLM and tool nodes | 1 | Meets | The compiled `StateGraph` has an LLM decision node, a tool-execution node, and a limit finalizer. A current compiled run with scripted decisions executed the real tool registry and passed the outputs back into the state. [Graph construction](src/agent/graph.py#L10) · [Node functions](src/agent/nodes.py#L401) |
| State | 1 | Meets | `AgentState` carries messages, customer data, tool results, iteration count and limit, errors, and iteration logs. The compiled graph test checks that the next decision receives the prior tool output. [State schema](src/agent/state.py#L9) · [Result propagation test](tests/test_agent_graph.py#L153) |
| Conditional routing | 1 | Meets | A tool decision goes to the tool node. Clarification, final answers and errors end the turn. After tools run, the router returns to the LLM or invokes the limit finalizer. Routing tests cover the branches and the five-cycle ceiling. [Edges](src/agent/graph.py#L17) · [Routers](src/agent/routing.py#L6) · [Routing tests](tests/test_routing.py) |

## 5. Agent Behavior (3 marks)

| Graded criterion | Marks | Status | Where it is and what was verified |
| --- | ---: | --- | --- |
| Dynamic selection | 1 | Meets | The planner receives the request, available tools, and completed tool calls. The live Ollama planner selected `search_retention_documents` for a policy lookup. Compiled graph tests cover prediction-only requests, multiple tool calls, and decisions that depend on a previous result. [Decision rules](src/agent/prompts.py#L40) · [Planner context](src/agent/planner.py#L132) · [Compiled graph tests](tests/test_agent_graph.py#L109) |
| Iteration limit, early stop and unresolved findings | 1 | Meets | The workflow caps decisions at five and stops early on a final answer or clarification. The limit finalizer reports obtained results, errors and unresolved work. Tests exercise both early completion and a run with exactly five decisions. [Limit](src/agent/constants.py#L4) · [Limit summary](src/agent/summary.py#L46) · [Limit and early-stop tests](tests/test_agent_graph.py#L276) |
| Missing/invalid inputs and errors | 0.5 | Meets | The agent can ask for missing information, and the CLI carries state into a follow-up. Tool wrappers validate inputs and return structured errors. Tests cover asking without a tool call and forwarding a tool failure to the planner. [Clarification](src/agent/nodes.py#L190) · [CLI state and follow-up](src/main.py#L290) · [Graph tests](tests/test_agent_graph.py#L231) |
| Structured results and grounding | 0.5 | Partial | Tools use `ok`, `tool`, `data` and `error`. The planner sees those results and fallback summaries quote real values. A regular `final_answer` can still pass through with unsupported claims. See [grounding gap](#grounding-05-mark). [Result envelope](src/tools/common.py) · [Grounding instructions](src/agent/prompts.py#L49) · [Final-answer handling](src/agent/nodes.py#L217) |

## 6. Testing & Documentation (2 marks)

| Graded criterion | Marks | Status | Where it is and what was verified |
| --- | ---: | --- | --- |
| Iteration logs | 0.5 | Meets | The graph records the iteration, chosen action, tool input and output or error. The CLI writes the full trace to JSONL. The committed live CLI transcript shows a real ML request and outcome. The separately labelled demo trace shows the scripted logging format. [Log update](src/agent/nodes.py#L247) · [CLI log writer](src/main.py#L103) · [Live CLI transcript](logs/live_cli_test.txt) · [Scripted trace](logs/demo_agent_trace.json) |
| Independent and integrated tests | 0.5 | Partial | Standalone tool tests, opt-in live tests, and compiled graph tests exist. The missing-index test fails when the working Chroma index is available. See [test isolation](#test-isolation-05-mark). [Tests](tests) · [Live integration tests](tests/integration/test_real_services.py) · [Live Ollama and ML test log](logs/live_ollama_test.txt) |
| README, code, artifacts and diagram | 1 | Partial | The source, setup scripts, saved model, README, diagram and test logs are present. The README and diagram describe the earlier unpopulated database state, and the declared LangGraph dependency versions differ from those used for verification. See [submission documentation](#submission-documentation-1-mark). [README](README.md) · [Artifacts](models) · [Diagram](architecture.png) · [Test logs](logs) · [Dependencies](requirements.txt#L13) |

## 7. Individual Discussion (3 marks)

| Graded criterion | Marks | Status | Where to prepare |
| --- | ---: | --- | --- |
| Technical concepts | 1 | Assessed live | Explain preprocessing, the train/test split, semantic embedding search, graph relationships and the agent state. [Training](src/train.py#L137) · [Embeddings](src/tools/embedding.py#L21) · [Cypher](database/neo4j_setup.cypher) · [State](src/agent/state.py#L9) |
| Code explanation | 1 | Assessed live | Trace a request through the LLM decision, router, tool registry, result and final response. Be ready to demonstrate a clarification or a tool failure. [Graph](src/agent/graph.py#L10) · [Nodes](src/agent/nodes.py#L401) · [Tool registry](src/tools/__init__.py#L88) |
| Design choices and contribution | 1 | Assessed live | Explain why the tools are separate, why the graph caps iterations, and which work you contributed. The rubric says each member must understand the whole project. [Design notes](docs/superpowers/specs/2026-12-04-customer-churn-retention-agent-design.md) · [Cover sheet](Data_Science_Project_Cover_Sheet.pdf) |

## Submission gaps

### Grounding (0.5 mark)

I passed a synthetic `final_answer` claiming customer `3655-SNQYZ` qualified for every offer into the decision handler with zero tool results. The handler accepted it and ended the turn. The prompt and fallback summaries support grounding, but the normal final-answer path checks for answer text without checking for the tool evidence needed by the claim. To close this gap, verify evidence before stating tool-dependent facts and test a missing or failed tool result. [Decision parsing](src/agent/decision.py#L150) · [Final-answer handling](src/agent/nodes.py#L217)

### Test isolation (0.5 mark)

I ran `python -B -m unittest discover -s tests -q` in both configurations. With a copy of the working Chroma index, **80 passed, 1 failed and 4 opt-in live tests were skipped**. With an empty temporary index and a deliberately unreachable local Neo4j target, **81 passed and 4 were skipped**. The failing test expects `semantic_search()` to fail while it uses whichever collection is configured. Give that test its own empty index. Two Neo4j unit tests similarly expect an unavailable service through the configured connection. Control that connection in those tests so their assertions stay valid while the database is running. [Failing Chroma test](tests/test_chroma_tool.py#L31) · [Neo4j unavailable test](tests/test_neo4j_tool.py#L19) · [Neo4j registry test](tests/test_neo4j_tool.py#L142)

### Submission documentation (1 mark)

- Update the README status and diagram to reflect the verified Chroma build and the IBM customer import for Neo4j. The archived test log reports 67 tests from an earlier version. Include a current log for the demonstration configuration. [README status](README.md#L11) · [Diagram](architecture.png) · [Archived run](logs/test_run_final.txt)
- The audit used LangGraph `1.2.25`, `langchain-core` `1.9.0` and `langchain-openai` `1.8.6`. `requirements.txt` specifies `<1` for all three. Verify a clean install with the declared versions or record the verified dependency versions for teammates. A fresh checkout builds the Chroma index from the tracked source documents because the local index is Git-ignored. [Requirements](requirements.txt#L13) · [Git ignore rules](.gitignore#L20) · [Chroma setup](README.md#L288)

## Demonstration and cover sheet notes

- The current four-iteration graph run with scripted decisions obtained real ML and Chroma results and reported the configured Neo4j connection error. The earlier successful Neo4j run used a temporary local database. For the live demonstration, verify the configured connection with the four-ID integration test from the machine that can reach it. [Live test instructions](tests/integration/README.md) · [Neo4j integration cases](tests/integration/test_real_services.py#L24)
- Use the CLI to show a clarification followed by a reply. Streamlit displays earlier messages but sends only the latest message to a fresh agent state. I confirmed that a second web-agent input did not contain the first turn. [Streamlit message handling](app.py#L288) · [Web agent state](agent.py#L137)
- Fill in the team number, date, project topic, day/time, and each member's name in Arabic and student ID on the cover sheet. The instructor or TA fills in the grades and final degrees after the discussion. The form also has a TA signature line. [Cover sheet](Data_Science_Project_Cover_Sheet.pdf)
