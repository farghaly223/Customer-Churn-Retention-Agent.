# Real integration tests

These tests are deliberately separate from the mocked agent tests. They are
skipped unless the relevant service is running and the corresponding environment
variable is set.

- ChromaDB: build the index first with `python -m scripts.build_chroma_index`,
  then run with `RUN_CHROMA_INTEGRATION=1`.
- Neo4j: execute `python -m scripts.init_neo4j` first, then run with
  `RUN_NEO4J_INTEGRATION=1`.
- Ollama: start `ollama serve`, pull the configured chat model, then run with
  `RUN_OLLAMA_INTEGRATION=1`.

No real integration test was run in the development environment used to create
this project because LangGraph, ChromaDB, Neo4j, and the Python LLM packages
were not installed there.
