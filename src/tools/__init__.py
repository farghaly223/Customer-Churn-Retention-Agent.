"""Tool registry for the retention agent.

The registry exposes exactly three business tools. ChromaDB and Neo4j are
implemented, but return honest configuration or availability errors until the
user builds those services.
"""

from typing import Any, Callable

from src.tools.chroma_tool import semantic_search
from src.tools.common import failure
from src.tools.ml_tool import predict_churn_tool
from src.tools.neo4j_tool import query_retention_graph_tool


TOOL_SPECS = [
    {
        "name": "predict_churn",
        "description": (
            "Predict whether one telecom customer is likely to churn. "
            "Use only when the user asks for a churn prediction or risk, or "
            "when a retention recommendation genuinely needs that prediction."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "customer_data": {
                    "type": "object",
                    "description": (
                        "Customer feature dictionary. Required fields are the "
                        "19 model features except TotalCharges, which is optional."
                    ),
                }
            },
            "required": ["customer_data"],
        },
    },
    {
        "name": "search_retention_documents",
        "description": (
            "Semantic search over demo retention policies, offer descriptions, "
            "and contact guidance. Use for policy or unstructured document "
            "questions; do not use it when the request only needs a churn prediction."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "query_retention_graph",
        "description": (
            "Query the demo Neo4j graph for a customer's segment, plan, and "
            "eligible retention offers. Use for structured relationship or "
            "eligibility questions; do not invent eligibility results."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "segment": {"type": "string"},
                "plan": {"type": "string"},
                "contract": {"type": "string"},
                "tenure": {"type": "number"},
                "monthly_charges": {"type": "number"},
            },
        },
    },
]


def search_retention_documents_tool(query: str, k: int = 4) -> dict:
    """Small named wrapper so the registry and prompt use the same tool name."""
    return semantic_search(query=query, k=k)


_TOOL_FUNCTIONS: dict[str, Callable[..., dict]] = {
    "predict_churn": predict_churn_tool,
    "search_retention_documents": search_retention_documents_tool,
    "query_retention_graph": query_retention_graph_tool,
}


def execute_tool(name: str, arguments: dict[str, Any]) -> dict:
    """Validate and execute one selected business tool."""
    valid_names = {spec["name"] for spec in TOOL_SPECS}
    if name not in valid_names:
        return failure(name, "unknown_tool", f"Unknown tool: {name!r}.")
    if not isinstance(arguments, dict):
        return failure(
            name,
            "invalid_tool_arguments",
            "Tool arguments must be a dictionary.",
        )

    try:
        return _TOOL_FUNCTIONS[name](**arguments)
    except TypeError as exc:
        return failure(
            name,
            "invalid_tool_arguments",
            f"Tool arguments do not match the tool signature: {exc}",
        )
    except Exception as exc:
        return failure(
            name,
            "tool_exception",
            f"The tool failed unexpectedly: {exc}",
            {"exception_type": type(exc).__name__},
        )
