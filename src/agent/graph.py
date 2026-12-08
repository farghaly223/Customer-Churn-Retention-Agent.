"""LangGraph workflow for the customer churn retention agent."""

from langgraph.graph import END, START, StateGraph

from src.agent.nodes import make_limit_node, make_llm_node, make_tool_node
from src.agent.routing import route_after_llm, route_after_tool
from src.agent.state import AgentState


def build_graph(planner, execute_tool_fn):
    """Build and compile the explicit StateGraph."""
    workflow = StateGraph(AgentState)
    workflow.add_node("llm", make_llm_node(planner))
    workflow.add_node("tools", make_tool_node(execute_tool_fn))
    workflow.add_node("limit_finalizer", make_limit_node())

    workflow.add_edge(START, "llm")
    workflow.add_conditional_edges(
        "llm",
        route_after_llm,
        {"tools": "tools", "end": END},
    )
    workflow.add_conditional_edges(
        "tools",
        route_after_tool,
        {"llm": "llm", "limit_finalizer": "limit_finalizer"},
    )
    workflow.add_edge("limit_finalizer", END)
    return workflow.compile()


def build_default_graph():
    """Build the production graph from environment configuration."""
    from src.agent.planner import LLMPlanner, create_llm
    from src.tools import execute_tool

    return build_graph(LLMPlanner(create_llm()), execute_tool)
