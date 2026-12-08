import importlib.util
import unittest


HAVE_AGENT_DEPENDENCIES = (
    importlib.util.find_spec("langgraph") is not None
    and importlib.util.find_spec("langchain_core") is not None
)


class FakePlanner:
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.calls = 0
        self.seen_messages = []
        self.seen_states = []

    def decide(self, messages, state):
        self.calls += 1
        self.seen_messages.append(list(messages))
        self.seen_states.append(dict(state))
        if self.decisions:
            decision = self.decisions.pop(0)
            if isinstance(decision, Exception):
                raise decision
            return decision
        from src.agent.decision import AgentDecision

        return AgentDecision(action="final_answer", answer="Fallback final answer.")


class RepeatingPlanner:
    def __init__(self):
        self.calls = 0

    def decide(self, messages, state):
        from src.agent.decision import AgentDecision

        self.calls += 1
        return AgentDecision(
            action="call_tool",
            reasoning="Always ask for another tool in the limit test.",
            tool_name="predict_churn",
            tool_args={"customer_data": {"tenure": self.calls}},
        )


class FakeExecutor:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def __call__(self, name, arguments):
        from src.tools.common import success

        self.calls.append((name, arguments))
        if self.results:
            return self.results.pop(0)
        return success(name or "unknown", {"mocked": True})


def _call_tool(tool_name, tool_args=None):
    from src.agent.decision import AgentDecision

    return AgentDecision(
        action="call_tool",
        reasoning=f"Call {tool_name}.",
        tool_name=tool_name,
        tool_args=tool_args or {},
    )


def _final(answer="Final answer from fake planner."):
    from src.agent.decision import AgentDecision

    return AgentDecision(action="final_answer", reasoning="Enough information.", answer=answer)


def _run_graph(planner, executor, customer_data=None):
    from langchain_core.messages import HumanMessage
    from src.agent.graph import build_graph

    graph = build_graph(planner, executor)
    initial_state = {
        "messages": [HumanMessage(content="Test request", id="human-1")],
        "customer_data": customer_data or {},
        "tool_results": [],
        "iteration": 0,
        "max_iterations": 5,
        "selected_action": None,
        "last_decision": None,
        "last_tool_call_id": None,
        "last_tool_result": None,
        "pending_question": None,
        "final_response": None,
        "status": "running",
        "errors": [],
        "iteration_logs": [],
        "log_path": None,
    }
    return graph.invoke(initial_state, config={"recursion_limit": 30})


@unittest.skipUnless(
    HAVE_AGENT_DEPENDENCIES,
    "LangGraph/LangChain are not installed; this is a real graph test.",
)
class AgentGraphTests(unittest.TestCase):
    def test_ml_only_request_uses_one_tool_and_stops_early(self):
        from src.tools.common import success

        planner = FakePlanner(
            [
                _call_tool("predict_churn", {"customer_data": {"MonthlyCharges": 70.7}}),
                _final("The customer is at risk."),
            ]
        )
        executor = FakeExecutor(
            [success("predict_churn", {"churn_prediction": "Yes", "churn_probability": 0.85})]
        )
        result = _run_graph(planner, executor, customer_data={"tenure": 2})

        self.assertEqual(result["iteration"], 2)
        self.assertEqual(result["status"], "final")
        self.assertEqual(len(result["tool_results"]), 1)
        self.assertEqual([name for name, _ in executor.calls], ["predict_churn"])

    def test_multi_tool_request_uses_multiple_tools(self):
        from src.tools.common import success

        planner = FakePlanner(
            [
                _call_tool("predict_churn", {"customer_data": {"tenure": 2}}),
                _call_tool("search_retention_documents", {"query": "monthly offers"}),
                _final("Here are the retrieved demo offers."),
            ]
        )
        executor = FakeExecutor(
            [
                success("predict_churn", {"churn_prediction": "Yes", "churn_probability": 0.85}),
                success("search_retention_documents", {"passages": [{"text": "Demo offer"}]}),
            ]
        )
        result = _run_graph(planner, executor)

        self.assertEqual(result["iteration"], 3)
        self.assertEqual(len(result["tool_results"]), 2)
        self.assertEqual(
            [name for name, _ in executor.calls],
            ["predict_churn", "search_retention_documents"],
        )

    def test_tool_result_is_available_to_the_next_llm_decision(self):
        from src.tools.common import success

        planner = FakePlanner(
            [
                _call_tool("predict_churn", {"customer_data": {"tenure": 2}}),
                _final("The customer is at risk."),
            ]
        )
        executor = FakeExecutor(
            [success("predict_churn", {"churn_prediction": "Yes", "churn_probability": 0.85})]
        )
        _run_graph(planner, executor)

        second_messages = planner.seen_messages[1]
        tool_messages = [
            message for message in second_messages if getattr(message, "type", None) == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("0.85", tool_messages[0].content)
        self.assertTrue(planner.seen_states[1]["tool_results"][0]["ok"])
        self.assertEqual(
            planner.seen_states[1]["last_tool_result"]["data"]["churn_probability"],
            0.85,
        )

    def test_duplicate_identical_tool_call_is_not_executed_again(self):
        from src.tools.common import success

        duplicate = _call_tool("predict_churn", {"customer_data": {"tenure": 2}})
        planner = FakePlanner([duplicate, duplicate])
        executor = FakeExecutor(
            [success("predict_churn", {"churn_prediction": "Yes", "churn_probability": 0.85})]
        )
        result = _run_graph(planner, executor)

        self.assertEqual(result["iteration"], 2)
        self.assertEqual(result["status"], "final")
        self.assertEqual(len(result["tool_results"]), 1)
        self.assertEqual(len(executor.calls), 1)
        self.assertIn("0.85", result["final_response"])
        self.assertEqual(result["iteration_logs"][-1]["selected_action"], "duplicate_tool_call")

    def test_invalid_llm_decision_recovers_from_existing_tool_result(self):
        from src.tools.common import success

        planner = FakePlanner(
            [
                _call_tool("predict_churn", {"customer_data": {"tenure": 2}}),
                ValueError("call_tool decisions require a non-empty tool_name."),
            ]
        )
        executor = FakeExecutor(
            [success("predict_churn", {"churn_prediction": "Yes", "churn_probability": 0.85})]
        )
        result = _run_graph(planner, executor)

        self.assertEqual(result["iteration"], 2)
        self.assertEqual(result["status"], "final")
        self.assertEqual(len(executor.calls), 1)
        self.assertIn("0.85", result["final_response"])
        self.assertIn("invalid decision", result["final_response"].lower())
        self.assertEqual(
            result["errors"][-1]["error"]["code"],
            "llm_decision_invalid_recovered",
        )

    def test_invalid_llm_decision_without_tool_result_ends_safely(self):
        planner = FakePlanner([ValueError("malformed JSON from the LLM")])
        executor = FakeExecutor([])
        result = _run_graph(planner, executor)

        self.assertEqual(result["iteration"], 1)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["tool_results"], [])
        self.assertIn("malformed JSON", result["final_response"])
        self.assertEqual(result["iteration_logs"][0]["selected_action"], "error")

    def test_missing_information_asks_user_and_runs_no_tool(self):
        from src.agent.decision import AgentDecision

        planner = FakePlanner(
            [
                AgentDecision(
                    action="ask_user",
                    reasoning="Tenure is missing.",
                    question="What is the customer's tenure in months?",
                )
            ]
        )
        executor = FakeExecutor([])
        result = _run_graph(planner, executor)

        self.assertEqual(result["iteration"], 1)
        self.assertEqual(result["status"], "awaiting_user")
        self.assertIn("tenure", result["pending_question"])
        self.assertEqual(executor.calls, [])

    def test_tool_failure_is_returned_to_the_llm(self):
        from src.tools.common import failure

        planner = FakePlanner(
            [
                _call_tool("query_retention_graph", {"customer_id": "CUST-1002"}),
                _final("Neo4j was unavailable, so eligibility could not be verified."),
            ]
        )
        executor = FakeExecutor(
            [
                failure(
                    "query_retention_graph",
                    "neo4j_unavailable",
                    "Connection refused",
                )
            ]
        )
        result = _run_graph(planner, executor)

        self.assertEqual(result["iteration"], 2)
        self.assertEqual(len(result["errors"]), 1)
        self.assertEqual(result["errors"][0]["error"]["code"], "neo4j_unavailable")
        self.assertIn("could not be verified", result["final_response"])

    def test_iteration_limit_is_exactly_five_and_no_sixth_llm_call(self):
        from src.tools.common import success

        planner = RepeatingPlanner()
        executor = FakeExecutor(
            [success("predict_churn", {"churn_prediction": "Yes", "churn_probability": 0.85})]
            * 5
        )
        result = _run_graph(planner, executor)

        self.assertEqual(planner.calls, 5)
        self.assertEqual(len(executor.calls), 5)
        self.assertEqual(result["iteration"], 5)
        self.assertEqual(result["status"], "final")
        self.assertIn("5-iteration", result["final_response"])
        decision_logs = [
            log for log in result["iteration_logs"] if log.get("event") == "llm_decision"
        ]
        self.assertEqual(len(decision_logs), 5)
        for log in decision_logs:
            self.assertIn("selected_action", log)
            self.assertIn("tool_input", log)
            self.assertIn("tool_output", log)
            self.assertIn("reasoning", log)
        self.assertEqual(result["iteration_logs"][-1]["event"], "limit_finalizer")

    def test_final_answer_on_first_iteration_stops_immediately(self):
        planner = FakePlanner([_final("Immediate final answer.")])
        executor = FakeExecutor([])
        result = _run_graph(planner, executor)

        self.assertEqual(result["iteration"], 1)
        self.assertEqual(result["tool_results"], [])
        self.assertEqual(executor.calls, [])


if __name__ == "__main__":
    unittest.main()
