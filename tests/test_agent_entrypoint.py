import importlib.util
import json
import unittest
from unittest.mock import Mock, patch


HAVE_AGENT_DEPENDENCIES = (
    importlib.util.find_spec("langgraph") is not None
    and importlib.util.find_spec("langchain_core") is not None
)


class FakeCompiledGraph:
    def __init__(self, result_or_exc):
        self.result_or_exc = result_or_exc
        self.seen_states = []
        self.seen_configs = []

    def invoke(self, state, config=None):
        self.seen_states.append(state)
        self.seen_configs.append(config)
        if isinstance(self.result_or_exc, Exception):
            raise self.result_or_exc
        return self.result_or_exc


class AgentEntrypointTests(unittest.TestCase):
    @unittest.skipUnless(HAVE_AGENT_DEPENDENCIES, "LangGraph/LangChain are not installed.")
    def test_web_clarification_resumes_task_with_completed_tool_results(self):
        from agent import run_agent
        from src.agent.decision import AgentDecision
        from src.agent.graph import build_graph
        from src.tools.common import success
        from src.tools.ml_tool import load_metadata

        planner = Mock()
        planner.decide.side_effect = [
            AgentDecision(action="call_tool", tool_name="query_retention_graph",
                          tool_args={"customer_id": "example"}),
            AgentDecision(action="ask_user", question="Please provide the feature record."),
            AgentDecision(action="call_tool", tool_name="predict_churn"),
            AgentDecision(action="final_answer", answer="The results are ready."),
        ]
        executor = Mock(side_effect=[
            success("query_retention_graph", {"customer": {"customer_id": "example"}, "offers": []}),
            success("predict_churn", {"churn_prediction": "Yes", "churn_probability": 0.85}),
        ])
        graph = build_graph(planner, executor)
        first = run_agent("Check this customer's Neo4j eligibility and predict churn.", graph=graph)
        self.assertIn("MonthlyCharges", first["answer"])
        self.assertIn("### Retention Offers Eligibility", first["answer"])

        customer = load_metadata()["example_input"]
        followup = run_agent(json.dumps(customer), graph=graph, continuation=first["continuation"])
        self.assertIn("### Churn Prediction", followup["answer"])
        self.assertIn("0.85", followup["answer"])
        self.assertIn("### Retention Offers Eligibility", followup["answer"])
        self.assertEqual(len(followup["iterations"]), 4)
        self.assertNotIn("continuation", followup)
        self.assertEqual(executor.call_count, 2)
        executor.assert_called_with("predict_churn", {"customer_data": customer})

    def test_empty_message_returns_error_without_invoking_graph(self):
        from agent import run_agent

        with patch("src.agent.graph.build_default_graph") as build_mock:
            result = run_agent("   ")

        build_mock.assert_not_called()
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["iterations"], [])
        self.assertTrue(result["answer"])

    def test_finished_response_maps_tool_and_final_iterations(self):
        from agent import run_agent

        fake_graph = FakeCompiledGraph(
            {
                "status": "final",
                "selected_action": "final_answer",
                "iteration": 2,
                "max_iterations": 5,
                "final_response": "The customer has high churn risk (85%).",
                "tool_results": [
                    {
                        "ok": True,
                        "tool": "predict_churn",
                        "data": {"churn_prediction": "Yes", "churn_probability": 0.85},
                        "error": None,
                    }
                ],
                "iteration_logs": [
                    {
                        "iteration": 1,
                        "event": "llm_decision",
                        "selected_action": "call_tool",
                        "reasoning": "Predict churn risk first.",
                        "tool_name": "predict_churn",
                        "tool_input": {"customer_data": {"tenure": 2}},
                        "tool_output": {"churn_prediction": "Yes", "churn_probability": 0.85},
                        "tool_ok": True,
                        "error": None,
                    },
                    {
                        "iteration": 2,
                        "event": "llm_decision",
                        "selected_action": "final_answer",
                        "reasoning": "Summarize tool output.",
                        "tool_name": None,
                        "tool_input": None,
                        "tool_output": None,
                        "error": None,
                        "final_response": "The customer has high churn risk (85%).",
                    },
                ],
            }
        )

        with patch("src.agent.graph.build_default_graph", return_value=fake_graph):
            result = run_agent('Predict churn for {"tenure": 2, "MonthlyCharges": 70.7}')

        self.assertEqual(result["status"], "finished")
        self.assertEqual(result["answer"], "The customer has high churn risk (85%).")
        self.assertEqual(
            fake_graph.seen_states[0]["customer_data"],
            {"tenure": 2, "MonthlyCharges": 70.7},
        )
        self.assertEqual(len(result["iterations"]), 2)
        self.assertEqual(result["iterations"][0]["action"], "predict_churn")
        self.assertEqual(result["iterations"][0]["tool_input"], {"customer_data": {"tenure": 2}})
        self.assertEqual(
            result["iterations"][0]["tool_output"],
            {"churn_prediction": "Yes", "churn_probability": 0.85},
        )
        self.assertEqual(result["iterations"][1]["action"], "final_answer")

    def test_pending_question_returns_finished_with_question(self):
        from agent import run_agent

        fake_graph = FakeCompiledGraph(
            {
                "status": "awaiting_user",
                "selected_action": "ask_user",
                "iteration": 1,
                "max_iterations": 5,
                "final_response": None,
                "pending_question": "What is the customer's contract type?",
                "tool_results": [],
                "iteration_logs": [
                    {
                        "iteration": 1,
                        "event": "llm_decision",
                        "selected_action": "ask_user",
                        "reasoning": "Contract is missing.",
                        "tool_name": None,
                        "tool_input": None,
                        "tool_output": None,
                        "error": None,
                    }
                ],
            }
        )

        result = run_agent("Predict churn", graph=fake_graph)

        self.assertEqual(result["status"], "finished")
        self.assertEqual(result["answer"], "What is the customer's contract type?")
        self.assertEqual(result["iterations"][0]["action"], "ask_user")

    def test_limit_finalizer_maps_to_max_iterations_status(self):
        from agent import run_agent

        fake_graph = FakeCompiledGraph(
            {
                "status": "final",
                "selected_action": "limit_finalizer",
                "iteration": 5,
                "max_iterations": 5,
                "final_response": "I reached the 5-iteration limit before completing the task.",
                "tool_results": [
                    {
                        "ok": False,
                        "tool": "query_retention_graph",
                        "data": None,
                        "error": {"code": "neo4j_unavailable", "message": "Connection refused"},
                    }
                ],
                "iteration_logs": [
                    {
                        "iteration": 5,
                        "event": "llm_decision",
                        "selected_action": "call_tool",
                        "reasoning": "Check graph offers.",
                        "tool_name": "query_retention_graph",
                        "tool_input": {"customer_id": "CUST-1002"},
                        "tool_output": None,
                        "tool_ok": False,
                        "error": {"code": "neo4j_unavailable", "message": "Connection refused"},
                    },
                    {
                        "iteration": 5,
                        "event": "limit_finalizer",
                        "selected_action": "limit_finalizer",
                        "reasoning": "The maximum iteration limit was reached.",
                        "tool_name": None,
                        "tool_input": None,
                        "tool_output": None,
                        "error": None,
                    },
                ],
            }
        )

        result = run_agent("Check CUST-1002", graph=fake_graph)

        self.assertEqual(result["status"], "max_iterations")
        self.assertIn("5-iteration", result["answer"])
        self.assertEqual(result["iterations"][0]["action"], "query_retention_graph")
        self.assertEqual(
            result["iterations"][0]["tool_output"],
            {"error": {"code": "neo4j_unavailable", "message": "Connection refused"}},
        )
        self.assertEqual(result["iterations"][1]["action"], "limit_finalizer")

    def test_ai_message_fallback_used_when_final_and_pending_missing(self):
        from agent import run_agent

        fake_graph = FakeCompiledGraph(
            {
                "status": "final",
                "selected_action": "final_answer",
                "messages": [{"role": "assistant", "content": "Fallback from AI message."}],
                "iteration_logs": [],
                "tool_results": [],
            }
        )

        result = run_agent("Hello", graph=fake_graph)

        self.assertEqual(result["status"], "finished")
        self.assertEqual(result["answer"], "Fallback from AI message.")

    def test_graph_error_status_and_exceptions_return_safe_error_dict(self):
        from agent import run_agent

        error_graph = FakeCompiledGraph(
            {
                "status": "error",
                "selected_action": "error",
                "final_response": "Model output was invalid JSON.",
                "iteration_logs": [
                    {
                        "iteration": 1,
                        "event": "llm_decision",
                        "selected_action": "error",
                        "reasoning": "",
                        "tool_name": None,
                        "tool_input": None,
                        "tool_output": None,
                        "error": {"code": "llm_error", "message": "Invalid JSON"},
                    }
                ],
                "tool_results": [],
            }
        )
        error_result = run_agent("Test", graph=error_graph)
        self.assertEqual(error_result["status"], "error")
        self.assertEqual(error_result["answer"], "Model output was invalid JSON.")
        self.assertEqual(error_result["iterations"][0]["action"], "error")

        with patch("src.agent.graph.build_default_graph", side_effect=RuntimeError("Ollama offline")):
            exc_result = run_agent("Test")
        self.assertEqual(exc_result["status"], "error")
        self.assertIn("Could not run the retention agent", exc_result["answer"])
        self.assertEqual(exc_result["iterations"], [])

    @unittest.skipUnless(
        HAVE_AGENT_DEPENDENCIES,
        "LangGraph/LangChain are not installed; skipping real compiled graph test.",
    )
    def test_run_agent_with_real_compiled_graph_and_fakes(self):
        from agent import run_agent
        from src.agent.decision import AgentDecision
        from src.agent.graph import build_graph
        from src.tools.common import success

        class FakePlanner:
            def __init__(self):
                self.step = 0

            def decide(self, messages, state):
                self.step += 1
                if self.step == 1:
                    return AgentDecision(
                        action="call_tool",
                        reasoning="Search retention docs.",
                        tool_name="search_retention_documents",
                        tool_args={"query": "monthly contract offers", "k": 2},
                    )
                return AgentDecision(
                    action="final_answer",
                    reasoning="Found demo offer.",
                    answer="Demo offer: 15% loyalty discount.",
                )

        def fake_executor(name, arguments):
            return success(name, {"passages": [{"text": "15% loyalty discount"}]})

        compiled = build_graph(FakePlanner(), fake_executor)
        result = run_agent("What offers exist for monthly contracts?", graph=compiled)

        self.assertEqual(result["status"], "finished")
        self.assertIn("### Retention Policy Findings", result["answer"])
        self.assertIn("15% loyalty discount", result["answer"])
        self.assertEqual(
            [step["action"] for step in result["iterations"]],
            ["search_retention_documents", "final_answer"],
        )
        self.assertEqual(
            result["iterations"][0]["tool_output"],
            {"passages": [{"text": "15% loyalty discount"}]},
        )


if __name__ == "__main__":
    unittest.main()
