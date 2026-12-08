import unittest


def base_state(**overrides):
    state = {
        "iteration": 0,
        "max_iterations": 5,
        "customer_data": {},
        "tool_results": [],
        "iteration_logs": [],
        "errors": [],
        "selected_action": None,
        "last_decision": None,
        "last_tool_result": None,
        "pending_question": None,
        "final_response": None,
        "status": "running",
    }
    state.update(overrides)
    return state


class NodeLogicTests(unittest.TestCase):
    def test_call_tool_increments_iteration_and_records_decision(self):
        from src.agent.decision import AgentDecision
        from src.agent.nodes import apply_llm_decision
        from src.tools.ml_tool import load_metadata

        customer = load_metadata()["example_input"]
        update = apply_llm_decision(
            base_state(customer_data=customer),
            AgentDecision(
                action="call_tool",
                reasoning="The user asked for churn risk.",
                tool_name="predict_churn",
                tool_args={"customer_data": {"MonthlyCharges": 999.0}},
            ),
        )

        self.assertEqual(update["iteration"], 1)
        self.assertEqual(update["selected_action"], "call_tool")
        self.assertEqual(update["status"], "running")
        self.assertEqual(
            update["last_decision"]["tool_args"]["customer_data"],
            customer,
        )
        self.assertEqual(len(update["iteration_logs"]), 1)
        log = update["iteration_logs"][0]
        self.assertEqual(log["iteration"], 1)
        self.assertEqual(log["selected_action"], "call_tool")
        self.assertEqual(log["tool_name"], "predict_churn")
        self.assertEqual(log["reasoning"], "The user asked for churn risk.")

    def test_ask_user_sets_awaiting_user_without_running_a_tool(self):
        from src.agent.decision import AgentDecision
        from src.agent.nodes import apply_llm_decision

        update = apply_llm_decision(
            base_state(),
            AgentDecision(
                action="ask_user",
                reasoning="Tenure and monthly charge are missing.",
                question="What are the customer's tenure and monthly charge?",
            ),
        )

        self.assertEqual(update["iteration"], 1)
        self.assertEqual(update["selected_action"], "ask_user")
        self.assertEqual(update["status"], "awaiting_user")
        self.assertIn("tenure", update["pending_question"])
        self.assertIsNone(update["final_response"])
        self.assertEqual(update["iteration_logs"][0]["selected_action"], "ask_user")

    def test_final_answer_ends_the_turn(self):
        from src.agent.decision import AgentDecision
        from src.agent.nodes import apply_llm_decision

        update = apply_llm_decision(
            base_state(),
            AgentDecision(
                action="final_answer",
                reasoning="The prediction is available.",
                answer="The customer is predicted to churn with probability 0.85.",
            ),
        )

        self.assertEqual(update["iteration"], 1)
        self.assertEqual(update["selected_action"], "final_answer")
        self.assertEqual(update["status"], "final")
        self.assertIn("0.85", update["final_response"])

    def test_tool_result_updates_the_same_iteration_log(self):
        from src.agent.decision import AgentDecision
        from src.agent.nodes import apply_llm_decision, apply_tool_result
        from src.tools.ml_tool import load_metadata

        decision_update = apply_llm_decision(
            base_state(customer_data=load_metadata()["example_input"]),
            AgentDecision(
                action="call_tool",
                reasoning="Predict churn.",
                tool_name="predict_churn",
                tool_args={"customer_data": {"tenure": 2}},
            ),
        )
        state = base_state(**decision_update)
        result = {
            "ok": True,
            "tool": "predict_churn",
            "data": {"churn_prediction": "Yes", "churn_probability": 0.85},
            "error": None,
        }
        update = apply_tool_result(state, result)

        self.assertEqual(update["iteration"], 1)
        self.assertEqual(len(update["tool_results"]), 1)
        log = update["iteration_logs"][0]
        self.assertEqual(log["tool_output"]["churn_probability"], 0.85)
        self.assertIsNone(log["error"])

    def test_tool_error_is_recorded_and_not_replaced(self):
        from src.agent.decision import AgentDecision
        from src.agent.nodes import apply_llm_decision, apply_tool_result

        decision_update = apply_llm_decision(
            base_state(),
            AgentDecision(
                action="call_tool",
                reasoning="Check offers.",
                tool_name="query_retention_graph",
                tool_args={"customer_id": "CUST-1002"},
            ),
        )
        state = base_state(**decision_update)
        result = {
            "ok": False,
            "tool": "query_retention_graph",
            "data": None,
            "error": {"code": "neo4j_unavailable", "message": "Connection refused"},
        }
        update = apply_tool_result(state, result)

        self.assertEqual(len(update["errors"]), 1)
        self.assertEqual(update["errors"][0]["error"]["code"], "neo4j_unavailable")
        log = update["iteration_logs"][0]
        self.assertIsNone(log["tool_output"])
        self.assertEqual(log["error"]["code"], "neo4j_unavailable")

    def test_llm_error_ends_with_honest_error(self):
        from src.agent.nodes import apply_llm_decision

        update = apply_llm_decision(base_state(), error=RuntimeError("Ollama is not running"))

        self.assertEqual(update["iteration"], 1)
        self.assertEqual(update["status"], "error")
        self.assertIn("could not obtain a valid decision", update["final_response"])
        self.assertEqual(update["errors"][0]["error"]["exception_type"], "RuntimeError")
        self.assertEqual(update["iteration_logs"][0]["selected_action"], "error")

    def test_llm_error_uses_existing_result_instead_of_failing(self):
        from src.agent.nodes import apply_llm_failure

        state = base_state(
            iteration=1,
            tool_results=[
                {
                    "ok": True,
                    "tool": "predict_churn",
                    "data": {"churn_prediction": "Yes", "churn_probability": 0.85},
                    "error": None,
                }
            ],
            iteration_logs=[
                {
                    "iteration": 1,
                    "event": "llm_decision",
                    "selected_action": "call_tool",
                    "tool_name": "predict_churn",
                    "tool_input": {"customer_data": {"tenure": 2}},
                    "tool_output": {"churn_prediction": "Yes", "churn_probability": 0.85},
                    "tool_ok": True,
                    "error": None,
                }
            ],
        )
        update = apply_llm_failure(state, ValueError("missing tool_name"))

        self.assertEqual(update["iteration"], 2)
        self.assertEqual(update["status"], "final")
        self.assertEqual(update["selected_action"], "fallback_final")
        self.assertIn("0.85", update["final_response"])
        self.assertEqual(
            update["errors"][-1]["error"]["code"],
            "llm_decision_invalid_recovered",
        )

    def test_duplicate_call_uses_cached_success_without_running_tool(self):
        from src.agent.decision import AgentDecision
        from src.agent.nodes import apply_llm_decision
        from src.tools.ml_tool import load_metadata

        customer = load_metadata()["example_input"]
        state = base_state(
            iteration=1,
            customer_data=customer,
            tool_results=[
                {
                    "ok": True,
                    "tool": "predict_churn",
                    "data": {"churn_prediction": "Yes", "churn_probability": 0.85},
                    "error": None,
                }
            ],
            iteration_logs=[
                {
                    "iteration": 1,
                    "event": "llm_decision",
                    "selected_action": "call_tool",
                    "tool_name": "predict_churn",
                    "tool_input": {"customer_data": customer},
                    "tool_output": {"churn_prediction": "Yes", "churn_probability": 0.85},
                    "tool_ok": True,
                    "error": None,
                }
            ],
        )
        update = apply_llm_decision(
            state,
            AgentDecision(
                action="call_tool",
                reasoning="Repeat the same prediction.",
                tool_name="predict_churn",
                tool_args={"customer_data": {"tenure": 2}},
            ),
        )

        self.assertEqual(update["iteration"], 2)
        self.assertEqual(update["status"], "final")
        self.assertEqual(update["selected_action"], "duplicate_tool_call")
        self.assertIn("0.85", update["final_response"])
        self.assertEqual(len(update["tool_results"]), 1)

    def test_limit_finalizer_uses_actual_tool_results(self):
        from src.agent.nodes import apply_limit_finalizer

        state = base_state(
            iteration=5,
            tool_results=[
                {
                    "ok": True,
                    "tool": "predict_churn",
                    "data": {"churn_prediction": "Yes", "churn_probability": 0.85},
                    "error": None,
                }
            ],
        )
        update = apply_limit_finalizer(state)

        self.assertEqual(update["status"], "final")
        self.assertEqual(update["selected_action"], "limit_finalizer")
        self.assertIn("5-iteration", update["final_response"])
        self.assertIn("### Churn Prediction", update["final_response"])
        self.assertIn("0.85", update["final_response"])
        self.assertEqual(update["iteration_logs"][-1]["event"], "limit_finalizer")

    def test_core_logic_never_exceeds_five_iterations(self):
        from src.agent.decision import AgentDecision
        from src.agent.nodes import apply_llm_decision

        update = apply_llm_decision(
            base_state(iteration=5, max_iterations=99),
            AgentDecision(
                action="final_answer",
                answer="This should not become iteration six.",
            ),
        )

        self.assertEqual(update["iteration"], 5)
        self.assertEqual(update["status"], "final")
        self.assertEqual(update["selected_action"], "limit_finalizer")


if __name__ == "__main__":
    unittest.main()
