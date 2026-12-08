import json
import unittest


def call_tool_decision(**overrides):
    decision = {
        "action": "call_tool",
        "reasoning": "The user asked for a churn prediction.",
        "tool_name": "predict_churn",
        "tool_args": {"customer_data": {"tenure": 2}},
        "customer_data": {"tenure": 2},
    }
    decision.update(overrides)
    return decision


class DecisionParsingTests(unittest.TestCase):
    def test_valid_call_tool_decision_is_parsed(self):
        from src.agent.decision import parse_decision

        decision = parse_decision(json.dumps(call_tool_decision()))

        self.assertEqual(decision.action, "call_tool")
        self.assertEqual(decision.tool_name, "predict_churn")
        self.assertEqual(decision.tool_args, {"customer_data": {"tenure": 2}})
        self.assertEqual(decision.customer_data, {"tenure": 2})

    def test_fenced_json_is_accepted(self):
        from src.agent.decision import parse_decision

        text = "```json\n" + json.dumps(call_tool_decision()) + "\n```"
        decision = parse_decision(text)

        self.assertEqual(decision.action, "call_tool")

    def test_ask_user_decision_is_parsed(self):
        from src.agent.decision import parse_decision

        decision = parse_decision(
            json.dumps(
                {
                    "action": "ask_user",
                    "reasoning": "The customer tenure is missing.",
                    "question": "What is the customer's tenure in months?",
                }
            )
        )

        self.assertEqual(decision.action, "ask_user")
        self.assertIn("tenure", decision.question)

    def test_final_answer_decision_is_parsed(self):
        from src.agent.decision import parse_decision

        decision = parse_decision(
            json.dumps(
                {
                    "action": "final_answer",
                    "reasoning": "The prediction is available.",
                    "answer": "The customer is predicted to churn with probability 0.85.",
                }
            )
        )

        self.assertEqual(decision.action, "final_answer")
        self.assertIn("0.85", decision.answer)

    def test_malformed_json_is_rejected(self):
        from src.agent.decision import parse_decision

        with self.assertRaises(ValueError):
            parse_decision("not json at all")

    def test_return_answer_alias_accepts_fenced_json_with_trailing_comma(self):
        from src.agent.decision import parse_decision

        decision = parse_decision(
            '```json\n{"action":" Return-Answer ","answer":"## Result\\n\\n- Keep ,} as text",}\n```'
        )
        self.assertEqual(decision.action, "final_answer")
        self.assertEqual(decision.answer, "## Result\n\n- Keep ,} as text")

    def test_final_answer_requires_text_instead_of_another_decision(self):
        from src.agent.decision import parse_decision

        for answer in (None, "  ", '{"action":"final_answer","answer":"inner"}'):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                parse_decision(json.dumps({"action": "return_answer", "answer": answer}))

    def test_unexpected_tool_argument_is_rejected(self):
        from src.agent.decision import parse_decision

        with self.assertRaises(ValueError):
            parse_decision(json.dumps({
                "action": "call_tool", "tool_name": "query_retention_graph",
                "tool_args": {"customer_id": "example", "eligible": "yes"},
            }))

    def test_unknown_action_is_rejected(self):
        from src.agent.decision import parse_decision

        with self.assertRaises(ValueError):
            parse_decision(json.dumps({"action": "launch_rocket"}))

    def test_tool_decision_without_tool_name_is_rejected(self):
        from src.agent.decision import parse_decision

        payload = call_tool_decision()
        del payload["tool_name"]
        with self.assertRaises(ValueError):
            parse_decision(json.dumps(payload))

    def test_common_qwen_tool_field_aliases_are_normalized(self):
        from src.agent.decision import parse_decision

        decision = parse_decision(
            json.dumps(
                {
                    "action": "call_tool",
                    "tool": "predict_churn",
                    "arguments": {"customer_data": {"tenure": 2}},
                }
            )
        )

        self.assertEqual(decision.action, "call_tool")
        self.assertEqual(decision.tool_name, "predict_churn")
        self.assertEqual(decision.tool_args, {"customer_data": {"tenure": 2}})

    def test_tool_decision_with_non_dictionary_args_is_rejected(self):
        from src.agent.decision import parse_decision

        with self.assertRaises(ValueError):
            parse_decision(json.dumps(call_tool_decision(tool_args=["not", "a", "dict"])))

    def test_unknown_tool_name_is_rejected(self):
        from src.agent.decision import parse_decision

        with self.assertRaises(ValueError):
            parse_decision(json.dumps(call_tool_decision(tool_name="invented_tool")))

    def test_prompt_contains_tools_schema_and_grounding_rules(self):
        from src.agent.prompts import build_system_prompt

        prompt = build_system_prompt()

        for token in [
            "predict_churn",
            "search_retention_documents",
            "query_retention_graph",
            "tenure",
            "ask_user",
            "Never invent",
            "call_tool",
            "final_answer",
        ]:
            self.assertIn(token, prompt)


class LimitSummaryTests(unittest.TestCase):
    def test_limit_summary_reports_actual_results_and_unresolved_items(self):
        from src.agent.summary import build_limit_response

        response = build_limit_response(
            {
                "iteration": 5,
                "max_iterations": 5,
                "tool_results": [
                    {
                        "ok": True,
                        "tool": "predict_churn",
                        "data": {"churn_prediction": "Yes", "churn_probability": 0.85},
                        "error": None,
                    },
                    {
                        "ok": False,
                        "tool": "query_retention_graph",
                        "data": None,
                        "error": {"code": "neo4j_unavailable", "message": "Down"},
                    },
                ],
            }
        )

        self.assertIn("5-iteration", response)
        self.assertIn("### Churn Prediction", response)
        self.assertIn("0.85", response)
        self.assertIn("### Retention Offers Eligibility", response)
        self.assertIn("neo4j_unavailable", response)
        self.assertIn("Unresolved", response)

    def test_limit_summary_handles_no_tool_results(self):
        from src.agent.summary import build_limit_response

        response = build_limit_response(
            {"iteration": 5, "max_iterations": 5, "tool_results": []}
        )

        self.assertIn("No tool results", response)
        self.assertIn("Unresolved", response)


if __name__ == "__main__":
    unittest.main()
