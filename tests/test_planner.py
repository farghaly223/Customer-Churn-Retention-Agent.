import json
import os
import unittest
from unittest.mock import patch


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, content):
        self.content = content
        self.prompts = []
        self.requests = []

    def invoke(self, request):
        self.requests.append(request)
        if isinstance(request, list):
            prompt = "\n".join(str(getattr(item, "content", item)) for item in request)
        else:
            prompt = str(request)
        self.prompts.append(prompt)
        return FakeResponse(self.content)


class PlannerTests(unittest.TestCase):
    def test_planner_parses_json_response(self):
        from src.agent.planner import LLMPlanner

        llm = FakeLLM(
            json.dumps(
                {
                    "action": "final_answer",
                    "reasoning": "Done.",
                    "answer": "The demo answer.",
                }
            )
        )
        planner = LLMPlanner(llm, system_prompt="System rules.")
        decision = planner.decide(
            [{"role": "human", "content": "Hello"}],
            {"iteration": 0, "max_iterations": 5, "customer_data": {}},
        )

        self.assertEqual(decision.action, "final_answer")
        self.assertIn("Current iteration: 1 of 5", llm.prompts[0])

    def test_planner_warns_on_last_iteration(self):
        from src.agent.planner import LLMPlanner

        llm = FakeLLM(
            json.dumps({"action": "final_answer", "answer": "Last answer."})
        )
        planner = LLMPlanner(llm, system_prompt="System rules.")
        planner.decide([], {"iteration": 4, "max_iterations": 5})

        self.assertIn("last allowed iteration", llm.prompts[0])

    def test_planner_uses_system_human_roles_and_completed_tool_results(self):
        from src.agent.planner import LLMPlanner

        llm = FakeLLM(
            json.dumps({"action": "final_answer", "answer": "Use the stored result."})
        )
        planner = LLMPlanner(llm, system_prompt="System rules.")
        planner.decide(
            [
                {"role": "human", "content": "Predict churn."},
                {"role": "tool", "content": '{"ok": true, "churn_probability": 0.85}'},
            ],
            {
                "iteration": 1,
                "max_iterations": 5,
                "customer_data": {"tenure": 2},
                "last_tool_result": {"ok": True, "tool": "predict_churn", "data": {"churn_probability": 0.85}},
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
                        "tool_name": "predict_churn",
                        "tool_input": {"customer_data": {"tenure": 2}},
                        "tool_output": {"churn_prediction": "Yes", "churn_probability": 0.85},
                        "tool_ok": True,
                        "error": None,
                    }
                ],
            },
        )

        request = llm.requests[0]
        self.assertIsInstance(request, list)
        self.assertEqual([getattr(item, "type", None) for item in request], ["system", "human"])
        self.assertIn("System rules.", llm.prompts[0])
        self.assertIn("Completed tool calls", llm.prompts[0])
        self.assertIn("predict_churn", llm.prompts[0])
        self.assertEqual(llm.prompts[0].count("0.85"), 1)
        self.assertIn("do not call the same tool", llm.prompts[0].lower())

    def test_planner_rejects_malformed_llm_output(self):
        from src.agent.planner import LLMPlanner

        planner = LLMPlanner(FakeLLM("this is not JSON"), system_prompt="System rules.")
        with self.assertRaises(ValueError):
            planner.decide([], {"iteration": 0, "max_iterations": 5})

    def test_unknown_llm_provider_raises_configuration_error(self):
        from src.agent.planner import LLMConfigurationError, create_llm

        with patch.dict(os.environ, {"LLM_PROVIDER": "not-a-provider"}):
            with self.assertRaises(LLMConfigurationError):
                create_llm()


if __name__ == "__main__":
    unittest.main()
