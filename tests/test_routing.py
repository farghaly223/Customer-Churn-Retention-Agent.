import unittest


class RoutingTests(unittest.TestCase):
    def test_call_tool_routes_to_tools(self):
        from src.agent.routing import route_after_llm

        self.assertEqual(
            route_after_llm({"status": "running", "selected_action": "call_tool"}),
            "tools",
        )

    def test_ask_user_ends_the_turn(self):
        from src.agent.routing import route_after_llm

        self.assertEqual(
            route_after_llm({"status": "awaiting_user", "selected_action": "ask_user"}),
            "end",
        )

    def test_final_answer_ends_the_turn(self):
        from src.agent.routing import route_after_llm

        self.assertEqual(
            route_after_llm({"status": "final", "selected_action": "final_answer"}),
            "end",
        )

    def test_error_ends_the_turn(self):
        from src.agent.routing import route_after_llm

        self.assertEqual(route_after_llm({"status": "error"}), "end")

    def test_below_limit_returns_to_llm(self):
        from src.agent.routing import route_after_tool

        self.assertEqual(
            route_after_tool({"iteration": 4, "max_iterations": 5}),
            "llm",
        )

    def test_at_limit_routes_to_limit_finalizer(self):
        from src.agent.routing import route_after_tool

        self.assertEqual(
            route_after_tool({"iteration": 5, "max_iterations": 5}),
            "limit_finalizer",
        )

    def test_above_limit_still_routes_to_limit_finalizer(self):
        from src.agent.routing import route_after_tool

        self.assertEqual(
            route_after_tool({"iteration": 6, "max_iterations": 5}),
            "limit_finalizer",
        )

    def test_configured_limit_above_five_is_clamped(self):
        from src.agent.routing import route_after_tool

        self.assertEqual(
            route_after_tool({"iteration": 4, "max_iterations": 99}),
            "llm",
        )
        self.assertEqual(
            route_after_tool({"iteration": 5, "max_iterations": 99}),
            "limit_finalizer",
        )


if __name__ == "__main__":
    unittest.main()
