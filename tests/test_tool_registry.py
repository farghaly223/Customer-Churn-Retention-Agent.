import unittest


class ToolRegistryTests(unittest.TestCase):
    def setUp(self):
        from src.tools import TOOL_SPECS, execute_tool

        self.tool_specs = TOOL_SPECS
        self.execute_tool = execute_tool

    def test_registry_exposes_exactly_three_business_tools(self):
        names = sorted(spec["name"] for spec in self.tool_specs)

        self.assertEqual(
            names,
            ["predict_churn", "query_retention_graph", "search_retention_documents"],
        )

    def test_unknown_tool_returns_unknown_tool_error(self):
        result = self.execute_tool("does_not_exist", {})

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "unknown_tool")

    def test_non_dictionary_arguments_return_invalid_tool_arguments(self):
        result = self.execute_tool("predict_churn", ["not", "a", "dict"])

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_tool_arguments")

    def test_known_tool_receives_arguments(self):
        result = self.execute_tool("predict_churn", {})

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_input")
        self.assertIn("missing_fields", result["error"]["details"])


if __name__ == "__main__":
    unittest.main()
