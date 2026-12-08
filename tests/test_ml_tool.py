import json
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


class MLToolTests(unittest.TestCase):
    def setUp(self):
        from src.tools.ml_tool import predict_churn_tool

        self.predict_churn_tool = predict_churn_tool
        self.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    def test_valid_customer_returns_real_prediction(self):
        result = self.predict_churn_tool(self.metadata["example_input"])

        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "predict_churn")
        self.assertIn(result["data"]["churn_prediction"], {"Yes", "No"})
        self.assertGreaterEqual(result["data"]["churn_probability"], 0.0)
        self.assertLessEqual(result["data"]["churn_probability"], 1.0)
        self.assertEqual(result["data"]["model_name"], "Random Forest")
        self.assertEqual(result["data"]["decision_threshold"], 0.5)
        self.assertIsNone(result["error"])

    def test_missing_customer_field_returns_invalid_input(self):
        customer = dict(self.metadata["example_input"])
        del customer["tenure"]

        result = self.predict_churn_tool(customer)

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_input")
        self.assertIn("tenure", result["error"]["details"]["missing_fields"])

    def test_unknown_customer_field_returns_invalid_input(self):
        customer = dict(self.metadata["example_input"])
        customer["Contrat"] = "Two year"

        result = self.predict_churn_tool(customer)

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_input")
        self.assertIn("Contrat", result["error"]["details"]["unknown_fields"])

    def test_non_dictionary_customer_returns_invalid_input(self):
        result = self.predict_churn_tool(["not", "a", "dictionary"])

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_input")

    def test_missing_metadata_returns_model_not_found(self):
        import src.tools.ml_tool as ml_tool

        missing_path = PROJECT_ROOT / "models" / "does_not_exist.json"
        with (
            patch.object(ml_tool, "METADATA_PATH", missing_path),
            patch.object(ml_tool, "_metadata_cache", None),
        ):
            result = self.predict_churn_tool(self.metadata["example_input"])

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "model_not_found")
        self.assertIn("metadata", result["error"]["message"].lower())


if __name__ == "__main__":
    unittest.main()
