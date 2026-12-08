import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CYPHER_PATH = PROJECT_ROOT / "database" / "neo4j_setup.cypher"


class Neo4jToolTests(unittest.TestCase):
    def test_missing_parameters_returns_clear_error(self):
        from src.tools.neo4j_tool import check_offers

        result = check_offers()

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "missing_parameters")
        self.assertIn("customer_id", result["error"]["details"]["required"])

    def test_unavailable_service_returns_honest_error(self):
        from src.tools import neo4j_tool

        config = {"uri": "bolt://127.0.0.1:1", "user": "test", "password": "test", "database": "neo4j"}
        with (
            patch.object(neo4j_tool, "_configuration", return_value=config),
            patch.object(neo4j_tool, "_import_neo4j") as database,
        ):
            database.return_value.driver.side_effect = OSError("private provider detail")
            result = neo4j_tool.check_offers(customer_id="CUST-1002")

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "neo4j_unavailable")
        self.assertNotIn("private provider detail", str(result))

    def test_cypher_file_declares_required_entities_and_relationships(self):
        text = CYPHER_PATH.read_text(encoding="utf-8")

        for token in [
            "Customer",
            "Segment",
            "Plan",
            "Offer",
            "EligibilityRule",
            "BELONGS_TO",
            "SUBSCRIBES_TO",
            "AVAILABLE_FOR",
            "REQUIRES_PLAN",
            "REQUIRES_RULE",
            "CUST-1002",
        ]:
            self.assertIn(token, text)

    def test_rule_with_met_conditions_is_eligible(self):
        from src.tools.neo4j_tool import evaluate_rule

        result = evaluate_rule(
            {
                "min_tenure_months": 3,
                "allowed_contracts": ["Month-to-month"],
                "max_monthly_charges": 90.0,
                "requires_plan_id": "PLAN-FIBER-M",
            },
            {
                "tenure": 4,
                "contract": "Month-to-month",
                "monthly_charges": 80.0,
                "plan_id": "PLAN-FIBER-M",
            },
        )

        self.assertEqual(result["eligible"], "yes")
        self.assertTrue(any("minimum of 3 months" in reason for reason in result["reasons"]))
        self.assertTrue(any("PLAN-FIBER-M" in reason for reason in result["reasons"]))

    def test_rule_with_failed_condition_is_not_eligible(self):
        from src.tools.neo4j_tool import evaluate_rule

        result = evaluate_rule(
            {"min_tenure_months": 12},
            {"tenure": 4},
        )

        self.assertEqual(result["eligible"], "no")
        self.assertTrue(result["reasons"])

    def test_rule_with_missing_value_is_unknown(self):
        from src.tools.neo4j_tool import evaluate_rule

        for rule, missing_field in [
            ({"min_tenure_months": 3}, "tenure"),
            ({"allowed_internet_services": ["Fiber optic"]}, "internet service"),
        ]:
            with self.subTest(missing_field=missing_field):
                result = evaluate_rule(rule, {})
                self.assertEqual(result["eligible"], "unknown")
                self.assertTrue(
                    any(missing_field in reason for reason in result["reasons"])
                )

    def test_rule_with_invalid_numeric_value_is_unknown(self):
        from src.tools.neo4j_tool import evaluate_rule

        result = evaluate_rule(
            {"min_tenure_months": 3},
            {"tenure": "not-a-number"},
        )

        self.assertEqual(result["eligible"], "unknown")
        self.assertTrue(any("invalid tenure" in reason for reason in result["reasons"]))

    def test_invalid_numeric_argument_is_rejected_before_connection(self):
        from src.tools.neo4j_tool import check_offers

        result = check_offers(segment="At Risk", tenure="not-a-number")

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_input")

    def test_offer_is_eligible_when_all_rules_pass(self):
        from src.tools.neo4j_tool import evaluate_offer

        result = evaluate_offer(
            {"offer_id": "OFFER-1", "rules": [{"rule_id": "RULE-1", "min_tenure_months": 3}]},
            {"tenure": 4},
        )

        self.assertEqual(result["eligible"], "yes")

    def test_offer_is_not_eligible_when_a_rule_fails(self):
        from src.tools.neo4j_tool import evaluate_offer

        result = evaluate_offer(
            {"offer_id": "OFFER-1", "rules": [{"rule_id": "RULE-1", "min_tenure_months": 12}]},
            {"tenure": 4},
        )

        self.assertEqual(result["eligible"], "no")

    def test_offer_is_unknown_when_a_rule_value_is_missing(self):
        from src.tools.neo4j_tool import evaluate_offer

        result = evaluate_offer(
            {"offer_id": "OFFER-1", "rules": [{"rule_id": "RULE-1", "min_tenure_months": 3}]},
            {},
        )

        self.assertEqual(result["eligible"], "unknown")

    def test_registry_dispatches_graph_tool(self):
        from src.tools import execute_tool
        from src.tools.common import success

        expected = success("query_retention_graph", {"offers": []})
        with patch("src.tools.neo4j_tool.check_offers", return_value=expected):
            result = execute_tool("query_retention_graph", {"customer_id": "CUST-1002"})

        self.assertEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
