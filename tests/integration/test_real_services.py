import os
import unittest


@unittest.skipUnless(
    os.getenv("RUN_CHROMA_INTEGRATION") == "1",
    "Set RUN_CHROMA_INTEGRATION=1 after building the ChromaDB index.",
)
class RealChromaTests(unittest.TestCase):
    def test_real_semantic_search_returns_passages(self):
        from src.tools.chroma_tool import semantic_search

        result = semantic_search("retention offers for monthly contracts", k=2)

        self.assertTrue(result["ok"], result)
        self.assertGreaterEqual(len(result["data"]["passages"]), 1)


@unittest.skipUnless(
    os.getenv("RUN_NEO4J_INTEGRATION") == "1",
    "Set RUN_NEO4J_INTEGRATION=1 after running scripts/init_neo4j.py.",
)
class RealNeo4jTests(unittest.TestCase):
    def test_real_offer_check_for_ibm_customers(self):
        from src.tools.neo4j_tool import check_offers

        cases = [
            ("3655-SNQYZ", "Two year", "Fiber optic", 69, {"OFFER-LOYALTY"}),
            ("7590-VHVEG", "Month-to-month", "DSL", 1, {"OFFER-WELCOME"}),
            ("8191-XWSZG", "One year", "No", 52, set()),
            (
                "6047-YHPVI", "Month-to-month", "Fiber optic", 5,
                {"OFFER-TECH", "OFFER-UPGRADE", "OFFER-WELCOME"},
            ),
        ]
        offer_ids = {"OFFER-LOYALTY", "OFFER-TECH", "OFFER-UPGRADE", "OFFER-WELCOME"}
        for customer_id, contract, service, tenure, eligible in cases:
            with self.subTest(customer_id=customer_id):
                result = check_offers(customer_id=customer_id)

                self.assertTrue(result["ok"], result)
                customer = result["data"]["customer"]
                self.assertEqual(customer["customer_id"], customer_id)
                self.assertEqual(customer["contract"], contract)
                self.assertEqual(customer["internet_service"], service)
                self.assertEqual(customer["tenure"], tenure)
                self.assertIsNone(customer["segment"])
                self.assertIsNotNone(customer["plan_id"])
                offers = result["data"]["offers"]
                expected = {
                    offer_id: "yes" if offer_id in eligible else "no"
                    for offer_id in offer_ids
                }
                self.assertEqual(
                    {offer["offer_id"]: offer["eligible"] for offer in offers}, expected
                )
                self.assertTrue(all(offer["reasons"] for offer in offers))


@unittest.skipUnless(
    os.getenv("RUN_OLLAMA_INTEGRATION") == "1",
    "Set RUN_OLLAMA_INTEGRATION=1 after starting Ollama and pulling the model.",
)
class RealOllamaTests(unittest.TestCase):
    def test_real_ollama_planner_returns_a_decision(self):
        from src.agent.planner import LLMPlanner, create_llm

        planner = LLMPlanner(create_llm())
        decision = planner.decide(
            [{"role": "human", "content": "Say hello with a final answer."}],
            {"iteration": 0, "max_iterations": 5, "customer_data": {}},
        )

        self.assertIn(decision.action, {"call_tool", "ask_user", "final_answer"})

    def test_real_prediction_finishes_without_repeating_the_same_tool(self):
        from langchain_core.messages import HumanMessage
        from src.agent.graph import build_graph
        from src.agent.planner import LLMPlanner, create_llm
        from src.tools import execute_tool

        customer = {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 1,
            "PhoneService": "No",
            "MultipleLines": "No phone service",
            "InternetService": "DSL",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 29.85,
            "TotalCharges": 29.85,
        }
        graph = build_graph(LLMPlanner(create_llm()), execute_tool)
        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            "Predict whether this customer is likely to leave. "
                            + __import__("json").dumps(customer)
                        ),
                        id="real-human-1",
                    )
                ],
                "customer_data": customer,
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
            },
            config={"recursion_limit": 40},
        )

        self.assertEqual(result["status"], "final", result)
        self.assertLessEqual(result["iteration"], 5)
        prediction_results = [
            item for item in result["tool_results"] if item.get("tool") == "predict_churn"
        ]
        self.assertEqual(len(prediction_results), 1, result)
        self.assertTrue(prediction_results[0]["ok"], prediction_results[0])
        self.assertIn(
            prediction_results[0]["data"]["churn_prediction"], {"Yes", "No"}
        )
        final_text = result["final_response"]
        self.assertTrue(
            any(token in final_text for token in ["0.7222", "0.72", "72.2", "72%"]),
            final_text,
        )


if __name__ == "__main__":
    unittest.main()
