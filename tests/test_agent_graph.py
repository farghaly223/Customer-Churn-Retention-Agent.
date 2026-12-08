import importlib.util
import json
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
            tool_name="search_retention_documents",
            tool_args={"query": f"retention topic {self.calls}"},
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


def _example_features():
    from src.tools.ml_tool import load_metadata

    return load_metadata()["example_input"]


def _run_graph(planner, executor, customer_data=None, request="Test request"):
    from langchain_core.messages import HumanMessage
    from src.agent.graph import build_graph

    graph = build_graph(planner, executor)
    initial_state = {
        "messages": [HumanMessage(content=request, id="human-1")],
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
        result = _run_graph(planner, executor, customer_data=_example_features())

        self.assertEqual(result["iteration"], 2)
        self.assertEqual(result["status"], "final")
        self.assertEqual(len(result["tool_results"]), 1)
        self.assertEqual([name for name, _ in executor.calls], ["predict_churn"])
        self.assertEqual(executor.calls[0][1]["customer_data"], _example_features())
        self.assertIn("### Churn Prediction", result["final_response"])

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
        result = _run_graph(planner, executor, customer_data=_example_features())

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
        _run_graph(planner, executor, customer_data=_example_features())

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
        result = _run_graph(planner, executor, customer_data=_example_features())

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
        result = _run_graph(planner, executor, customer_data=_example_features())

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
        self.assertIn("could not obtain a valid decision", result["final_response"])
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
            [success("search_retention_documents", {"passages": [{"text": "Demo policy"}]})]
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

    def test_neo4j_markdown_preserves_every_offer_and_ignores_planner_eligibility(self):
        from src.tools.common import success

        offers = [
            {"name": "Loyalty discount", "eligible": "no", "reasons": ["Tenure is below twelve months."]},
            {"name": "Free technical support", "eligible": "yes", "reasons": ["Fiber rule passed."]},
            {"name": "Contract upgrade credit", "eligible": "yes", "reasons": ["Monthly contract rule passed."]},
            {"name": "New customer welcome", "eligible": "yes", "reasons": ["Welcome rule passed."]},
        ]
        customer = {"customer_id": "6047-YHPVI", "plan": "Fiber Monthly", "tenure": 5}
        planner = FakePlanner([
            _call_tool("query_retention_graph", {"customer_id": customer["customer_id"]}),
            _final("The customer qualifies for the loyalty discount. No other offer applies."),
        ])
        executor = FakeExecutor([success("query_retention_graph", {"customer": customer, "offers": offers})])
        result = _run_graph(planner, executor, request=(
            "Find customer 6047-YHPVI and show me all the retention offers this customer is "
            "eligible for. Also explain why the customer is eligible or ineligible for each offer."
        ))

        answer = result["final_response"]
        self.assertIn("### Customer Information", answer)
        self.assertIn("### Retention Offers Eligibility", answer)
        self.assertIn("### Summary", answer)
        for count, label in [(4, "Total offers"), (3, "Eligible offers"),
                             (1, "Ineligible offers"), (0, "Unknown offers")]:
            self.assertIn(f"- **{label}** {count}", answer)
        for offer, section in zip(offers, answer.split("**Status** ")[1:], strict=True):
            self.assertIn(f"`{offer['eligible']}`", section.splitlines()[0])
            self.assertIn(offer["name"], answer)
            self.assertIn(offer["reasons"][0], section)
        self.assertNotIn("No other offer applies", answer)

    def test_bad_model_response_recovers_unknown_offer_and_preserves_tool_failure(self):
        from src.agent.planner import LLMPlanner
        from src.tools.common import failure, success

        for invalid in ('{"action":', '{"action":"return_answer","answer":" "}'):
            with self.subTest(invalid=invalid):
                class ScriptedLLM:
                    def __init__(self, outputs):
                        self.outputs = iter(outputs)
                        self.calls = 0

                    def invoke(self, messages):
                        self.calls += 1
                        return next(self.outputs)

                llm = ScriptedLLM([
                    json.dumps(_call_tool("search_retention_documents", {"query": "policies"}).to_dict()),
                    json.dumps(_call_tool("query_retention_graph", {"customer_id": "example"}).to_dict()),
                    invalid,
                ])
                executor = FakeExecutor([
                    failure("search_retention_documents", "index_not_built", "Missing index"),
                    success("query_retention_graph", {"offers": [
                        {"name": "Second offer", "eligible": "unknown", "reasons": ["missing tenure"]},
                    ]}),
                ])
                result = _run_graph(LLMPlanner(llm), executor)
                self.assertEqual(llm.calls, 3)
                self.assertEqual(result["selected_action"], "fallback_final")
                self.assertIn("**Unknown offers** 1", result["final_response"])
                self.assertIn("Second offer", result["final_response"])
                self.assertIn("missing tenure", result["final_response"])
                self.assertIn("index_not_built", result["final_response"])
                self.assertEqual(result["errors"][-1]["error"]["code"], "llm_decision_invalid_recovered")

    def test_id_only_combined_request_ignores_model_supplied_features(self):
        from src.tools.common import success
        from src.tools.ml_tool import load_metadata

        attempted_prediction = _call_tool("predict_churn", {"customer_data": load_metadata()["example_input"]})
        planner = FakePlanner([
            _call_tool("query_retention_graph", {"customer_id": "6047-YHPVI"}),
            _call_tool("search_retention_documents", {"query": "selecting retention offers"}),
            attempted_prediction,
        ])
        executor = FakeExecutor([
            success("query_retention_graph", {"offers": []}),
            success("search_retention_documents", {"passages": [{"text": "Confirm the customer's concern."}]}),
        ])
        result = _run_graph(planner, executor, request=(
            "Analyze customer 6047-YHPVI. Predict the customer's churn risk using ML, retrieve eligible "
            "retention offers from Neo4j, search relevant policies using ChromaDB, and recommend the "
            "most appropriate offer. Explain the reasoning and show all tool results clearly."
        ))

        self.assertEqual([name for name, _ in executor.calls], [
            "query_retention_graph", "search_retention_documents",
        ])
        self.assertEqual(result["status"], "awaiting_user")
        answer = result["pending_question"]
        self.assertIn("### Retention Policy Findings", answer)
        self.assertIn("### Retention Offers Eligibility", answer)
        self.assertIn("### Recommendation", answer)
        self.assertIn("### Churn Prediction", answer)
        self.assertIn("MonthlyCharges", answer)

    def test_failed_duplicate_is_not_retried_automatically(self):
        from src.tools.common import failure

        attempt = _call_tool("query_retention_graph", {"customer_id": "example"})
        planner = FakePlanner([attempt, attempt])
        executor = FakeExecutor([failure("query_retention_graph", "neo4j_unavailable", "Connection refused")])
        result = _run_graph(planner, executor)

        self.assertEqual(len(executor.calls), 1)
        self.assertIn("neo4j_unavailable", result["final_response"])
        self.assertEqual(result["iteration"], 2)

    def test_eligibility_claim_without_graph_result_is_withheld(self):
        fabricated = "Customer example is eligible for every offer."
        result = _run_graph(FakePlanner([_final(fabricated)]), FakeExecutor([]),
                            request="Check customer example eligibility in Neo4j.")

        self.assertNotIn(fabricated, result["final_response"])
        self.assertIn("could not be verified", result["final_response"])

    def test_combined_request_completes_explicit_lookups_before_clarifying(self):
        from src.agent.decision import AgentDecision, DecisionParseError
        from src.tools.common import success

        request = (
            "Analyze customer 6047-YHPVI. Predict churn using ML, check Neo4j retention offers, "
            "search ChromaDB policies, and recommend an offer."
        )
        clarification = AgentDecision(action="ask_user", question="Please provide all customer details.")
        planner = FakePlanner([clarification, DecisionParseError("Invalid decision JSON."), clarification])
        executor = FakeExecutor([
            success("query_retention_graph", {"customer": {"customer_id": "6047-YHPVI"}, "offers": []}),
            success("search_retention_documents", {"passages": [{"text": "Verify eligibility."}]}),
        ])
        result = _run_graph(planner, executor, request=request)

        self.assertEqual(executor.calls, [
            ("query_retention_graph", {"customer_id": "6047-YHPVI"}),
            ("search_retention_documents", {"query": request}),
        ])
        self.assertEqual(result["status"], "awaiting_user")
        self.assertIn("MonthlyCharges", result["pending_question"])
        self.assertIn("Verify eligibility.", result["pending_question"])
        self.assertIn("decision_error", result["iteration_logs"][1])

    def test_policy_only_request_is_searchable_without_a_customer_record(self):
        from src.agent.decision import AgentDecision
        from src.tools.common import success

        request = (
            "What steps and policies should the Retention Agent follow before presenting a retention "
            "offer to a customer? How should it select the most appropriate offer?"
        )
        question = AgentDecision(action="ask_user", question="What is the customer ID?")
        planner = FakePlanner([question, question])
        executor = FakeExecutor([success("search_retention_documents", {"passages": [
            {"text": "Confirm the customer's identity and recommend only eligible offers."},
        ]})])
        result = _run_graph(planner, executor, request=request)

        self.assertEqual(executor.calls, [("search_retention_documents", {"query": request})])
        self.assertEqual(result["status"], "final")
        self.assertIn("### Retention Policy Findings", result["final_response"])
        self.assertIn("Confirm the customer's identity", result["final_response"])

    def test_combined_duplicate_keeps_missing_record_clarification_open(self):
        from src.tools.common import success

        graph_call = _call_tool("query_retention_graph", {"customer_id": "6047-YHPVI"})
        docs_call = _call_tool("search_retention_documents", {"query": "retention policy"})
        planner = FakePlanner([graph_call, docs_call, docs_call])
        executor = FakeExecutor([
            success("query_retention_graph", {"offers": []}),
            success("search_retention_documents", {"passages": [{"text": "Verify eligibility."}]}),
        ])
        result = _run_graph(
            planner, executor,
            request="For customer 6047-YHPVI, predict churn, check Neo4j offers, and search ChromaDB.",
        )

        self.assertEqual(len(executor.calls), 2)
        self.assertEqual(result["status"], "awaiting_user")
        self.assertIn("MonthlyCharges", result["pending_question"])
        self.assertIn("Verify eligibility.", result["pending_question"])

    def test_graph_lookup_uses_the_supplied_customer_id(self):
        from src.tools.common import success

        planner = FakePlanner([
            _call_tool("query_retention_graph", {"customer_id": "incorrect", "segment": "invented"}),
            _final(),
        ])
        executor = FakeExecutor([success("query_retention_graph", {"offers": []})])
        _run_graph(planner, executor, request="Check all offers for customer 6047-YHPVI in Neo4j.")

        self.assertEqual(executor.calls, [("query_retention_graph", {"customer_id": "6047-YHPVI"})])


if __name__ == "__main__":
    unittest.main()
