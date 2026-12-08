"""Neo4j queries for IBM Telco customers and demo offer eligibility."""

import os
from math import isfinite
from typing import Any

from src.env import load_env
from src.tools.common import failure, success


TOOL_NAME = "query_retention_graph"


class Neo4jConfigurationError(ValueError):
    """Raised when the Neo4j connection settings are incomplete."""


def _configuration() -> dict[str, str]:
    load_env()
    uri = os.getenv("NEO4J_URI", "").strip()
    user = os.getenv("NEO4J_USER", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    database = os.getenv("NEO4J_DATABASE", "neo4j").strip() or "neo4j"
    missing = [
        name
        for name, value in [
            ("NEO4J_URI", uri),
            ("NEO4J_USER", user),
            ("NEO4J_PASSWORD", password),
        ]
        if not value
    ]
    if missing:
        raise Neo4jConfigurationError(
            "Neo4j is not configured. Set these variables in .env: "
            + ", ".join(missing)
        )
    return {
        "uri": uri,
        "user": user,
        "password": password,
        "database": database,
    }


def _import_neo4j():
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise ImportError(
            "The Neo4j Python driver is not installed. Install it with: "
            "pip install 'neo4j>=5.20,<7'"
        ) from exc
    return GraphDatabase


def _customer_number(customer: dict[str, Any], field: str) -> tuple[float | None, str | None]:
    """Return a numeric customer value plus a clear missing/invalid marker."""
    value = customer.get(field)
    if value is None:
        return None, "missing"
    if isinstance(value, bool):
        return None, "invalid"
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None, "invalid"
    if not isfinite(number) or number < 0:
        return None, "invalid"
    return number, None


def evaluate_rule(rule: dict[str, Any], customer: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one eligibility rule without guessing missing customer values."""
    reasons: list[str] = []
    met: list[str] = []
    unknown = False
    failed = False

    tenure, tenure_problem = _customer_number(customer, "tenure")
    min_tenure = rule.get("min_tenure_months")
    max_tenure = rule.get("max_tenure_months")
    if min_tenure is not None or max_tenure is not None:
        if tenure_problem is not None:
            unknown = True
            reasons.append(f"{tenure_problem} tenure; cannot check tenure rules")
        elif min_tenure is not None and tenure < float(min_tenure):
            failed = True
            reasons.append(f"tenure {tenure} is below the required {min_tenure} months")
        elif max_tenure is not None and tenure > float(max_tenure):
            failed = True
            reasons.append(f"tenure {tenure} is above the allowed {max_tenure} months")
        else:
            if min_tenure is not None:
                met.append(f"tenure of {tenure:g} months meets the minimum of {min_tenure} months")
            if max_tenure is not None:
                met.append(f"tenure of {tenure:g} months is within the limit of {max_tenure} months")

    for field, label, allowed in [
        ("contract", "contract", rule.get("allowed_contracts")),
        ("internet_service", "internet service", rule.get("allowed_internet_services")),
    ]:
        if not allowed:
            continue
        if isinstance(allowed, str):
            allowed = [allowed]
        value = customer.get(field)
        if not isinstance(value, str) or not value.strip():
            unknown = True
            reasons.append(f"missing {label} required by this rule")
        elif value not in allowed:
            failed = True
            reasons.append(f"{label} {value!r} is not one of {list(allowed)}")
        else:
            met.append(f"{label} {value!r} is allowed")

    max_monthly = rule.get("max_monthly_charges")
    if max_monthly is not None:
        monthly, monthly_problem = _customer_number(customer, "monthly_charges")
        if monthly_problem is not None:
            unknown = True
            reasons.append(
                f"{monthly_problem} monthly charge; cannot check the price rule"
            )
        elif monthly > float(max_monthly):
            failed = True
            reasons.append(
                f"monthly charge {monthly} is above the allowed {max_monthly}"
            )
        else:
            met.append(f"monthly charge {monthly:g} is within the limit of {max_monthly}")

    required_plan = rule.get("requires_plan_id")
    if required_plan:
        plan_id = customer.get("plan_id")
        if not plan_id:
            unknown = True
            reasons.append("missing plan; cannot check the required plan")
        elif plan_id != required_plan:
            failed = True
            reasons.append(f"plan {plan_id!r} does not match required plan {required_plan!r}")
        else:
            met.append(f"plan matches required plan {required_plan!r}")

    if failed:
        return {"eligible": "no", "reasons": reasons}
    if unknown:
        return {"eligible": "unknown", "reasons": reasons}
    return {"eligible": "yes", "reasons": met or ["all rule conditions were met"]}


def evaluate_offer(offer: dict[str, Any], customer: dict[str, Any]) -> dict[str, Any]:
    """Evaluate every rule attached to one offer against the customer context."""
    rules = offer.get("rules") or []
    if not rules:
        return {
            **offer,
            "eligible": "unknown",
            "reasons": ["no eligibility rule is attached to this offer"],
        }

    evaluations = [evaluate_rule(rule, customer) for rule in rules]
    any_no = any(item["eligible"] == "no" for item in evaluations)
    any_unknown = any(item["eligible"] == "unknown" for item in evaluations)
    reasons = [
        f"{rule.get('rule_id', 'rule')}: {reason}"
        for rule, evaluation in zip(rules, evaluations)
        for reason in evaluation["reasons"]
    ]
    return {
        **offer,
        "eligible": "no" if any_no else "unknown" if any_unknown else "yes",
        "reasons": reasons,
    }


def _customer_context(session, customer_id: str) -> dict[str, Any] | None:
    query = """
    MATCH (c:Customer {customer_id: $customer_id})
    OPTIONAL MATCH (c)-[:BELONGS_TO]->(s:Segment)
    OPTIONAL MATCH (c)-[:SUBSCRIBES_TO]->(p:Plan)
    RETURN c.customer_id AS customer_id,
           c.name AS customer_name,
           c.tenure AS tenure,
           c.monthly_charges AS monthly_charges,
           c.contract AS contract,
           c.internet_service AS internet_service,
           c.payment_method AS payment_method,
           s.segment_id AS segment_id,
           s.name AS segment,
           p.plan_id AS plan_id,
           p.name AS plan
    ORDER BY CASE WHEN p.contract = c.contract AND p.technology = c.internet_service
                  THEN 0 ELSE 1 END, plan_id, segment_id
    LIMIT 1
    """
    record = session.run(query, customer_id=customer_id).single()
    return record.data() if record else None


def _resolve_plan(session, plan: str | None) -> dict[str, Any] | None:
    if not plan:
        return None
    query = """
    MATCH (p:Plan)
    WHERE p.name = $plan OR p.plan_id = $plan
    RETURN p.plan_id AS plan_id, p.name AS plan,
           p.contract AS contract, p.technology AS internet_service
    LIMIT 1
    """
    record = session.run(query, plan=plan).single()
    return record.data() if record else None


def _offers(
    session,
    segment: str | None,
    customer: dict[str, Any],
) -> list[dict[str, Any]]:
    query = """
    MATCH (o:Offer)-[:AVAILABLE_FOR]->(s:Segment)
    WHERE $segment IS NULL OR s.name = $segment OR s.segment_id = $segment
    WITH DISTINCT o, CASE WHEN $segment IS NOT NULL THEN s.name END AS segment
    OPTIONAL MATCH (o)-[:REQUIRES_RULE]->(r:EligibilityRule)
    OPTIONAL MATCH (o)-[:REQUIRES_PLAN]->(rp:Plan)
    RETURN o.offer_id AS offer_id,
           o.name AS name,
           o.description AS description,
           segment,
           r.rule_id AS rule_id,
           r.description AS rule_description,
           r.min_tenure_months AS min_tenure_months,
           r.max_tenure_months AS max_tenure_months,
           r.allowed_contracts AS allowed_contracts,
           r.allowed_internet_services AS allowed_internet_services,
           properties(r)['max_monthly_charges'] AS max_monthly_charges,
           r.requires_plan_id AS requires_plan_id,
           rp.plan_id AS required_plan_id
    ORDER BY o.offer_id, r.rule_id
    """
    offers: dict[str, dict[str, Any]] = {}
    for record in session.run(query, segment=segment):
        row = record.data()
        offer_id = row["offer_id"]
        offer = offers.setdefault(
            offer_id,
            {
                "offer_id": offer_id,
                "name": row["name"],
                "description": row.get("description"),
                "segment": row.get("segment"),
                "rules": [],
            },
        )
        if row.get("rule_id"):
            offer["rules"].append(
                {
                    "rule_id": row["rule_id"],
                    "description": row.get("rule_description"),
                    "min_tenure_months": row.get("min_tenure_months"),
                    "max_tenure_months": row.get("max_tenure_months"),
                    "allowed_contracts": row.get("allowed_contracts"),
                    "allowed_internet_services": row.get("allowed_internet_services"),
                    "max_monthly_charges": row.get("max_monthly_charges"),
                    "requires_plan_id": row.get("requires_plan_id")
                    or row.get("required_plan_id"),
                }
            )

    return [evaluate_offer(offer, customer) for offer in offers.values()]


def check_offers(
    customer_id: str | None = None,
    segment: str | None = None,
    plan: str | None = None,
    contract: str | None = None,
    tenure: float | None = None,
    monthly_charges: float | None = None,
) -> dict:
    """Check demo offers and eligibility for a customer or segment."""
    for field, value in [
        ("customer_id", customer_id),
        ("segment", segment),
        ("plan", plan),
        ("contract", contract),
    ]:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            return failure(
                TOOL_NAME,
                "invalid_input",
                f"{field} must be a non-empty string when provided.",
            )

    for field, value in [("tenure", tenure), ("monthly_charges", monthly_charges)]:
        if value is None:
            continue
        number, problem = _customer_number({field: value}, field)
        if problem:
            return failure(
                TOOL_NAME,
                "invalid_input",
                f"{field} must be a non-negative number.",
            )
        if field == "tenure":
            tenure = number
        else:
            monthly_charges = number

    if not customer_id and not segment:
        return failure(
            TOOL_NAME,
            "missing_parameters",
            "Provide a customer_id or a segment so the graph can find offers.",
            {"required": ["customer_id", "segment"]},
        )

    try:
        GraphDatabase = _import_neo4j()
    except ImportError as exc:
        return failure(TOOL_NAME, "dependency_missing", str(exc))

    try:
        config = _configuration()
    except Neo4jConfigurationError as exc:
        return failure(TOOL_NAME, "configuration_missing", str(exc))

    driver = None
    try:
        driver = GraphDatabase.driver(
            config["uri"],
            auth=(config["user"], config["password"]),
        )
        driver.verify_connectivity()

        with driver.session(database=config["database"]) as session:
            if customer_id:
                customer_id = customer_id.strip()
                row = _customer_context(session, customer_id)
                if row is None:
                    return failure(
                        TOOL_NAME,
                        "customer_not_found",
                        f"No customer with customer_id={customer_id!r} was found.",
                    )
                customer = {
                    "customer_id": row.get("customer_id"),
                    "name": row.get("customer_name"),
                    "segment": row.get("segment"),
                    "segment_id": row.get("segment_id"),
                    "plan": row.get("plan"),
                    "plan_id": row.get("plan_id"),
                    "contract": row.get("contract"),
                    "internet_service": row.get("internet_service"),
                    "payment_method": row.get("payment_method"),
                    "tenure": row.get("tenure"),
                    "monthly_charges": row.get("monthly_charges"),
                }

            else:
                customer = {
                    key: value
                    for key, value in [
                        ("segment", segment),
                        ("plan", plan),
                        ("contract", contract),
                        ("tenure", tenure),
                        ("monthly_charges", monthly_charges),
                    ]
                    if value is not None
                }
                resolved_plan = _resolve_plan(session, plan)
                if resolved_plan:
                    customer.update(resolved_plan)
                    if contract is not None:
                        customer["contract"] = contract

            offers = _offers(session, segment or customer.get("segment"), customer)
            return success(
                TOOL_NAME,
                {
                    "customer": customer,
                    "offers": offers,
                    "source": "neo4j_demo_graph",
                },
            )
    except Exception as exc:
        return failure(
            TOOL_NAME,
            "neo4j_unavailable",
            "Could not connect to or query Neo4j. The eligibility result is unknown.",
            {"exception_type": type(exc).__name__},
        )
    finally:
        if driver is not None:
            driver.close()


def query_retention_graph_tool(**kwargs) -> dict:
    """Registry wrapper for the graph tool."""
    return check_offers(**kwargs)
