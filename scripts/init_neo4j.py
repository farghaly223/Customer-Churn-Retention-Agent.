
"""Load the demo Neo4j offers and the IBM Telco customer dataset."""

import argparse
import csv
import os
import sys
from math import isfinite
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env import load_env  # noqa: E402


CSV_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CONTRACT_CODES = {"Month-to-month": "M", "One year": "1Y", "Two year": "2Y"}
SERVICE_CODES = {"DSL": "DSL", "Fiber optic": "FIBER", "No": "NO-INTERNET"}
IMPORT_CUSTOMERS = """
UNWIND $customers AS row
MERGE (c:Customer {customer_id: row.customer_id})
SET c += row.properties
WITH c, row
OPTIONAL MATCH (c)-[old:SUBSCRIBES_TO]->(previous:Plan)
WHERE old.source = 'ibm_telco_csv'
  AND (row.plan_id IS NULL OR previous.plan_id <> row.plan_id)
DELETE old
WITH DISTINCT c, row
WHERE row.plan_id IS NOT NULL
MERGE (p:Plan {plan_id: row.plan_id})
ON CREATE SET p.name = row.plan_name,
              p.contract = row.properties.contract,
              p.technology = row.properties.internet_service
MERGE (c)-[subscription:SUBSCRIBES_TO]->(p)
ON CREATE SET subscription.source = 'ibm_telco_csv'
"""


def _has_cypher(statement: str) -> bool:
    return any(
        line.strip() and not line.strip().startswith("//")
        for line in statement.splitlines()
    )


def _nonnegative_number(
    raw: str | None, convert: type[int] | type[float]
) -> int | float | None:
    try:
        value = convert(raw or "")
        if isinstance(value, int):
            return value if 0 <= value < 2**63 else None
        return value if isfinite(value) and value >= 0 else None
    except ValueError:
        return None


def _read_customers(path: Path) -> tuple[list[dict], int]:
    customers = []
    seen = set()
    skipped = 0
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if "customerID" not in (reader.fieldnames or []):
            raise ValueError("IBM CSV must have a customerID column.")

        for row in reader:
            customer_id = (row.get("customerID") or "").strip()
            if not customer_id or customer_id in seen:
                skipped += 1
                continue
            seen.add(customer_id)

            contract = (row.get("Contract") or "").strip()
            service = (row.get("InternetService") or "").strip()
            contract_code = CONTRACT_CODES.get(contract)
            service_code = SERVICE_CODES.get(service)
            plan_id = plan_name = None
            if contract_code and service_code:
                plan_id = f"PLAN-{service_code}-{contract_code}"
                if plan_id == "PLAN-DSL-M":
                    plan_id = "PLAN-BASIC-M"
                plan_name = f"{'No internet' if service == 'No' else service} / {contract}"

            customers.append(
                {
                    "customer_id": customer_id,
                    "properties": {
                        "tenure": _nonnegative_number(row.get("tenure"), int),
                        "monthly_charges": _nonnegative_number(row.get("MonthlyCharges"), float),
                        "contract": contract if contract_code else None,
                        "internet_service": service if service_code else None,
                        "payment_method": (row.get("PaymentMethod") or "").strip() or None,
                    },
                    "plan_id": plan_id,
                    "plan_name": plan_name,
                }
            )

    if not customers:
        raise ValueError("No usable customer IDs found in the IBM CSV.")
    return customers, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file",
        type=Path,
        default=PROJECT_ROOT / "database" / "neo4j_setup.cypher",
    )
    args = parser.parse_args()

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
        print("Neo4j is not configured. Set: " + ", ".join(missing))
        return 1

    if not args.file.exists():
        print(f"Setup file not found: {args.file}")
        return 1

    try:
        from neo4j import GraphDatabase
    except ImportError:
        print("Install the Neo4j driver with: pip install 'neo4j>=5.20,<7'")
        return 1

    statements = [
        statement.strip()
        for statement in args.file.read_text(encoding="utf-8").split(";")
        if _has_cypher(statement)
    ]

    if not statements:
        print("No Cypher statements found in setup file.")
        return 1

    try:
        customers, skipped = _read_customers(CSV_PATH)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Could not read IBM customer CSV: {exc}")
        return 1

    driver = GraphDatabase.driver(
        uri,
        auth=(user, password),
    )

    try:
        driver.verify_connectivity()
        print("Neo4j connection OK")

        with driver.session(database=database) as session:
            for index, statement in enumerate(statements, start=1):
                session.run(statement).consume()
                print(f"Executed statement {index}/{len(statements)}")
            session.run(IMPORT_CUSTOMERS, customers=customers).consume()

    except Exception as exc:
        print(f"Neo4j setup failed: {type(exc).__name__}: {exc}")
        return 1

    finally:
        driver.close()

    print(f"Loaded demo graph from {args.file}")
    print(f"Upserted {len(customers)} IBM Telco customers from {CSV_PATH.name}")
    if skipped:
        print(f"Skipped {skipped} rows with missing or duplicate customer IDs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
