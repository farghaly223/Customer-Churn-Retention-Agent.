"""Render user-facing Markdown from structured tool results."""

import re
from collections import Counter
from typing import Any

from src.agent.constants import clamp_max_iterations
from src.tools.ml_tool import required_feature_columns


_TOOL_LABELS = {
    "predict_churn": "Churn Prediction",
    "query_retention_graph": "Retention Offers Eligibility",
    "search_retention_documents": "Retention Policy Findings",
}
_ELIGIBILITY_LABELS = {"yes": "Eligible", "no": "Ineligible", "unknown": "Unknown"}
_CUSTOMER_ID = re.compile(r"\b(?:\d{4}-[a-z0-9]{5}|cust-\d+)\b", re.IGNORECASE)


def request_text(state: dict) -> str:
    """Read the current task request, including when a user is clarifying it."""
    if state.get("request"):
        return state["request"]
    for message in reversed(state.get("messages") or []):
        if isinstance(message, dict):
            role, content = message.get("role") or message.get("type"), message.get("content")
        else:
            role, content = getattr(message, "type", None), getattr(message, "content", None)
        if role in {"human", "user"} and isinstance(content, str):
            return content
    return ""


def requested_tools(state: dict) -> set[str]:
    """Identify explicit requests for use when reporting an unverified result."""
    request = request_text(state).lower()
    request = re.sub(
        r"\b(?:do not|don't|never|without)\s+(?:use|call|run|predict)\b[^,.!?;\n]*",
        "",
        request,
    )
    requested = set()
    if (
        "predict_churn" in request
        or (request.lstrip().startswith("{") and state.get("customer_data"))
        or re.search(r"\b(?:predict|estimate|assess|calculate)\b[^.!?\n]{0,80}\b(?:churn|leave)\b", request)
    ):
        requested.add("predict_churn")
    if (
        "chromadb" in request
        or "search_retention_documents" in request
        or (
            re.search(r"\b(?:policy|policies|playbook|retention documents?)\b", request)
            and re.search(r"\b(?:retention|offers?|contact|discounts?)\b", request)
        )
    ):
        requested.add("search_retention_documents")
    if "neo4j" in request or "query_retention_graph" in request or (
        (_CUSTOMER_ID.search(request) or re.search(r"\bcustomer\b", request))
        and re.search(r"\b(?:eligible|eligibility|ineligible|qualif\w*|offers?)\b", request)
        and "search_retention_documents" not in requested
    ):
        requested.add("query_retention_graph")
    return requested


def customer_reference(state: dict) -> str | None:
    """Find one explicit ID in the request or its submitted feature record."""
    ids = set(_CUSTOMER_ID.findall(request_text(state)))
    customer_data = state.get("customer_data") or {}
    supplied = customer_data.get("customerID") or customer_data.get("customer_id")
    if isinstance(supplied, str) and supplied.strip():
        ids.add(supplied.strip())
    return next(iter(ids)) if len(ids) == 1 else None


def missing_prediction_fields(state: dict) -> list[str]:
    """Return missing model features from the user-supplied record only."""
    try:
        required = required_feature_columns()
    except (OSError, ValueError, KeyError, TypeError):
        return []  # The ML adapter reports unavailable metadata if invoked.
    known = state.get("customer_data") or {}
    return [field for field in required if known.get(field) is None or known.get(field) == ""]


def _inline(value: Any) -> str:
    """Keep a tool-provided value on one Markdown line."""
    return re.sub(r"([\\`*_<>|\[\]])", r"\\\1", " ".join(str(value).split()))


def _format_prediction(data: dict) -> str:
    lines = ["### Churn Prediction"]
    if data.get("churn_prediction") is not None:
        lines.append(f"- **Predicted churn** {_inline(data['churn_prediction'])}")
    probability = data.get("churn_probability")
    if type(probability) in (int, float) and 0 <= probability <= 1:
        lines.append(f"- **Churn probability** {probability:.2%} (`{probability}`)")
    else:
        lines.append("- The tool did not return a valid churn probability.")
    if data.get("model_name"):
        lines.append(f"- **Model** {_inline(data['model_name'])}")
    return lines[0] + "\n\n" + "\n".join(lines[1:])


def _format_eligibility(data: dict) -> str:
    customer = data.get("customer") or {}
    details = []
    for key, label in (
        ("customer_id", "Customer ID"), ("plan", "Plan"),
        ("contract", "Contract"), ("internet_service", "Internet service"),
        ("tenure", "Tenure"),
    ):
        if customer.get(key) is not None:
            unit = " months" if key == "tenure" else ""
            details.append(f"- **{label}** {_inline(customer[key])}{unit}")
    sections = []
    if details:
        sections.append("### Customer Information\n\n" + "\n".join(details))
    sections.append("### Retention Offers Eligibility")
    if not isinstance(data.get("offers"), list):
        sections.append("Neo4j did not return an offer list.")
        return "\n\n".join(sections)
    offers = data["offers"]
    if not offers:
        sections.append("Neo4j returned no offers for this lookup.")
    counts: Counter[str] = Counter()
    for number, offer in enumerate(offers, start=1):
        if not isinstance(offer, dict):
            offer = {}
        status = str(offer.get("eligible", "missing"))
        counts[status] += 1
        name = _inline(offer.get("name") or offer.get("offer_id") or "Unnamed offer")
        label = _ELIGIBILITY_LABELS.get(status, "Unrecognized status")
        reasons = offer.get("reasons") or []
        if isinstance(reasons, str):
            reasons = [reasons]
        lines = [
            f"**Offer {number} — {name}**", "",
            f"- **Status** {label} (`{_inline(status)}`)", "- **Reasons**",
        ]
        lines.extend(f"  - {_inline(reason)}" for reason in reasons)
        if not reasons:
            lines.append("  - Neo4j returned no reasons.")
        sections.append("\n".join(lines))
    summary = [
        "### Summary", "", f"- **Total offers** {len(offers)}",
        f"- **Eligible offers** {counts['yes']}",
        f"- **Ineligible offers** {counts['no']}",
        f"- **Unknown offers** {counts['unknown']}",
    ]
    other = len(offers) - sum(counts[status] for status in _ELIGIBILITY_LABELS)
    if other:
        summary.append(f"- **Offers with an unrecognized status** {other}")
    sections.append("\n".join(summary))
    return "\n\n".join(sections)


def _format_policies(data: dict) -> str:
    """Organize excerpts by source and subsection while preserving the policy wording."""
    sources: dict[tuple[str, str], list[str]] = {}
    for passage in data.get("passages") or []:
        metadata = passage.get("metadata") or {}
        source = metadata.get("source") or "Source not supplied"
        title = metadata.get("title") or source
        items = sources.setdefault((title, source), [])
        heading = ""
        for paragraph in re.split(r"\n\s*\n", (passage.get("text") or "").strip()):
            if not paragraph or paragraph.startswith(">"):
                continue
            if paragraph.startswith("#"):
                line, _, paragraph = paragraph.partition("\n")
                heading = line.lstrip("# ").strip()
                if heading == title:
                    heading = ""
            for item in re.split(r"\n(?=\s*(?:[-*]|\d+\.)\s+)", paragraph):
                item = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", item).strip()
                if item:
                    prefix = f"**{_inline(heading)}.** " if heading else ""
                    bullet = f"- {prefix}{_inline(item)}"
                    if bullet not in items:
                        items.append(bullet)
    sections = ["### Retention Policy Findings", "Excerpts from the fictional retention documents."]
    for (title, source), items in sources.items():
        if items:
            attribution = f" ({_inline(source)})" if source != title else ""
            sections.append(f"**{_inline(title)}**{attribution}\n\n" + "\n".join(items))
    if len(sections) == 2:
        sections.append("No policy passages were returned.")
    return "\n\n".join(sections)


def _format_recommendation(graph_results: list[dict]) -> str:
    if len(graph_results) != 1:
        return "Verify eligibility for the intended customer in Neo4j before presenting an offer."
    offers = graph_results[0].get("offers")
    if not isinstance(offers, list):
        return "Verify eligibility in Neo4j before presenting an offer."
    names = [
        _inline(offer.get("name") or offer.get("offer_id") or "Unnamed offer")
        for offer in offers
        if isinstance(offer, dict) and offer.get("eligible") == "yes"
    ]
    if not names:
        return "Neo4j did not mark any returned offer eligible. Resolve any unknown eligibility before presenting an offer."
    if len(names) == 1:
        return f"Consider **{names[0]}**, which Neo4j marked eligible. First confirm it addresses the customer's concern."
    return (
        f"Neo4j marked {', '.join(names)} eligible. "
        "Confirm what the customer wants to resolve, then choose an eligible offer that addresses that concern."
    )


def build_final_response(
    state: dict, answer: str = "", *, question: str = "", missing_fields: list[str] | None = None
) -> str:
    """Use tool results for factual sections and keep unfinished work visible."""
    results = state.get("tool_results") or []
    requested = requested_tools(state)
    sections = []
    formatters = {
        "predict_churn": _format_prediction,
        "query_retention_graph": _format_eligibility,
        "search_retention_documents": _format_policies,
    }
    successful = {tool: [] for tool in formatters}
    for result in results:
        if result.get("ok") is True and result.get("tool") in successful:
            successful[result["tool"]].append(result.get("data") or {})

    unresolved = {
        "predict_churn": "No churn prediction is available for this request.",
        "query_retention_graph": "Customer eligibility could not be verified in Neo4j.",
        "search_retention_documents": "No retention policy passages were verified for this request.",
    }
    for tool, formatter in formatters.items():
        if successful[tool]:
            sections.extend(formatter(data) for data in successful[tool])
        elif tool == "predict_churn" and missing_fields:
            fields = ", ".join(f"`{name}`" for name in missing_fields)
            sections.append(
                "### Churn Prediction\n\nA customer ID does not supply the ML features. "
                f"Please provide the missing fields as JSON.\n\n{fields}"
            )
        elif tool in requested or any(result.get("tool") == tool for result in results):
            sections.append(f"### {_TOOL_LABELS[tool]}\n\n{unresolved[tool]}")

    errors = []
    for result in results:
        if result.get("ok") is not True:
            tool = result.get("tool")
            error = result.get("error") or {}
            label = _TOOL_LABELS.get(tool, "Tool")
            code = str(error.get("code") or "tool_error")
            if not re.fullmatch(r"[A-Za-z0-9_-]+", code):
                code = "tool_error"
            message = _inline(error.get("message") or "This tool did not return a result.")
            errors.append(f"- **{label}** (`{code}`) {message}")
    if errors:
        sections.append("### Tool Errors\n\n" + "\n".join(errors))
    if re.search(r"\brecommend\w*\b", request_text(state).lower()) and (results or requested):
        sections.append("### Recommendation\n\n" + _format_recommendation(successful["query_retention_graph"]))
    if question:
        sections.append("### More Information Needed\n\n" + question if sections else question)
    if sections:
        return "\n\n".join(sections)
    if not results and not requested:
        return answer or "No tool results were obtained."
    return "The tools did not return a readable result for this request."


def build_recovery_response(state: dict) -> str:
    fields = missing_prediction_fields(state) if "predict_churn" in requested_tools(state) else []
    return (
        "The language model returned an invalid decision. Here are the stored results.\n\n"
        + build_final_response(state, missing_fields=fields)
    )


def build_limit_response(state: dict) -> str:
    maximum = clamp_max_iterations(state.get("max_iterations"))
    fields = missing_prediction_fields(state) if "predict_churn" in requested_tools(state) else []
    return (
        f"I reached the {maximum}-iteration limit.\n\n"
        + build_final_response(state, missing_fields=fields)
        + "\n\n**Unresolved** The task reached the limit before a final decision was returned."
    )
