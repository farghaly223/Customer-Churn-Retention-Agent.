"""Adapter that exposes the existing churn model as an agent tool."""

import json
from pathlib import Path
from typing import Any

from src.predict import METADATA_PATH, predict_churn
from src.tools.common import failure, success


TOOL_NAME = "predict_churn"
_metadata_cache: dict[str, Any] | None = None


def load_metadata() -> dict[str, Any]:
    """Load the model metadata once so the prompt and tool agree on the schema."""
    global _metadata_cache
    if _metadata_cache is None:
        with Path(METADATA_PATH).open(encoding="utf-8") as handle:
            _metadata_cache = json.load(handle)
    return _metadata_cache


def required_feature_columns() -> list[str]:
    metadata = load_metadata()
    optional = set(metadata["optional_columns"])
    return [column for column in metadata["feature_columns"] if column not in optional]


def _field_problems(customer_data: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return missing required fields and unknown fields without changing values."""
    metadata = load_metadata()
    allowed_extra = {"customerID"}
    allowed = set(metadata["feature_columns"]) | allowed_extra

    missing = [column for column in required_feature_columns() if column not in customer_data]
    unknown = [field for field in customer_data if field not in allowed]
    return missing, unknown


def predict_churn_tool(customer_data: dict[str, Any] | None = None) -> dict:
    """Predict churn for one customer and return a structured tool result."""
    if customer_data is None:
        customer_data = {}
    if not isinstance(customer_data, dict):
        return failure(
            TOOL_NAME,
            "invalid_input",
            "customer_data must be a dictionary of feature name to value.",
            {"reason": "customer_data must be a dictionary"},
        )

    try:
        missing, unknown = _field_problems(customer_data)
    except FileNotFoundError as exc:
        return failure(
            TOOL_NAME,
            "model_not_found",
            "The churn model metadata is missing. Run `python src/train.py` first.",
            {"path_error": str(exc)},
        )
    except Exception as exc:
        return failure(
            TOOL_NAME,
            "tool_exception",
            "The churn model metadata could not be read.",
            {"exception_type": type(exc).__name__},
        )

    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"missing required field(s): {missing}")
        if unknown:
            parts.append(f"unknown field(s): {unknown}")
        return failure(
            TOOL_NAME,
            "invalid_input",
            "Invalid customer input: " + "; ".join(parts),
            {"missing_fields": missing, "unknown_fields": unknown},
        )

    try:
        prediction = predict_churn(customer_data)
        metadata = load_metadata()
        return success(
            TOOL_NAME,
            {
                "churn_prediction": prediction["churn_prediction"],
                "churn_probability": prediction["churn_probability"],
                "model_name": metadata["model_name"],
                "decision_threshold": metadata["decision_threshold"],
            },
        )
    except FileNotFoundError as exc:
        return failure(
            TOOL_NAME,
            "model_not_found",
            "The churn model files are missing. Run `python src/train.py` first.",
            {"path_error": str(exc)},
        )
    except ValueError as exc:
        return failure(
            TOOL_NAME,
            "invalid_input",
            str(exc),
            {"missing_fields": [], "unknown_fields": []},
        )
    except Exception as exc:  # keep the agent alive, but report the real failure
        return failure(
            TOOL_NAME,
            "tool_exception",
            "The churn model failed unexpectedly.",
            {"exception_type": type(exc).__name__},
        )
