"""
predict.py
----------
Reusable prediction function for the churn model.

Usage from another Python file (e.g. the LangGraph agent):

    import sys
    sys.path.append("customer_churn_ml/src")      # path to this folder
    from predict import predict_churn

    predict_churn({...one customer...})       # -> {"churn_prediction": "Yes", "churn_probability": 0.82}
    predict_churn([{...}, {...}])             # -> list of such dicts

This file is self-contained: it only needs joblib + pandas and the two files
saved by train.py (models/churn_model.joblib and models/model_metadata.json).
The saved pipeline already contains the preprocessing (scaling + encoding),
so the exact same transformations used in training are applied automatically.
"""

import json
from pathlib import Path

import joblib
import pandas as pd

_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = _MODELS_DIR / "churn_model.joblib"
METADATA_PATH = _MODELS_DIR / "model_metadata.json"

_cache = {}   # load the model only once, not at every call


def _load_artifacts():
    if not _cache:
        if not MODEL_PATH.exists() or not METADATA_PATH.exists():
            raise FileNotFoundError(
                "Model files not found. Run `python src/train.py` first.")
        _cache["model"] = joblib.load(MODEL_PATH)
        with open(METADATA_PATH) as f:
            _cache["meta"] = json.load(f)
    return _cache["model"], _cache["meta"]


def _validate_one(record, meta, index):
    """Check ONE customer dict. Returns (clean_record, list_of_error_strings)."""
    errors = []
    prefix = f"customer {index}: "

    if not isinstance(record, dict):
        return None, [prefix + "must be a dict of feature name -> value"]

    features = meta["feature_columns"]
    optional = set(meta["optional_columns"])
    ignored = {"customerID"}                      # allowed but not used

    unknown = [k for k in record if k not in features and k not in ignored]
    if unknown:
        errors.append(prefix + f"unknown field(s): {unknown}")
    missing = [c for c in features if c not in record and c not in optional]
    if missing:
        errors.append(prefix + f"missing required field(s): {missing}")

    clean = {}

    # numeric columns: must be numbers >= 0
    for col in meta["numeric_columns"]:
        if col not in record:
            continue
        value = record[col]
        try:
            if isinstance(value, bool):
                raise ValueError
            number = float(value)
        except (TypeError, ValueError):
            errors.append(prefix + f"'{col}' must be a number, got {value!r}")
            continue
        if number != number or number < 0:        # NaN or negative
            errors.append(prefix + f"'{col}' must be >= 0, got {value!r}")
            continue
        clean[col] = number

    # binary columns: must be 0 or 1
    for col in meta["binary_columns"]:
        if col not in record:
            continue
        if record[col] in (0, 1) and not isinstance(record[col], bool):
            clean[col] = int(record[col])
        else:
            errors.append(prefix + f"'{col}' must be 0 or 1, got {record[col]!r}")

    # categorical columns: must be one of the values seen in training
    # (comparison ignores upper/lower case and extra spaces)
    for col in meta["categorical_columns"]:
        if col not in record:
            continue
        allowed = meta["allowed_categories"][col]
        lookup = {a.lower(): a for a in allowed}
        key = str(record[col]).strip().lower()
        if key in lookup:
            clean[col] = lookup[key]
        else:
            errors.append(prefix + f"'{col}' must be one of {allowed}, got {record[col]!r}")

    # TotalCharges is optional: if the caller does not know it, approximate it
    # as tenure x MonthlyCharges (in the training data the ratio is ~1.0).
    if "TotalCharges" not in record and not errors:
        clean["TotalCharges"] = clean["tenure"] * clean["MonthlyCharges"]

    return clean, errors


def predict_churn(customer_data):
    """
    Predict churn for one customer (dict) or several customers (list of dicts
    or a pandas DataFrame).

    Returns
    -------
    one customer  -> {"churn_prediction": "Yes"/"No", "churn_probability": float}
    many          -> list of the dicts above, in the same order as the input

    Raises
    ------
    ValueError if the input is invalid (the message lists every problem found).
    """
    model, meta = _load_artifacts()

    # accept dict, list of dicts, or DataFrame
    single = isinstance(customer_data, dict)
    if isinstance(customer_data, pd.DataFrame):
        records = customer_data.to_dict(orient="records")
    elif single:
        records = [customer_data]
    elif isinstance(customer_data, (list, tuple)):
        records = list(customer_data)
    else:
        raise ValueError("customer_data must be a dict, a list of dicts or a DataFrame")
    if not records:
        raise ValueError("customer_data is empty")

    # validate everything first, report all problems together
    cleaned, all_errors = [], []
    for i, rec in enumerate(records):
        clean, errors = _validate_one(rec, meta, i)
        all_errors.extend(errors)
        cleaned.append(clean)
    if all_errors:
        raise ValueError("Invalid input:\n- " + "\n- ".join(all_errors))

    # same column order as in training; the pipeline applies scaling + encoding
    X_new = pd.DataFrame(cleaned)[meta["feature_columns"]]
    probabilities = model.predict_proba(X_new)[:, 1]
    threshold = meta["decision_threshold"]

    results = [{
        "churn_prediction": "Yes" if p >= threshold else "No",
        "churn_probability": round(float(p), 4),
    } for p in probabilities]

    return results[0] if single else results


if __name__ == "__main__":
    # quick demo with the example stored in the metadata
    _, _meta = _load_artifacts()
    print(predict_churn(_meta["example_input"]))
