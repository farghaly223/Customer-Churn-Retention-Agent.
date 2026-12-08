"""
train.py
--------
Trains, compares and saves the churn classifier.

Run from the project root:
    python src/train.py

Steps: load -> clean -> split (stratified) -> compare 4 models with
cross-validation on the TRAINING set only -> pick the best by F1 of the
Churn=Yes class -> evaluate ONCE on the untouched test set -> save everything.
"""

import json
from datetime import datetime

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from preprocessing import (BINARY_COLS, CATEGORICAL_COLS, CLEAN_DATA_PATH, FEATURE_COLS,
                           METADATA_PATH, MODEL_PATH, NUMERIC_COLS, build_preprocessor,
                           clean_data, load_raw_data, split_features_target)

RANDOM_STATE = 42   # fixed seed -> the results can be reproduced exactly
TEST_SIZE = 0.20


def get_candidate_models():
    """
    The models we compare. Every model uses class_weight="balanced" because
    only ~26.5% of customers churn: this makes mistakes on the minority class
    (churners) cost more, WITHOUT creating synthetic data (no SMOTE needed).
    Tree depth is limited to reduce overfitting.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=20, class_weight="balanced",
            random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200,
            class_weight="balanced", random_state=RANDOM_STATE),
    }


def make_pipeline(model):
    """Preprocessing + model in ONE object, so preprocessing is always fitted
    on the training data only and is re-applied identically at prediction time."""
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])


def cross_validate_models(X_train, y_train, n_splits=5):
    """5-fold stratified CV on the training set. Returns one row per model."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "precision": "precision",
               "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
    rows = []
    for name, model in get_candidate_models().items():
        res = cross_validate(make_pipeline(model), X_train, y_train, cv=cv, scoring=scoring)
        rows.append({"model": name,
                     **{m: res[f"test_{m}"].mean() for m in scoring},
                     "f1_std": res["test_f1"].std()})
    return pd.DataFrame(rows).set_index("model")


def evaluate(pipeline, X, y, threshold=0.5):
    """Metrics for the positive class (Churn = Yes = 1)."""
    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def save_artifacts(pipeline, X_train, model_name, cv_table, train_metrics, test_metrics,
                   n_rows_raw, n_rows_clean):
    """Save the full pipeline (Joblib) and a metadata JSON used by predict.py."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    metadata = {
        "model_name": model_name,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "target": {"column": "Churn", "positive_class": "Yes", "negative_class": "No"},
        "decision_threshold": 0.5,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "rows_raw": n_rows_raw,
        "rows_after_cleaning": n_rows_clean,
        "feature_columns": FEATURE_COLS,
        "numeric_columns": NUMERIC_COLS,
        "binary_columns": BINARY_COLS,
        "categorical_columns": CATEGORICAL_COLS,
        # allowed values for each categorical column (learned from training data)
        "allowed_categories": {c: sorted(X_train[c].unique().tolist()) for c in CATEGORICAL_COLS},
        # min / max seen in training data (information only)
        "numeric_ranges": {c: [float(X_train[c].min()), float(X_train[c].max())]
                           for c in NUMERIC_COLS},
        "optional_columns": ["TotalCharges"],
        "example_input": {
            "SeniorCitizen": 0, "gender": "Female", "Partner": "No", "Dependents": "No",
            "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
            "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
            "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": 70.7, "TotalCharges": 151.65,
        },
        "cv_results_train_only": cv_table.round(4).to_dict(orient="index"),
        "train_metrics": {k: round(v, 4) if isinstance(v, float) else v
                          for k, v in train_metrics.items()},
        "test_metrics": {k: round(v, 4) if isinstance(v, float) else v
                         for k, v in test_metrics.items()},
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)


def main():
    # 1) load raw + clean (raw file is never changed)
    df_raw = load_raw_data()
    df_clean = clean_data(df_raw)
    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(CLEAN_DATA_PATH, index=False)
    print(f"Rows: raw={len(df_raw)}  clean={len(df_clean)}")

    # 2) X / y and stratified split (keeps the ~26.5% churn rate in both parts)
    X, y = split_features_target(df_clean)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print(f"Train={len(X_train)} (churn {y_train.mean():.3f})  "
          f"Test={len(X_test)} (churn {y_test.mean():.3f})")

    # 3) compare models with cross-validation on the training set only
    cv_table = cross_validate_models(X_train, y_train)
    print("\nCross-validation (training set only):")
    print(cv_table.round(4))

    # 4) choose the model with the best mean F1 for the churn class
    best_name = cv_table["f1"].idxmax()
    print(f"\nSelected model (highest CV F1): {best_name}")

    # 5) fit the final pipeline on the training set, evaluate once on the test set
    pipeline = make_pipeline(get_candidate_models()[best_name]).fit(X_train, y_train)
    train_metrics = evaluate(pipeline, X_train, y_train)
    test_metrics = evaluate(pipeline, X_test, y_test)
    print("\nTrain:", {k: round(v, 4) for k, v in train_metrics.items()})
    print("Test :", {k: round(v, 4) for k, v in test_metrics.items()})

    # 6) save
    save_artifacts(pipeline, X_train, best_name, cv_table, train_metrics, test_metrics,
                   len(df_raw), len(df_clean))
    print(f"\nSaved model    -> {MODEL_PATH}\nSaved metadata -> {METADATA_PATH}")


if __name__ == "__main__":
    main()
