"""Train churn models, compare them with cross-validation, and save the best one.

Dataset: IBM Telco Customer Churn (7043 customers). The target column
``Churn`` is mapped from Yes/No to 1/0. ``TotalCharges`` arrives as text
with a few blank values, so it is converted to numeric (blanks become NaN
and are imputed by the pipeline).
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
TARGET = "Churn"
MODEL_CANDIDATES = ["logistic_regression", "random_forest", "hist_gradient_boosting"]


def load_dataset(data_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    dataset = pd.read_csv(data_path)
    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    missing = [c for c in required if c not in dataset.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    dataset["TotalCharges"] = pd.to_numeric(dataset["TotalCharges"], errors="coerce")
    y = dataset[TARGET].map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Target column Churn must contain only Yes/No values")

    X = dataset[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    return X, y.astype(int)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_candidates() -> dict[str, Pipeline]:
    """Return one pipeline per candidate model."""
    estimators = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=250, random_state=42
        ),
    }
    return {
        name: Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", estimator)])
        for name, estimator in estimators.items()
    }


def evaluate_on_test(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
    }


def train_model(data_path: Path) -> tuple[Pipeline, dict]:
    X, y = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Model selection by cross-validated ROC-AUC on the training part,
    # so the test set stays untouched until the final evaluation.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidates()
    cross_validation = {}
    for name, pipeline in candidates.items():
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cross_validation[name] = {
            "roc_auc_mean": round(float(scores.mean()), 4),
            "roc_auc_std": round(float(scores.std()), 4),
        }

    selected_name = max(
        cross_validation, key=lambda name: cross_validation[name]["roc_auc_mean"]
    )
    selected_model = clone(candidates[selected_name])
    selected_model.fit(X_train, y_train)

    test_results = {
        name: evaluate_on_test(clone(pipeline).fit(X_train, y_train), X_test, y_test)
        for name, pipeline in candidates.items()
    }

    importance = permutation_importance(
        selected_model,
        X_test,
        y_test,
        n_repeats=3,
        random_state=42,
        scoring="roc_auc",
    )
    feature_importance = [
        {"feature": feature, "importance": round(float(value), 4)}
        for feature, value in zip(X.columns, importance.importances_mean)
    ]
    feature_importance.sort(key=lambda item: item["importance"], reverse=True)

    metrics = {
        "dataset_rows": int(len(X)),
        "churn_rate": round(float(y.mean()), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "selected_model": selected_name,
        "cross_validation": cross_validation,
        "test_results": test_results,
        "selected_model_test": test_results[selected_name],
        "top_features": feature_importance[:10],
    }
    return selected_model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare churn models")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "telco_churn.csv",
        help="Path to the training CSV",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=PROJECT_ROOT / "models" / "churn_model.pkl",
        help="Where to save the selected model",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=PROJECT_ROOT / "reports" / "metrics.json",
        help="Where to save evaluation metrics",
    )
    args = parser.parse_args()

    model, metrics = train_model(args.data)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_out)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"{'model':<26} {'CV ROC-AUC':<22} {'test ROC-AUC':<14} accuracy")
    for name in MODEL_CANDIDATES:
        cv_mean = metrics["cross_validation"][name]["roc_auc_mean"]
        cv_std = metrics["cross_validation"][name]["roc_auc_std"]
        test = metrics["test_results"][name]
        marker = "  <- selected" if name == metrics["selected_model"] else ""
        print(f"{name:<26} {cv_mean:.4f} +- {cv_std:.4f}   {test['roc_auc']:.4f}        {test['accuracy']:.4f}{marker}")
    print(f"\nModel saved to {args.model_out}")
    print(f"Metrics saved to {args.metrics_out}")


if __name__ == "__main__":
    main()
