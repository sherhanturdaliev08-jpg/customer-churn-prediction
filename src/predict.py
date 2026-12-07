"""Predict churn probability for a single customer."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.pkl"


def predict_customer(model, customer: dict) -> dict:
    features = pd.DataFrame([customer])
    probability = float(model.predict_proba(features)[0, 1])
    return {
        "churn_probability": round(probability, 4),
        "will_churn": probability >= 0.5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict churn for one customer")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the trained model",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help='JSON object with customer features, e.g. \'{"tenure_months": 12, ...}\'',
    )
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Model not found at {args.model}. Run src/train.py first.")

    customer = {
        "tenure_months": 12,
        "monthly_charges": 85.0,
        "total_charges": 1020.0,
        "support_calls": 3,
        "age": 45,
        "dependents": 0,
        "contract_type": "Month-to-month",
        "internet_service": "Fiber optic",
        "payment_method": "Electronic check",
    }
    if args.input:
        customer.update(json.loads(args.input))

    model = joblib.load(args.model)
    result = predict_customer(model, customer)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
