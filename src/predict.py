"""Predict churn probability for a single customer."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.pkl"

# Example of a high-risk profile: new customer, expensive fiber plan,
# month-to-month contract, no tech support.
DEFAULT_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 105.0,
    "TotalCharges": 210.0,
}


def risk_level(probability: float) -> str:
    if probability < 0.3:
        return "low"
    if probability < 0.6:
        return "medium"
    return "high"


def predict_customer(model, customer: dict) -> dict:
    features = pd.DataFrame([customer])
    probability = float(model.predict_proba(features)[0, 1])
    return {
        "churn_probability": round(probability, 4),
        "risk_level": risk_level(probability),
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
        help='JSON object with customer features, e.g. \'{"tenure": 12, ...}\'',
    )
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Model not found at {args.model}. Run src/train.py first.")

    customer = dict(DEFAULT_CUSTOMER)
    if args.input:
        customer.update(json.loads(args.input))

    model = joblib.load(args.model)
    result = predict_customer(model, customer)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
