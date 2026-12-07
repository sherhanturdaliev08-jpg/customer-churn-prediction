"""Generate a small synthetic telecom churn dataset for demo purposes.

The real-world churn datasets used in internships are often under NDA or
require registration, so this project ships with a deterministic synthetic
dataset with a similar structure. Run it again any time to recreate
``data/churn.csv`` exactly (seed=42).
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "churn.csv"

CONTRACT_TYPES = ["Month-to-month", "One year", "Two year"]
INTERNET_SERVICES = ["DSL", "Fiber optic", "No"]
PAYMENT_METHODS = [
    "Bank transfer",
    "Credit card",
    "Electronic check",
    "Mailed check",
]


def generate_dataset(n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(0, 73, size=n_rows)
    monthly_charges = np.round(rng.normal(65, 25, size=n_rows).clip(18, 130), 2)
    support_calls = rng.poisson(1.2, size=n_rows).clip(0, 8)
    age = rng.integers(18, 81, size=n_rows)
    dependents = rng.integers(0, 2, size=n_rows)

    contract_type = rng.choice(CONTRACT_TYPES, size=n_rows, p=[0.55, 0.25, 0.20])
    internet_service = rng.choice(INTERNET_SERVICES, size=n_rows, p=[0.35, 0.45, 0.20])
    payment_method = rng.choice(PAYMENT_METHODS, size=n_rows)

    total_charges = np.round(monthly_charges * tenure_months * rng.uniform(0.85, 1.15, size=n_rows), 2)

    # Churn risk grows with short tenure, high charges and support calls,
    # and is lower for long-term contracts.
    logit = (
        -1.1
        - 0.035 * tenure_months
        + 0.018 * monthly_charges
        + 0.45 * support_calls
        + np.where(contract_type == "Month-to-month", 0.7, 0.0)
        + np.where(contract_type == "Two year", -0.9, 0.0)
        + np.where(internet_service == "Fiber optic", 0.3, 0.0)
        + np.where(payment_method == "Electronic check", 0.35, 0.0)
        - 0.25 * dependents
    )
    churn_probability = 1 / (1 + np.exp(-logit))
    churned = (rng.random(n_rows) < churn_probability).astype(int)

    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:04d}" for i in range(1, n_rows + 1)],
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_calls": support_calls,
            "age": age,
            "dependents": dependents,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "churned": churned,
        }
    )


def main() -> None:
    dataset = generate_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(OUTPUT_PATH, index=False)
    churn_rate = dataset["churned"].mean()
    print(f"Wrote {len(dataset)} rows to {OUTPUT_PATH} (churn rate: {churn_rate:.1%})")


if __name__ == "__main__":
    main()
