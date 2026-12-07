import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_customer  # noqa: E402
from src.train import NUMERIC_FEATURES, CATEGORICAL_FEATURES, train_model  # noqa: E402


class TestChurnPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_path = PROJECT_ROOT / "data" / "churn.csv"
        cls.model, cls.metrics = train_model(cls.data_path)

    def test_dataset_has_required_columns(self):
        dataset = pd.read_csv(self.data_path)
        for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["churned"]:
            self.assertIn(column, dataset.columns)
        self.assertGreater(len(dataset), 100)

    def test_model_learns_better_than_random(self):
        self.assertGreater(self.metrics["accuracy"], 0.6)
        self.assertGreater(self.metrics["roc_auc"], 0.6)

    def test_prediction_returns_probability(self):
        customer = {
            "tenure_months": 24,
            "monthly_charges": 60.0,
            "total_charges": 1440.0,
            "support_calls": 1,
            "age": 38,
            "dependents": 1,
            "contract_type": "One year",
            "internet_service": "DSL",
            "payment_method": "Bank transfer",
        }
        result = predict_customer(self.model, customer)
        self.assertIn("churn_probability", result)
        self.assertGreaterEqual(result["churn_probability"], 0.0)
        self.assertLessEqual(result["churn_probability"], 1.0)


if __name__ == "__main__":
    unittest.main()
