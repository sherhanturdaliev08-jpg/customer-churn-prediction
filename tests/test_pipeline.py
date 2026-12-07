import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import DEFAULT_CUSTOMER, predict_customer  # noqa: E402
from src.train import MODEL_CANDIDATES, load_dataset, train_model  # noqa: E402


class TestChurnPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_path = PROJECT_ROOT / "data" / "telco_churn.csv"
        cls.model, cls.metrics = train_model(cls.data_path)

    def test_dataset_shape_and_target(self):
        X, y = load_dataset(self.data_path)
        self.assertGreater(len(X), 7000)
        # Telco churn rate is roughly 26.5%
        self.assertAlmostEqual(float(y.mean()), 0.2654, delta=0.01)
        self.assertTrue(set(y.unique()) <= {0, 1})

    def test_model_selection_metrics(self):
        self.assertIn(self.metrics["selected_model"], MODEL_CANDIDATES)
        self.assertEqual(set(self.metrics["cross_validation"]), set(MODEL_CANDIDATES))
        self.assertGreater(self.metrics["selected_model_test"]["roc_auc"], 0.80)
        self.assertGreater(len(self.metrics["top_features"]), 0)

    def test_prediction_returns_probability(self):
        result = predict_customer(self.model, dict(DEFAULT_CUSTOMER))
        self.assertIn("churn_probability", result)
        self.assertIn("risk_level", result)
        self.assertGreaterEqual(result["churn_probability"], 0.0)
        self.assertLessEqual(result["churn_probability"], 1.0)


if __name__ == "__main__":
    unittest.main()
