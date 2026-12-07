import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import DEFAULT_CUSTOMER  # noqa: E402

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


@unittest.skipUnless(HAS_FASTAPI, "fastapi is not installed")
class TestChurnApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The API needs a trained model file; train one if this is a fresh
        # checkout (the .pkl is git-ignored and not committed).
        model_path = PROJECT_ROOT / "models" / "churn_model.pkl"
        if not model_path.exists():
            import joblib

            from src.train import train_model

            model, _ = train_model(PROJECT_ROOT / "data" / "telco_churn.csv")
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, model_path)

        from fastapi.testclient import TestClient

        from api.main import app, load_model

        load_model.cache_clear()
        cls.client = TestClient(app)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["model_loaded"])

    def test_predict(self):
        response = self.client.post("/predict", json=DEFAULT_CUSTOMER)
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertGreaterEqual(payload["churn_probability"], 0.0)
        self.assertLessEqual(payload["churn_probability"], 1.0)
        self.assertIn(payload["risk_level"], {"low", "medium", "high"})

    def test_predict_rejects_invalid_payload(self):
        response = self.client.post("/predict", json={"tenure": 12})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
