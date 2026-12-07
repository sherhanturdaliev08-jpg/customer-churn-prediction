"""FastAPI service exposing the trained churn model over HTTP.

Run locally after training (``python src/train.py``):

    pip install -r requirements-api.txt
    uvicorn api.main:app --reload

Endpoints:
    GET  /health   -> service status
    POST /predict  -> churn probability for one customer
"""

import os
from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import predict_customer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", PROJECT_ROOT / "models" / "churn_model.pkl"))

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")


class CustomerFeatures(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def get_model():
    model = load_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not found at {MODEL_PATH}. Run `python src/train.py` first.",
        )
    return model


@app.get("/")
def root() -> dict:
    return {
        "service": "customer-churn-prediction",
        "model_loaded": MODEL_PATH.exists(),
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict")
def predict(customer: CustomerFeatures) -> dict:
    model = get_model()
    features = customer.model_dump()
    # predict_customer expects a plain dict of features; wrap errors from
    # unexpected categorical values into a 422 instead of a 500.
    try:
        return predict_customer(model, features)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
