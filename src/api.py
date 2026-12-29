from fastapi import FastAPI, HTTPException
from pathlib import Path
from src.schemas import CustomerInput
import pandas as pd
import joblib
import json

# Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the trained model
model = joblib.load(
    BASE_DIR / "models" / "churn_model.joblib"
)

# Load model metadata
with open(BASE_DIR / "models" / "model_metadata.json") as f:
    metadata = json.load(f)

threshold = metadata["classification_threshold"]
features = metadata["features"]

app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Customer Churn API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_version": metadata["model_version"]
    }


@app.get("/model-info")
def model_info():
    return metadata


@app.post("/predict")
def predict(customer: CustomerInput):

    try:
        customer_df = pd.DataFrame(
            [customer.model_dump(by_alias=True)],
            columns=features
        )

        probability = float(
            model.predict_proba(customer_df)[0, 1]
        )

    except (ValueError, TypeError) as e:
        raise HTTPException(
            status_code=422,
            detail="Invalid customer feature values"
        ) from e

    return {
        "churn_probability": probability,
        "prediction": (
            "Churn" if probability >= threshold
            else "Stay"
        ),
        "threshold": threshold,
        "model_version": metadata["model_version"]
    }