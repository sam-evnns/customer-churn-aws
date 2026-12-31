"""Standalone inference using the existing serialized serving pipeline."""

import pandas as pd

from src.schemas import CustomerInput


def predict_customer(features, model, metadata):
    """Validate and score one customer with the same contract as the API."""
    customer = CustomerInput.model_validate(features)
    feature_frame = pd.DataFrame(
        [customer.model_dump(by_alias=True)],
        columns=metadata["features"],
    )
    probability = float(model.predict_proba(feature_frame)[0, 1])
    threshold = float(metadata["classification_threshold"])
    return {
        "churn_probability": probability,
        "prediction": "Churn" if probability >= threshold else "Stay",
        "threshold": threshold,
        "model_version": metadata["model_version"],
    }
