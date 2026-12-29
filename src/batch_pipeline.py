import argparse
import json
import os
import time
import math
import requests

from datetime import datetime, timezone
from statistics import mean

from src.synthetic_data import generate_batch
from src.cloud_storage import upload_json, download_json
from src.prediction_store import save_batch_predictions


API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)


def process_batch(records, session):

    predictions = []
    errors = []

    for record in records:

        start = time.perf_counter()

        try:
            response = session.post(
                f"{API_URL}/predict",
                json=record["features"],
                timeout=10
            )

            response.raise_for_status()
            result = response.json()

            probability = float(
                result["churn_probability"]
            )

            threshold = float(result["threshold"])

            if not 0 <= probability <= 1:
                raise ValueError("Invalid probability")

            predicted = int(probability >= threshold)
            actual = record["actual_churn"]

            latency = (
                time.perf_counter() - start
            ) * 1000

            predictions.append({
                "prediction_id": record["customer_id"],
                "customer_id": record["customer_id"],
                "batch_id": record["batch_id"],
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "churn_probability": probability,
                "predicted_churn": predicted,
                "actual_churn": actual,
                "correct_prediction": predicted == actual,
                "threshold": threshold,
                "model_version": result["model_version"],
                "latency_ms": round(latency, 3),
                "data_source": record["data_source"]
            })

        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError
        ) as error:

            errors.append({
                "customer_id": record["customer_id"],
                "error": str(error)
            })

    return predictions, errors


def calculate_metrics(predictions, errors, total):

    tp = sum(
        r["predicted_churn"] == 1
        and r["actual_churn"] == 1
        for r in predictions
    )

    tn = sum(
        r["predicted_churn"] == 0
        and r["actual_churn"] == 0
        for r in predictions
    )

    fp = sum(
        r["predicted_churn"] == 1
        and r["actual_churn"] == 0
        for r in predictions
    )

    fn = sum(
        r["predicted_churn"] == 0
        and r["actual_churn"] == 1
        for r in predictions
    )

    count = len(predictions)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    latencies = sorted(
        r["latency_ms"] for r in predictions
    )

    return {
        "records_received": total,
        "successful_predictions": count,
        "failed_predictions": len(errors),
        "success_rate": count / total if total else 0,
        "simulation_accuracy": (
            (tp + tn) / count if count else None
        ),
        "precision": precision if count else None,
        "recall": recall if count else None,
        "f1": f1 if count else None,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "average_latency_ms": (
            mean(latencies) if latencies else None
        ),
        "p95_latency_ms": (
            latencies[math.ceil(0.95 * count) - 1]
            if count else None
        ),
        "average_churn_probability": (
            mean(r["churn_probability"] for r in predictions)
            if count else None
        ),
        "predicted_churn_rate": (
            (tp + fp) / count if count else None
        ),
        "actual_churn_rate": (
            (tp + fn) / count if count else None
        )
    }


def run_pipeline(n=100, seed=42, batch_id=None):

    start = time.perf_counter()

    if batch_id is None:
        batch_id = datetime.now(timezone.utc).strftime(
            "dev-%Y%m%dT%H%M%S%f"
        )

    print(f"Starting batch: {batch_id}")

    # Generate customer data
    records = generate_batch(
        n=n,
        seed=seed,
        batch_id=batch_id
    )

    # Keep development records separate
    for record in records:
        record["data_source"] = "development_test"

    print(f"Generated {len(records)} customers")

    # Store original data in S3
    input_key = f"tests/incoming/{batch_id}.json"

    upload_json(records, input_key)

    print("Uploaded customer batch to S3")

    # Retrieve the batch from S3
    records = download_json(input_key)

    print("Retrieved customer batch from S3")

    # Send customers to the prediction API
    with requests.Session() as session:

        health = session.get(
            f"{API_URL}/health",
            timeout=10
        )

        health.raise_for_status()

        predictions, errors = process_batch(
            records,
            session
        )

    print(f"Successful predictions: {len(predictions)}")
    print(f"Failed predictions: {len(errors)}")

    # Save predictions to DynamoDB
    saved = save_batch_predictions(predictions)

    print(f"Saved {saved} predictions to DynamoDB")

    # Save complete prediction results
    upload_json(
        predictions,
        f"tests/predictions/{batch_id}.json"
    )

    # Calculate performance metrics
    metrics = calculate_metrics(
        predictions,
        errors,
        len(records)
    )

    metrics["batch_id"] = batch_id
    metrics["data_source"] = "development_test"
    metrics["records_saved"] = saved

    metrics["processing_time_seconds"] = round(
        time.perf_counter() - start,
        3
    )

    # Save errors and metrics
    upload_json(
        errors,
        f"tests/errors/{batch_id}.json"
    )

    upload_json(
        metrics,
        f"tests/metrics/{batch_id}.json"
    )

    print("\nBATCH RESULTS")
    print(json.dumps(metrics, indent=4))

    return metrics


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--customers",
        type=int,
        default=100
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if not 1 <= args.customers <= 5000:
        parser.error("Customers must be between 1 and 5000")

    run_pipeline(
        n=args.customers,
        seed=args.seed
    )