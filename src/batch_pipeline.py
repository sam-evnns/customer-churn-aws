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
from src.experiment_config import EXPERIMENT_PLAN
from src.drift_monitor import calculate_drift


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

            expected_invalid = record.get(
                "expected_invalid", False
            )

            if expected_invalid:
                errors.append({
                    "customer_id": record["customer_id"],
                    "status_code": response.status_code,
                    "expected_invalid": True,
                    "expected_rejection": (
                        response.status_code == 422
                    ),
                    "error": (
                        "Expected validation rejection"
                        if response.status_code == 422
                        else "Unexpected response to invalid input"
                    )
                })

                continue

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
                "expected_invalid": record.get(
                    "expected_invalid", False
                ),
                "expected_rejection": False,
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


def run_pipeline(
    n=100,
    seed=42,
    batch_id=None,
    scenario="baseline",
    experiment_day=None,
    experiment_id=None
):

    start = time.perf_counter()

    is_experiment = experiment_day is not None

    if is_experiment and not experiment_id:
        raise ValueError("Experiment ID is required")

    if batch_id is None:

        if is_experiment:
            batch_id = (
                f"{experiment_id}-day-{experiment_day:02d}"
            )

        else:
            batch_id = datetime.now(
                timezone.utc
            ).strftime("dev-%Y%m%dT%H%M%S%f")

    prefix = (
        f"experiment/{experiment_id}"
        if is_experiment else "tests"
    )

    data_source = (
        "synthetic_experiment"
        if is_experiment else "development_test"
    )

    print(f"Starting batch: {batch_id}")
    print(f"Scenario: {scenario}")

    records = generate_batch(
        n=n,
        seed=seed,
        batch_id=batch_id,
        scenario=scenario
    )

    for record in records:
        record["data_source"] = data_source

    print(f"Generated {len(records)} customers")

    input_key = f"{prefix}/incoming/{batch_id}.json"

    upload_json(records, input_key)

    records = download_json(input_key)

    drift_metrics = calculate_drift(records)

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

    expected_invalid_count = sum(
        r.get("expected_invalid", False)
        for r in records
    )

    expected_rejections = sum(
        e.get("expected_rejection", False)
        for e in errors
    )

    unexpected_failures = (
        len(errors) - expected_rejections
    )

    valid_count = len(records) - expected_invalid_count

    for prediction in predictions:
        prediction["scenario"] = scenario
        prediction["experiment_day"] = experiment_day
        prediction["experiment_id"] = experiment_id

    saved = save_batch_predictions(predictions)

    upload_json(
        predictions,
        f"{prefix}/predictions/{batch_id}.json"
    )

    metrics = calculate_metrics(
        predictions,
        errors,
        len(records)
    )

    metrics.update({
        "batch_id": batch_id,
        "experiment_id": experiment_id,
        "experiment_day": experiment_day,
        "scenario": scenario,
        "data_source": data_source,
        "records_saved": saved,
        "valid_records": valid_count,
        "expected_invalid_records": expected_invalid_count,
        "expected_rejections": expected_rejections,
        "unexpected_failures": unexpected_failures,
        "valid_request_success_rate": (
            len(predictions) / valid_count
            if valid_count else None
        ),
        "invalid_rejection_rate": (
            expected_rejections / expected_invalid_count
            if expected_invalid_count else None
        ),
        "correct_handling_rate": (
            (len(predictions) + expected_rejections)
            / len(records)
        ),
        "drift": drift_metrics,
        "processing_time_seconds": round(
            time.perf_counter() - start, 3
        )
    })

    upload_json(
        errors,
        f"{prefix}/errors/{batch_id}.json"
    )

    upload_json(
        metrics,
        f"{prefix}/metrics/{batch_id}.json"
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

    parser.add_argument(
        "--scenario",
        choices=[
            "baseline",
            "normal",
            "contract_drift",
            "price_drift",
            "invalid_inputs",
            "high_volume"
        ],
        default="baseline"
    )

    parser.add_argument(
        "--day",
        type=int,
        choices=range(1, 8)
    )

    parser.add_argument(
        "--experiment-id",
        type=str
    )

    args = parser.parse_args()

    if args.day is not None:

        if not args.experiment_id:
            parser.error(
                "--experiment-id is required with --day"
            )

        config = EXPERIMENT_PLAN[args.day]

        run_pipeline(
            n=config["customers"],
            seed=config["seed"],
            scenario=config["scenario"],
            experiment_day=args.day,
            experiment_id=args.experiment_id
        )

    else:

        if not 1 <= args.customers <= 5000:
            parser.error(
                "Customers must be between 1 and 5000"
            )

        run_pipeline(
            n=args.customers,
            seed=args.seed,
            scenario=args.scenario
        )