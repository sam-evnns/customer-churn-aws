import argparse
import fcntl
import json
import re

from pathlib import Path
from botocore.exceptions import ClientError

from src.batch_pipeline import run_pipeline
from src.cloud_storage import download_json
from src.experiment_config import EXPERIMENT_PLAN


def run_experiment_day(day, experiment_id):

    if day not in EXPERIMENT_PLAN:
        raise ValueError("Invalid experiment day")

    if not re.fullmatch(
        r"[a-zA-Z0-9-]{1,40}", experiment_id
    ):
        raise ValueError("Invalid experiment ID")

    batch_id = f"{experiment_id}-day-{day:02d}"

    metrics_key = (
        f"experiment/{experiment_id}/metrics/"
        f"{batch_id}.json"
    )

    lock_dir = Path.home() / ".churn-locks"
    lock_dir.mkdir(exist_ok=True)

    lock_path = lock_dir / f"{batch_id}.lock"

    with open(lock_path, "a") as lock:

        try:
            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError:
            raise RuntimeError(
                f"Batch already running: {batch_id}"
            )

        # Check whether this batch already completed
        try:
            existing = download_json(metrics_key)

        except ClientError as error:

            code = error.response["Error"]["Code"]

            if code not in ("NoSuchKey", "404"):
                raise

        else:
            if (
                existing["unexpected_failures"] == 0
                and existing["correct_handling_rate"] == 1.0
                and existing["records_saved"]
                == existing["valid_records"]
            ):
                print(f"Already completed: {batch_id}")
                return existing

        config = EXPERIMENT_PLAN[day]

        metrics = run_pipeline(
            n=config["customers"],
            seed=config["seed"],
            scenario=config["scenario"],
            experiment_day=day,
            experiment_id=experiment_id
        )

        if (
            metrics["unexpected_failures"] != 0
            or metrics["correct_handling_rate"] != 1.0
            or metrics["records_saved"]
            != metrics["valid_records"]
        ):
            raise RuntimeError(
                "Experiment batch did not complete correctly"
            )

        return metrics


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--day",
        type=int,
        choices=range(1, 8),
        required=True
    )

    parser.add_argument(
        "--experiment-id",
        required=True
    )

    args = parser.parse_args()

    result = run_experiment_day(
        args.day,
        args.experiment_id
    )

    print(json.dumps(result, indent=2))