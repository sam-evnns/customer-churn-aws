import os
import requests

from src.synthetic_data import generate_batch

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

records = generate_batch(
    n=100,
    seed=42,
    scenario="invalid_inputs"
)

valid_accepted = 0
invalid_rejected = 0
unexpected_results = 0

with requests.Session() as session:

    for record in records:

        response = session.post(
            f"{API_URL}/predict",
            json=record["features"],
            timeout=10
        )

        expected_invalid = record.get(
            "expected_invalid", False
        )

        if expected_invalid and response.status_code == 422:
            invalid_rejected += 1

        elif not expected_invalid and response.status_code == 200:
            valid_accepted += 1

        else:
            unexpected_results += 1

print("Valid records accepted:", valid_accepted)
print("Invalid records rejected:", invalid_rejected)
print("Unexpected results:", unexpected_results)

assert valid_accepted == 90
assert invalid_rejected == 10
assert unexpected_results == 0

print("API validation test passed.")