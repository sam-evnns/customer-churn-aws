from src.synthetic_data import generate_batch
from src.drift_monitor import calculate_drift
import json


for scenario in [
    "baseline",
    "contract_drift",
    "price_drift"
]:

    records = generate_batch(
        n=1000,
        seed=42,
        scenario=scenario
    )

    metrics = calculate_drift(records)

    print(f"\nScenario: {scenario}")
    print(json.dumps(metrics, indent=4))