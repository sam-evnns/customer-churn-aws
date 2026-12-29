from collections import Counter
from statistics import mean
from src.synthetic_data import generate_batch

for scenario in [
    "baseline",
    "contract_drift",
    "price_drift"
]:

    batch = generate_batch(
        n=10000,
        seed=42,
        scenario=scenario
    )

    contracts = Counter(
        r["features"]["Contract"]
        for r in batch
    )

    monthly_charges = mean(
        r["features"]["Monthly Charges"]
        for r in batch
    )

    churn_rate = mean(
        r["actual_churn"]
        for r in batch
    )

    print(f"\nScenario: {scenario}")
    print("Contracts:", dict(contracts))
    print("Average monthly charges:", round(monthly_charges, 2))
    print("Synthetic churn rate:", round(churn_rate, 4))