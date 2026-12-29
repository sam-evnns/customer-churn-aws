from statistics import mean
from collections import Counter


BASELINE = {
    "month_to_month_rate": 0.5482,
    "average_monthly_charges": 69.95
}


def calculate_drift(records):

    valid_records = [
        r["features"]
        for r in records
        if not r.get("expected_invalid", False)
    ]

    if not valid_records:
        return {"status": "no_valid_records"}

    count = len(valid_records)

    contracts = Counter(
        r["Contract"] for r in valid_records
    )

    month_to_month_rate = (
        contracts["Month-to-month"] / count
    )

    average_monthly_charges = mean(
        r["Monthly Charges"]
        for r in valid_records
    )

    contract_change = (
        month_to_month_rate
        - BASELINE["month_to_month_rate"]
    )

    price_change = (
        average_monthly_charges
        / BASELINE["average_monthly_charges"]
        - 1
    )

    return {
        "valid_records_analyzed": count,
        "contract_distribution": {
            k: v / count
            for k, v in contracts.items()
        },
        "month_to_month_rate": month_to_month_rate,
        "average_monthly_charges": average_monthly_charges,
        "contract_change_percentage_points": (
            contract_change * 100
        ),
        "price_change_percent": price_change * 100,
        "contract_drift_detected": (
            abs(contract_change) >= 0.10
        ),
        "price_drift_detected": (
            abs(price_change) >= 0.10
        )
    }