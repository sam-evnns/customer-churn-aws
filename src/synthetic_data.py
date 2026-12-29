import random
import math
import json
from datetime import datetime, timezone


def generate_customer(rng, scenario="baseline"):

    # Customer demographics
    gender = rng.choice(["Male", "Female"])
    senior = rng.choices(["No", "Yes"], [0.84, 0.16])[0]
    partner = rng.choices(["No", "Yes"], [0.52, 0.48])[0]

    dependents = rng.choices(
        ["No", "Yes"],
        [0.55, 0.45] if partner == "Yes" else [0.85, 0.15]
    )[0]

    # Contract and tenure
    contract_weights = (
        [0.85, 0.08, 0.07]
        if scenario == "contract_drift"
        else [0.55, 0.21, 0.24]
    )

    contract = rng.choices(
        ["Month-to-month", "One year", "Two year"],
        contract_weights
    )[0]

    tenure_ranges = {
        "Month-to-month": (1, 72),
        "One year": (1, 72),
        "Two year": (1, 72)
    }

    tenure = round(rng.triangular(
        *tenure_ranges[contract],
        {
            "Month-to-month": 3,
            "One year": 35,
            "Two year": 65
        }[contract]
    ))

    # Phone services
    phone = rng.choices(["Yes", "No"], [0.90, 0.10])[0]

    multiple_lines = (
        rng.choice(["Yes", "No"])
        if phone == "Yes"
        else "No phone service"
    )

    # Internet services
    internet = rng.choices(
        ["DSL", "Fiber optic", "No"],
        [0.34, 0.44, 0.22]
    )[0]

    if phone == "No" and internet == "No":
        internet = "DSL"

    def internet_addon(probability):
        if internet == "No":
            return "No internet service"

        return "Yes" if rng.random() < probability else "No"

    security = internet_addon(0.38)
    backup = internet_addon(0.44)
    protection = internet_addon(0.44)
    support = internet_addon(0.38)
    streaming_tv = internet_addon(0.50)
    streaming_movies = internet_addon(0.50)

    # Billing
    paperless = rng.choices(["Yes", "No"], [0.59, 0.41])[0]

    payment = rng.choices(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ],
        [0.34, 0.23, 0.22, 0.21]
    )[0]

    # Estimate charges based on subscribed services
    monthly = 20 if phone == "Yes" else 0

    if multiple_lines == "Yes":
        monthly += 5

    if internet == "DSL":
        monthly += 30
    elif internet == "Fiber optic":
        monthly += 55

    for service in [security, backup, protection, support]:
        if service == "Yes":
            monthly += 5

    for service in [streaming_tv, streaming_movies]:
        if service == "Yes":
            monthly += 10

    monthly += rng.uniform(-3, 3)

    if scenario == "price_drift":
        monthly *= 1.15

    monthly = round(max(18, min(monthly, 120)), 2)

    total = round(
        monthly * tenure * rng.uniform(0.90, 1.10),
        2
    )

    return {
        "Gender": gender,
        "Senior Citizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "Tenure Months": tenure,
        "Phone Service": phone,
        "Multiple Lines": multiple_lines,
        "Internet Service": internet,
        "Online Security": security,
        "Online Backup": backup,
        "Device Protection": protection,
        "Tech Support": support,
        "Streaming TV": streaming_tv,
        "Streaming Movies": streaming_movies,
        "Contract": contract,
        "Paperless Billing": paperless,
        "Payment Method": payment,
        "Monthly Charges": monthly,
        "Total Charges": total
    }


def generate_churn_label(customer, rng):

    # Independent statistical simulation
    z = -1.6

    if customer["Contract"] == "Month-to-month":
        z += 1.1
    elif customer["Contract"] == "Two year":
        z -= 0.8

    z -= 0.025 * customer["Tenure Months"]

    z += 0.012 * (customer["Monthly Charges"] - 65)

    if customer["Tech Support"] == "No":
        z += 0.55

    if customer["Online Security"] == "No":
        z += 0.40

    if customer["Dependents"] == "Yes":
        z -= 0.40

    if customer["Payment Method"] == "Electronic check":
        z += 0.35

    if customer["Internet Service"] == "Fiber optic":
        z += 0.30

    # Introduce unobserved customer behavior
    z += rng.gauss(0, 0.5)

    probability = 1 / (1 + math.exp(-z))

    return int(rng.random() < probability)


def generate_batch(
    n=100,
    seed=None,
    batch_id=None,
    scenario="baseline"
):

    rng = random.Random(seed)

    if batch_id is None:
        batch_id = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S%f"
        )

    records = []

    for i in range(n):

        customer = generate_customer(rng, scenario=scenario)
        label = generate_churn_label(customer, rng)

        records.append({
            "customer_id": f"SYN-{batch_id}-{i+1:04d}",
            "batch_id": batch_id,
            "data_source": "synthetic",
            "actual_churn": label,
            "features": customer
        })

    if scenario == "invalid_inputs":

        invalid_count = n // 10

        invalid_records = rng.sample(
            records, invalid_count
        )

        for i, record in enumerate(invalid_records):

            features = record["features"]
            record["expected_invalid"] = True

            error_type = i % 5

            if error_type == 0:
                features["Tenure Months"] = -10

            elif error_type == 1:
                features["Contract"] = "Invalid contract"

            elif error_type == 2:
                features.pop("Monthly Charges")

            elif error_type == 3:
                features["Monthly Charges"] = -50

            elif error_type == 4:
                features["Internet Service"] = "No"
                features["Streaming TV"] = "Yes"
                
    return records


if __name__ == "__main__":

    batch = generate_batch(n=100, seed=42)

    print("Customers generated:", len(batch))

    churn_rate = sum(
        row["actual_churn"] for row in batch
    ) / len(batch)

    print(f"Synthetic churn rate: {churn_rate:.2%}")

    print("\nExample customer:")
    print(json.dumps(batch[0], indent=4))