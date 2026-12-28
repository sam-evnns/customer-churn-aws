import requests

API_URL = "http://127.0.0.1:8000"

customer = {
    "Gender": "Male",
    "Senior Citizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "Tenure Months": 5,
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "Fiber optic",
    "Online Security": "No",
    "Online Backup": "No",
    "Device Protection": "No",
    "Tech Support": "No",
    "Streaming TV": "Yes",
    "Streaming Movies": "Yes",
    "Contract": "Month-to-month",
    "Paperless Billing": "Yes",
    "Payment Method": "Electronic check",
    "Monthly Charges": 95.5,
    "Total Charges": 477.5
}

response = requests.post(
    f"{API_URL}/predict",
    json=customer,
    timeout=10
)

response.raise_for_status()

result = response.json()

print("Churn Probability:", result["churn_probability"])
print("Prediction:", result["prediction"])
print("Model Version:", result["model_version"])