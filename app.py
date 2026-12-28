import streamlit as st
import pandas as pd
import requests
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

st.set_page_config(
    page_title="Customer Churn Intelligence",
    layout="wide"
)

st.title("Customer Retention Intelligence")
st.caption("Machine Learning Customer Churn Prediction")

# Check API availability
try:
    health = requests.get(
        f"{API_URL}/health",
        timeout=5
    )
    health.raise_for_status()

    st.sidebar.success("Prediction API connected")

except requests.RequestException:
    st.sidebar.error("Prediction API unavailable")

# Dashboard metrics
col1, col2, col3 = st.columns(3)

col1.metric("Customers Analyzed", "7,043")
col2.metric("Validation ROC-AUC", "0.8548")
col3.metric("Model", "XGBoost")

# Customer input form
st.header("Customer Risk Assessment")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Customer Profile")

        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        senior = st.selectbox(
            "Senior Citizen", ["No", "Yes"]
        )

        partner = st.selectbox(
            "Partner", ["No", "Yes"]
        )

        dependents = st.selectbox(
            "Dependents", ["No", "Yes"]
        )

        tenure = st.slider(
            "Tenure Months", 0, 72, 12
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

    with col2:
        st.subheader("Services")

        phone = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        lines = st.selectbox(
            "Multiple Lines", ["No", "Yes"]
        )

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        security = st.selectbox(
            "Online Security", ["No", "Yes"]
        )

        backup = st.selectbox(
            "Online Backup", ["No", "Yes"]
        )

        protection = st.selectbox(
            "Device Protection", ["No", "Yes"]
        )

        support = st.selectbox(
            "Tech Support", ["No", "Yes"]
        )

    with col3:
        st.subheader("Billing & Additional Services")

        streaming_tv = st.selectbox(
            "Streaming TV", ["No", "Yes"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies", ["No", "Yes"]
        )

        paperless = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=75.0
        )

        total = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=900.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )

if submitted:

    customer = {
        "Gender": gender,
        "Senior Citizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "Tenure Months": tenure,
        "Phone Service": phone,
        "Multiple Lines": (
            "No phone service" if phone == "No"
            else lines
        ),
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

    # Ensure service categories are consistent
    if internet == "No":
        for feature in [
            "Online Security",
            "Online Backup",
            "Device Protection",
            "Tech Support",
            "Streaming TV",
            "Streaming Movies"
        ]:
            customer[feature] = "No internet service"

    if tenure == 0:
        customer["Total Charges"] = 0.0

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=customer,
            timeout=10
        )

        response.raise_for_status()
        result = response.json()

        probability = result["churn_probability"]

        st.subheader("Prediction Results")

        st.metric(
            "Estimated Churn Probability",
            f"{probability:.2%}"
        )

        st.progress(probability)

        if result["prediction"] == "Churn":
            st.warning("Customer is classified as at risk.")
        else:
            st.success("Customer is below the risk threshold.")

        st.caption(
            f"Classification threshold: "
            f"{result['threshold']:.0%} | "
            f"Model version: {result['model_version']}"
        )

    except requests.RequestException as e:
        st.error(f"Prediction request failed: {e}")

# Feature importance
st.divider()
st.header("Model Feature Importance")

importance = pd.read_csv(
    BASE_DIR / "reports" / "feature_importance.csv"
)

st.bar_chart(
    importance.head(10),
    x="Feature",
    y="Importance",
    horizontal=True
)

st.caption(
    "Permutation importance measured on validation data."
)

# Customer segment analytics
st.divider()
st.header("Customer Segment Analysis")

df = pd.read_csv(
    BASE_DIR / "data" / "telco_cleaned.csv"
)

segment = st.selectbox(
    "Analyze churn by",
    [
        "Contract",
        "Internet Service",
        "Payment Method",
        "Tech Support",
        "Dependents"
    ]
)

segment_data = (
    df.groupby(segment)["Churn Value"]
    .agg(["mean", "count"])
    .reset_index()
)

segment_data["Churn Rate (%)"] = (
    segment_data["mean"] * 100
)

st.bar_chart(
    segment_data,
    x=segment,
    y="Churn Rate (%)"
)

st.dataframe(
    segment_data[
        [segment, "Churn Rate (%)", "count"]
    ],
    hide_index=True
)

st.caption(
    "Historical descriptive analysis of the full dataset, "
    "not an estimate of model performance."
)