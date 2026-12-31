import json
import os
from pathlib import Path

import joblib
import altair as alt
import pandas as pd
import requests
import streamlit as st
from src.local_predictor import predict_customer

BASE_DIR = Path(__file__).resolve().parent
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
BUCKET = os.getenv("S3_BUCKET", "sam-evnns-churn-data")
PREFIX = "experiment/production-001/metrics/"
PLAN = [(1, 1000, "Baseline"), (2, 1000, "Normal operations"),
        (3, 1000, "Contract drift"), (4, 1000, "Price drift"),
        (5, 1000, "Invalid inputs"), (6, 5000, "High volume"),
        (7, 1000, "Return to baseline")]

st.set_page_config(page_title="Retention Intelligence", page_icon="◈", layout="wide")
st.markdown("""<style>
html, body, [class*="css"] {font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
h1,h2,h3 {font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; letter-spacing:-.045em;font-weight:650}
.block-container {padding-top:3.2rem; max-width:1320px}
[data-testid="stMetric"] {background:#fff;border:1px solid #e9e9ed;padding:22px 24px;border-radius:20px;box-shadow:0 2px 12px rgba(20,30,45,.035)}
[data-testid="stSidebar"] {background:#f5f5f7;border-right:1px solid #e8e8eb}
[data-testid="stSidebar"] *, [data-testid="stSidebar"] p, [data-testid="stSidebar"] label {color:#17283b !important}
[data-testid="stMetric"] {color:#17283b !important}
[data-testid="stMetric"] label, [data-testid="stMetric"] label *, [data-testid="stMetricValue"], [data-testid="stMetricValue"] *, [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {color:#17283b !important; opacity:1 !important}
.eyebrow {color:#6e6e73;font-size:.75rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
.hero {background:linear-gradient(145deg,#f7f8fa 0%,#e9eff5 100%);color:#1d1d1f;padding:54px 48px 50px;border-radius:28px;margin:12px 0 28px;text-align:center;border:1px solid #eef0f3}
.hero {background:radial-gradient(circle at 18% 15%,rgba(255,255,255,.95),transparent 31%),linear-gradient(130deg,#d8efff 0%,#e7e0ff 48%,#ffe5d7 100%);}
.hero h1 {color:#1d1d1f;margin:16px auto 18px;max-width:950px;font-size:clamp(2.8rem,6vw,5.2rem);line-height:1.02;font-weight:700;letter-spacing:-.065em}
.hero p {color:#55565a;max-width:720px;margin:0 auto;font-size:1.18rem;line-height:1.55}
.muted {color:#6e6e73}
[data-testid="stHorizontalBlock"] {gap:1rem}
[data-testid="stMetricLabel"] {font-size:.92rem}
[data-testid="stMetricValue"] {font-size:2rem;font-weight:650;letter-spacing:-.04em}
div.stButton > button, div.stFormSubmitButton > button {border-radius:999px;padding:.62rem 1.2rem;font-weight:600}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {border-radius:12px}
section[data-testid="stSidebar"] [role="radiogroup"] label {padding:.42rem .55rem;border-radius:9px}
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"], [data-testid="stGraphVizChart"], [data-testid="stGraphVizChart"] > div {width:100% !important;max-width:100% !important;overflow-x:hidden !important;overflow-y:hidden !important;}
[data-testid="stVegaLiteChart"] canvas, [data-testid="stVegaLiteChart"] svg, [data-testid="stGraphVizChart"] svg {max-width:100% !important;height:auto}
[data-testid="stVegaLiteChart"] .vega-embed, [data-testid="stArrowVegaLiteChart"] .vega-embed {width:100% !important;max-width:100% !important;overflow:hidden !important}
.flow-card {border:1px solid #e6e8ec;background:linear-gradient(145deg,#fff,#f7f9fc);border-radius:22px;padding:22px 24px;height:100%;box-shadow:0 8px 28px rgba(22,38,58,.055)}
.flow-step {display:inline-block;background:#e8f4ff;color:#1769aa;padding:5px 10px;border-radius:999px;font-size:.72rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase}
.flow-arrow {color:#8b96a5;font-size:1.5rem;text-align:center;padding:8px}
.arch-panel {background:linear-gradient(135deg,#102842,#234d6a);color:#fff;border-radius:24px;padding:28px;margin:18px 0}
.arch-panel h3,.arch-panel p {color:#fff}
.service-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:14px;margin:18px 0}
.service-tile {background:#fff;border:1px solid #e8ebef;border-radius:18px;padding:18px;box-shadow:0 4px 18px rgba(22,38,58,.04)}
.service-tile strong {display:block;margin-bottom:6px;color:#1d1d1f}
.service-tile span {color:#6e6e73;font-size:.92rem;line-height:1.4}
</style>""", unsafe_allow_html=True)

@st.cache_data(ttl=90, show_spinner=False)
def load_reports(source):
    if source == "Archived local files":
        archive_dir = BASE_DIR / "reports" / "experiment" / "production-001" / "metrics"
        reports = {}
        if not archive_dir.is_dir():
            return reports, f"Archive directory not found: {archive_dir}"
        for path in sorted(archive_dir.glob("*.json")):
            try:
                value = json.loads(path.read_text())
                day = value.get("experiment_day")
                if day is None:
                    import re
                    match = re.search(r"day-(\d{2})\.json$", path.name)
                    day = int(match.group(1)) if match else None
                if day is not None and 1 <= int(day) <= 7:
                    reports[int(day)] = value
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                continue
        return reports, None
    try:
        import boto3
        client = boto3.client("s3", region_name=os.getenv("AWS_REGION", "us-east-2"))
        pager = client.get_paginator("list_objects_v2")
        keys = [o["Key"] for page in pager.paginate(Bucket=BUCKET, Prefix=PREFIX)
                for o in page.get("Contents", []) if o["Key"].endswith(".json")]
        reports = {}
        for key in keys:
            try:
                body = client.get_object(Bucket=BUCKET, Key=key)["Body"].read()
                value = json.loads(body)
                day = value.get("experiment_day")
                if day is None:
                    import re
                    match = re.search(r"day-(\d{2})\.json$", key)
                    day = int(match.group(1)) if match else None
                if day:
                    reports[int(day)] = value
            except (ValueError, TypeError):
                continue
        return reports, None
    except Exception as exc:
        return {}, f"S3 report access unavailable ({type(exc).__name__}). Configure an IAM role or AWS profile with list/get access to this prefix."

def summarize_experiment(reports):
    """Aggregate from counts and summed confusion matrices, never daily rates."""
    count_fields = ("records_received", "successful_predictions", "failed_predictions",
                    "expected_invalid_records", "expected_rejections", "unexpected_failures",
                    "true_positives", "true_negatives", "false_positives", "false_negatives")
    totals = {key: sum(int(r.get(key, 0) or 0) for r in reports.values()) for key in count_fields}
    tp, tn, fp, fn = (totals[k] for k in ("true_positives", "true_negatives", "false_positives", "false_negatives"))
    classified = tp + tn + fp + fn
    totals["confusion_available"] = all(
        all(k in r for k in ("true_positives", "true_negatives", "false_positives", "false_negatives"))
        for r in reports.values()
    ) and bool(reports)
    totals["accuracy"] = (tp + tn) / classified if totals["confusion_available"] and classified else None
    totals["precision"] = (tp / (tp + fp) if tp + fp else 0.0) if totals["confusion_available"] and classified else None
    totals["recall"] = (tp / (tp + fn) if tp + fn else 0.0) if totals["confusion_available"] and classified else None
    p, r = totals["precision"], totals["recall"]
    totals["f1"] = (2 * p * r / (p + r)) if p is not None and r is not None and p + r else (0.0 if p == 0 and r == 0 else None)
    totals["valid_request_success_rate"] = (
        totals["successful_predictions"] / max(0, totals["records_received"] - totals["expected_invalid_records"])
        if totals["records_received"] > totals["expected_invalid_records"] else None
    )
    return totals

def fmt(value, suffix="", digits=1):
    return "—" if value is None else f"{value*100:.{digits}f}%{suffix}"

def page_header(kicker, title, description):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="muted">{description}</p>', unsafe_allow_html=True)

def architecture_diagram(filename):
    svg = (BASE_DIR / "docs" / "architecture" / filename).read_text()
    st.image(svg, width="stretch")

@st.cache_resource(show_spinner="Loading the local prediction model…")
def load_local_model():
    return joblib.load(BASE_DIR / "models" / "churn_model.joblib")

def predict_standalone(features):
    return predict_customer(features, load_local_model(), meta)

def check_api_health():
    """Return an accurate health state, including model load and version checks."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=1.5)
        response.raise_for_status()
        health = response.json()
        if health.get("status") != "healthy" or health.get("model_loaded") is not True:
            return False, "API unhealthy"
        if health.get("model_version") != meta["model_version"]:
            return False, f"API model version mismatch ({health.get('model_version', 'unknown')})"
        return True, "API connected"
    except (requests.RequestException, ValueError):
        return False, "API offline · predictions unavailable"

meta = json.loads((BASE_DIR / "models/model_metadata.json").read_text())

with st.sidebar:
    st.markdown("## ◈ Retention\n**INTELLIGENCE**")
    page = st.radio("Workspace", ["Overview", "Customer Risk Assessment", "Model Analytics", "Production Monitoring", "Cloud Architecture"], label_visibility="collapsed")
    experiment_options = ["Archived local files", "Live S3"]
    prediction_options = ["Standalone model", "FastAPI service"]
    experiment_default = os.getenv("EXPERIMENT_SOURCE", experiment_options[0])
    prediction_default = os.getenv("PREDICTION_ENGINE", prediction_options[0])
    experiment_index = experiment_options.index(experiment_default) if experiment_default in experiment_options else 0
    prediction_index = prediction_options.index(prediction_default) if prediction_default in prediction_options else 0
    experiment_source = st.selectbox("Experiment data", experiment_options, index=experiment_index)
    prediction_engine = st.selectbox("Prediction engine", prediction_options, index=prediction_index)
    st.divider()
    st.caption("MODEL API")
    api_is_healthy, api_status = check_api_health()
    (st.success if api_is_healthy else st.warning)(api_status)
    st.caption(f"Prediction mode: {prediction_engine}")
    st.caption("Model v" + json.loads((BASE_DIR / "models/model_metadata.json").read_text()).get("model_version", "unknown"))

test = pd.read_csv(BASE_DIR / "reports/test_metrics.csv", index_col=0, header=None).iloc[:, 0].to_dict()
comparison = pd.read_csv(BASE_DIR / "reports/model_comparison.csv")
importance = pd.read_csv(BASE_DIR / "reports/feature_importance.csv")

if page == "Overview":
    st.markdown('<div class="hero"><div class="eyebrow">CUSTOMER RETENTION ANALYTICS</div><h1>See risk earlier.<br>Make retention measurable.</h1><p>A practical churn intelligence workspace connecting customer-level predictions, model evidence, and a seven-day monitored AWS experiment.</p></div>', unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric("Held-out ROC–AUC", f"{test['ROC-AUC']:.3f}", "Historical test set")
    c[1].metric("Test F1", f"{test['F1']:.3f}", "Threshold 0.34")
    c[2].metric("Held-out test accuracy", f"{test['Accuracy']:.3f}", "Threshold 0.34")
    reports, err = load_reports(experiment_source)
    summary = summarize_experiment(reports)
    processed = summary["records_received"]
    observed_value = f"{processed:,}" if reports else ("Unavailable" if err else "Not available")
    c[3].metric("Observed records", observed_value, f"{len(reports)} of 7 reports found")
    if reports:
        completed = list(reports.values())
        reliability = summary["valid_request_success_rate"]
        latencies = [x["p95_latency_ms"] for x in completed if x.get("p95_latency_ms") is not None]
        x, y = st.columns(2)
        x.metric("Valid request success", f"{reliability:.1%}" if reliability is not None else "Unavailable", "Weighted by valid records")
        y.metric("Mean p95 inference latency", f"{sum(latencies)/len(latencies):.1f} ms" if latencies else "—", "Completed synthetic batches")
    st.subheader("The business problem")
    st.write("Customer churn reduces recurring revenue and raises replacement costs. This platform estimates individual churn risk so retention teams can prioritize outreach, while the monitoring view makes system behavior and data quality visible.")
    st.subheader("Live experiment progress")
    st.progress(len(reports) / 7, text=f"{len(reports)} of 7 daily reports available · {processed:,} of 11,000 planned records reported" if reports else (f"Experiment source unavailable · {experiment_source}" if err else f"No reports in {experiment_source}"))
    st.caption(f"Current source: {experiment_source}. Only completed reports contribute to totals. Synthetic experiment scores are not real-world performance claims.")
    if err: st.warning(err)

elif page == "Customer Risk Assessment":
    page_header("DECISION SUPPORT", "Customer risk assessment", "Enter a customer profile to estimate churn probability with the deployed prediction API.")
    with st.form("customer_form"):
        st.subheader("Customer profile")
        a,b,c = st.columns([1,1.15,1], gap="large")
        with a: st.markdown("#### Profile & contract")
        with b: st.markdown("#### Services")
        with c: st.markdown("#### Billing & support")
        gender=a.selectbox("Gender",["Female","Male"]); senior=a.selectbox("Senior citizen",["No","Yes"])
        partner=a.selectbox("Partner",["No","Yes"]); dependents=a.selectbox("Dependents",["No","Yes"])
        tenure=a.slider("Tenure (months)",0,72,12); contract=a.selectbox("Contract",["Month-to-month","One year","Two year"])
        phone=b.selectbox("Phone service",["Yes","No"]); lines=b.selectbox("Multiple lines",["No","Yes"]); internet=b.selectbox("Internet service",["Fiber optic","DSL","No"])
        security=b.selectbox("Online security",["No","Yes"]); backup=b.selectbox("Online backup",["No","Yes"])
        tv=b.selectbox("Streaming TV",["No","Yes"]); movies=b.selectbox("Streaming movies",["No","Yes"])
        protection=c.selectbox("Device protection",["No","Yes"]); support=c.selectbox("Tech support",["No","Yes"])
        paperless=c.selectbox("Paperless billing",["Yes","No"]); payment=c.selectbox("Payment method",["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
        monthly=c.number_input("Monthly charges ($)",min_value=0.0,value=75.0); total=c.number_input("Total charges ($)",min_value=0.0,value=900.0)
        submitted=st.form_submit_button("Assess churn risk", type="primary", width="stretch")
    if submitted:
        features={"Gender":gender,"Senior Citizen":senior,"Partner":partner,"Dependents":dependents,"Tenure Months":tenure,"Phone Service":phone,"Multiple Lines":"No phone service" if phone=="No" else lines,"Internet Service":internet,"Online Security":security if internet!="No" else "No internet service","Online Backup":backup if internet!="No" else "No internet service","Device Protection":protection if internet!="No" else "No internet service","Tech Support":support if internet!="No" else "No internet service","Streaming TV":tv if internet!="No" else "No internet service","Streaming Movies":movies if internet!="No" else "No internet service","Contract":contract,"Paperless Billing":paperless,"Payment Method":payment,"Monthly Charges":monthly,"Total Charges":0.0 if tenure==0 else total}
        try:
            if prediction_engine == "Standalone model":
                result = predict_standalone(features)
            else:
                if not api_is_healthy:
                    raise RuntimeError(f"{api_status}. Select Standalone model to predict without the API.")
                response=requests.post(f"{API_URL}/predict",json=features,timeout=10)
                response.raise_for_status()
                result=response.json()
            p=float(result["churn_probability"])
            st.subheader("Assessment result")
            risk_color = "#c94c65" if result["prediction"] == "Churn" else "#168568"
            st.markdown(f'<div style="background:linear-gradient(120deg,#fff,#f4f8fc);border:1px solid #e4e9ef;border-left:7px solid {risk_color};border-radius:20px;padding:22px 26px;margin:8px 0 16px"><div style="font-size:.8rem;color:#6e6e73;font-weight:700;letter-spacing:.1em;text-transform:uppercase">Estimated churn probability</div><div style="font-size:2.6rem;font-weight:700;color:#17283b;letter-spacing:-.04em">{p:.1%}</div><div style="font-size:1.15rem;font-weight:650;color:{risk_color}">{result["prediction"]} classification · threshold 34%</div></div>', unsafe_allow_html=True)
            st.progress(p, text="Probability scale · 0% to 100%")
            st.caption(f"The model returns a probability. At the fixed classification threshold of 0.34 (34%), scores at or above the threshold are classified as churn. Model version: {result['model_version']}. This supports prioritization; it is not a certainty about an individual customer.")
        except (requests.RequestException, RuntimeError, ValueError, TypeError, KeyError) as exc: st.error(f"Prediction failed: {exc}")
    else: st.info("Choose standalone mode to predict from the bundled model, or FastAPI service to use the API. No customer data is saved by this page.")

elif page == "Model Analytics":
    page_header("MODEL EVIDENCE", "Performance & drivers", "Historical held-out evaluation and validation-based feature analysis are shown as separate evidence sources.")
    st.info("Held-out test metrics below use the production classification threshold of 0.34 where threshold-dependent. ROC–AUC and average precision are threshold-independent.")
    st.markdown(f"**Evaluation source:** cleaned IBM Telco customer churn dataset · stratified 70/15/15 train/validation/test split (`random_state=42`) · **held-out test rows: 1,057** · threshold selected on validation data: **0.34**. The notebook then evaluated the untouched test split at that threshold.")
    percent_cols={x:"{:.1%}" for x in ("Accuracy","Precision","Recall","F1","ROC-AUC","Average Precision") if x in comparison.columns}
    st.dataframe(comparison.rename(columns={"Model":"Model variant"}).style.format(percent_cols), hide_index=True, width="stretch")
    st.caption("Model comparison rows are from the 1,056-row validation set. Threshold-dependent classification metrics use each estimator's default `predict()` cutoff (0.50 for these binary classifiers), not the production threshold. Validation ROC–AUC ranks score separation without selecting a cutoff. The final held-out test ROC–AUC of 0.8592 is measured once on separate, untouched 1,057 test rows; the validation tuned-XGBoost ROC–AUC is 0.8548.")
    st.subheader("Selected XGBoost · held-out test")
    cols=st.columns(4)
    for col,key in zip(cols,["Accuracy","Precision","Recall","F1"]): col.metric(key,f"{test[key]:.1%}","Threshold 0.34")
    st.metric("ROC–AUC",f"{test['ROC-AUC']:.1%}","Threshold independent")
    st.subheader("Feature importance")
    importance_top=importance.sort_values("Importance",ascending=False).head(12)
    importance_chart=(alt.Chart(importance_top).mark_bar().encode(
        x=alt.X("Importance:Q",title="Permutation importance"),
        y=alt.Y("Feature:N",sort=alt.SortField(field="Importance",order="descending"),title=None),
        tooltip=[alt.Tooltip("Feature:N"),alt.Tooltip("Importance:Q",format=".4f")],
    ).properties(height=380))
    st.altair_chart(importance_chart,width="stretch",alt="Permutation feature importance, ordered from highest to lowest")
    st.caption("Permutation importance measured on validation data. It is not a held-out test metric.")
    st.subheader("Exploratory churn patterns")
    try:
        df=pd.read_csv(BASE_DIR/"data/telco_cleaned.csv")
        segment=st.selectbox("Group customers by",["Contract","Internet Service","Payment Method","Tech Support","Dependents"])
        summary=df.groupby(segment)["Churn Value"].agg(churn_rate="mean",customers="count").reset_index(); summary["Churn rate (%)"]=summary.pop("churn_rate")*100
        st.bar_chart(summary.set_index(segment)["Churn rate (%)"],height=320); st.dataframe(summary,hide_index=True,width="stretch")
        st.caption("Descriptive rates from the historical dataset; not model performance or experiment data.")
    except (FileNotFoundError,KeyError): st.info("The cleaned dataset is not included in this frontend build.")

elif page == "Production Monitoring":
    source_description = "private S3 bucket via IAM" if experiment_source == "Live S3" else "local archived JSON files; no AWS credentials required"
    page_header("PRODUCTION-001", "Experiment monitoring", f"Current source: {experiment_source} · {source_description}.")
    reports,err=load_reports(experiment_source)
    if err: st.warning(f"{experiment_source} unavailable. {err}")
    elif not reports: st.info(f"{experiment_source} is selected, but no daily report files are available. Record metrics are not being treated as zero.")
    rows=[]
    for day,n,scenario in PLAN:
        r=reports.get(day,{})
        status = "Unknown" if err else ("Complete" if r else "Pending")
        rows.append({"Day":day,"Scenario":r.get("scenario",scenario),"Status":status,"Received":r.get("records_received"),"Successful":r.get("successful_predictions"),"Throughput (records/s)":(r.get("records_received",0)/r.get("processing_time_seconds",1) if r and r.get("processing_time_seconds") else None),"Accuracy":r.get("simulation_accuracy"),"Precision":r.get("precision"),"Recall":r.get("recall"),"F1":r.get("f1"),"p95 latency (ms)":r.get("p95_latency_ms"),"Predicted churn":r.get("predicted_churn_rate"),"Simulated churn":r.get("actual_churn_rate")})
    frame=pd.DataFrame(rows); complete=frame[frame.Status=="Complete"]
    pending_count = sum(row["Status"] == "Pending" for row in rows)
    a,b,c=st.columns(3); a.metric("Completed days",f"{len(complete)} / 7" if not err else "Unknown"); b.metric("Reported customers",f"{int(complete.Received.fillna(0).sum()):,}" if reports else "Not available"); c.metric("Pending days",str(pending_count) if not err else "Unknown")
    st.subheader("Cumulative experiment results")
    totals=summarize_experiment(reports)
    m=st.columns(4)
    m[0].metric("Records received",f"{totals['records_received']:,}" if reports else "Not available")
    m[1].metric("Successful predictions",f"{totals['successful_predictions']:,}" if reports else "Not available")
    m[2].metric("Expected invalid",f"{totals['expected_invalid_records']:,}" if reports else "Not available")
    m[3].metric("Unexpected failures",f"{totals['unexpected_failures']:,}" if reports else "Not available")
    if totals["confusion_available"]:
        cm=st.columns(4)
        cm[0].metric("Cumulative accuracy",fmt(totals["accuracy"]))
        cm[1].metric("Cumulative precision",fmt(totals["precision"]))
        cm[2].metric("Cumulative recall",fmt(totals["recall"]))
        cm[3].metric("Cumulative F1",fmt(totals["f1"]))
        st.caption(f"Computed from summed confusion counts across {len(reports)} completed report(s): TP {totals['true_positives']:,} · TN {totals['true_negatives']:,} · FP {totals['false_positives']:,} · FN {totals['false_negatives']:,}. Daily rates are not averaged.")
    elif reports:
        st.caption("Cumulative classification metrics are unavailable because one or more reports do not contain confusion-matrix counts.")
    table_formats={
        "Day":"{:,.0f}", "Received":"{:,.0f}", "Successful":"{:,.0f}",
        "Throughput (records/s)":"{:.2f}", "p95 latency (ms)":"{:.2f}",
        **{k:"{:.2%}" for k in ["Accuracy","Precision","Recall","F1","Predicted churn","Simulated churn"]},
    }
    st.dataframe(frame.style.format(table_formats,na_rep="—"),hide_index=True,width="stretch")
    if not complete.empty:
        st.subheader("Daily quality and performance")
        st.line_chart(complete.set_index("Day")[["Accuracy","Precision","Recall","F1"]],height=320)
        st.subheader("p95 API latency")
        st.line_chart(complete.set_index("Day")[["p95 latency (ms)"]],height=280)
        st.subheader("Batch throughput")
        st.line_chart(complete.set_index("Day")[["Throughput (records/s)"]],height=280)
        st.subheader("Predicted vs simulated churn")
        st.line_chart(complete.set_index("Day")[["Predicted churn","Simulated churn"]],height=320)
        st.subheader("Daily report detail")
        selected=st.selectbox("Inspect a completed day",complete.Day.tolist(),format_func=lambda d:f"Day {d} · {PLAN[d-1][2]}")
        detail=reports[int(selected)]
        st.json(detail)
        drift=detail.get("drift")
        if drift is not None: st.subheader("Data drift"); st.json(drift)
        st.subheader("Input validation & reliability")
        x,y,z=st.columns(3); x.metric("Expected invalid records",detail.get("expected_invalid_records",0)); y.metric("Expected rejections",detail.get("expected_rejections",0)); z.metric("Unexpected failures",detail.get("unexpected_failures",0))
        st.caption("Expected validation rejections are tracked separately from unexpected failures. Pending days have no metrics displayed.")
    elif not err: st.info("No completed daily reports were found. The page does not generate or estimate experiment metrics.")
    st.caption(f"Source: s3://{BUCKET}/{PREFIX} · refreshed every 90 seconds" if experiment_source == "Live S3" else f"Source directory: {BASE_DIR / 'reports/experiment/production-001/metrics'} · refresh after files are added")

else:
    page_header("SYSTEM MAP · AWS", "How the platform works", "Model development, interactive inference, and automated monitoring are distinct flows with clear handoffs.")
    st.markdown('<div class="arch-panel"><span class="flow-step">01 · Machine learning development lifecycle</span><h3>How the serving model was built</h3><p>Model selection and threshold tuning use training and validation data. The held-out test set is reserved for final evaluation.</p></div>',unsafe_allow_html=True)
    architecture_diagram("ml-development-lifecycle.svg")
    st.download_button("Download lifecycle SVG",(BASE_DIR/"docs/architecture/ml-development-lifecycle.svg").read_bytes(),file_name="ml-development-lifecycle.svg",mime="image/svg+xml")
    st.markdown('<div class="arch-panel"><span class="flow-step">02 · Cloud application architecture</span><h3>How a user request reaches the model</h3><p>This is the current SSH-tunnel deployment path. Public HTTPS access has not been configured.</p></div>',unsafe_allow_html=True)
    architecture_diagram("cloud-application-architecture.svg")
    st.caption("The frontend reads private S3 metrics using IAM credentials from the EC2 instance profile. The diagram does not assume a narrower policy scope than the attached role actually grants.")
    st.download_button("Download cloud architecture SVG",(BASE_DIR/"docs/architecture/cloud-application-architecture.svg").read_bytes(),file_name="cloud-application-architecture.svg",mime="image/svg+xml")
    st.markdown('<div class="arch-panel"><span class="flow-step">03 · Automated MLOps pipeline</span><h3>How a scheduled experiment becomes evidence</h3><p>Lambda dispatches a restricted Systems Manager command; EC2 performs generation, inference, evaluation, and persistence.</p></div>',unsafe_allow_html=True)
    architecture_diagram("automated-mlops-pipeline.svg")
    st.download_button("Download MLOps pipeline SVG",(BASE_DIR/"docs/architecture/automated-mlops-pipeline.svg").read_bytes(),file_name="automated-mlops-pipeline.svg",mime="image/svg+xml")
    st.subheader("Operational notes")
    st.markdown("- The EC2 experiment runner owns the local execution lock and completed-report check that prevent duplicate runs.\n- Lambda validates the day and experiment ID, then sends the restricted `ChurnRunExperiment` Systems Manager command. EC2 does the ML workload.\n- S3 stores incoming batches, prediction output, errors, and final metrics. DynamoDB stores individual prediction records.\n- CloudWatch receives Lambda/SSM command output and service logs; SNS is the email notification path for operational alarms.\n- Streamlit uses IAM role credentials for S3 reads. The exact effective permissions are determined by the attached instance role and bucket policy.")
    st.link_button("View source on GitHub", "https://github.com/sam-evnns/customer-churn-aws")
