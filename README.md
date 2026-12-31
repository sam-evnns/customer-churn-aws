## Frontend analytics workspace

The Streamlit frontend includes an overview, interactive customer risk assessment, model analytics, production experiment monitoring, and an AWS architecture view. Historical held-out test results, validation feature importance, and synthetic experiment reports are labeled separately.

### Architecture diagrams

The architecture page uses standalone responsive SVGs, also available for GitHub documentation:

![Machine learning development lifecycle](docs/architecture/ml-development-lifecycle.svg)

![Current cloud application architecture](docs/architecture/cloud-application-architecture.svg)

![Automated MLOps pipeline](docs/architecture/automated-mlops-pipeline.svg)

### Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.frontend.txt
streamlit run app.py
```

Standalone customer predictions work without FastAPI or AWS credentials. To test the optional API provider, run `uvicorn src.api:app --reload --port 8000`; set `API_URL` if it runs elsewhere. Production Monitoring defaults to bundled archived reports. Live S3 uses boto3's standard credential chain to read `s3://sam-evnns-churn-data/experiment/production-001/metrics/`. For local AWS access, configure a profile with only the permissions your existing policy actually grants for this prefix. Set `AWS_PROFILE`, `AWS_REGION` (default `us-east-2`), and optionally `S3_BUCKET` as needed. Never put credentials in source files.

### Experiment report sources

Use the **Experiment data** selector in the sidebar to choose **Archived local files** or **Live S3**. Archived mode is the default and reads `reports/experiment/production-001/metrics/*.json` without AWS credentials. Live S3 uses boto3's standard credential chain to read the private bucket. Missing/unavailable reports are shown as unavailable; a completed report with `records_received: 0` is shown as zero. Cumulative accuracy, precision, recall, and F1 are derived from summed TP/TN/FP/FN counts, not averaged daily rates.

### Historical evaluation provenance

The held-out values are from the untouched 1,057-row test split of the cleaned IBM Telco churn dataset in `notebooks/03_model_training.ipynb`. The notebook creates a stratified 70/15/15 train/validation/test split with `random_state=42`, selects the 0.34 threshold using validation data, and evaluates the selected XGBoost on the test set. The resulting test metrics include ROC-AUC 0.8592, F1 0.6559, and accuracy 0.7975. The threshold applies to accuracy, precision, recall, and F1; ROC-AUC is threshold-independent.

`reports/model_comparison.csv` is a separate 1,056-row validation comparison. Its threshold-dependent classification metrics come from each estimator's default `predict()` cutoff (0.50 for these classifiers), while the final held-out test metrics above use the production cutoff of 0.34.

### Prediction modes

The risk assessment offers **Standalone model** and **FastAPI service** modes. Standalone mode loads the unchanged `models/churn_model.joblib`, validates input with the same `CustomerInput` schema used by FastAPI, creates the same ordered feature dataframe, and uses the threshold and model version from `models/model_metadata.json`. The sidebar checks API health, model load status, and model version independently of the selected prediction mode. The serialized model is about 245 KB. Standalone/API parity was checked on representative valid customer profiles.

### Streamlit Community Cloud preparation

The root `requirements.txt` includes the app's pinned `requirements.frontend.txt`. Those versions match the saved model metadata (`python 3.15.3`, scikit-learn 1.10.0, XGBoost 3.5.0, pandas 3.1.2, NumPy 2.5.5). `packages.txt` installs Linux `libgomp1` for XGBoost. In Community Cloud, select Python 3.15 in the app's advanced settings and use `app.py` as the entrypoint. The archived JSON reports, model, model metadata, analytics reports, and diagrams must be committed with the app.

Archived monitoring and standalone predictions do not require AWS credentials or an API service. Live S3 and FastAPI modes are optional and will show unavailable/offline status when their services cannot be reached. Do not add AWS keys to Community Cloud secrets or make the S3 bucket public. Before public hosting, review that the model artifact and repository contents are intended to be public, and confirm current Community Cloud resource and dependency limits. This prepares the repository but does not deploy it.

The local Docker frontend can also run standalone predictions. For the current SSH-tunnel deployment, build only the frontend image, keep S3 private, and do not expose the FastAPI port publicly. No AWS resources are changed by this repository update.
