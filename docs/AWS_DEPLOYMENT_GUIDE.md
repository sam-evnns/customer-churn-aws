# Customer Churn Platform: AWS Build Guide

This guide turns the local churn project into a documented, short-lived AWS portfolio demo. Work through one stage at a time. Each stage explains what we are building, how to tell it is complete, and what cost or security decision it introduces.

## Project goal

Run the Streamlit website and FastAPI model API on AWS, run one synthetic labeled batch each morning for seven days, measure the application and model, and remove billable resources after the experiment. Keep the existing held-out test result as a separate offline benchmark.

## What is already here

- A cleaned IBM Telco churn dataset downloaded from Kaggle, analysis notebooks, reports, and a saved XGBoost preprocessing/model pipeline.
- A FastAPI API in `src/api.py` and a Streamlit app in `app.py`.
- Dockerfiles and a Compose file that start both services locally.
- A training notebook that tunes on training/validation data and evaluates the selected threshold on held-out test data. The checked-in test ROC-AUC is 0.8592; the validation score is a separate result.

The application has been reported to run locally. This guide does not claim that an AWS deployment has been created or verified. This folder currently has no `.git` directory, so GitHub setup is still ahead.

## Proposed architecture

```mermaid
flowchart LR
    Visitor[Website visitor] -->|HTTPS| Web[EC2: reverse proxy and Streamlit]
    Web -->|Docker network| API[EC2: FastAPI and model]
    Schedule[EventBridge daily schedule] -->|invoke| Job[Lambda: generate, score, measure]
    Job -->|HTTPS with service authentication| API
    Job -->|batch files and reports| S3[S3: experiment artifacts]
    Job -->|run status and summary| DB[DynamoDB: run index]
    Web -->|container and proxy logs| Logs[CloudWatch]
    Job -->|function logs and metrics| Logs
```

EC2 hosts both existing containers so they can share a private Docker network. Only the website/reverse-proxy entry point should accept public traffic; the model API should require service authentication and must not be exposed as an unrestricted public endpoint. We will choose the least-complex secure route for Lambda-to-API access during the deployment stage. EventBridge provides the schedule, Lambda runs the daily job, S3 keeps detailed batch artifacts, DynamoDB makes run status easy to query, and CloudWatch gives us operational logs and alarms.

## Evaluation rules

Use two clearly named evaluations:

1. **Offline held-out test:** the existing labeled test split, evaluated once after model selection. Its metrics describe performance on the held-out portion of this dataset.
2. **Daily synthetic scenario evaluation:** Lambda creates customer records and assigns labels using a documented, reproducible generator independent of the model's predictions. The model predicts the records; the job compares predictions with generated labels and reports accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and Brier score where the batch supports them.

Synthetic scores measure behavior against the generator's assumptions. They are not real-world accuracy claims. In the case study, publish the generator's rules, seed/version, batch size, and per-day scenario mix alongside the scores. Keep the held-out result separate. Also measure successful/failed run count, input validation failures, API latency (p50/p95), and AWS costs.

## Learning and completion loop

For every stage, we will use this rhythm:

1. Explain the service and the data it receives/sends.
2. Make one small change or AWS configuration step.
3. Verify the result and read the logs or output together.
4. Record what we learned and update the project documentation.
5. Check cost and security before moving on.

Do not put access keys, passwords, API tokens, or `.env` values in GitHub. Use an EC2 instance role for AWS access and a protected parameter for the Lambda-to-API secret. Scope IAM permissions to the specific bucket, table, and actions the project uses.

## Stage 0 — protect the budget and account

**What we learn:** AWS billing, credits, regions, and budgets.

Before launching anything:

- Confirm the remaining promotional credit, its expiry, and which services/charges it covers in Billing and Cost Management.
- Enable billing/credit notifications and create a low project budget alert. Treat alerts as warnings, not a hard spending cap.
- Pick one AWS region and keep every project resource there unless a service requires otherwise.
- Use a project prefix and tags such as `Project=customer-churn-portfolio`, `Environment=demo`, and `ExpiresOn=YYYY-MM-DD`.
- Estimate the complete seven-day run, including EC2 hours, EBS storage, public IPv4, logs, storage, and any domain or TLS option. Do not launch if the estimate or account credit coverage is unclear.

**Complete when:** credit balance/expiry are known, alerts are active, region is selected, and a seven-day cost estimate is recorded.

## Stage 1 — make the project GitHub-ready

**What we learn:** source control, reproducible setup, and keeping secrets out of history.

- Initialize a Git repository in this project folder and create a GitHub repository.
- Keep the Kaggle dataset and add its source/attribution and any applicable license terms to the README.
- Keep `.venv`, caches, credentials, local logs, and generated run data out of Git. Review `.dockerignore` separately from `.gitignore`: they control different copies.
- Add a README with project purpose, data, model, local run instructions, current metrics, app screenshots, and a clear statement that results are based on the Kaggle dataset and synthetic scenarios.
- Record the exact dependency versions used to train and serve the saved Joblib model.

**Complete when:** a clean clone can follow the README to build and start the app locally, with no secrets in tracked files.

## Stage 2 — deployment readiness

**What we learn:** API contracts, input validation, containers, and basic reliability checks.

- Replace the untyped prediction input with a schema that checks required fields, allowed categories, numeric ranges, and finite numeric values.
- Add checks for `/health`, a valid prediction, missing/invalid fields, and model load failure. Add a container smoke check that calls the API after Compose starts.
- Check that model and preprocessing library versions match the serving container. A serialized scikit-learn/XGBoost pipeline can depend on compatible library versions.
- Review whether the deployed UI needs the full cleaned CSV or only aggregate figures. Keep only necessary data in the image.
- Set request timeouts and ensure the API returns useful errors without exposing internal exception details.

**Complete when:** the API's expected input/output is documented and the readiness checks pass locally.

## Stage 3 — build the daily synthetic experiment locally

**What we learn:** data contracts, repeatability, model monitoring, and idempotent batch jobs.

- Implement a generator with fixed seeds, documented feature distributions and label logic, and scenario versions.
- Generate a small sample locally, validate its schema, score it through FastAPI, and calculate the agreed metrics.
- Save one run as JSON or CSV plus a summary JSON. Include run ID, date, generator version, model version, record count, metrics, and latency summaries.
- Make repeat runs for the same run ID safe: they should not silently create duplicate records.

**Complete when:** a local command creates a complete, repeatable, labeled batch report without modifying the held-out test split.

## Stage 4 — deploy the website to EC2

**What we learn:** virtual machines, security groups, SSH, Linux, Docker, and public web access.

- Choose a small instance with enough memory for both containers; verify the current regional estimate first.
- Restrict SSH to your current IP. Allow public access only to the required web port(s); do not expose the FastAPI port directly.
- Attach an EC2 role with only the AWS permissions the app needs. Do not put long-lived AWS access keys on the instance.
- Install Docker, deploy the pinned application version, and configure the reverse proxy and HTTPS route before sharing the URL.
- Add a startup/health check and record the deployed commit and model version.

**Complete when:** an external browser can load the website over HTTPS and the prediction flow works, while the API is not directly open to arbitrary internet traffic.

## Stage 5 — add AWS experiment storage and scheduling

**What we learn:** object storage, key-value records, event schedules, serverless jobs, and cloud logs.

- Create one private S3 bucket for daily inputs, predictions, and reports. Block public access and enable encryption.
- Create a DynamoDB table keyed by run ID for status, timestamps, versions, and summary metrics; avoid storing the full customer row there if it is already in S3.
- Package a small Lambda job that generates one batch, calls the authenticated prediction endpoint, computes metrics/latency, writes artifacts to S3, and updates DynamoDB.
- Give Lambda an execution role with access only to the required S3 prefix/table and log group. Store the API credential in a protected parameter, not source code.
- Trigger Lambda with an EventBridge schedule in the chosen timezone. Record that EventBridge schedules are UTC unless configured otherwise.
- Configure CloudWatch logs, retention, and alarms for Lambda errors, missed/failed runs, and API health. Avoid high-cardinality per-customer custom metrics.

**Complete when:** a manual Lambda invocation completes end to end and the S3 object, DynamoDB run record, and CloudWatch logs agree.

## Stage 6 — seven-day run and evidence

**What we learn:** operational monitoring, metrics interpretation, and cost observation.

- Run a manual end-to-end rehearsal before enabling the schedule.
- Enable exactly seven daily executions and confirm schedule timezone and start/end dates.
- Review every day's run status, data checks, metric report, latency, prediction distribution, logs, and estimated cost.
- Keep any failed run visible; document retries or gaps instead of silently replacing evidence.
- Do not describe the synthetic metrics as production accuracy. Compare them with the separately reported held-out benchmark and explain the limits.

**Complete when:** seven dated run records (or transparently documented failures) and a cost summary are exported for the case study.

## Stage 7 — teardown and portfolio package

**What we learn:** lifecycle management and communicating engineering work.

- Disable/delete the EventBridge schedule first so no new runs start.
- Delete the Lambda function and its log groups when logs are no longer needed; delete the API secret/parameter.
- Terminate the EC2 instance and delete its EBS volumes, snapshots, and any allocated Elastic IP.
- Delete the DynamoDB table and S3 bucket contents/bucket if you do not need to retain the experiment artifacts. Keep a local copy of evidence first.
- Review Billing and Cost Management after usage has settled; usage/cost views can lag. Check each region for leftover resources.
- Revoke temporary credentials and remove temporary public ingress rules.
- Publish a technical case study with problem, data, modeling, architecture, deployment, seven-day results, costs, limitations, teardown, and lessons learned.
- Add a clean architecture diagram, a short demo video plan, screenshots, and a portfolio page linking to the repository and case study.

**Complete when:** no intended billable runtime resources remain and a final cost review is recorded.

## Portfolio deliverables checklist

- [ ] Professional GitHub repository and README
- [ ] Architecture diagram matching the deployed system
- [ ] API and data-generation documentation
- [ ] Deployment and cleanup instructions
- [ ] Held-out test benchmark and separate seven-day synthetic results
- [ ] Reliability, latency, data-quality, and cost summary
- [ ] Limitations and security decisions
- [ ] Demo video outline: problem, live prediction, architecture, daily experiment evidence, cost/teardown
- [ ] Portfolio page with links to the repo, case study, and demo

## First working session

Start with Stage 0. Verify the AWS credit balance, expiry, account plan, and billing notifications in the console. Then record the selected region and estimated maximum seven-day cost in this guide or a project log. Do not create the EC2 instance until those are clear. After that, start Stage 1 by setting up Git and reviewing the ignore rules together.
