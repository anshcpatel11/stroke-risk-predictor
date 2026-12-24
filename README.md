# Stroke Risk Predictor

**Ansh Patel** — [github.com/anshcpatel11](https://github.com/anshcpatel11)

![Stroke Risk Predictor app](plots/app_screenshot.png)

**[Live Demo →](https://anshcpatel11-stroke-risk-predictor.streamlit.app/)** *(free hosting: if the app is asleep, click "wake up" and allow ~1 minute)*

End-to-end machine learning project predicting stroke risk from patient health records, with a deployed interactive Streamlit application. The model accepts patient demographics and clinical measurements and returns a stroke probability with a Low / Moderate / High risk tier.

---

## Problem

Stroke is a leading cause of death and long-term disability worldwide. Early identification of high-risk patients enables preventive intervention — medication, lifestyle changes, and closer monitoring. This project builds a stroke risk classifier using the Kaggle Stroke Prediction dataset (5,109 records) where only 4.9% of patients experienced a stroke, making this a severely imbalanced binary classification problem.

---

## Key Techniques

- **Clinical feature engineering** — ADA glucose risk tiers (Normal / Prediabetic / Diabetic), WHO BMI categories, stroke-relevant age bands (Under 40 / 40-55 / 55-65 / Over 65), cardiovascular comorbidity score, and age × hypertension / age × heart disease interaction features
- **Random oversampling** — training set resampled to 4:1 majority-to-minority ratio to handle extreme 20:1 class imbalance; applied to training data only to prevent leakage
- **Model comparison** — Logistic Regression, Random Forest, HistGradientBoosting, and a Stacking Ensemble (LR meta-learner, 5-fold stratified CV) evaluated side by side
- **MLflow experiment tracking** — every candidate model logged with parameters, metrics, and a deployable pipeline artifact for reproducible comparison
- **Threshold optimization** — precision-recall sweep across 200 thresholds
- **Permutation importance** — model-agnostic feature interpretation that avoids the high-cardinality bias of tree-based importance
- **Streamlit deployment** — app loads a pre-trained pipeline (preprocessor + model) with pinned dependency versions and serves predictions with a gauge chart, risk tier badge, and per-patient risk factor visualization

---

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7182 | 0.1281 | 0.82 | 0.2216 | 0.8275 |
| HistGradient Boosting | 0.8836 | 0.1947 | 0.44 | 0.2699 | 0.8186 |
| Stacking Ensemble | 0.8973 | 0.1765 | 0.30 | 0.2222 | 0.7870 |
| Stacking (opt. threshold=0.434) | 0.8963 | 0.2083 | 0.40 | 0.2740 | 0.7870 |
| **Random Forest** | **0.8092** | **0.1778** | **0.80** | **0.2909** | **0.8350** |

Random Forest achieved the best F1 (0.2909) and ROC-AUC (0.8350) and is the model served in the live app. Its high recall (0.80) means it correctly identifies 80% of true stroke cases — the most clinically important metric here, where missing a high-risk patient is more costly than a false alarm.

![ROC and precision-recall curves](plots/roc_pr_curves.png)

---

## Repo Structure

```
├── data/
│   └── healthcare-dataset-stroke-data.csv
├── model/
│   └── stroke_pipeline.pkl           ← Trained pipeline loaded by the app
├── notebooks/
│   └── stroke_risk_analysis.ipynb    ← EDA, feature engineering, model development
├── plots/                            ← Visualizations and app screenshot
├── app.py                            ← Streamlit inference app
├── train.py                          ← Training script with MLflow tracking (saves pkl)
├── requirements.txt                  ← App dependencies (pinned)
└── requirements-train.txt            ← Extra dependencies for training and the notebook
```

---

## Setup

```bash
# Run the app
pip install -r requirements.txt
streamlit run app.py

# Optional: retrain and regenerate model/stroke_pipeline.pkl
pip install -r requirements-train.txt
python train.py
```

To compare all training runs in MLflow:

```bash
mlflow ui
# open http://127.0.0.1:5000
```

---

## Deployment (AWS Lambda)

The FastAPI service (`api.py`) also runs on AWS Lambda in **us-east-2**, alongside the existing Docker/Render deployment (the original `Dockerfile` is unchanged).

**Live API:** https://g2mpug4tgqm5cngy5dvemcs5gu0fzwln.lambda-url.us-east-2.on.aws ([`/health`](https://g2mpug4tgqm5cngy5dvemcs5gu0fzwln.lambda-url.us-east-2.on.aws/health), [`/docs`](https://g2mpug4tgqm5cngy5dvemcs5gu0fzwln.lambda-url.us-east-2.on.aws/docs))

```bash
curl -X POST https://g2mpug4tgqm5cngy5dvemcs5gu0fzwln.lambda-url.us-east-2.on.aws/predict \
  -H 'Content-Type: application/json' \
  -d '{"age":75,"gender":"Male","hypertension":true,"heart_disease":true,"ever_married":"Yes","work_type":"Private","Residence_type":"Urban","avg_glucose_level":220.0,"bmi":32.0,"smoking_status":"smokes"}'
# {"probability":0.7678,"risk_tier":"High","threshold":0.5656,"above_threshold":true}
```

**Architecture**

```
client ──HTTPS──▶ Lambda Function URL (auth NONE, us-east-2)
                        │
                        ▼
           Lambda (container image, arm64, 1024 MB, 30 s)
           ┌───────────────────────────────────────────────┐
           │ AWS Lambda Web Adapter (extension)             │
           │   └─▶ uvicorn api:app on localhost:8000        │
           │         └─ model/stroke_pipeline.pkl            │
           └───────────────────────────────────────────────┘
                        │
                        ▼
           CloudWatch Logs (/aws/lambda/stroke-risk-api, 7-day retention)

image: Amazon ECR (stroke-risk-api, lifecycle policy keeps the last 2 images)
```

- **`Dockerfile.lambda`** builds the same `python:3.12-slim` image with the same pinned `requirements-api.txt`, plus the [AWS Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter). The adapter turns Function URL events into ordinary HTTP requests, so `api.py` runs unmodified under uvicorn: no Mangum handler, no Lambda-specific code, and one image definition that behaves the same locally, on Render and on Lambda.
- **Concurrency cap:** the deploy script asks for reserved concurrency of 2 (at most two instances; further requests get HTTP 429). New AWS accounts have an account-wide quota of only 10 concurrent executions, and Lambda must keep 10 unreserved, so the reservation is refused until that quota is raised. Until then the script prints a warning, and the account quota (10) is the cap.

**Measured latency** (client-side `curl` round trip to `POST /predict`, 2026-12-24):

| | Latency | Notes |
|---|---|---|
| Cold start, first after a fresh image push | 18.4 s | Init hit Lambda's 10 s init limit while the new image was not yet cached, then re-ran inside the request |
| Cold start, typical (3 forced fresh environments) | 2.7 s / 3.3 s / 4.6 s | Server-side init 2.4–4.1 s (importing pandas/scikit-learn, loading the model) |
| Warm, p50 over 20 requests | **157 ms** | p90 220 ms; new TLS connection per request; server-side duration 20–40 ms |

**Deploy** (needs the AWS CLI v2 configured, Docker with buildx, and `jq`; uses the CLI's configured region, override with `AWS_REGION`):

```bash
scripts/deploy_lambda.sh                         # idempotent: creates or updates everything, prints the URL
scripts/smoke_test_live.sh <function-url>        # /health + high/low-risk /predict checks
```

The deploy script creates the ECR repo and IAM execution role (AWSLambdaBasicExecutionRole only) if they are missing, builds a `linux/arm64` image with `--provenance=false` (Lambda rejects attestation manifests), pushes it, deploys by digest, and sets up the Function URL, concurrency limit and log retention. The account ID is looked up at runtime, never stored.

The smoke test works against any base URL, including a local container:

```bash
docker buildx build --platform linux/arm64 --provenance=false -f Dockerfile.lambda -t stroke-api-lambda --load .
docker run --rm -p 8000:8000 stroke-api-lambda
scripts/smoke_test_live.sh http://localhost:8000
# expected: high-risk p=0.7678 "High", low-risk p=0.0129 "Low"
```

---

## Dataset

Kaggle Stroke Prediction dataset — included in `data/`, no download needed.

Source: [Kaggle — Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

**Features:** age, gender, hypertension, heart disease, marital status, work type, residence type, average glucose level, BMI, smoking status.

**Class distribution:** 4,860 no stroke (95.1%) / 249 stroke (4.9%)

---

## References

- WHO. (2022). Cardiovascular diseases fact sheet.
- American Diabetes Association. (2023). Standards of Medical Care in Diabetes.
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR 12*.
