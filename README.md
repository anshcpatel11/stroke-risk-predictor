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
- **Random oversampling inside the folds** — minority class resampled to a 4:1 majority-to-minority ratio to handle the 20:1 class imbalance. It runs as a step inside an `imblearn` Pipeline, so it only ever sees the rows a model is being trained on (each CV training fold, including the Stacking Ensemble's internal folds) and never the validation or test rows
- **Model comparison** — Logistic Regression, Random Forest, HistGradientBoosting, and a Stacking Ensemble (LR meta-learner, 5-fold stratified CV) evaluated side by side
- **MLflow experiment tracking** — every candidate model logged with parameters, metrics, and a deployable pipeline artifact for reproducible comparison
- **Threshold chosen on held-out training data** — F1-maximising threshold from 5-fold out-of-fold predictions on the training set; the test set is used once, for the final evaluation
- **Permutation importance** — model-agnostic feature interpretation that avoids the high-cardinality bias of tree-based importance
- **Streamlit deployment** — app loads a pre-trained pipeline (preprocessor + model) with pinned dependency versions and serves predictions with a gauge chart, risk tier badge, and per-patient risk factor visualization

---

## Results

Test set: 1,022 patients, 50 strokes, held out from all training and tuning and scored once. Each model's decision threshold was chosen on the training set (see [How the threshold is chosen](#how-the-threshold-is-chosen)).

| Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.774 | 0.8275 | 0.1977 | 0.1982 | 0.44 | 0.2733 |
| HistGradient Boosting | 0.502 | 0.8186 | 0.1747 | 0.1947 | 0.44 | 0.2699 |
| Stacking Ensemble | 0.783 | 0.8367 | 0.2209 | 0.2077 | 0.54 | 0.3000 |
| **Random Forest (deployed)** | **0.498** | **0.8350** | **0.2072** | **0.1770** | **0.80** | **0.2899** |

PR-AUC (average precision) is the more informative ranking metric here: a model with no skill scores 0.049, the stroke rate. The Random Forest catches 40 of the 50 test strokes, but about 4 in 5 patients it flags did not have a stroke (precision 0.18). With 50 positives, one patient moves recall by 2 points, so the differences between models above are within noise.

### Previous (test-tuned) numbers vs. the current ones

An earlier version of `train.py` picked each threshold by maximising F1 **on the test set**, then reported metrics at that threshold on the same test set. It also oversampled the training set *before* the Stacking Ensemble's internal 5-fold CV, so 95–99% of each validation fold's stroke cases were copies of rows in the training fold. The table below compares the two procedures on the same test set. `python train.py` logs both to MLflow as separate runs (tag `approach`) and writes [`results/metrics_comparison.csv`](results/metrics_comparison.csv).

| Model | Procedure | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Random Forest (deployed) | previous: threshold tuned on test | 0.566 | 0.8350 | 0.2072 | 0.2254 | 0.78 | 0.3498 |
| Random Forest (deployed) | current: threshold from training OOF | 0.498 | 0.8350 | 0.2072 | 0.1770 | 0.80 | 0.2899 |
| Stacking Ensemble | previous: test-tuned threshold, oversampled before CV | 0.434 | 0.7870 | 0.1632 | 0.2083 | 0.40 | 0.2740 |
| Stacking Ensemble | current: training OOF, oversampled inside folds | 0.783 | 0.8367 | 0.2209 | 0.2077 | 0.54 | 0.3000 |
| Logistic Regression | previous | 0.728 | 0.8275 | 0.1977 | 0.2055 | 0.60 | 0.3061 |
| Logistic Regression | current | 0.774 | 0.8275 | 0.1977 | 0.1982 | 0.44 | 0.2733 |
| HistGradient Boosting | previous | 0.498 | 0.8186 | 0.1747 | 0.2000 | 0.46 | 0.2788 |
| HistGradient Boosting | current | 0.502 | 0.8186 | 0.1747 | 0.1947 | 0.44 | 0.2699 |

- **Deployed Random Forest:** the fitted model is unchanged (identical probabilities). Only its threshold moved, from 0.5656 to 0.4977. The previous F1 of 0.3498 was an artifact of choosing the threshold on the test labels; the honest F1 is 0.2899. Recall happens to be 0.80 rather than 0.78 because the honest threshold is slightly lower.
- **Stacking Ensemble:** the leak made the base models' out-of-fold scores look far better than they were (HistGradientBoosting OOF ROC-AUC 0.98 on duplicated rows vs. 0.80 honestly), so the meta-learner over-weighted HistGradientBoosting and gave Logistic Regression a negative weight. Fixing it raises its test ROC-AUC from 0.787 to 0.837.
- The ROC-AUC and PR-AUC of the three single models don't depend on the threshold, so they are unchanged.

![ROC and precision-recall curves](plots/roc_pr_curves.png)

### How the threshold is chosen

1. The data is split 80/20 (stratified, seed 42). The test 20% is not touched until step 4.
2. For each model, 5-fold `cross_val_predict` on the training set gives an out-of-fold probability for every training patient. The preprocessor and the oversampler are refit inside each fold.
3. The threshold that maximises F1 on those out-of-fold predictions (200-point grid between 0.05 and 0.95) is fixed, and the model is refit on the full training set.
4. The test set is scored once at that threshold.

Out-of-fold predictions were used rather than a separate validation split because the training set has only 199 stroke cases. A 20% validation split would leave about 40 positives to place the threshold on, which is very noisy, and those 40 would be lost from the training data. Out-of-fold predictions use all 199 for the threshold, and the final model still trains on all of them. One caveat: each out-of-fold model trains on 80% of the training set, so the final model's probabilities can sit slightly differently.

![Threshold selection on training out-of-fold predictions](plots/threshold_optimization.png)

The API returns this threshold as `threshold`, plus `above_threshold`. The Low / Moderate / High tiers use fixed cut-offs (0.20 and 0.50), not the tuned threshold.

### Limitations

- **Small, rare-event test set.** 50 test strokes. Recall moves 2 points per patient and the confidence intervals are wide, so small metric differences between models (or between runs) are not meaningful.
- **Low precision.** At the deployed threshold roughly 4 in 5 flagged patients did not have a stroke. This suits screening for follow-up, not diagnosis.
- **Model choice was made on the test set.** Random Forest was picked as the deployed model earlier by comparing test-set scores. It is kept for continuity, but on the training-set out-of-fold metrics, Logistic Regression (ROC-AUC 0.842, PR-AUC 0.195) and the Stacking Ensemble (0.843, 0.192) rank as high as or higher than the Random Forest (0.836, 0.171). Treat the Random Forest's test numbers as slightly optimistic for that reason.
- **Uncalibrated probabilities.** Models are trained on oversampled data with balanced class weights, so the probabilities are useful for ranking but are not calibrated absolute risks, and the Low / Moderate / High tiers inherit that.
- **Not a medical device.** Single public dataset, no external validation; for education and research only.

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
├── results/
│   └── metrics_comparison.csv        ← Test metrics: previous vs. current threshold procedure (written by train.py)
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
# (Python 3.12, with the pinned scikit-learn/numpy/pandas, so the API can load the pickle)
pip install -r requirements-train.txt
python train.py                 # ~1 min; logs the current and the previous procedure to MLflow
python train.py --skip-legacy   # current procedure only
```

To compare all training runs in MLflow (parent runs `honest_oof` and `legacy_test_tuned`, one nested run per model):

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
# {"probability":0.7678,"risk_tier":"High","threshold":0.4977,"above_threshold":true}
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
scripts/smoke_test_live.sh <function-url>        # /health + high/low-risk /predict checks (incl. threshold 0.4977)
```

The deploy script creates the ECR repo and IAM execution role (AWSLambdaBasicExecutionRole only) if they are missing, builds a `linux/arm64` image with `--provenance=false` (Lambda rejects attestation manifests), pushes it, deploys by digest, and sets up the Function URL, concurrency limit and log retention. The account ID is looked up at runtime, never stored.

The smoke test works against any base URL, including a local container:

```bash
docker buildx build --platform linux/arm64 --provenance=false -f Dockerfile.lambda -t stroke-api-lambda --load .
docker run --rm -p 8000:8000 stroke-api-lambda
scripts/smoke_test_live.sh http://localhost:8000
# expected: high-risk p=0.7678 "High", low-risk p=0.0129 "Low", threshold 0.4977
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
