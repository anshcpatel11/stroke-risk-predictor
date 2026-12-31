"""
train.py — Train the stroke risk prediction pipeline with MLflow experiment tracking.

Trains 4 candidates (Logistic Regression, Random Forest, HistGradientBoosting and
a Stacking Ensemble of the three) under two procedures, each logged to the
"stroke-risk-prediction" MLflow experiment as a parent run with one nested run
per model:

  honest_oof        (the procedure used for the deployed model)
      * Oversampling happens inside every cross-validation fold (imblearn
        Pipeline), including the Stacking Ensemble's internal CV, so no
        duplicated minority row is ever in both a training and a validation fold.
      * The decision threshold is chosen on out-of-fold predictions for the
        training set (5-fold cross_val_predict). The test set is used once, for
        the final evaluation; nothing is tuned on it.

  legacy_test_tuned (the previous procedure, kept only for comparison)
      * The training set is oversampled once, before the Stacking Ensemble's
        internal CV (duplicated rows cross folds).
      * The threshold is chosen by maximising F1 on the test set, so the metrics
        reported at that threshold are optimistic.

The Random Forest from the honest_oof run is saved to model/stroke_pipeline.pkl
with its out-of-fold threshold. The bundle contains only scikit-learn objects
(the oversampler is a training-time step and is not pickled), so api.py and
app.py need neither imbalanced-learn nor MLflow.

Usage:
    python train.py
    python train.py --skip-legacy          # only the honest procedure
    python train.py --data data/healthcare-dataset-stroke-data.csv
    python train.py --model-out model/stroke_pipeline.pkl

View results after running:
    mlflow ui
    # then open http://127.0.0.1:5000 in a browser
"""

import argparse
import os
import pickle
import warnings
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score, roc_auc_score, average_precision_score,
    precision_score, recall_score, accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
EXPERIMENT_NAME = "stroke-risk-prediction"
CV_FOLDS = 5
DEPLOYED_MODEL = "random_forest"


# ── Feature Engineering ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add clinically-motivated features before preprocessing."""
    df = df.copy()

    # Clinical glucose tiers (ADA definitions)
    df["glucose_risk"] = pd.cut(
        df["avg_glucose_level"],
        bins=[0, 100, 125, 999],
        labels=["Normal", "Prediabetic", "Diabetic"]
    ).astype(str)

    # BMI category (WHO)
    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[0, 18.5, 25, 30, 999],
        labels=["Underweight", "Normal", "Overweight", "Obese"]
    ).astype(str)

    # Age risk tier — stroke risk accelerates sharply after 65
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 40, 55, 65, 999],
        labels=["Under40", "40to55", "55to65", "Over65"]
    ).astype(str)

    # Comorbidity score: number of known cardiovascular risk factors
    df["comorbidity_score"] = df["hypertension"].astype(int) + df["heart_disease"].astype(int)

    # Interaction: age × hypertension (older hypertensive patients = highest risk)
    df["age_x_hypertension"] = df["age"] * df["hypertension"]

    # Interaction: age × heart_disease
    df["age_x_heart_disease"] = df["age"] * df["heart_disease"]

    return df


# ── Preprocessing ─────────────────────────────────────────────────────────────

NUMERIC_FEATURES = [
    "age", "avg_glucose_level", "bmi",
    "comorbidity_score", "age_x_hypertension", "age_x_heart_disease"
]
BINARY_FEATURES = ["hypertension", "heart_disease"]
CATEGORICAL_FEATURES = [
    "gender", "ever_married", "work_type", "Residence_type",
    "smoking_status", "glucose_risk", "bmi_category", "age_group"
]


def build_preprocessor():
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    binary_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("bin", binary_transformer, BINARY_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    return preprocessor


# ── Oversampling ──────────────────────────────────────────────────────────────

def oversample_training(X_proc, y):
    """Resample minority class to 1:4 ratio on processed training data."""
    y = np.array(y)
    X_maj = X_proc[y == 0]
    X_min = X_proc[y == 1]
    target = len(X_maj) // 4
    X_min_over = resample(X_min, n_samples=target, replace=True, random_state=RANDOM_STATE)
    y_min_over = np.ones(target, dtype=int)
    X_bal = np.vstack([X_maj, X_min_over])
    y_bal = np.concatenate([np.zeros(len(X_maj), dtype=int), y_min_over])
    idx = np.random.RandomState(RANDOM_STATE).permutation(len(X_bal))
    return X_bal[idx], y_bal[idx]


def oversampler():
    """oversample_training() as an imblearn sampler step.

    Inside an imblearn Pipeline a sampler runs only during fit, on whatever rows
    that fit receives (one CV training fold, or the full training set for the
    final model), and is skipped at predict time. So validation and test rows
    are never oversampled, and a duplicated row can never cross a fold.
    """
    return FunctionSampler(func=oversample_training, validate=False)


# ── Candidate models ──────────────────────────────────────────────────────────
# Each entry: (friendly run name, unfitted estimator, params dict to log to MLflow)

LR_PARAMS = dict(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
RF_PARAMS = dict(
    n_estimators=300, max_depth=8, min_samples_leaf=5,
    class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
)
HGB_PARAMS = dict(
    max_iter=200, max_depth=6, learning_rate=0.05,
    class_weight="balanced", random_state=RANDOM_STATE
)
STACK_PARAMS = {
    "model_type": "StackingClassifier",
    "base_estimators": "lr+rf+hgb",
    "meta_learner": "LogisticRegression",
    "cv_folds": CV_FOLDS,
}


def base_estimators():
    return [
        ("lr", LogisticRegression(**LR_PARAMS)),
        ("rf", RandomForestClassifier(**RF_PARAMS)),
        ("hgb", HistGradientBoostingClassifier(**HGB_PARAMS)),
    ]


def build_stacking(oversample_in_base_folds: bool):
    """Stacking ensemble of LR + RF + HGB with an LR meta-learner.

    oversample_in_base_folds=True wraps every base estimator in
    (oversampler -> estimator), and the stack is then fit on the *original*
    training rows. StackingClassifier's internal CV therefore splits original
    rows, each base estimator oversamples only its own training fold, and the
    meta-learner is trained on out-of-fold predictions for real, non-duplicated
    rows. With False (legacy) the caller oversamples first and the internal CV
    splits the duplicated rows.
    """
    estimators = base_estimators()
    if oversample_in_base_folds:
        estimators = [
            (name, ImbPipeline([("oversample", oversampler()), ("clf", est)]))
            for name, est in estimators
        ]
    meta_learner = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    return StackingClassifier(
        estimators=estimators,
        final_estimator=meta_learner,
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        passthrough=False,
        n_jobs=-1
    )


def build_candidates(oversample_in_base_folds: bool):
    return {
        "logistic_regression": (
            LogisticRegression(**LR_PARAMS), {"model_type": "LogisticRegression", **LR_PARAMS}
        ),
        "random_forest": (
            RandomForestClassifier(**RF_PARAMS), {"model_type": "RandomForestClassifier", **RF_PARAMS}
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(**HGB_PARAMS),
            {"model_type": "HistGradientBoostingClassifier", **HGB_PARAMS}
        ),
        "stacking_ensemble": (build_stacking(oversample_in_base_folds), STACK_PARAMS),
    }


# ── Training helpers ──────────────────────────────────────────────────────────

def load_and_prepare(data_path):
    df = pd.read_csv(data_path)
    df = df[df["gender"] != "Other"].reset_index(drop=True)  # 1 row
    df = engineer_features(df)
    X = df.drop(columns=["id", "stroke"])
    y = df["stroke"]
    return X, y


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def evaluate(y_true, y_proba, threshold):
    """All metrics for one set of probabilities at one threshold."""
    y_true = np.asarray(y_true)
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc":    round(float(average_precision_score(y_true, y_proba)), 4),
    }


def find_best_threshold(y_true, y_proba):
    """Threshold in [0.05, 0.95] that maximises F1 on (y_true, y_proba).

    Only ever call this with held-out *training* predictions (out-of-fold).
    """
    thresholds = np.linspace(0.05, 0.95, 200)
    f1s = [f1_score(y_true, (y_proba >= t).astype(int), zero_division=0) for t in thresholds]
    return float(thresholds[np.argmax(f1s)]), float(max(f1s))


def log_inference_model(preprocessor, model):
    """Log preprocessor + fitted model as one MLflow model, reloadable for inference."""
    inference_pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    mlflow.sklearn.log_model(
        inference_pipeline,
        artifact_path="model",
        registered_model_name=None,  # set to a string to auto-register in Model Registry
        serialization_format="cloudpickle",  # MLflow 3.x defaults to skops, which rejects tree models
    )


def log_test_metrics(m_default, m_thresh, threshold):
    mlflow.log_metric("threshold", threshold)
    for k, v in m_default.items():
        mlflow.log_metric(f"test_{k}_at_0.5", v)
    for k, v in m_thresh.items():
        mlflow.log_metric(f"test_{k}", v)


# ── Procedure 1: legacy (test-tuned threshold, oversample before stacking CV) ─

def run_legacy(X_train, X_test, y_train, y_test):
    """Reproduces the previous train.py exactly; logged for comparison only."""
    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    X_train_bal, y_train_bal = oversample_training(X_train_proc, y_train)

    results = {}
    with mlflow.start_run(run_name="legacy_test_tuned"):
        mlflow.set_tags({
            "approach": "legacy_test_tuned",
            "threshold_source": "test set (F1-max on y_test) - optimistic",
            "oversampling": "once, before the stacking CV (duplicates cross folds)",
        })
        for run_name, (model, params) in build_candidates(oversample_in_base_folds=False).items():
            with mlflow.start_run(run_name=f"legacy/{run_name}", nested=True):
                mlflow.set_tags({"approach": "legacy_test_tuned", "model_family": params["model_type"]})
                mlflow.log_params(params)
                mlflow.log_param("oversample_ratio", "1:4")
                mlflow.log_param("n_train_samples_balanced", len(y_train_bal))

                model.fit(X_train_bal, y_train_bal)
                y_proba = model.predict_proba(X_test_proc)[:, 1]
                # The flaw being documented: the threshold is fit on the test labels.
                threshold, _ = find_best_threshold(np.array(y_test), y_proba)
                m_default = evaluate(y_test, y_proba, 0.5)
                m_thresh = evaluate(y_test, y_proba, threshold)
                log_test_metrics(m_default, m_thresh, threshold)
                log_inference_model(preprocessor, model)

                results[run_name] = {"threshold": threshold, "test_at_0.5": m_default,
                                     "test_at_threshold": m_thresh}
                print(f"  [legacy/{run_name}] thr={threshold:.4f} (tuned on TEST) "
                      f"test: {m_thresh}")
    return results


# ── Procedure 2: honest (OOF threshold, oversample inside folds) ─────────────

def make_training_pipeline(run_name, model):
    """preprocessor -> [oversampler] -> model, as one estimator.

    The preprocessor is refit on each CV training fold too. The stacking
    ensemble has no outer oversampler: its base estimators oversample inside
    the stack's own CV folds (see build_stacking).
    """
    steps = [("preprocessor", build_preprocessor())]
    if run_name != "stacking_ensemble":
        steps.append(("oversample", oversampler()))
    steps.append(("model", model))
    return ImbPipeline(steps)


def run_honest(X_train, X_test, y_train, y_test):
    outer_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    with mlflow.start_run(run_name="honest_oof"):
        mlflow.set_tags({
            "approach": "honest_oof",
            "threshold_source": f"training-set out-of-fold predictions ({CV_FOLDS}-fold cross_val_predict)",
            "oversampling": "inside every CV training fold (imblearn Pipeline)",
        })
        for run_name, (model, params) in build_candidates(oversample_in_base_folds=True).items():
            with mlflow.start_run(run_name=f"honest/{run_name}", nested=True):
                mlflow.set_tags({"approach": "honest_oof", "model_family": params["model_type"]})
                mlflow.log_params(params)
                mlflow.log_param("oversample_ratio", "1:4")
                mlflow.log_param("threshold_cv_folds", CV_FOLDS)

                pipe = make_training_pipeline(run_name, model)

                # 1. Threshold from out-of-fold predictions on the training set only.
                oof = cross_val_predict(clone(pipe), X_train, y_train, cv=outer_cv,
                                        method="predict_proba")[:, 1]
                threshold, _ = find_best_threshold(np.array(y_train), oof)
                m_oof = evaluate(y_train, oof, threshold)
                for k, v in m_oof.items():
                    mlflow.log_metric(f"cv_{k}", v)

                # 2. Final model on the full training set; threshold is now fixed.
                pipe.fit(X_train, y_train)

                # 3. The test set, used once.
                y_proba = pipe.predict_proba(X_test)[:, 1]
                m_default = evaluate(y_test, y_proba, 0.5)
                m_thresh = evaluate(y_test, y_proba, threshold)
                log_test_metrics(m_default, m_thresh, threshold)

                preprocessor = pipe.named_steps["preprocessor"]
                fitted_model = pipe.named_steps["model"]
                log_inference_model(preprocessor, fitted_model)

                results[run_name] = {"threshold": threshold, "cv": m_oof,
                                     "test_at_0.5": m_default, "test_at_threshold": m_thresh,
                                     "preprocessor": preprocessor, "model": fitted_model}
                print(f"  [honest/{run_name}] thr={threshold:.4f} (from train OOF) "
                      f"cv: {m_oof} | test: {m_thresh}")
    return results


# ── Reporting ─────────────────────────────────────────────────────────────────

COLS = ["threshold", "roc_auc", "pr_auc", "precision", "recall", "f1", "accuracy"]


def comparison_table(legacy, honest):
    rows = []
    for approach, res in (("legacy_test_tuned", legacy), ("honest_oof", honest)):
        for name, r in res.items():
            rows.append({"approach": approach, "model": name,
                         "threshold": round(r["threshold"], 4), **r["test_at_threshold"]})
    return pd.DataFrame(rows)[["approach", "model"] + COLS]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/healthcare-dataset-stroke-data.csv")
    parser.add_argument("--model-out", default="model/stroke_pipeline.pkl")
    parser.add_argument("--results-out", default="results/metrics_comparison.csv")
    parser.add_argument("--skip-legacy", action="store_true",
                        help="skip re-running the old test-tuned procedure")
    args = parser.parse_args()

    print("\n" + "─" * 60)
    print("  Stroke Risk Prediction — Training Pipeline (MLflow-tracked)")
    print("─" * 60)

    mlflow.set_experiment(EXPERIMENT_NAME)

    print("\nLoading data...")
    X, y = load_and_prepare(args.data)
    print(f"  Shape: {X.shape} | Positive rate: {y.mean():.1%}")
    X_train, X_test, y_train, y_test = split(X, y)
    print(f"  Train: {len(y_train)} ({int(y_train.sum())} positive) | "
          f"Test: {len(y_test)} ({int(y_test.sum())} positive)")

    legacy = {}
    if not args.skip_legacy:
        print("\n[1/2] legacy_test_tuned: previous procedure, for comparison only")
        legacy = run_legacy(X_train, X_test, y_train, y_test)

    print(f"\n[{1 if args.skip_legacy else 2}/{1 if args.skip_legacy else 2}] "
          "honest_oof: threshold from training OOF predictions, oversampling inside folds")
    honest = run_honest(X_train, X_test, y_train, y_test)

    table = comparison_table(legacy, honest)
    print("\n" + "─" * 60)
    print("  Test-set metrics at each model's chosen threshold")
    print("─" * 60)
    print(table.to_string(index=False))

    if args.results_out:
        os.makedirs(os.path.dirname(args.results_out) or ".", exist_ok=True)
        table.to_csv(args.results_out, index=False)
        print(f"\n  Comparison table written to: {args.results_out}")

    # Save the honest random forest as the production pickle bundle. Same
    # structure as before, so app.py / api.py load it unchanged.
    best = honest[DEPLOYED_MODEL]
    pipeline_bundle = {
        "preprocessor": best["preprocessor"],
        "model": best["model"],
        "threshold": best["threshold"],
        "feature_names": list(X.columns),
    }
    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)
    with open(args.model_out, "wb") as f:
        pickle.dump(pipeline_bundle, f)
    print(f"\n  Production model ({DEPLOYED_MODEL}, threshold={best['threshold']:.4f} "
          f"from training OOF) saved to: {args.model_out}")
    print("  Run `mlflow ui` and open http://127.0.0.1:5000 to compare the runs "
          "(filter by tag approach).")
    print("─" * 60 + "\n")


if __name__ == "__main__":
    main()
