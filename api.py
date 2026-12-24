"""
api.py — FastAPI service for the Stroke Risk Predictor model.

Wraps the same preprocessor + model bundle used by app.py (Streamlit) behind a
REST API, so the model can be called from other services rather than only
through the Streamlit UI.

Usage (local):
    uvicorn api:app --reload --port 8000
    # then open http://127.0.0.1:8000/docs for interactive Swagger UI

Usage (Docker):
    docker build -t stroke-api .
    docker run -p 8000:8000 stroke-api
"""

import pickle
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")

MODEL_PATH = Path("model/stroke_pipeline.pkl")

# Populated at startup by the lifespan handler below.
_state = {"preprocessor": None, "model": None, "threshold": None}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Must stay identical to engineer_features() in train.py / app.py."""
    df = df.copy()
    df["glucose_risk"] = pd.cut(
        df["avg_glucose_level"], bins=[0, 100, 125, 999],
        labels=["Normal", "Prediabetic", "Diabetic"]
    ).astype(str)
    df["bmi_category"] = pd.cut(
        df["bmi"], bins=[0, 18.5, 25, 30, 999],
        labels=["Underweight", "Normal", "Overweight", "Obese"]
    ).astype(str)
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 40, 55, 65, 999],
        labels=["Under40", "40to55", "55to65", "Over65"]
    ).astype(str)
    df["comorbidity_score"] = df["hypertension"].astype(int) + df["heart_disease"].astype(int)
    df["age_x_hypertension"] = df["age"] * df["hypertension"]
    df["age_x_heart_disease"] = df["age"] * df["heart_disease"]
    return df


def risk_tier(p: float) -> str:
    """Must stay identical to risk_tier() in app.py."""
    if p < 0.20:
        return "Low"
    elif p < 0.50:
        return "Moderate"
    else:
        return "High"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, not per-request.
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"{MODEL_PATH} not found. Run `python train.py` first to create it."
        )
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    _state["preprocessor"] = bundle["preprocessor"]
    _state["model"] = bundle["model"]
    _state["threshold"] = bundle["threshold"]
    yield
    _state.clear()


app = FastAPI(
    title="Stroke Risk Predictor API",
    description="Predicts stroke risk from patient clinical/demographic data. "
                "Educational/research use only — not a medical device.",
    version="1.0.0",
    lifespan=lifespan,
)


class PatientInput(BaseModel):
    age: float = Field(..., ge=0, le=120, description="Patient age in years")
    gender: Literal["Male", "Female"]
    hypertension: bool
    heart_disease: bool
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(..., ge=0, description="Average glucose level (mg/dL)")
    bmi: float = Field(..., gt=0, le=100, description="Body mass index")
    smoking_status: Literal["never smoked", "formerly smoked", "smokes", "Unknown"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 67,
                "gender": "Male",
                "hypertension": True,
                "heart_disease": True,
                "ever_married": "Yes",
                "work_type": "Private",
                "Residence_type": "Urban",
                "avg_glucose_level": 228.69,
                "bmi": 36.6,
                "smoking_status": "formerly smoked",
            }
        }
    }


class PredictionResponse(BaseModel):
    probability: float
    risk_tier: Literal["Low", "Moderate", "High"]
    threshold: float
    above_threshold: bool


@app.get("/health")
def health():
    """Basic liveness/readiness check -- also useful for Render/Railway health checks."""
    model_loaded = _state["model"] is not None
    return {"status": "ok" if model_loaded else "model not loaded", "model_loaded": model_loaded}


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientInput):
    if _state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    row = {
        "age": patient.age,
        "gender": patient.gender,
        "hypertension": int(patient.hypertension),
        "heart_disease": int(patient.heart_disease),
        "ever_married": patient.ever_married,
        "work_type": patient.work_type,
        "Residence_type": patient.Residence_type,
        "avg_glucose_level": patient.avg_glucose_level,
        "bmi": patient.bmi,
        "smoking_status": patient.smoking_status,
    }

    df = engineer_features(pd.DataFrame([row]))
    X_proc = _state["preprocessor"].transform(df)
    probability = float(_state["model"].predict_proba(X_proc)[0, 1])
    threshold = float(_state["threshold"])

    return PredictionResponse(
        probability=round(probability, 4),
        risk_tier=risk_tier(probability),
        threshold=round(threshold, 4),
        above_threshold=probability >= threshold,
    )
