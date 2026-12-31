"""
test_api.py — Basic test suite for api.py

Run with:
    pytest test_api.py -v
"""

import pytest
from fastapi.testclient import TestClient
from api import app

# Decision threshold stored in model/stroke_pipeline.pkl. train.py chooses it by
# maximising F1 on out-of-fold predictions for the training set (never on the
# test set). The previous, test-tuned value was 0.5656.
EXPECTED_THRESHOLD = 0.4977


@pytest.fixture(scope="module")
def client():
    # The `with` form is required so the lifespan handler (model loading) runs.
    with TestClient(app) as c:
        yield c


def valid_payload(**overrides):
    payload = {
        "age": 45,
        "gender": "Female",
        "hypertension": False,
        "heart_disease": False,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 100.0,
        "bmi": 25.0,
        "smoking_status": "never smoked",
    }
    payload.update(overrides)
    return payload


def test_health_check(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid_input_returns_200(client):
    resp = client.post("/predict", json=valid_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert "probability" in body
    assert "risk_tier" in body
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_tier"] in ("Low", "Moderate", "High")
    assert body["threshold"] == pytest.approx(EXPECTED_THRESHOLD, abs=1e-4)


def test_predict_invalid_gender_returns_422(client):
    # "Other" is not in the allowed Literal set
    resp = client.post("/predict", json=valid_payload(gender="Other"))
    assert resp.status_code == 422


def test_predict_invalid_age_returns_422(client):
    # age is constrained to 0-120
    resp = client.post("/predict", json=valid_payload(age=150))
    assert resp.status_code == 422


def test_predict_missing_field_returns_422(client):
    payload = valid_payload()
    del payload["bmi"]
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_known_high_risk_patient(client):
    # Elderly, hypertensive, heart disease, high glucose, smoker --
    # verified against the real trained model: probability 0.7678, well above
    # the 0.4977 threshold, landing in the "High" tier (>0.50).
    high_risk = {
        "age": 75,
        "gender": "Male",
        "hypertension": True,
        "heart_disease": True,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 220.0,
        "bmi": 32.0,
        "smoking_status": "smokes",
    }
    resp = client.post("/predict", json=high_risk)
    assert resp.status_code == 200
    body = resp.json()
    assert body["risk_tier"] == "High"
    assert body["probability"] > 0.5
    assert body["above_threshold"] is True


def test_predict_known_low_risk_patient(client):
    # Young, no comorbidities, normal glucose/BMI, never smoked --
    # verified against the real trained model: probability 0.0129, below the
    # 0.4977 threshold, landing in the "Low" tier (<0.20).
    low_risk = {
        "age": 25,
        "gender": "Female",
        "hypertension": False,
        "heart_disease": False,
        "ever_married": "No",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 85.0,
        "bmi": 22.0,
        "smoking_status": "never smoked",
    }
    resp = client.post("/predict", json=low_risk)
    assert resp.status_code == 200
    body = resp.json()
    assert body["risk_tier"] == "Low"
    assert body["probability"] < 0.20
    assert body["above_threshold"] is False
