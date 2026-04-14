"""Model loading tests (Session 11) — 2 tests."""

import pandas as pd


def test_model_loads_successfully(loaded_model_artifacts):
    """Model artifacts load and contain model/scaler with required methods."""
    assert loaded_model_artifacts is not None
    assert "model" in loaded_model_artifacts
    assert "scaler" in loaded_model_artifacts

    model = loaded_model_artifacts["model"]
    scaler = loaded_model_artifacts["scaler"]

    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")
    assert hasattr(scaler, "transform")


def test_model_prediction_format(loaded_model_artifacts):
    """Prediction is binary and probabilities are in [0, 1]."""
    model = loaded_model_artifacts["model"]
    scaler = loaded_model_artifacts["scaler"]

    X = pd.DataFrame([
        {
            "age": 21,
            "gender": 1,
            "degree": 0,
            "branch": 3,
            "cgpa": 7.5,
            "internships": 1,
            "projects": 3,
            "coding_skills": 7,
            "communication_skills": 6,
            "aptitude_test_score": 72,
            "soft_skills_rating": 7,
            "certifications": 2,
            "backlogs": 0,
        }
    ])

    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]
    assert prediction in [0, 1]

    proba = model.predict_proba(X_scaled)[0]
    assert len(proba) == 2
    assert all(0.0 <= p <= 1.0 for p in proba)
