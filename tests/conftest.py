"""Shared test fixtures (Session 11)."""
import os
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import settings


@pytest.fixture(scope="session")
def client():
    """FastAPI test client with model loaded via lifespan startup."""
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def temp_predictions_log(tmp_path, monkeypatch):
    """Redirect predictions log to a temp file for every test."""
    log_file = tmp_path / "predictions.jsonl"
    monkeypatch.setattr("app.pred_store.settings.PREDICTIONS_LOG_PATH", str(log_file))
    return log_file


@pytest.fixture(scope="session")
def loaded_model_artifacts():
    """Load model artifacts once for the whole test session."""
    model_path = settings.resolve_path(settings.MODEL_PATH)
    if not model_path.exists():
        pytest.skip(f"Model file not found: {model_path}")
    return joblib.load(model_path)


@pytest.fixture
def valid_student_data():
    """Valid prediction request for Student Placement schema."""
    return {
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


@pytest.fixture
def sample_dataframe():
    """Small raw DataFrame for testing pipeline normalize_columns()."""
    return pd.DataFrame(
        {
            "Student_ID": [1, 2, 3],
            "Age": [21, 22, 20],
            "Gender": ["Male", "Female", "Female"],
            "Degree": ["B.Tech", "BCA", "MCA"],
            "Branch": ["CSE", "ECE", "IT"],
            "CGPA": [7.5, 6.9, 8.2],
            "Internships": [1, 0, 2],
            "Projects": [3, 2, 4],
            "Coding_Skills": [7, 5, 8],
            "Communication_Skills": [6, 7, 8],
            "Aptitude_Test_Score": [72, 65, 81],
            "Soft_Skills_Rating": [7, 6, 8],
            "Certifications": [2, 1, 2],
            "Backlogs": [0, 1, 0],
            "Placement_Status": ["Placed", "Not Placed", "Placed"],
        }
    )
