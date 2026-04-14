"""
API d'inferència - Student Placement Prediction (Sessió 6)

Endpoints:
    GET  /health  - Health check
    POST /predict - Fer predicció de col·locació
"""

from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import joblib
import pandas as pd

from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from app.schemas import StudentPlacementInput, PredictionResponse, HealthResponse
from app.pred_store import save_prediction, find_all_predictions

import logging
from app.config import settings, setup_logging

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

# Variables globals per emmagatzemar el model i scaler
_model = None
_scaler = None
_model_version = None

FEATURE_NAMES = [
    'age', 'gender', 'degree', 'branch', 'cgpa', 'internships', 'projects',
    'coding_skills', 'communication_skills', 'aptitude_test_score',
    'soft_skills_rating', 'certifications', 'backlogs',
]


def load_model():
    """Carregar el model i scaler a l'inici de l'aplicació."""
    global _model, _scaler, _model_version
    model_path = settings.resolve_path(settings.MODEL_PATH)
    logger.info(f"Carregant model des de {model_path}...")
    artifacts = joblib.load(str(model_path))
    _model = artifacts['model']
    _scaler = artifacts['scaler']

    # Backward-compatibility for serialized sklearn models missing this field.
    if hasattr(_model, 'predict_proba') and not hasattr(_model, 'multi_class'):
        _model.multi_class = 'auto'

    _model_version = settings.APP_VERSION
    logger.info(f"Model carregat: {type(_model).__name__}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestió del cicle de vida de l'aplicació (startup/shutdown)."""
    load_model()
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="API per predir si un estudiant serà col·locat durant el campus placement",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": _model is not None,
        "model_version": _model_version,
    }


@app.get("/predictions", tags=["Monitoring"])
async def get_predictions(limit: int = 100):
    """Retrieve recent predictions from the store (most recent first)."""
    try:
        predictions = find_all_predictions(limit=limit)
        return {
            "count": len(predictions),
            "predictions": predictions,
        }
    except Exception as e:
        logger.error(f"Failed to read predictions: {e}")
        raise HTTPException(status_code=500, detail="Failed to read prediction records")


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: StudentPlacementInput):
    """
    Endpoint de predicció.

    Accepta les característiques d'un estudiant (ja codificades numèricament)
    i retorna la predicció de col·locació.

    Codificació necessària:
      gender:  Female=0, Male=1
      degree:  B.Tech=0, BCA=1, MCA=2, B.Sc=3
      branch:  ECE=0, ME=1, Civil=2, CSE=3, IT=4
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    features_dict = request.model_dump()
    X = pd.DataFrame([features_dict])[FEATURE_NAMES]
    X_scaled = _scaler.transform(X)

    prediction = int(_model.predict(X_scaled)[0])

    probability = None
    if hasattr(_model, 'predict_proba'):
        proba = _model.predict_proba(X_scaled)[0]
        probability = float(proba[1])  # Probabilitat de Placed

    # Persist prediction record
    save_prediction(
        input_data=features_dict,
        prediction=prediction,
        probability=probability,
        model_version=_model_version or "unknown",
    )

    logger.info(
        "Prediction: %d | Probability: %s",
        prediction,
        f"{probability:.3f}" if probability is not None else "N/A",
    )

    return {
        "prediction": prediction,
        "probability": probability,
        "model_version": _model_version,
    }


@app.get("/")
def root():
    """Endpoint arrel amb informació bàsica."""
    return {
        "message": "Student Placement Prediction API",
        "version": settings.APP_VERSION,
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs",
        },
    }


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    """Custom handler per errors de validació de Pydantic."""
    return JSONResponse(
        status_code=422,
        content={
            "error": "ValidationError",
            "detail": str(exc),
        },
    )
