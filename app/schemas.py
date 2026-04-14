"""
Pydantic Schemas - Student Placement (Sessió 6)

Models per validació de requests/responses amb restriccions de rang.

Codificació de categòriques (aplicada pel pipeline):
  - gender:  Female=0, Male=1
  - degree:  B.Tech=0, BCA=1, MCA=2, B.Sc=3
  - branch:  ECE=0, ME=1, Civil=2, CSE=3, IT=4
"""

from pydantic import BaseModel, Field
from typing import Optional


class StudentPlacementInput(BaseModel):
    """Request schema per predicció de col·locació d'estudiant (13 features)."""

    age: int = Field(..., ge=18, le=24, description="Edat en anys (18-24)")
    gender: int = Field(..., ge=0, le=1, description="Gènere: 0=Female, 1=Male")
    degree: int = Field(
        ..., ge=0, le=3,
        description="Titulació: 0=B.Tech, 1=BCA, 2=MCA, 3=B.Sc"
    )
    branch: int = Field(
        ..., ge=0, le=4,
        description="Branca: 0=ECE, 1=ME, 2=Civil, 3=CSE, 4=IT"
    )
    cgpa: float = Field(..., ge=4.5, le=9.8, description="CGPA (4.5–9.8)")
    internships: int = Field(..., ge=0, le=3, description="Nombre d'estàgies (0-3)")
    projects: int = Field(..., ge=1, le=6, description="Nombre de projectes (1-6)")
    coding_skills: int = Field(..., ge=1, le=10, description="Habilitats de programació (1-10)")
    communication_skills: int = Field(
        ..., ge=1, le=10, description="Habilitats comunicatives (1-10)"
    )
    aptitude_test_score: int = Field(
        ..., ge=35, le=100, description="Puntuació test d'aptitud (35-100)"
    )
    soft_skills_rating: int = Field(
        ..., ge=1, le=10, description="Valoració soft skills (1-10)"
    )
    certifications: int = Field(..., ge=0, le=3, description="Nombre de certificacions (0-3)")
    backlogs: int = Field(..., ge=0, le=3, description="Nombre de backlogs (0-3)")

    model_config = {
        "json_schema_extra": {
            "examples": [{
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
            }]
        }
    }


class PredictionResponse(BaseModel):
    """Response schema per l'endpoint de predicció."""

    prediction: int = Field(
        ..., description="Predicció binària: 0=Not Placed, 1=Placed"
    )
    probability: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confiança de la predicció")
    model_version: str = Field(..., description="Versió del model")


class HealthResponse(BaseModel):
    """Response schema per l'endpoint de health check."""

    status: str = Field(..., description="Estat del servei: 'healthy' o 'unhealthy'")
    model_loaded: bool = Field(..., description="Si el model està carregat")
    model_version: Optional[str] = Field(None, description="Versió del model carregat")


class ErrorResponse(BaseModel):
    """Response schema per errors."""

    error: str = Field(..., description="Tipus d'error")
    detail: str = Field(..., description="Detalls de l'error")
