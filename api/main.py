"""
Credit Approval API
===================

FastAPI service wrapping the trained classifier.

Run locally:
    uvicorn api.main:app --reload --port 8000

Interactive docs are generated automatically at /docs.
"""

import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Make the shared module importable when the app runs from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import CATEGORIES, load_artifacts, predict, range_warnings  # noqa: E402

app = FastAPI(
    title="Credit Approval API",
    description=(
        "Predicts whether a credit card application is likely to be rejected. "
        "Trained on 1,496 applications with an 89/11 class split; scored on F1 "
        "for the rejection class rather than accuracy."
    ),
    version="1.0.0",
)

# Streamlit runs on a different origin, so the browser needs CORS permission.
# Narrow this to your deployed Streamlit URL before putting it in front of real users.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Loaded once at import rather than per request: unpickling on every call would
# dominate the response time.
try:
    ARTIFACTS = load_artifacts()
    LOAD_ERROR = None
except Exception as exc:  # surfaced through /health instead of crashing the process
    ARTIFACTS = None
    LOAD_ERROR = str(exc)


class Application(BaseModel):
    """One credit card application. Field constraints mirror the training ranges."""

    GENDER: Literal["F", "M"] = "F"
    Car_Owner: Literal["N", "Y"] = "N"
    Propert_Owner: Literal["N", "Y"] = "Y"
    Type_Income: Literal[tuple(CATEGORIES["Type_Income"])] = "Working"
    EDUCATION: Literal[tuple(CATEGORIES["EDUCATION"])] = "Higher education"
    Marital_status: Literal[tuple(CATEGORIES["Marital_status"])] = "Married"
    Housing_type: Literal[tuple(CATEGORIES["Housing_type"])] = "House / apartment"

    age_years: float = Field(35, ge=18, le=100, description="Applicant age in years")
    employed_years: float = Field(5, ge=0, le=60, description="Years in current employment")
    currently_employed: bool = Field(True, description="False marks pensioner / unemployed")

    Annual_income: float = Field(180_000, gt=0)
    CHILDREN: int = Field(0, ge=0, le=20)
    Family_Members: int = Field(2, ge=1, le=20)

    Work_Phone: int = Field(0, ge=0, le=1)
    Phone: int = Field(0, ge=0, le=1)
    EMAIL_ID: int = Field(0, ge=0, le=1)

    model_config = {
        "json_schema_extra": {
            "example": {
                "GENDER": "M",
                "Car_Owner": "Y",
                "Propert_Owner": "Y",
                "Type_Income": "Working",
                "EDUCATION": "Higher education",
                "Marital_status": "Married",
                "Housing_type": "House / apartment",
                "age_years": 42,
                "employed_years": 8,
                "currently_employed": True,
                "Annual_income": 225000,
                "CHILDREN": 1,
                "Family_Members": 3,
                "Work_Phone": 1,
                "Phone": 1,
                "EMAIL_ID": 0,
            }
        }
    }


class Prediction(BaseModel):
    prediction: int = Field(description="0 = approved, 1 = rejected")
    verdict: str
    rejection_probability: float
    threshold: float
    confidence: str
    warnings: list[str] = []


def _require_model():
    if ARTIFACTS is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {LOAD_ERROR}. Is credit_model.pkl present?",
        )


@app.get("/")
def root():
    return {
        "service": "Credit Approval API",
        "docs": "/docs",
        "endpoints": ["/health", "/schema", "/predict"],
    }


@app.get("/health")
def health():
    """Liveness probe. Also the fastest way to diagnose a bad deployment."""
    return {
        "status": "ok" if ARTIFACTS else "degraded",
        "model_loaded": ARTIFACTS is not None,
        "model_type": type(ARTIFACTS["model"]).__name__ if ARTIFACTS else None,
        "error": LOAD_ERROR,
    }


@app.get("/schema")
def schema():
    """Valid category values, so a client can build its form without guessing."""
    _require_model()
    return {
        "categories": CATEGORIES,
        "features": ARTIFACTS["feature_names"],
    }


@app.post("/predict", response_model=Prediction)
def predict_endpoint(application: Application, threshold: float = 0.5):
    """
    Score a single application.

    `threshold` is adjustable: lower it to catch more rejections at the cost of
    more false alarms. A sweep on the test set showed F1 peaking near 0.5.
    """
    _require_model()
    payload = application.model_dump()
    try:
        result = predict(payload, ARTIFACTS, threshold=threshold)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    result["warnings"] = range_warnings(payload)
    return result


@app.post("/predict/batch")
def predict_batch(applications: list[Application], threshold: float = 0.5):
    """Score many applications in one call \u2014 useful for bulk review queues."""
    _require_model()
    if len(applications) > 500:
        raise HTTPException(status_code=413, detail="Maximum 500 applications per request.")

    results = []
    for i, application in enumerate(applications):
        try:
            results.append(predict(application.model_dump(), ARTIFACTS, threshold))
        except ValueError as exc:
            results.append({"index": i, "error": str(exc)})
    return {"count": len(results), "results": results}
