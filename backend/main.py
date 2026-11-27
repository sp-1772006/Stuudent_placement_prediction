"""FastAPI backend for the Student Placement Prediction System."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from schemas import HealthResponse, PredictionResponse, StudentPlacementInput

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "placement_model.pkl"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))

EXPECTED_FEATURES = [
    "IQ",
    "Prev_Sem_Result",
    "CGPA",
    "Academic_Performance",
    "Internship_Experience",
    "Extra_Curricular_Score",
    "Communication_Skills",
    "Projects_Completed",
]

model_state: dict[str, Any] = {
    "model": None,
    "error": None,
    "model_path": str(MODEL_PATH),
}


def load_saved_model() -> None:
    """Load the pre-trained Scikit-learn Pipeline once at application startup."""
    model_state["model"] = None
    model_state["error"] = None

    if not MODEL_PATH.exists():
        error_msg = f"Model file not found at '{MODEL_PATH}'."
        logger.error(error_msg)
        model_state["error"] = error_msg
        return

    try:
        loaded = joblib.load(MODEL_PATH)
        model_state["model"] = loaded
        logger.info("Successfully loaded placement model from %s", MODEL_PATH)
    except Exception as exc:
        error_msg = f"Failed to load model from '{MODEL_PATH}': {exc}"
        logger.exception(error_msg)
        model_state["error"] = error_msg


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_saved_model()
    yield
    model_state["model"] = None


app = FastAPI(
    title="Student Placement Prediction API",
    description="Predicts student placement using a pre-trained Scikit-learn Pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow browser requests from local static servers or file:// pages.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    """Return readable validation error messages for invalid requests."""
    messages: list[str] = []
    for err in exc.errors():
        loc = " -> ".join(str(part) for part in err.get("loc", []) if part != "body")
        msg = err.get("msg", "Invalid value")
        # Strip Pydantic's 'Value error, ' prefix for cleaner user-facing text.
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        messages.append(f"{loc}: {msg}" if loc else msg)

    summary = "; ".join(messages) if messages else "Invalid request payload."
    return JSONResponse(
        status_code=422,
        content={
            "detail": jsonable_encoder(exc.errors()),
            "message": f"Validation error: {summary}",
        },
    )


@app.get("/", summary="Backend status check")
def root() -> dict[str, Any]:
    """Check whether the FastAPI backend is running."""
    return {
        "status": "running",
        "service": "Student Placement Prediction API",
        "model_loaded": model_state["model"] is not None,
        "docs_url": "/docs",
    }


@app.get("/health", response_model=HealthResponse, summary="Model health check")
def health_check() -> JSONResponse:
    """Verify whether placement_model.pkl is loaded and ready for inference."""
    loaded = model_state["model"] is not None
    features = EXPECTED_FEATURES
    if loaded and hasattr(model_state["model"], "feature_names_in_"):
        features = [str(col) for col in model_state["model"].feature_names_in_]

    payload = HealthResponse(
        status="healthy" if loaded else "unhealthy",
        model_loaded=loaded,
        model_path=model_state["model_path"],
        expected_features=features,
        error=model_state["error"],
    )
    http_status = status.HTTP_200_OK if loaded else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_status, content=payload.model_dump())


def _build_raw_dataframe(student: StudentPlacementInput) -> pd.DataFrame:
    """Convert validated JSON payload into a raw DataFrame for the saved Pipeline.

    Converts Python None to np.nan so the Pipeline's SimpleImputer(missing_values=nan)
    handles missing values automatically without manual imputation or encoding.
    """
    raw_row = student.model_dump()
    ordered_row = {
        col: (np.nan if raw_row[col] is None else raw_row[col])
        for col in EXPECTED_FEATURES
    }
    return pd.DataFrame([ordered_row], columns=EXPECTED_FEATURES)


@app.post("/predict", response_model=PredictionResponse, summary="Predict student placement")
def predict_placement(student: StudentPlacementInput) -> PredictionResponse:
    """Run the saved Scikit-learn Pipeline on raw student attributes."""
    model = model_state["model"]
    if model is None:
        detail = model_state["error"] or "Model is not loaded."
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Prediction unavailable: {detail}",
        )

    input_df = _build_raw_dataframe(student)

    try:
        prediction_value = str(model.predict(input_df)[0])
        yes_probability: float | None = None
        if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
            classes = [str(c) for c in model.classes_]
            if "Yes" in classes:
                yes_idx = classes.index("Yes")
                yes_probability = round(float(model.predict_proba(input_df)[0][yes_idx]) * 100, 2)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid input for model pipeline: {exc}",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected prediction error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed due to an internal error: {exc}",
        ) from exc

    if prediction_value == "Yes":
        message = "Congratulations! The model predicts that you may get placed."
    else:
        message = (
            "The model predicts that placement may be challenging right now. "
            "Focus on improving skills, projects, and academic scores."
        )

    return PredictionResponse(
        prediction=prediction_value,
        placement_probability=yes_probability,
        message=message,
    )
