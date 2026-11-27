"""Pydantic schemas for the Student Placement Prediction API."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _validate_numeric(value: Any, *, allow_float: bool = True) -> Optional[float | int]:
    """Ensure numeric inputs are real finite numbers (reject booleans and non-numeric strings)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid numbers.")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("Empty string is not a valid number; send null or a number.")
        try:
            num = float(stripped)
        except ValueError as exc:
            raise ValueError(f"'{value}' is not a valid number.") from exc
    elif isinstance(value, (int, float)):
        num = float(value)
    else:
        raise ValueError(f"Expected a number, got {type(value).__name__}.")

    if not math.isfinite(num):
        raise ValueError("Number must be finite (NaN and Infinity are not allowed).")

    if not allow_float:
        if not num.is_integer():
            raise ValueError("Value must be a whole integer.")
        return int(num)
    return num


def _validate_float(value: Any) -> Optional[float]:
    return _validate_numeric(value, allow_float=True)


def _validate_int(value: Any) -> Optional[int]:
    result = _validate_numeric(value, allow_float=False)
    return int(result) if result is not None else None


def _validate_internship(value: Any) -> Optional[Literal["Yes", "No"]]:
    """Normalize and validate Internship_Experience against the trained encoder categories."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Internship_Experience must be a string ('Yes' or 'No').")
    cleaned = value.strip().lower()
    if cleaned == "yes":
        return "Yes"
    if cleaned == "no":
        return "No"
    raise ValueError(
        f"Unknown value '{value}' for Internship_Experience. Allowed values are 'Yes' or 'No'."
    )


FiniteFloat = Annotated[Optional[float], BeforeValidator(_validate_float)]
FiniteInt = Annotated[Optional[int], BeforeValidator(_validate_int)]
InternshipCategory = Annotated[
    Optional[Literal["Yes", "No"]], BeforeValidator(_validate_internship)
]


class StudentPlacementInput(BaseModel):
    """Input schema matching the exact 8 features expected by placement_model.pkl."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "IQ": 112,
                "Prev_Sem_Result": 8.2,
                "CGPA": 8.5,
                "Academic_Performance": 8,
                "Internship_Experience": "Yes",
                "Extra_Curricular_Score": 7,
                "Communication_Skills": 8,
                "Projects_Completed": 4,
            }
        },
    )

    IQ: FiniteFloat = Field(
        ...,
        ge=40,
        le=200,
        description="Student IQ score (typically 40 to 200; null uses model median imputer).",
    )
    Prev_Sem_Result: FiniteFloat = Field(
        ...,
        ge=0.0,
        le=10.0,
        description="Previous semester GPA/result on a 0.0 to 10.0 scale.",
    )
    CGPA: FiniteFloat = Field(
        ...,
        ge=0.0,
        le=11.0,
        description="Cumulative GPA (typically 0.0 to 10.0; up to 11.0 supported).",
    )
    Academic_Performance: FiniteFloat = Field(
        ...,
        ge=0.0,
        le=10.0,
        description="Academic performance rating on a 0 to 10 scale.",
    )
    Internship_Experience: InternshipCategory = Field(
        ...,
        description="Whether the student has internship experience ('Yes' or 'No').",
    )
    Extra_Curricular_Score: FiniteFloat = Field(
        ...,
        ge=0.0,
        le=10.0,
        description="Extra-curricular activities score on a 0 to 10 scale.",
    )
    Communication_Skills: FiniteFloat = Field(
        ...,
        ge=0.0,
        le=10.0,
        description="Communication skills rating on a 0 to 10 scale.",
    )
    Projects_Completed: FiniteInt = Field(
        ...,
        ge=0,
        le=50,
        description="Total number of projects completed (integer >= 0).",
    )


class PredictionResponse(BaseModel):
    """Output schema returned by POST /predict."""

    prediction: str
    placement_probability: Optional[float] = None
    message: str


class HealthResponse(BaseModel):
    """Output schema returned by GET /health."""

    status: str
    model_loaded: bool
    model_path: str
    expected_features: list[str]
    error: Optional[str] = None
