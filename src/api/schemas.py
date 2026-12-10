"""Pydantic v2 request/response contracts for the prediction API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

BinaryResult = Literal["Positive", "Negative"] | None

EXAMPLE: dict = {
    "age": 45,
    "gender": "Female",
    "esr": 38.0,
    "crp": 21.5,
    "rf": 32.0,
    "anti_ccp": 30.0,
    "hla_b27": "Negative",
    "ana": "Positive",
    "anti_ro": "Positive",
    "anti_la": "Negative",
    "anti_dsdna": "Positive",
    "anti_sm": "Negative",
    "c3": 120.0,
    "c4": 40.0,
}


class PatientInput(BaseModel):
    """Raw laboratory panel for one patient (all values optional except demographics)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": EXAMPLE},
        str_strip_whitespace=True,
    )

    age: int = Field(ge=18, le=100, description="Age in years")
    gender: Literal["Male", "Female"]
    esr: float | None = Field(default=None, ge=0, le=150, description="Erythrocyte sedimentation rate, mm/h")
    crp: float | None = Field(default=None, ge=0, le=400, description="C-reactive protein, mg/L")
    rf: float | None = Field(default=None, ge=0, le=1000, description="Rheumatoid factor, IU/mL")
    anti_ccp: float | None = Field(default=None, ge=0, le=1000, description="Anti-CCP, U/mL")
    hla_b27: BinaryResult = None
    ana: BinaryResult = None
    anti_ro: BinaryResult = None
    anti_la: BinaryResult = None
    anti_dsdna: BinaryResult = None
    anti_sm: BinaryResult = None
    c3: float | None = Field(default=None, ge=10, le=300, description="Complement C3, mg/dL")
    c4: float | None = Field(default=None, ge=1, le=100, description="Complement C4, mg/dL")


class BatchInput(BaseModel):
    """A batch of 1..100 patients."""

    patients: list[PatientInput] = Field(min_length=1, max_length=100)


class RankedDiagnosis(BaseModel):
    class_id: str
    disease: str
    probability: float = Field(ge=0, le=1)


class ShapContribution(BaseModel):
    feature: str
    value: float | None
    shap_value: float
    direction: Literal["increases", "decreases"]


class OodIssue(BaseModel):
    feature: str
    value: float | str | None = None
    low: float | None = None
    high: float | None = None
    severity: Literal["warning", "severe"]
    reason: str


class PredictionResponse(BaseModel):
    predicted_class: str
    predicted_disease: str
    probability: float
    triage_class: str
    prediction_set: list[str] = []
    conformal_alpha: float | None = None
    abstain: bool = False
    requires_review: bool = False
    review_reason: str | None = None
    out_of_distribution: bool = False
    outside_reference_range: bool = False
    ood_features: list[OodIssue] = []
    ood_warning: str | None = None
    top3: list[RankedDiagnosis]
    urgent: bool
    urgent_reason: str
    shap_top_features: list[ShapContribution]
    model_version: str
    latency_ms: float
    request_id: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
    detail: str | None = None


class ModelInfoResponse(BaseModel):
    model_version: str
    trained_at: str | None = None
    class_order: list[str]
    feature_names: list[str]
    thresholds: dict[str, float]
    metrics: dict
    library_versions: dict
    dataset_sha256: str | None = None


class FeaturesResponse(BaseModel):
    patient_id: str
    source: Literal["online", "offline"]
    features: dict
