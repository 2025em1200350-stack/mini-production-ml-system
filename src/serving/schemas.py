"""Request/response contracts for the churn scoring API.

Design choices
* Categorical fields are closed Literal sets: an unknown category on the online
  path almost always means an upstream bug, so it is rejected with 422 rather
  than silently scored. (The batch path is lenient instead; see predict_batch.py.)
* Numeric bounds are wider than the training range (tenure <= 72,
  MonthlyCharges <= 118.75) so that plausible future values are accepted and
  handled by the fitted clipper plus drift monitoring, while absurd values
  (negative tenure, 1e9 charges, NaN/inf) are rejected.
* Cross-field rules that hold for 100% of the 7,043 source rows are enforced,
  e.g. PhoneService == "No"  <=>  MultipleLines == "No phone service".
* TotalCharges is optional: it is the one field that is legitimately blank in
  the source system (brand-new customers). The pipeline imputes it.
"""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]
ADDON_FIELDS = ("OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies")


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True, json_schema_extra={
        "example": {
            "customerID": "7590-VHVEG", "SeniorCitizen": 0, "Partner": "Yes",
            "Dependents": "No", "tenure": 1, "PhoneService": "No",
            "MultipleLines": "No phone service", "InternetService": "DSL",
            "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
            "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
            "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85,
            "TotalCharges": 29.85}})

    customerID: Optional[str] = Field(None, max_length=64)
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(gt=0, le=500, allow_inf_nan=False)
    TotalCharges: Optional[float] = Field(None, ge=0, le=50_000, allow_inf_nan=False)

    @model_validator(mode="after")
    def _consistency(self):
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError("MultipleLines must be 'No phone service' iff PhoneService is 'No'")
        no_net = self.InternetService == "No"
        for f in ADDON_FIELDS:
            if no_net != (getattr(self, f) == "No internet service"):
                raise ValueError(f"{f} must be 'No internet service' iff InternetService is 'No'")
        return self


class Prediction(BaseModel):
    customerID: Optional[str]
    churn_probability: float = Field(ge=0, le=1)
    contact: bool = Field(description="probability >= decision threshold")
    risk_band: Literal["low", "medium", "high"]
    threshold: float
    source: Literal["model", "fallback"]
    model_version: str


class BatchRequest(BaseModel):
    records: list[CustomerFeatures] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    n: int
    source: Literal["model", "fallback"]
    predictions: list[Prediction]


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    fallback_loaded: bool
    model_version: str
    uptime_s: float
    detail: Optional[str] = None
