"""Artifact loading and scoring, independent of any web framework.

Used by both the FastAPI app and the batch CLI, so the two inference paths
share one implementation of loading, scoring and fallback.

Degradation ladder
  1. model.joblib  (prior-corrected classifier pipeline)
  2. fallback_table.json  (churn rate per Contract x tenure bucket, learned on train)
  3. training prior (constant), if even the fallback table cannot be read
"""
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.models import HeuristicScorer

log = logging.getLogger("model_service")


class ModelService:
    def __init__(self, artifact_dir=None):
        self.dir = Path(artifact_dir or config.ARTIFACTS)
        self.started = time.time()
        self.model, self.fallback, self.meta = None, None, {}
        self.load_error = None
        self._load()

    # ------------------------------------------------------------------ loading
    def _load(self):
        try:
            self.meta = json.loads((self.dir / "metadata.json").read_text())
        except Exception as e:  # noqa: BLE001 - metadata is optional for scoring
            log.error("metadata unavailable: %s", e)
        try:
            self.fallback = HeuristicScorer.from_json(self.dir / "fallback_table.json")
        except Exception as e:  # noqa: BLE001
            log.error("fallback table unavailable: %s", e)
        try:
            self.model = joblib.load(self.dir / "model.joblib")
            self._self_test()
            log.info("model loaded: %s", self.version)
        except Exception as e:  # noqa: BLE001 - any failure => serve from fallback
            self.model, self.load_error = None, f"{type(e).__name__}: {e}"
            log.error("model unavailable, serving fallback: %s", self.load_error)

    def _self_test(self):
        """Score one canned record at start-up so a broken artifact fails fast."""
        probe = pd.DataFrame([{
            "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 12,
            "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
            "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
            "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
            "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Mailed check", "MonthlyCharges": 50.0, "TotalCharges": 600.0}])
        p = self.model.predict_proba(probe)[:, 1]
        if not (np.isfinite(p).all() and 0 <= p[0] <= 1):
            raise ValueError("self-test produced an invalid probability")

    # ---------------------------------------------------------------- properties
    @property
    def version(self):
        return self.meta.get("model_version", "unknown") if self.model else "fallback-heuristic"

    @property
    def threshold(self):
        return float(self.meta.get("threshold", 0.5))

    @property
    def fallback_threshold(self):
        t = getattr(self.fallback, "threshold_", None)
        return float(t if t is not None else self.meta.get("fallback_threshold", 0.5))

    @property
    def prior(self):
        if self.fallback is not None:
            return self.fallback.prior_
        return float(self.meta.get("train_prior", 0.2653))

    # ------------------------------------------------------------------ scoring
    def score(self, df: pd.DataFrame):
        """Return (probabilities, source, threshold, version) for a frame of inputs."""
        if self.model is not None:
            try:
                p = self.model.predict_proba(df)[:, 1]
                if not np.isfinite(p).all():
                    raise ValueError("non-finite probability")
                return p, "model", self.threshold, self.version
            except Exception:  # noqa: BLE001
                log.exception("model scoring failed for %d rows; using fallback", len(df))
        if self.fallback is not None:
            try:
                p = self.fallback.predict_proba(df)[:, 1]
                return p, "fallback", self.fallback_threshold, "fallback-heuristic"
            except Exception:  # noqa: BLE001
                log.exception("fallback scoring failed; using constant prior")
        return (np.full(len(df), self.prior), "fallback", self.fallback_threshold,
                "fallback-prior")


def risk_band(p, threshold):
    """low: below the contact threshold; high: at least as likely to churn as not."""
    if p < threshold:
        return "low"
    return "high" if p >= max(0.5, threshold) else "medium"
