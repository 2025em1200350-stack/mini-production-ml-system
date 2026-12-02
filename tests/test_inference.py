import shutil

import numpy as np
import pandas as pd
import pytest

from src import config
from src.serving.model_service import ModelService, risk_band


@pytest.fixture(scope="module")
def svc():
    return ModelService()


def test_scores_are_valid_probabilities(svc, test_frame):
    p, source, thr, _ = svc.score(test_frame[config.INPUT_COLUMNS])
    assert source == "model"
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert 0 < thr < 1


def test_scoring_is_deterministic_and_row_independent(svc, test_frame):
    X = test_frame[config.INPUT_COLUMNS].head(50)
    batch = svc.score(X)[0]
    single = np.array([svc.score(X.iloc[[i]])[0][0] for i in range(len(X))])
    np.testing.assert_allclose(batch, single, rtol=1e-12)
    np.testing.assert_allclose(batch, svc.score(X)[0])


def test_probabilities_are_calibrated_on_average(svc):
    val = pd.read_csv(config.DATA_PROCESSED / "val.csv")
    p = svc.score(val[config.INPUT_COLUMNS])[0]
    assert abs(p.mean() - val[config.TARGET].mean()) < 0.02


def test_robust_to_missing_unseen_and_extreme_values(svc, record):
    rows = pd.DataFrame([
        {**record, "Contract": "Weekly"},                      # unseen category
        {**record, "PaymentMethod": None, "TotalCharges": None},  # missing values
        {**record, "MonthlyCharges": 1e9, "TotalCharges": 1e12},  # extreme outliers
        {k: None for k in record},                             # everything missing
    ])
    p, source, _, _ = svc.score(rows[config.INPUT_COLUMNS])
    assert source == "model" and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_extreme_values_are_clipped_not_extrapolated(svc, record, test_frame):
    hi = float(test_frame["MonthlyCharges"].max())
    base = pd.DataFrame([{**record, "MonthlyCharges": hi * 1.5}])
    absurd = pd.DataFrame([{**record, "MonthlyCharges": 1e9}])
    assert svc.score(base)[0][0] == pytest.approx(svc.score(absurd)[0][0])


def test_missing_model_artifact_uses_fallback(tmp_path, record):
    d = tmp_path / "a"
    shutil.copytree(config.ARTIFACTS, d, ignore=shutil.ignore_patterns("candidates"))
    (d / "model.joblib").unlink()
    s = ModelService(d)
    p, source, thr, version = s.score(pd.DataFrame([record]))
    assert s.model is None and source == "fallback" and version == "fallback-heuristic"
    assert thr == s.fallback_threshold and 0 < p[0] < 1


def test_corrupt_model_artifact_uses_fallback(tmp_path, record):
    d = tmp_path / "b"
    shutil.copytree(config.ARTIFACTS, d, ignore=shutil.ignore_patterns("candidates"))
    (d / "model.joblib").write_bytes(b"not a pickle")
    s = ModelService(d)
    assert s.model is None and "Error" in s.load_error
    assert s.score(pd.DataFrame([record]))[1] == "fallback"


def test_no_artifacts_at_all_returns_prior(tmp_path, record):
    s = ModelService(tmp_path)
    p, source, _, version = s.score(pd.DataFrame([record]))
    assert source == "fallback" and version == "fallback-prior"
    assert p[0] == pytest.approx(s.prior)


def test_runtime_scoring_failure_falls_back(svc, record, monkeypatch):
    def boom(_):
        raise RuntimeError("simulated failure")
    monkeypatch.setattr(svc.model, "predict_proba", boom)
    assert svc.score(pd.DataFrame([record]))[1] == "fallback"


def test_risk_band_consistent_with_threshold():
    assert risk_band(0.10, 0.24) == "low"
    assert risk_band(0.30, 0.24) == "medium"
    assert risk_band(0.70, 0.24) == "high"
    assert risk_band(0.52, 0.54) == "low"       # never 'high' while not contacted
