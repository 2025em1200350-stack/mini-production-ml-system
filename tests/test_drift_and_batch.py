import json

import numpy as np
import pandas as pd

from src import config
from src.monitoring.drift import compute_drift, psi
from src.predict_batch import run as run_batch


def _profile():
    return json.loads((config.ARTIFACTS / "reference_profile.json").read_text())


def test_psi_basics():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.25


def test_no_drift_on_held_out_split(test_frame):
    _, overall = compute_drift(_profile(), test_frame[config.INPUT_COLUMNS])
    assert overall == "OK"


def test_shift_and_unseen_categories_alert(test_frame):
    X = test_frame[config.INPUT_COLUMNS].copy()
    X["tenure"] = np.minimum(X["tenure"], 3)
    X["PaymentMethod"] = "Crypto"
    table, overall = compute_drift(_profile(), X)
    flagged = set(table.loc[table.status == "ALERT", "feature"])
    assert overall == "ALERT" and {"tenure", "PaymentMethod"} <= flagged


def test_batch_cli_scores_messy_input(tmp_path, test_frame):
    df = test_frame.drop(columns=[config.TARGET]).head(20).copy()
    df.loc[0, "Contract"] = "Weekly"
    df.loc[1, "MonthlyCharges"] = np.nan
    df.loc[2, "TotalCharges"] = 1e12
    df = df.drop(columns=["TechSupport"])
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    df.to_csv(src, index=False)
    code, summary = run_batch(src, dst)
    out = pd.read_csv(dst)
    assert code == 0 and len(out) == 20
    assert out[config.ID_COL].tolist() == df[config.ID_COL].tolist()
    assert out["churn_probability"].between(0, 1).all()
    dq = summary["data_quality"]
    assert dq["unseen_categories"]["Contract"]["rows"] == 1
    assert dq["missing_values"]["MonthlyCharges"] == 1
    assert dq["missing_values"]["TechSupport"] == 20


def test_batch_cli_fails_fast_without_critical_column(tmp_path, test_frame):
    src = tmp_path / "in.csv"
    test_frame.drop(columns=["Contract"]).head(5).to_csv(src, index=False)
    assert run_batch(src, tmp_path / "out.csv")[0] == 1
