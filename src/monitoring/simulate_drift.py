"""Exercise the drift monitor on controlled scenarios built from the held-out test split.

Scenarios (each is a plausible operational event, not random noise):
  S0  no drift           - the untouched test split (expected: no alerts)
  S1  price increase     - +15% MonthlyCharges for fibre customers (TotalCharges
                           unchanged, i.e. a fresh price rise)
  S2  acquisition push   - traffic dominated by new month-to-month customers
  S3  upstream bug       - PaymentMethod values renamed by a source system and
                           TotalCharges arriving null for 30% of rows

It also records a what-if probe: how each candidate's mean score for fibre
customers responds to a 15% price rise (S1), which exposed that the linear model
extrapolates a price effect in an implausible direction.

Run:  python -m src.monitoring.simulate_drift
"""
import json

import joblib
import numpy as np
import pandas as pd

from src import config
from src.monitoring.drift import compute_drift


def scenarios(test):
    rng = np.random.default_rng(config.SEED)
    s1 = test.copy()
    fibre = s1["InternetService"] == "Fiber optic"
    s1.loc[fibre, "MonthlyCharges"] = (s1.loc[fibre, "MonthlyCharges"] * 1.15).round(2)

    pool = test[(test["tenure"] <= 6) & (test["Contract"] == "Month-to-month")]
    s2 = pd.concat([test.sample(frac=0.5, random_state=config.SEED),
                    pool.sample(n=len(test) // 2, replace=True, random_state=config.SEED)],
                   ignore_index=True)

    s3 = test.copy()
    s3["PaymentMethod"] = s3["PaymentMethod"].replace(
        {"Electronic check": "E-Check", "Mailed check": "Paper cheque"})
    s3.loc[rng.random(len(s3)) < 0.30, "TotalCharges"] = np.nan
    return {"S0_no_drift": test, "S1_price_increase": s1,
            "S2_acquisition_push": s2, "S3_upstream_bug": s3}


def run():
    profile = json.loads((config.ARTIFACTS / "reference_profile.json").read_text())
    model = joblib.load(config.ARTIFACTS / "model.joblib")
    test = pd.read_csv(config.DATA_PROCESSED / "test.csv")
    out = {}
    for name, df in scenarios(test).items():
        X = df[config.INPUT_COLUMNS]
        scores = model.predict_proba(X)[:, 1]
        table, overall = compute_drift(profile, X, scores)
        flagged = table[table.status != "OK"].astype(object).where(
            table[table.status != "OK"].notna(), None)
        out[name] = {
            "overall": overall,
            "mean_score": float(scores.mean()),
            "score_psi": float(table.loc[table.feature == "__score__", "psi"].iloc[0]),
            "flagged": flagged[["feature", "psi", "ks_d", "null_rate", "unseen_rate", "status"]
                               ].to_dict("records"),
            "max_psi_feature": table.sort_values("psi", ascending=False).iloc[0][
                ["feature", "psi"]].to_dict(),
        }
        print(f"\n=== {name}: {overall} (mean score {scores.mean():.3f}) ===")
        print(table.head(6).to_string(index=False))
    out["price_shock_probe"] = price_shock_probe(test)
    print("\nprice-shock probe:", json.dumps(out["price_shock_probe"], indent=1))
    (config.REPORTS / "drift_scenarios.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def price_shock_probe(test):
    """Mean predicted churn for fibre customers before/after a +15% price rise.

    'fresh_rise' keeps TotalCharges unchanged (the rise just happened);
    'proportional' scales TotalCharges too (as if the price had always been higher).
    """
    X = test[config.INPUT_COLUMNS]
    fibre = X["InternetService"] == "Fiber optic"
    fresh, prop = X[fibre].copy(), X[fibre].copy()
    fresh["MonthlyCharges"] *= 1.15
    prop["MonthlyCharges"] *= 1.15
    prop["TotalCharges"] *= 1.15
    res = {}
    for name in ("logreg", "lgbm_weighted"):
        m = joblib.load(config.ARTIFACTS / "candidates" / f"{name}.joblib")
        res[name] = {k: round(float(m.predict_proba(df)[:, 1].mean()), 4)
                     for k, df in (("before", X[fibre]), ("fresh_rise", fresh),
                                   ("proportional", prop))}
    res["n_fibre_customers"] = int(fibre.sum())
    return res


if __name__ == "__main__":
    run()
