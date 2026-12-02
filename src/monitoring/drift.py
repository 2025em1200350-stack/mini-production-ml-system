"""Data / prediction drift checks against a reference profile frozen at training time.

* Continuous features and the model score: PSI on reference-decile bins + two-sample KS.
* Categorical features: PSI on category shares, with an explicit '__unseen__' bucket.
* Null-rate change per feature (catches upstream pipeline breakage early).

Run:  python -m src.monitoring.drift --current data/processed/test.csv
Exit code 2 if any ALERT is raised, so the command can gate a scheduled job.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config
from src.features import FeatureBuilder

CONTINUOUS = ["tenure", "MonthlyCharges", "TotalCharges"]
DISCRETE = config.CATEGORICAL + ["SeniorCitizen"]
EPS = 1e-4
PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_D_ALERT, KS_P = 0.10, 0.01
NULL_DELTA_ALERT = 0.05
SAMPLE_SIZE = 2000


def psi(ref_share, cur_share):
    r = np.clip(np.asarray(ref_share, float), EPS, None)
    c = np.clip(np.asarray(cur_share, float), EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _continuous_profile(values, rng):
    v = values[~np.isnan(values)]
    edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    counts = np.histogram(v, bins=edges)[0]
    sample = rng.choice(v, size=min(SAMPLE_SIZE, len(v)), replace=False)
    return {"edges": [float(e) if np.isfinite(e) else None for e in edges],
            "share": (counts / counts.sum()).tolist(),
            "sample": np.round(np.sort(sample), 4).tolist(),
            "null_rate": float(np.isnan(values).mean())}


def _edges(p):
    return np.array([-np.inf if e is None and i == 0 else np.inf if e is None else e
                     for i, e in enumerate(p["edges"])])


def build_reference_profile(X_raw, scores):
    rng = np.random.default_rng(config.SEED)
    X = FeatureBuilder().transform(X_raw)
    prof = {"n": int(len(X)), "continuous": {}, "discrete": {}}
    for col in CONTINUOUS:
        prof["continuous"][col] = _continuous_profile(X[col].to_numpy(float), rng)
    prof["continuous"]["__score__"] = _continuous_profile(np.asarray(scores, float), rng)
    for col in DISCRETE:
        s = X[col].astype(str).where(X[col].notna(), "__null__")
        prof["discrete"][col] = {"share": s.value_counts(normalize=True).to_dict(),
                                 "null_rate": float(X[col].isna().mean())}
    return prof


def _status(psi_v, ks_alert=False, null_alert=False):
    if psi_v >= PSI_ALERT or ks_alert or null_alert:
        return "ALERT"
    return "WARN" if psi_v >= PSI_WARN else "OK"


def compute_drift(profile, X_raw, scores=None):
    X = FeatureBuilder().transform(X_raw)
    rows = []
    cont = dict(profile["continuous"])
    if scores is None:
        cont.pop("__score__")
    for col, p in cont.items():
        cur = np.asarray(scores, float) if col == "__score__" else X[col].to_numpy(float)
        null_rate = float(np.isnan(cur).mean())
        v = cur[~np.isnan(cur)]
        share = np.histogram(v, bins=_edges(p))[0] / max(len(v), 1)
        ks = ks_2samp(p["sample"], v) if len(v) else None
        psi_v = psi(p["share"], share)
        ks_alert = bool(ks and ks.statistic > KS_D_ALERT and ks.pvalue < KS_P)
        null_alert = null_rate - p["null_rate"] > NULL_DELTA_ALERT
        rows.append({"feature": col, "type": "continuous", "psi": round(psi_v, 4),
                     "ks_d": round(float(ks.statistic), 4) if ks else None,
                     "ks_p": float(ks.pvalue) if ks else None,
                     "null_rate": round(null_rate, 4),
                     "status": _status(psi_v, ks_alert, null_alert)})
    for col, p in profile["discrete"].items():
        s = X[col].astype(str).where(X[col].notna(), "__null__")
        known = set(p["share"])
        s = s.where(s.isin(known), "__unseen__")
        cur = s.value_counts(normalize=True)
        cats = sorted(known | set(cur.index))
        psi_v = psi([p["share"].get(c, 0.0) for c in cats], [cur.get(c, 0.0) for c in cats])
        null_rate = float(X[col].isna().mean())
        unseen = float(cur.get("__unseen__", 0.0))
        null_alert = (null_rate - p["null_rate"] > NULL_DELTA_ALERT) or unseen > NULL_DELTA_ALERT
        rows.append({"feature": col, "type": "categorical", "psi": round(psi_v, 4),
                     "ks_d": None, "ks_p": None, "null_rate": round(null_rate, 4),
                     "unseen_rate": round(unseen, 4),
                     "status": _status(psi_v, False, null_alert)})
    df = pd.DataFrame(rows)
    order = {"ALERT": 0, "WARN": 1, "OK": 2}
    df = df.sort_values(["status", "psi"], key=lambda c: c.map(order) if c.name == "status"
                        else -c).reset_index(drop=True)
    overall = "ALERT" if (df.status == "ALERT").any() else (
        "WARN" if (df.status == "WARN").any() else "OK")
    return df, overall


def main(argv=None):
    import joblib
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--current", required=True, help="CSV of recent inference inputs")
    ap.add_argument("--out", help="optional JSON output path")
    a = ap.parse_args(argv)
    profile = json.loads((config.ARTIFACTS / "reference_profile.json").read_text())
    model = joblib.load(config.ARTIFACTS / "model.joblib")
    cur = pd.read_csv(a.current)
    scores = model.predict_proba(cur[[c for c in config.INPUT_COLUMNS if c in cur]])[:, 1]
    table, overall = compute_drift(profile, cur, scores)
    print(table.to_string(index=False))
    print(f"\nOVERALL: {overall}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"overall": overall, "features": table.to_dict("records")}, f, indent=2)
    return 2 if overall == "ALERT" else 0


if __name__ == "__main__":
    sys.exit(main())
