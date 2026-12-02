"""Metrics, business-value model, and the one-shot held-out test evaluation.

Run (after train.py):  python -m src.evaluate
"""
import json
import logging

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from src import config
from src.data_pipeline import xy
from src.models import HeuristicScorer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- metrics
def recall_at_precision(y, s, min_precision=config.MIN_PRECISION):
    """Highest recall achievable while keeping precision >= min_precision."""
    prec, rec, _ = precision_recall_curve(y, s)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def net_value(y, s, monthly, threshold, cost=config.OFFER_COST,
              success=config.OFFER_SUCCESS, horizon=config.VALUE_HORIZON_MONTHS):
    """Expected net revenue (USD) of sending an offer to everyone with score >= threshold.

    A targeted true churner is saved with probability `success`, preserving
    `horizon` months of their own MonthlyCharges; every offer costs `cost`.
    """
    target = np.asarray(s) >= threshold
    saved = success * horizon * np.asarray(monthly) * np.asarray(y)
    return float((saved[target]).sum() - cost * target.sum())


def value_curve(y, s, monthly, thresholds, **kw):
    return np.array([net_value(y, s, monthly, t, **kw) for t in thresholds])


def best_value_threshold(y, s, monthly, **kw):
    grid = np.round(np.arange(0.02, 0.981, 0.01), 2)
    vals = value_curve(y, s, monthly, grid, **kw)
    i = int(np.argmax(vals))
    return float(grid[i]), float(vals[i])


def best_f1_threshold(y, s):
    grid = np.round(np.arange(0.02, 0.981, 0.01), 2)
    f1s = [f1_score(y, s >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def summarize(y, s, monthly, threshold):
    pred = (np.asarray(s) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "brier": float(brier_score_loss(y, s)),
        f"recall_at_p{int(config.MIN_PRECISION * 100)}": recall_at_precision(y, s),
        "threshold": threshold,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_churn": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "flagged_share": float(pred.mean()),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "net_value_usd": net_value(y, s, monthly, threshold),
    }


def bootstrap_ci(y, scores_a, scores_b=None, n=1000, seed=config.SEED):
    """95% percentile bootstrap CI for PR-AUC (or for the paired difference a-b)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        a = average_precision_score(y[idx], scores_a[idx])
        stats.append(a - average_precision_score(y[idx], scores_b[idx])
                     if scores_b is not None else a)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------ test evaluation
def load_candidates():
    c = {}
    for name in ("logreg", "lgbm_weighted", "lgbm_unweighted"):
        c[name] = joblib.load(config.ARTIFACTS / "candidates" / f"{name}.joblib")
    c["heuristic"] = HeuristicScorer.from_json(config.ARTIFACTS / "fallback_table.json")
    return c


def run():
    meta = json.loads((config.ARTIFACTS / "metadata.json").read_text())
    thr = meta["threshold"]
    chosen = meta["selected_candidate"]
    val = pd.read_csv(config.DATA_PROCESSED / "val.csv")
    test = pd.read_csv(config.DATA_PROCESSED / "test.csv")
    Xv, yv = xy(val)
    Xt, yt = xy(test)
    mv, mt = val["MonthlyCharges"].to_numpy(), test["MonthlyCharges"].to_numpy()
    models = load_candidates()

    test_scores = {k: m.predict_proba(Xt)[:, 1] for k, m in models.items()}
    val_scores = {k: m.predict_proba(Xv)[:, 1] for k, m in models.items()}
    test_scores["prior"] = np.full(len(yt), meta["train_prior"])
    val_scores["prior"] = np.full(len(yv), meta["train_prior"])

    results = {}
    for k, s in test_scores.items():
        # each candidate is judged at its own validation-chosen value threshold
        t = thr if k == chosen else best_value_threshold(yv, val_scores[k], mv)[0]
        results[k] = summarize(yt, s, mt, t)
        results[k]["pr_auc_ci95"] = bootstrap_ci(yt, s) if k != "prior" else None

    diff = {}
    for other in ("logreg", "lgbm_weighted", "heuristic"):
        if other != chosen:
            diff[f"{chosen}_minus_{other}"] = bootstrap_ci(
                yt, test_scores[chosen], test_scores[other])

    # Policy comparisons on test (same business assumptions)
    policies = {
        "contact_nobody": 0.0,
        "contact_everyone": net_value(yt, np.ones_like(yt, dtype=float), mt, 0.0),
        "heuristic_rule": results["heuristic"]["net_value_usd"],
        "selected_model": results[chosen]["net_value_usd"],
        "oracle": net_value(yt, yt.astype(float), mt, 0.5),
    }

    # Sensitivity of the value-optimal threshold (chosen on validation) to assumptions
    sens = []
    for cost in (20, 40, 60, 100):
        for succ in (0.2, 0.3, 0.5):
            t, _ = best_value_threshold(yv, val_scores[chosen], mv, cost=cost, success=succ)
            sens.append({"offer_cost": cost, "success": succ, "threshold": t,
                         "test_net_value": net_value(yt, test_scores[chosen], mt, t,
                                                     cost=cost, success=succ),
                         "test_flagged_share": float((test_scores[chosen] >= t).mean())})

    out = {"selected": chosen, "threshold": thr, "test": results,
           "paired_pr_auc_diff_ci95": diff, "policies_test_usd": policies,
           "sensitivity": sens}
    (config.REPORTS / "test_metrics.json").write_text(json.dumps(out, indent=2))
    make_figures(yv, val_scores, mv, yt, test_scores, chosen, thr, models)
    return out


# ------------------------------------------------------------------------- figures
LABELS = {"prior": "Prior (dummy)", "heuristic": "Heuristic rule",
          "logreg": "Logistic (weighted+corr.)", "lgbm_weighted": "LightGBM (weighted+corr.)",
          "lgbm_unweighted": "LightGBM (unweighted)"}


def make_figures(yv, val_scores, mv, yt, test_scores, chosen, thr, models):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    ax = axes[0]
    for k in ("heuristic", "logreg", "lgbm_weighted"):
        p, r, _ = precision_recall_curve(yt, test_scores[k])
        ax.plot(r, p, label=f"{LABELS[k]} (AP={average_precision_score(yt, test_scores[k]):.3f})",
                lw=2 if k == chosen else 1.2, drawstyle="steps-post")
    ax.axhline(yt.mean(), ls=":", c="grey", label=f"Prior ({yt.mean():.3f})")
    ax.axhline(config.MIN_PRECISION, ls="--", c="black", lw=0.7)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall (test)")
    ax.legend(fontsize=7, loc="upper right"); ax.set_ylim(0, 1.02)

    ax = axes[1]
    grid = np.round(np.arange(0.02, 0.981, 0.01), 2)
    for k in ("heuristic", "logreg", "lgbm_weighted"):
        ax.plot(grid, value_curve(yv, val_scores[k], mv, grid) / 1000, label=LABELS[k],
                lw=2 if k == chosen else 1.2)
    ax.axvline(thr, ls="--", c="black", lw=0.8)
    ax.axhline(0, c="grey", lw=0.6)
    ax.set_xlabel("Score threshold"); ax.set_ylabel("Net value (USD '000)")
    ax.set_title("Expected net value vs threshold (validation)")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(config.FIGURES / "pr_and_value.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    ax = axes[0]
    for k in ("logreg", "lgbm_weighted", "lgbm_unweighted"):
        fp_, mp_ = calibration_curve(yt, test_scores[k], n_bins=10, strategy="quantile")
        ax.plot(mp_, fp_, marker="o", ms=3, label=LABELS[k])
    ax.plot([0, 1], [0, 1], ls=":", c="grey")
    ax.set_xlabel("Mean predicted score"); ax.set_ylabel("Observed churn rate")
    ax.set_title("Reliability (test, quantile bins)"); ax.legend(fontsize=7)

    ax = axes[1]
    m = models[chosen]
    m = getattr(m, "pipeline", m)
    names = m.named_steps["prep"].get_feature_names_out()
    clf = m.named_steps["clf"]
    if hasattr(clf, "coef_"):
        imp, xlabel = clf.coef_[0], "Standardised coefficient (log-odds)"
        colors = lambda v: ["#c0392b" if x > 0 else "#2471a3" for x in v]  # noqa: E731
    else:
        imp = clf.booster_.feature_importance("gain")
        imp, xlabel = imp / imp.sum(), "Share of total split gain"
        colors = lambda v: ["#7f8c8d"] * len(v)  # noqa: E731
    order = np.argsort(np.abs(imp))[-12:]
    ax.barh(np.array(names)[order], np.array(imp)[order], color=colors(np.array(imp)[order]))
    ax.set_xlabel(xlabel); ax.set_title(f"Top features: {LABELS[chosen]}")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig(config.FIGURES / "calibration_importance.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(run(), indent=2))
