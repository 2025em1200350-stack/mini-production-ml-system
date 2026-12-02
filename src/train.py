"""Train baselines and candidate models, select one, choose its threshold, export.

Protocol (fixed before any result was seen):
  * Hyper-parameters: 5-fold stratified CV on the TRAIN partition only,
    scored by average precision (PR-AUC).
  * Model selection: VALIDATION PR-AUC. LightGBM is deployed only if it beats
    logistic regression by > 0.01; otherwise the simpler model wins.
  * Threshold: maximise expected net retention value on VALIDATION.
  * TEST is touched once, in evaluate.py, after all choices are frozen.

Run:  python -m src.train
"""
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm
import numpy as np
import sklearn
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from src import config, data_pipeline, models
from src.data_pipeline import xy
from src.evaluate import best_f1_threshold, best_value_threshold, summarize
from src.monitoring.drift import build_reference_profile

log = logging.getLogger("train")
SELECTION_MARGIN = 0.01


def tune_logreg(X, y, cv):
    search = GridSearchCV(models.logistic(), {"clf__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]},
                          scoring="average_precision", cv=cv, n_jobs=1)
    search.fit(X, y)
    return search


def tune_lgbm(X, y, cv):
    space = {
        "clf__n_estimators": randint(100, 600),
        "clf__learning_rate": loguniform(0.01, 0.1),
        "clf__num_leaves": randint(4, 32),
        "clf__min_child_samples": randint(10, 100),
        "clf__subsample": uniform(0.6, 0.4),
        "clf__subsample_freq": [1],
        "clf__colsample_bytree": uniform(0.5, 0.5),
        "clf__reg_lambda": loguniform(1e-3, 10),
    }
    search = RandomizedSearchCV(models.lightgbm(), space, n_iter=40,
                                scoring="average_precision", cv=cv,
                                random_state=config.SEED, n_jobs=1)
    search.fit(X, y)
    return search


def main():
    t0 = time.perf_counter()
    train, val, _test, audit = data_pipeline.run()
    Xtr, ytr = xy(train)
    Xv, yv = xy(val)
    mv = val["MonthlyCharges"].to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)

    candidates, cv_scores = {}, {}
    candidates["prior"] = models.build_pipeline(
        DummyClassifier(strategy="prior")).fit(Xtr, ytr)
    candidates["heuristic"] = models.HeuristicScorer().fit(Xtr, ytr)

    lr = tune_logreg(Xtr, ytr, cv)
    prior = float(ytr.mean())
    candidates["logreg"] = models.PriorCorrected(lr.best_estimator_, prior)
    cv_scores["logreg"] = {"cv_pr_auc": lr.best_score_, "params": lr.best_params_}
    log.info("LogReg CV PR-AUC %.4f %s", lr.best_score_, lr.best_params_)

    gb = tune_lgbm(Xtr, ytr, cv)
    candidates["lgbm_weighted"] = models.PriorCorrected(gb.best_estimator_, prior)
    cv_scores["lgbm_weighted"] = {"cv_pr_auc": gb.best_score_,
                                  "params": {k: (float(v) if isinstance(v, (float, np.floating))
                                                 else int(v)) for k, v in gb.best_params_.items()}}
    log.info("LGBM CV PR-AUC %.4f", gb.best_score_)

    # Ablation: identical hyper-parameters, no class weighting.
    best_lgbm = {k.replace("clf__", ""): v for k, v in gb.best_params_.items()}
    candidates["lgbm_unweighted"] = models.lightgbm(class_weight=None, **best_lgbm).fit(Xtr, ytr)

    val_scores = {k: m.predict_proba(Xv)[:, 1] for k, m in candidates.items()}
    val_report = {}
    for k, s in val_scores.items():
        t_val, _ = best_value_threshold(yv, s, mv)
        val_report[k] = summarize(yv, s, mv, t_val)
        val_report[k]["f1_opt_threshold"] = best_f1_threshold(yv, s)
        if k in cv_scores:
            val_report[k].update(cv_scores[k])

    # Calibration before the prior correction, to document its effect.
    for k in ("logreg", "lgbm_weighted"):
        raw = candidates[k].pipeline.predict_proba(Xv)[:, 1]
        val_report[k]["brier_uncorrected"] = float(np.mean((raw - yv) ** 2))
        val_report[k]["mean_score_uncorrected"] = float(raw.mean())
        val_report[k]["mean_score"] = float(val_scores[k].mean())

    gain = val_report["lgbm_weighted"]["pr_auc"] - val_report["logreg"]["pr_auc"]
    chosen = "lgbm_weighted" if gain > SELECTION_MARGIN else "logreg"
    threshold = val_report[chosen]["threshold"]
    log.info("Val PR-AUC gain of LGBM over LogReg = %.4f -> selected %s @ %.2f",
             gain, chosen, threshold)

    # ---------------------------------------------------------------- export
    (config.ARTIFACTS / "candidates").mkdir(parents=True, exist_ok=True)
    for k in ("logreg", "lgbm_weighted", "lgbm_unweighted"):
        joblib.dump(candidates[k], config.ARTIFACTS / "candidates" / f"{k}.joblib")
    joblib.dump(candidates[chosen], config.ARTIFACTS / "model.joblib")
    candidates["heuristic"].to_json(config.ARTIFACTS / "fallback_table.json",
                                    threshold=val_report["heuristic"]["threshold"])

    train_scores = candidates[chosen].predict_proba(Xtr)[:, 1]
    profile = build_reference_profile(Xtr, train_scores)
    (config.ARTIFACTS / "reference_profile.json").write_text(json.dumps(profile))

    version = f"churn-{chosen}-{datetime.now(timezone.utc):%Y%m%d%H%M}"
    meta = {
        "model_version": version,
        "selected_candidate": chosen,
        "selection_rule": f"LGBM if val PR-AUC gain over LogReg > {SELECTION_MARGIN}",
        "val_pr_auc_gain_lgbm_minus_logreg": gain,
        "threshold": threshold,
        "threshold_rule": "maximise expected net retention value on validation",
        "business_assumptions": {"offer_cost_usd": config.OFFER_COST,
                                 "offer_success": config.OFFER_SUCCESS,
                                 "value_horizon_months": config.VALUE_HORIZON_MONTHS},
        "train_prior": float(ytr.mean()),
        "fallback_threshold": val_report["heuristic"]["threshold"],
        "probability_correction": "class-weight prior correction (logit + log(pi/(1-pi)))",
        "input_columns": config.INPUT_COLUMNS,
        "data_md5": config.DATA_MD5,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__},
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    (config.ARTIFACTS / "metadata.json").write_text(json.dumps(meta, indent=2))
    (config.REPORTS / "validation_metrics.json").write_text(
        json.dumps({"selected": chosen, "val": val_report}, indent=2, default=str))
    log.info("Done in %.1fs -> %s", meta["train_seconds"], version)
    return meta, val_report, audit


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
