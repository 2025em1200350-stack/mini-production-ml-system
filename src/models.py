"""Pipeline builders and the heuristic scorer.

Every learnable model is wrapped in one sklearn Pipeline:
    FeatureBuilder -> ColumnTransformer(impute, clip, scale | impute, one-hot) -> classifier
so cross-validation folds, the validation set, the test set and production
traffic all pass through transformers fitted on training rows only.
"""
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import FeatureBuilder, QuantileClipper, tenure_bucket


def build_preprocessor():
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", QuantileClipper()),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # Unseen categories encode to an all-zero block instead of raising.
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, config.NUMERIC),
        ("cat", categorical, config.CATEGORICAL),
    ], verbose_feature_names_out=False)


def build_pipeline(classifier):
    return Pipeline([
        ("features", FeatureBuilder()),
        ("prep", build_preprocessor()),
        ("clf", classifier),
    ])


def logistic(C=1.0, class_weight="balanced"):
    return build_pipeline(LogisticRegression(
        C=C, class_weight=class_weight, max_iter=2000, random_state=config.SEED))


def lightgbm(class_weight="balanced", **params):
    return build_pipeline(LGBMClassifier(
        class_weight=class_weight, random_state=config.SEED, n_jobs=1,
        verbose=-1, **params))


class PriorCorrected(BaseEstimator, ClassifierMixin):
    """Undo the probability inflation caused by class_weight='balanced'.

    Balanced weights make the effective training prior 0.5 instead of the true
    prior pi. For a logistic-link model the posterior odds are therefore scaled
    by (1-pi)/pi, so adding log(pi/(1-pi)) to the logit restores calibrated
    probabilities (King & Zeng, 2001 prior correction). The transform is
    monotonic, so ranking metrics (PR-AUC, ROC-AUC) are unchanged. pi comes from
    the training labels only.
    """

    def __init__(self, pipeline, train_prior):
        self.pipeline = pipeline
        self.train_prior = train_prior

    def fit(self, X, y):
        self.pipeline.fit(X, y)
        self.train_prior = float(np.mean(y))
        return self

    @property
    def classes_(self):
        return self.pipeline.classes_

    def predict_proba(self, X):
        p = np.clip(self.pipeline.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p)) + np.log(self.train_prior / (1 - self.train_prior))
        q = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1 - q, q])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class HeuristicScorer:
    """Churn rate per (Contract, tenure bucket) cell, learned on training data.

    Serves two roles: (1) the interpretable rule baseline, and (2) the serving
    fallback. It is stored as plain JSON so the fallback still works if the
    joblib model artifact is missing or cannot be unpickled.
    """

    def __init__(self, smoothing=10.0):
        self.smoothing = smoothing

    def fit(self, X, y):
        y = np.asarray(y)
        self.prior_ = float(y.mean())
        cells = pd.DataFrame({"c": X["Contract"].astype(str).to_numpy(),
                              "t": tenure_bucket(X["tenure"]), "y": y})
        agg = cells.groupby(["c", "t"])["y"].agg(["sum", "count"])
        # Additive smoothing towards the global prior for sparse cells.
        rate = (agg["sum"] + self.smoothing * self.prior_) / (agg["count"] + self.smoothing)
        self.table_ = {f"{c}|{t}": round(float(r), 6) for (c, t), r in rate.items()}
        return self

    def predict_proba(self, X):
        keys = (pd.Series(X["Contract"]).astype(str).to_numpy().astype(object)
                + "|" + tenure_bucket(X["tenure"]).astype(object))
        p = np.array([self.table_.get(k, self.prior_) for k in keys], dtype=float)
        return np.column_stack([1 - p, p])

    def to_json(self, path, threshold=None):
        path.write_text(json.dumps({"prior": self.prior_, "smoothing": self.smoothing,
                                    "threshold": threshold, "table": self.table_}, indent=2))

    @classmethod
    def from_json(cls, path):
        blob = json.loads(path.read_text())
        obj = cls(smoothing=blob["smoothing"])
        obj.prior_, obj.table_ = blob["prior"], blob["table"]
        obj.threshold_ = blob.get("threshold")
        return obj
