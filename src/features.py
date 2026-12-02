"""Feature construction shared by training and every inference path.

Transformers here are either stateless (row-wise) or learn their state in
`fit`, which is only ever called on the training partition inside a sklearn
Pipeline. Pickling them inside the pipeline guarantees train/serve parity.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src import config


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless, row-wise cleaning and feature engineering.

    Implemented on NumPy arrays rather than chained pandas operations: profiling
    showed the pandas version cost ~5.6 ms per single-row call (fixed overhead
    per operation), more than half of total online latency.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        n = len(df)
        out = {}
        for col in config.CATEGORICAL:
            v = (df[col].to_numpy(dtype=object, copy=True) if col in df.columns
                 else np.full(n, np.nan, dtype=object))
            v[pd.isna(v)] = np.nan            # None -> NaN so SimpleImputer sees it
            out[col] = v
        num = {}
        for col in config.NUMERIC_RAW:
            num[col] = (pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
                        if col in df.columns else np.full(n, np.nan))
        tenure, total = num["tenure"], num["TotalCharges"].copy()
        # Business rule, not a fitted statistic: a customer with zero tenure has
        # not been billed yet, so a blank TotalCharges means 0.
        total[np.isnan(total) & (tenure == 0)] = 0.0
        num["TotalCharges"] = total
        with np.errstate(invalid="ignore"):
            num["avg_monthly_spend"] = total / np.fmax(tenure, 1.0)
        # > 0 means the current bill is above the customer's historical average,
        # i.e. a recent price rise or upgrade.
        num["charge_delta"] = num["MonthlyCharges"] - num["avg_monthly_spend"]
        num["n_addons"] = sum((out[c] == "Yes").astype(float) for c in config.ADDONS)
        out.update(num)
        return pd.DataFrame(out, columns=config.CATEGORICAL + config.NUMERIC, index=df.index)

    def get_feature_names_out(self, input_features=None):
        return np.array(config.CATEGORICAL + config.NUMERIC, dtype=object)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric columns to [q_low, q_high] quantiles learned on training data.

    Protects the linear model from absurd values (e.g. TotalCharges = 1e9)
    arriving through the batch path, where no API schema sits in front of it.
    """

    def __init__(self, q_low=0.001, q_high=0.999):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(arr, self.q_low, axis=0)
        self.high_ = np.nanquantile(arr, self.q_high, axis=0)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def tenure_bucket(tenure):
    """Tenure buckets used by the heuristic baseline / fallback scorer."""
    t = pd.to_numeric(pd.Series(tenure), errors="coerce").fillna(0).to_numpy()
    edges = [6, 12, 24, 48]
    labels = np.array(["0-6", "7-12", "13-24", "25-48", "49+"])
    return labels[np.searchsorted(edges, t, side="left")]
