import numpy as np
import pandas as pd

from src import config, data_pipeline, models
from src.data_pipeline import xy
from src.features import FeatureBuilder, QuantileClipper, tenure_bucket


def test_zero_tenure_blank_total_becomes_zero(record):
    record.update(tenure=0, TotalCharges=None)
    out = FeatureBuilder().transform(pd.DataFrame([record]))
    assert out.loc[0, "TotalCharges"] == 0.0
    assert out.loc[0, "avg_monthly_spend"] == 0.0


def test_engineered_features(record):
    out = FeatureBuilder().transform(pd.DataFrame([record])).iloc[0]
    assert np.isclose(out["avg_monthly_spend"], 420.0 / 5)
    assert np.isclose(out["charge_delta"], 84.5 - 84.0)
    assert out["n_addons"] == 1.0           # StreamingTV only


def test_absent_column_becomes_missing(record):
    record.pop("TechSupport")
    out = FeatureBuilder().transform(pd.DataFrame([record]))
    assert pd.isna(out.loc[0, "TechSupport"])


def test_quantile_clipper_bounds_learned_from_fit_data_only():
    clip = QuantileClipper(0.0, 1.0).fit(np.array([[1.0], [2.0], [3.0]]))
    assert clip.transform(np.array([[1e9], [-5.0]])).ravel().tolist() == [3.0, 1.0]


def test_tenure_buckets():
    assert tenure_bucket([0, 6, 7, 12, 13, 48, 49, 72]).tolist() == \
        ["0-6", "0-6", "7-12", "7-12", "13-24", "25-48", "49+", "49+"]


def test_split_is_disjoint_stratified_and_deterministic():
    df = data_pipeline.load_clean()
    tr, va, te = data_pipeline.split(df)
    assert len(tr) + len(va) + len(te) == len(df)
    ids = [set(p[config.ID_COL]) for p in (tr, va, te)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    rates = [p[config.TARGET].mean() for p in (tr, va, te)]
    assert max(rates) - min(rates) < 0.005
    tr2, _, _ = data_pipeline.split(df)
    assert tr[config.ID_COL].tolist() == tr2[config.ID_COL].tolist()


def test_preprocessing_statistics_come_from_train_only():
    """Leakage guard: fitted imputer/scaler state must equal train-only statistics."""
    df = data_pipeline.load_clean()
    tr, _, _ = data_pipeline.split(df)
    Xtr, ytr = xy(tr)
    pipe = models.logistic().fit(Xtr, ytr)
    num = pipe.named_steps["prep"].named_transformers_["num"]
    feats = FeatureBuilder().transform(Xtr)[config.NUMERIC]
    np.testing.assert_allclose(num.named_steps["impute"].statistics_,
                               feats.median().to_numpy())
    clipped = num.named_steps["clip"].transform(
        num.named_steps["impute"].transform(feats))
    np.testing.assert_allclose(num.named_steps["scale"].mean_, clipped.mean(axis=0))
    full = FeatureBuilder().transform(df[config.INPUT_COLUMNS])[config.NUMERIC]
    assert not np.allclose(num.named_steps["scale"].mean_, full.mean().to_numpy())
