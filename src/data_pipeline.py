"""Ingestion, validation, leak-free partitioning and a leakage audit.

Run:  python -m src.data_pipeline
"""
import hashlib
import json
import logging
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

log = logging.getLogger(__name__)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_raw(force=False):
    """Download the dataset if absent and verify its checksum."""
    path = config.DATA_RAW
    if force or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading %s", config.DATA_URL)
        urllib.request.urlretrieve(config.DATA_URL, path)
    digest = md5(path)
    if digest != config.DATA_MD5:
        raise ValueError(f"Checksum mismatch for {path}: {digest} != {config.DATA_MD5}")
    return path


def load_clean():
    """Load raw CSV and apply only label-independent, stateless cleaning."""
    df = pd.read_csv(fetch_raw())
    if df[config.ID_COL].duplicated().any():
        raise ValueError("Duplicate customer IDs in raw data")
    # TotalCharges is stored as text with 11 blank strings -> numeric NaN.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df[config.TARGET] = (df[config.TARGET] == "Yes").astype(int)
    return df


def split(df):
    """Stratified 60/20/20 split on the label.

    The dataset is a single cross-sectional snapshot (no observation dates), so a
    calendar cut-off is impossible; 'tenure' is customer age, not time. Stratifying
    keeps the 26.5% churn rate identical across partitions so that PR-AUC values
    (whose floor equals prevalence) are comparable between validation and test.
    """
    train_val, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df[config.TARGET],
        random_state=config.SEED)
    rel_val = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=train_val[config.TARGET],
        random_state=config.SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def leakage_audit(train, val, test):
    """Checks that can be verified mechanically; returned as a dict for the report."""
    ids = {k: set(v[config.ID_COL]) for k, v in
           {"train": train, "val": val, "test": test}.items()}
    feat_cols = config.INPUT_COLUMNS

    def key(d):
        return pd.util.hash_pandas_object(d[feat_cols], index=False)

    tr_keys = set(key(train))
    audit = {
        "id_overlap_train_val": len(ids["train"] & ids["val"]),
        "id_overlap_train_test": len(ids["train"] & ids["test"]),
        "id_overlap_val_test": len(ids["val"] & ids["test"]),
        # Distinct customers can share an identical feature vector (basic plans,
        # short tenure). We count them rather than drop them: they are legitimate
        # future traffic, not copies of the same record.
        "test_rows_with_feature_twin_in_train": int(key(test).isin(tr_keys).sum()),
        "val_rows_with_feature_twin_in_train": int(key(val).isin(tr_keys).sum()),
        "excluded_columns": [config.ID_COL, "gender", config.TARGET],
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "churn_rate": {"train": round(float(train[config.TARGET].mean()), 4),
                       "val": round(float(val[config.TARGET].mean()), 4),
                       "test": round(float(test[config.TARGET].mean()), 4)},
    }
    full = pd.concat([train, val, test])
    dup = full[full.duplicated(feat_cols, keep=False)]
    groups = dup.groupby(feat_cols, dropna=False)[config.TARGET].nunique()
    audit["full_data_duplicate_feature_groups"] = int(len(groups))
    audit["duplicate_groups_with_conflicting_labels"] = int((groups > 1).sum())
    # Correlation of each raw numeric with the label; anything near |1| would
    # indicate a target proxy (e.g. a 'cancellation date' column).
    corr = train[config.NUMERIC_RAW + [config.TARGET]].corr()[config.TARGET].drop(config.TARGET)
    audit["max_abs_numeric_label_corr_train"] = round(float(corr.abs().max()), 3)
    assert audit["id_overlap_train_val"] == audit["id_overlap_train_test"] == \
        audit["id_overlap_val_test"] == 0, "customer appears in more than one split"
    return audit


def run():
    df = load_clean()
    train, val, test = split(df)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(config.DATA_PROCESSED / f"{name}.csv", index=False)
    audit = leakage_audit(train, val, test)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "leakage_audit.json").write_text(json.dumps(audit, indent=2))
    log.info("Split sizes %s, churn %s", audit["rows"], audit["churn_rate"])
    return train, val, test, audit


def xy(df):
    return df[config.INPUT_COLUMNS], df[config.TARGET].to_numpy()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _, _, _, a = run()
    print(json.dumps(a, indent=2))
