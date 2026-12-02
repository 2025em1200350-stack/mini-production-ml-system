"""Batch scoring CLI, e.g. a nightly job that scores the whole active base.

    python -m src.predict_batch --input data/processed/test.csv --output scores.csv

Unlike the online API, the batch path is lenient by design: one bad row must
not block scoring of 100k others. Instead it
  * fails fast (exit 1) only if a column the model cannot do without is absent,
  * scores rows with missing values / unseen categories / out-of-range numbers
    (the fitted pipeline imputes, ignores unknown one-hot levels and clips),
  * counts every such issue and writes a JSON data-quality summary next to the output,
  * scores chunk by chunk; a failing chunk falls back to the heuristic scorer.
"""
import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.serving.model_service import ModelService

log = logging.getLogger("predict_batch")
CRITICAL = ["Contract", "tenure", "MonthlyCharges"]   # also used by the fallback
TRAIN_RANGE = {"tenure": (0, 72), "MonthlyCharges": (18.25, 118.75)}


def quality_report(df, profile):
    rep = {"rows": int(len(df)), "missing_values": {}, "unseen_categories": {},
           "out_of_training_range": {}}
    zero_tenure = pd.to_numeric(df["tenure"], errors="coerce") == 0
    for col in config.INPUT_COLUMNS:
        miss = df[col].isna()
        if col == "TotalCharges":          # blank is expected for brand-new customers
            miss &= ~zero_tenure
        n = int(miss.sum())
        if n:
            rep["missing_values"][col] = n
    for col in config.CATEGORICAL:
        known = set(profile["discrete"][col]["share"]) if profile else set()
        if known:
            bad = df[col].notna() & ~df[col].astype(str).isin(known)
            if bad.any():
                rep["unseen_categories"][col] = {
                    "rows": int(bad.sum()),
                    "values": sorted(df.loc[bad, col].astype(str).unique().tolist())[:10]}
    for col, (lo, hi) in TRAIN_RANGE.items():
        v = pd.to_numeric(df[col], errors="coerce")
        n = int(((v < lo) | (v > hi)).sum())
        if n:
            rep["out_of_training_range"][col] = n
    return rep


def run(input_path, output_path, artifact_dir=None, chunk_size=50_000, id_col=config.ID_COL):
    t0 = time.perf_counter()
    df = pd.read_csv(input_path, dtype={id_col: str})
    t_read = time.perf_counter() - t0
    log.info("read %d rows from %s in %.2fs", len(df), input_path, t_read)

    missing_critical = [c for c in CRITICAL if c not in df.columns]
    if missing_critical:
        log.error("input lacks required columns %s; aborting", missing_critical)
        return 1, None
    absent = [c for c in config.INPUT_COLUMNS if c not in df.columns]
    if absent:
        log.warning("columns absent, will be imputed: %s", absent)
        for c in absent:
            df[c] = np.nan
    if id_col not in df.columns:
        log.warning("no %s column; generating row ids", id_col)
        df[id_col] = [f"row_{i}" for i in range(len(df))]

    svc = ModelService(artifact_dir)
    profile_path = Path(artifact_dir or config.ARTIFACTS) / "reference_profile.json"
    profile = json.loads(profile_path.read_text()) if profile_path.exists() else None
    dq = quality_report(df, profile)
    if dq["unseen_categories"] or dq["missing_values"]:
        log.warning("data quality issues: %s", {k: dq[k] for k in
                                                ("missing_values", "unseen_categories")})

    t1 = time.perf_counter()
    parts, sources = [], {}
    for start in range(0, len(df), chunk_size):
        chunk = df.iloc[start:start + chunk_size]
        p, source, thr, version = svc.score(chunk[config.INPUT_COLUMNS])
        sources[source] = sources.get(source, 0) + len(chunk)
        parts.append(pd.DataFrame({
            id_col: chunk[id_col].to_numpy(), "churn_probability": np.round(p, 6),
            "contact": p >= thr, "threshold": thr, "source": source,
            "model_version": version}))
    t_score = time.perf_counter() - t1
    out = pd.concat(parts, ignore_index=True)
    out["scored_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    total = time.perf_counter() - t0

    summary = {"rows": len(out), "sources": sources, "contact_rate": float(out.contact.mean()),
               "seconds_total": round(total, 3), "seconds_scoring": round(t_score, 3),
               "records_per_sec_total": round(len(out) / total, 1),
               "records_per_sec_scoring": round(len(out) / max(t_score, 1e-9), 1),
               "data_quality": dq}
    Path(str(output_path) + ".summary.json").write_text(json.dumps(summary, indent=2))
    log.info("scored %d rows (%s) in %.2fs -> %.0f rec/s end-to-end; wrote %s",
             len(out), sources, total, summary["records_per_sec_total"], output_path)
    return 0, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--artifacts", default=None)
    ap.add_argument("--chunk-size", type=int, default=50_000)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    code, _ = run(a.input, a.output, a.artifacts, a.chunk_size)
    return code


if __name__ == "__main__":
    sys.exit(main())
