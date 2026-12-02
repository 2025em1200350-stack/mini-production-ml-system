"""Empirical latency / throughput profiling.

    python -m src.benchmark            # full run (~2-3 min on 1 vCPU)
    python -m src.benchmark --quick    # smaller request counts

What is measured
  A. Online API over real HTTP (uvicorn subprocess, 1 worker, localhost):
       A1 /predict, sequential, deployed model (logistic)
       A2 /predict, 8 concurrent clients
       A3 /predict/batch, 100 records per request
       A4 /predict with the LightGBM candidate swapped in (the model not chosen)
       A5 /predict in fallback mode (model artifact removed)
     Client-side wall time is the headline number; the server-side time from the
     x-process-time-ms header separates framework+model cost from transport.
  B. In-process predict_proba on one row (model-only cost), plus a per-stage
     breakdown of the deployed pipeline.
  C. Batch CLI end-to-end throughput (read CSV -> score -> write CSV).
Results: reports/benchmark.json and reports/figures/latency.png
"""
import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import joblib
import matplotlib
import numpy as np
import pandas as pd

from src import config
from src.models import HeuristicScorer
from src.predict_batch import run as run_batch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def pct(a):
    a = np.asarray(a, float)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 3),
            "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3),
            "max": round(float(a.max()), 3)}


def payloads():
    test = pd.read_csv(config.DATA_PROCESSED / "test.csv")
    recs = test[[config.ID_COL] + config.INPUT_COLUMNS].to_dict("records")
    for r in recs:
        if pd.isna(r["TotalCharges"]):
            r["TotalCharges"] = None
        r["SeniorCitizen"] = int(r["SeniorCitizen"])
        r["tenure"] = int(r["tenure"])
    return recs


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, artifact_dir):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        env = {**os.environ, "ARTIFACT_DIR": str(artifact_dir)}
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.serving.app:app", "--port", str(self.port),
             "--workers", "1", "--no-access-log", "--log-level", "warning"],
            cwd=config.ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                if httpx.get(self.url + "/health", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                time.sleep(0.2)
        raise RuntimeError("server did not start")

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=10)


def fire(url, path, bodies, warmup=50, concurrency=1):
    with httpx.Client(base_url=url, timeout=30) as c:
        for b in bodies[:warmup]:
            c.post(path, json=b)
        def one(b):
            t0 = time.perf_counter()
            r = c.post(path, json=b)
            wall = (time.perf_counter() - t0) * 1000
            assert r.status_code == 200, r.text
            return wall, float(r.headers["x-process-time-ms"]), r.json()
        t0 = time.perf_counter()
        if concurrency == 1:
            res = [one(b) for b in bodies]
        else:
            with ThreadPoolExecutor(concurrency) as ex:
                res = list(ex.map(one, bodies))
        elapsed = time.perf_counter() - t0
    wall, server, bodies_out = zip(*res)
    return {"client_ms": pct(wall), "server_ms": pct(server),
            "requests_per_sec": round(len(bodies) / elapsed, 1),
            "concurrency": concurrency}, np.array(wall), bodies_out


def artifact_variant(tmp, name, model_file=None):
    d = Path(tmp) / name
    shutil.copytree(config.ARTIFACTS, d, ignore=shutil.ignore_patterns("candidates"))
    if model_file is None:
        (d / "model.joblib").unlink()
    else:
        shutil.copy(model_file, d / "model.joblib")
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    n_seq = 300 if a.quick else 1000
    recs = payloads()
    rng = np.random.default_rng(config.SEED)
    singles = [recs[i] for i in rng.integers(0, len(recs), n_seq)]
    batches = [{"records": [recs[i] for i in rng.integers(0, len(recs), 100)]}
               for _ in range(50 if a.quick else 200)]
    out = {"hardware": {"cpu": platform.processor() or platform.machine(),
                        "logical_cpus": os.cpu_count(), "python": platform.python_version()},
           "api": {}, "inprocess_single_row_ms": {}, "batch_cli": []}
    curves = {}

    srv = Server(config.ARTIFACTS)
    try:
        out["api"]["A1_predict_sequential"], curves["A1 logistic, sequential"], _ = \
            fire(srv.url, "/predict", singles)
        out["api"]["A2_predict_concurrent8"], curves["A2 logistic, 8 concurrent"], _ = \
            fire(srv.url, "/predict", singles, concurrency=8)
        res, _, _ = fire(srv.url, "/predict/batch", batches, warmup=5)
        res["records_per_sec"] = round(res["requests_per_sec"] * 100, 1)
        out["api"]["A3_batch_endpoint_100"] = res
    finally:
        srv.stop()

    with tempfile.TemporaryDirectory() as tmp:
        for key, label, variant in (
                ("A4_predict_lgbm_candidate", "A4 LightGBM, sequential",
                 artifact_variant(tmp, "lgbm",
                                  config.ARTIFACTS / "candidates" / "lgbm_weighted.joblib")),
                ("A5_predict_fallback_mode", "A5 fallback, sequential",
                 artifact_variant(tmp, "fallback"))):
            srv = Server(variant)
            try:
                res, curves[label], bodies = fire(srv.url, "/predict", singles)
                res["sources"] = sorted({b["source"] for b in bodies})
                out["api"][key] = res
            finally:
                srv.stop()

    X = pd.DataFrame(recs)[config.INPUT_COLUMNS]
    one_row = X.iloc[[0]]
    for name, m in (("logistic", joblib.load(config.ARTIFACTS / "model.joblib")),
                    ("lightgbm", joblib.load(config.ARTIFACTS / "candidates" /
                                             "lgbm_weighted.joblib")),
                    ("fallback", HeuristicScorer.from_json(
                        config.ARTIFACTS / "fallback_table.json"))):
        for _ in range(20):
            m.predict_proba(one_row)
        ts = []
        for i in range(300 if a.quick else 1000):
            row = X.iloc[[i % len(X)]]
            t0 = time.perf_counter()
            m.predict_proba(row)
            ts.append((time.perf_counter() - t0) * 1000)
        out["inprocess_single_row_ms"][name] = pct(ts)

    # B2: where does single-row time go inside the deployed pipeline?
    pipe = joblib.load(config.ARTIFACTS / "model.joblib").pipeline
    fb, prep, clf = (pipe.named_steps[k] for k in ("features", "prep", "clf"))
    feats = fb.transform(one_row)
    mat = prep.transform(feats)
    stages = {"feature_builder": lambda: fb.transform(one_row),
              "column_transformer": lambda: prep.transform(feats),
              "classifier": lambda: clf.predict_proba(mat)}
    out["inprocess_stage_breakdown_ms_p50"] = {}
    for name, f in stages.items():
        for _ in range(20):
            f()
        ts = []
        for _ in range(500):
            t0 = time.perf_counter()
            f()
            ts.append((time.perf_counter() - t0) * 1000)
        out["inprocess_stage_breakdown_ms_p50"][name] = round(float(np.median(ts)), 3)

    sizes = [10_000, 100_000] if a.quick else [10_000, 100_000, 500_000]
    test = pd.read_csv(config.DATA_PROCESSED / "test.csv").drop(columns=[config.TARGET])
    with tempfile.TemporaryDirectory() as tmp:
        for n in sizes:
            big = test.sample(n=n, replace=True, random_state=config.SEED).reset_index(drop=True)
            big[config.ID_COL] = [f"C{i:07d}" for i in range(n)]
            src, dst = Path(tmp) / f"in_{n}.csv", Path(tmp) / f"out_{n}.csv"
            big.to_csv(src, index=False)
            runs = [run_batch(src, dst)[1] for _ in range(3)]
            best = sorted(runs, key=lambda r: r["seconds_total"])[1]   # median of 3
            out["batch_cli"].append({"rows": n, "seconds_total": best["seconds_total"],
                                     "records_per_sec_total": best["records_per_sec_total"],
                                     "records_per_sec_scoring": best["records_per_sec_scoring"]})

    config.REPORTS.mkdir(exist_ok=True)
    (config.REPORTS / "benchmark.json").write_text(json.dumps(out, indent=2))
    plot(curves, out)
    print(json.dumps(out, indent=2))


def plot(curves, out):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    ax = axes[0]
    for label, w in curves.items():
        xs = np.sort(w)
        ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), label=label, lw=1.3)
    ax.axhline(0.95, ls=":", c="grey", lw=0.7)
    ax.axhline(0.99, ls=":", c="grey", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("Client-side latency per /predict call (ms, log scale)")
    ax.set_ylabel("Cumulative share of requests")
    ax.set_title("Online latency distribution (ECDF)")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    rows = [b["rows"] for b in out["batch_cli"]]
    ax.bar([f"{r:,}" for r in rows], [b["records_per_sec_total"] / 1000 for b in out["batch_cli"]],
           color="#5d6d7e", label="end-to-end (incl. CSV I/O)")
    ax.plot([f"{r:,}" for r in rows], [b["records_per_sec_scoring"] / 1000
                                       for b in out["batch_cli"]],
            "o-", c="#c0392b", label="scoring only")
    ax.set_xlabel("Rows in input file"); ax.set_ylabel("Thousand records / second")
    ax.set_title("Batch CLI throughput"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(config.FIGURES / "latency.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
