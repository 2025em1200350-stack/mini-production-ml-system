# Mini Production ML System — Customer Churn Scoring

End-to-end churn prediction system for a telecom subscriber base: leak-free data
pipeline, class-weighted models with a business-value decision threshold, a
FastAPI scoring service, a batch scoring CLI, latency/throughput benchmarks and
drift monitoring. Built for the BITS Pilani WILP *ML Model Engineering* assignment
(Option A: Customer Churn Prediction).

| | |
|---|---|
| Dataset | IBM Telco Customer Churn, 7,043 customers, 26.5% churn (fetched from GitHub, MD5-verified) |
| Deployed model | Logistic regression, balanced class weights + prior correction, threshold 0.24 |
| Test PR-AUC | 0.630 (95% CI 0.578–0.683) vs 0.510 for the rule baseline and 0.265 for the prior |
| Online latency | `/predict` p50 7.6 ms, p95 7.8 ms, p99 8.1 ms (1,000 sequential HTTP requests, 1 vCPU) |
| Batch throughput | ~140,000 records/s end-to-end (500k-row CSV in, scores CSV out) |

## Quickstart

Requires Python 3.12.

```bash
git clone https://github.com/2025em1200350-stack/mini-production-ml-system.git && cd mini-production-ml-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

./run_all.sh            # rebuilds data splits, models, metrics, figures; runs tests and benchmark
```

The trained artifacts are committed under `artifacts/`, so the service and the
batch CLI work immediately after `pip install` without retraining.

### Individual steps

```bash
python -m src.data_pipeline                 # download + checksum, stratified split, leakage audit
python -m src.train                         # CV tuning on train, selection + threshold on validation
python -m src.evaluate                      # single held-out test evaluation, figures
python -m src.monitoring.simulate_drift     # drift monitor on four controlled scenarios
python -m pytest -q                         # 48 tests
python -m src.benchmark [--quick]           # latency + throughput profiling
```

## Online scoring (FastAPI)

```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
# interactive docs: http://localhost:8000/docs
```

```bash
curl -s localhost:8000/health

curl -s -X POST localhost:8000/predict -H "content-type: application/json" -d '{
  "customerID": "7590-VHVEG", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
  "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
  "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85}'
```

Response:

```json
{"customerID": "7590-VHVEG", "churn_probability": 0.607, "contact": true,
 "risk_band": "high", "threshold": 0.24, "source": "model",
 "model_version": "churn-logreg-<timestamp>"}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | `status: ok` (model serving) or `degraded` (fallback serving) |
| `GET /model-info` | version, threshold, business assumptions, library versions |
| `POST /predict` | one customer |
| `POST /predict/batch` | up to 1,000 customers per call |

Status codes: `200` scored (always check `source`), `422` invalid payload with a
per-field error list, `500` unexpected error (JSON body with `request_id`, no stack trace).

Environment variables: `ARTIFACT_DIR` (default `artifacts/`), `LOG_LEVEL`
(default `INFO`), `PREDICTION_LOG` (optional JSONL file of scored inputs for drift monitoring).

## Batch scoring (CLI)

```bash
python -m src.predict_batch --input data/processed/test.csv --output out/scores.csv
```

Writes `customerID, churn_probability, contact, threshold, source, model_version,
scored_at_utc`, plus `out/scores.csv.summary.json` with throughput and a
data-quality report (missing values, unseen categories, out-of-range values).
Exit code `1` if a critical column (`Contract`, `tenure`, `MonthlyCharges`) is absent.

## Drift check on new data

```bash
python -m src.monitoring.drift --current path/to/recent_inputs.csv --out drift.json
```

Exit code `2` when any feature is in ALERT, so the command can gate a scheduled job.

## Rebuilding the PDF report

Every number in the report is read from the JSON files in `reports/`, so the
report always matches the code's latest outputs:

```bash
python report/build_report.py --name "Gurleen Kaur" --id 2025EM1200350 \
    --repo https://github.com/2025em1200350-stack/mini-production-ml-system
```

## Repository layout

```
README.md              this file
requirements.txt       exact pinned dependencies
run_all.sh             one-command reproduction
pytest.ini
data/
  raw/telco_churn.csv  source data (re-downloaded and MD5-checked if missing)
  processed/           train/val/test splits written by data_pipeline.py
artifacts/
  model.joblib         deployed pipeline (features -> impute/clip/scale/one-hot -> LR -> prior correction)
  fallback_table.json  rule-based fallback scorer + its own threshold
  reference_profile.json  training distributions for drift monitoring
  metadata.json        version, threshold, assumptions, data MD5, library versions
  candidates/          all trained candidates (used by evaluate.py and benchmark.py)
src/
  config.py            paths, feature lists, seeds, business assumptions
  features.py          FeatureBuilder (shared train/serve), QuantileClipper
  data_pipeline.py     ingestion, stratified split, leakage audit
  models.py            pipeline builders, PriorCorrected wrapper, HeuristicScorer
  train.py             tuning, selection, threshold choice, export
  evaluate.py          metrics, business-value model, test evaluation, figures
  predict_batch.py     batch scoring CLI
  benchmark.py         latency/throughput profiling
  make_architecture_diagram.py
  serving/
    app.py             FastAPI service
    schemas.py         Pydantic request/response contracts
    model_service.py   artifact loading, scoring, fallback ladder (shared by API and CLI)
  monitoring/
    drift.py           PSI / KS / null-rate drift checks + CLI
    simulate_drift.py  controlled drift scenarios
tests/                 schema, feature, leakage, inference, API, drift and batch tests
reports/               JSON metrics, benchmark results, figures (all regenerated by run_all.sh)
report/build_report.py generates the submission PDF from reports/*.json
```

## Key design decisions

* **Split.** Stratified 60/20/20 on the label. The dataset is one snapshot
  without observation dates, so a temporal cut-off is not possible; `tenure` is
  customer age, not calendar time. All fitted preprocessing lives inside one
  sklearn `Pipeline` that only ever sees training rows (enforced by a unit test).
* **Selection protocol, fixed before results.** Hyper-parameters by 5-fold CV on
  train; LightGBM deployed only if it beats logistic regression on validation
  PR-AUC by more than 0.01; threshold maximises expected net retention value on
  validation; test used once.
* **Imbalance.** Balanced class weights, then an analytic prior correction so the
  API returns calibrated probabilities (Brier 0.168 → 0.138, ranking unchanged).
* **Fallback.** model → Contract×tenure churn-rate table → training prior.
  Every response states which one produced it.
* **Excluded feature.** `gender` (no signal: 26.9% vs 26.2% churn; protected attribute).

## Limitations

The business-value figures depend on stated assumptions (USD 60 offer, 30%
save rate, 12-month horizon) that are varied in a sensitivity analysis but not
validated against real campaign data. The model is predictive, not causal, and
must not be used for pricing what-if analysis (see report, Section 5).
Benchmarks were run on a single vCPU; absolute numbers will differ on other hardware.
