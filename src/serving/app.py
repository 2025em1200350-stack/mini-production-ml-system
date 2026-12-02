"""FastAPI churn-scoring service.

Run:  uvicorn src.serving.app:app --host 0.0.0.0 --port 8000

Endpoints
  GET  /health         liveness + whether the real model or the fallback is serving
  GET  /model-info     training metadata (version, threshold, assumptions)
  POST /predict        score one customer
  POST /predict/batch  score up to 1,000 customers in one vectorised call

Status codes
  200 scored (check `source`: "model" or "fallback")
  422 payload failed schema / consistency validation (nothing is scored)
  500 unexpected server error (JSON body with request_id; never a stack trace)
"""
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src import config
from src.serving.model_service import ModelService, risk_band
from src.serving.schemas import (BatchRequest, BatchResponse, CustomerFeatures,
                                 Health, Prediction)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")
PREDICTION_LOG = os.getenv("PREDICTION_LOG")  # optional JSONL sink for drift monitoring


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.svc = ModelService(os.getenv("ARTIFACT_DIR", config.ARTIFACTS))
    yield


app = FastAPI(title="Churn scoring service", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    request.state.rid = rid
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["x-request-id"] = rid
    response.headers["x-process-time-ms"] = f"{ms:.2f}"
    # One structured line per request: the raw material for latency/error dashboards.
    log.info(json.dumps({"rid": rid, "path": request.url.path, "status": response.status_code,
                         "ms": round(ms, 2), "source": response.headers.get("x-score-source")}))
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in e["loc"] if p != "body") or "(record)",
               "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={
        "error": "invalid_payload", "request_id": getattr(request.state, "rid", None),
        "details": errors})


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    log.exception("unhandled error")
    return JSONResponse(status_code=500, content={
        "error": "internal_error", "request_id": getattr(request.state, "rid", None)})


def _score(records: list[CustomerFeatures], request: Request):
    svc: ModelService = request.app.state.svc
    df = pd.DataFrame([r.model_dump() for r in records])
    probs, source, thr, version = svc.score(df[config.INPUT_COLUMNS])
    preds = [Prediction(customerID=r.customerID, churn_probability=round(float(p), 6),
                        contact=bool(p >= thr), risk_band=risk_band(p, thr),
                        threshold=thr, source=source, model_version=version)
             for r, p in zip(records, probs)]
    if PREDICTION_LOG:
        with open(PREDICTION_LOG, "a") as f:
            for r, p in zip(records, preds):
                f.write(json.dumps({**r.model_dump(), "churn_probability": p.churn_probability,
                                    "source": source, "ts": time.time()}) + "\n")
    return preds, source


@app.get("/health", response_model=Health)
def health(request: Request):
    svc: ModelService = request.app.state.svc
    ok = svc.model is not None
    return Health(status="ok" if ok else "degraded", model_loaded=ok,
                  fallback_loaded=svc.fallback is not None, model_version=svc.version,
                  uptime_s=round(time.time() - svc.started, 1),
                  detail=None if ok else svc.load_error)


@app.get("/model-info")
def model_info(request: Request):
    return request.app.state.svc.meta


@app.post("/predict", response_model=Prediction)
def predict(record: CustomerFeatures, request: Request):
    preds, source = _score([record], request)
    return JSONResponse(preds[0].model_dump(), headers={"x-score-source": source})


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request):
    preds, source = _score(batch.records, request)
    body = BatchResponse(n=len(preds), source=source, predictions=preds)
    return JSONResponse(body.model_dump(), headers={"x-score-source": source})
