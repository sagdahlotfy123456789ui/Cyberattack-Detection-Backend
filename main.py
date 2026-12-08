import io
from contextlib import asynccontextmanager
from typing import Dict, Optional

import pandas as pd
from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .model_service import ModelService
from .schemas import BatchRequest, BatchResponse, ModelInfo, PredictionResponse

MAX_BATCH = 5000

EXAMPLE_FLOW = {
    # Demo payload only: unspecified features are filled by the imputer.
    # For real tests, send a row from test.parquet (see README).
    "Flow Duration": 60812, "Total Fwd Packet": 2, "Total Bwd packets": 0,
    "Packet Length Max": 77, "Fwd Seg Size Min": 8, "Bwd Init Win Bytes": 0,
    "RST Flag Count": 0,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.svc = ModelService()
    yield


app = FastAPI(
    title="Intelligent Cyberattack Detection API",
    description="Classifies network flows (CICIDS2017-improved, 77 features) into "
                "BENIGN or 15 attack types using a tuned XGBoost model, with SHAP explanations.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def svc(request: Request) -> ModelService:
    return request.app.state.svc


def _predict_one(request: Request, flow: Dict[str, Optional[float]], explain: bool, top_k: int) -> dict:
    s = svc(request)
    try:
        df = s.to_frame([flow])
        s.check_missing(df)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    res = s.predict_frame(df)[0]
    idx = res.pop("_pred_idx")
    if explain:
        try:
            res["top_reasons"] = s.explain_row(df, idx, res["prediction"], top_k)
        except ImportError:
            raise HTTPException(status_code=503, detail="shap is not installed on the server")
    return res


@app.get("/health", tags=["system"])
def health(request: Request):
    s = svc(request)
    return {"status": "ok", "model": s.metadata["model_name"], "n_features": len(s.features)}


@app.get("/model-info", response_model=ModelInfo, tags=["system"])
def model_info(request: Request):
    m = svc(request).metadata
    return {
        "model_name": m["model_name"], "n_features": m["n_features"], "classes": m["classes"],
        "val_metrics": m["val_metrics"], "test_metrics": m["test_metrics"],
    }


@app.get("/features", tags=["system"])
def features(request: Request):
    return {"count": len(svc(request).features), "features": svc(request).features}


@app.post("/predict", response_model=PredictionResponse, response_model_exclude_none=True, tags=["prediction"])
def predict(request: Request, flow: Dict[str, Optional[float]] = Body(..., examples=[EXAMPLE_FLOW])):
    """Classify ONE flow. Body = flat JSON of feature name -> value."""
    return _predict_one(request, flow, explain=False, top_k=0)


@app.post("/predict/explain", response_model=PredictionResponse, tags=["prediction"])
def predict_explain(
    request: Request,
    flow: Dict[str, Optional[float]] = Body(..., examples=[EXAMPLE_FLOW]),
    top_k: int = Query(5, ge=1, le=20, description="Number of SHAP features to return"),
):
    """Classify ONE flow and return the top SHAP features behind the decision."""
    return _predict_one(request, flow, explain=True, top_k=top_k)


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(request: Request, body: BatchRequest):
    if len(body.flows) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"Max {MAX_BATCH} flows per request")
    return _run_batch(request, body.flows)


@app.post("/predict/csv", response_model=BatchResponse, tags=["prediction"])
async def predict_csv(request: Request, file: UploadFile = File(...)):
    """Upload a CSV of flows (columns = feature names; extra columns like Label are ignored)."""
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not parse the CSV file")
    df.columns = df.columns.str.strip()
    s = svc(request)
    keep = [c for c in df.columns if c in s.features]
    if not keep:
        raise HTTPException(status_code=422, detail="CSV has none of the model's features")
    if len(df) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"Max {MAX_BATCH} rows per file")
    num = df[keep].apply(pd.to_numeric, errors="coerce")
    rows = [{k: (None if pd.isna(v) else float(v)) for k, v in r.items()} for r in num.to_dict(orient="records")]
    return _run_batch(request, rows)


def _run_batch(request: Request, rows: list) -> dict:
    s = svc(request)
    try:
        df = s.to_frame(rows)
        s.check_missing(df)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    preds = s.predict_frame(df, top_n=1)
    counts: Dict[str, int] = {}
    results = []
    for i, p in enumerate(preds):
        counts[p["prediction"]] = counts.get(p["prediction"], 0) + 1
        results.append({"index": i, "prediction": p["prediction"], "is_attack": p["is_attack"],
                        "confidence_percentage": p["confidence_percentage"]})
    benign = counts.get("BENIGN", 0)
    return {"total": len(preds), "attacks": len(preds) - benign, "benign": benign,
            "counts_by_class": counts, "results": results}
