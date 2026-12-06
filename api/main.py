"""Scoring API. GET a known customer's scores, or POST raw features to score a new one with the churn model.

    uvicorn api.main:app --reload
"""
from functools import lru_cache
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn_clv.features import model_matrix

A = Path(__file__).resolve().parents[1] / "artifacts"
app = FastAPI(title="Olist churn & CLV API", version="1.0")


@lru_cache
def scores() -> pd.DataFrame:
    return pd.read_parquet(A / "customer_scores.parquet").set_index("customer")


@lru_cache
def bundle():
    return joblib.load(A / "churn_xgb.joblib")


class Features(BaseModel):
    """Customer history as of today. Missing optional fields are allowed (the model handles NaN)."""
    recency_days: float = Field(ge=0)
    tenure_days: float = Field(ge=0)
    frequency: int = Field(ge=1)
    monetary: float = Field(ge=0)
    avg_order_value: float = Field(ge=0)
    avg_items: float = Field(1, ge=0)
    freight_share: Optional[float] = Field(None, ge=0, le=1)
    avg_installments: Optional[float] = Field(None, ge=0)
    credit_card_share: float = Field(1, ge=0, le=1)
    boleto_share: float = Field(0, ge=0, le=1)
    avg_review: Optional[float] = Field(None, ge=1, le=5)
    min_review: Optional[float] = Field(None, ge=1, le=5)
    no_review_share: float = Field(0, ge=0, le=1)
    avg_days_late: Optional[float] = None
    ever_late: int = Field(0, ge=0, le=1)
    avg_delivery_days: Optional[float] = Field(None, ge=0)
    n_categories: int = Field(1, ge=0)
    n_sellers: int = Field(1, ge=0)
    state: str = Field("SP", max_length=2)
    last_category: str = Field("unknown", max_length=60)


@app.get("/health")
def health():
    return {"status": "ok", "customers": len(scores())}


@app.get("/customers/{customer_id}")
def customer(customer_id: str):
    try:
        r = scores().loc[customer_id]
    except KeyError:
        raise HTTPException(404, "customer not found")
    return {"customer": customer_id, "p_return_180d": float(r.p_return), "p_alive": float(r.p_alive),
            "expected_purchases_26w": float(r.exp_purchases), "clv_6m_brl": float(r.clv), "clv_decile": int(r.clv_decile),
            "reasons": r.reasons}


@app.post("/score")
def score(f: Features):
    b = bundle()
    X = model_matrix(pd.DataFrame([f.model_dump()])).reindex(columns=b["columns"])
    return {"p_return_180d": float(b["model"].predict_proba(X)[0, 1])}
