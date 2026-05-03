"""
FastAPI Backend — Cross-Sell & Engagement Analytics API
========================================================
Serves 7 endpoints that expose the full analytics pipeline:
segmentation, cross-sell scoring, product penetration, churn risk,
ML engagement prediction, and AI narrative generation.

All routes use Pydantic schemas for request/response validation
and include error handling with HTTP 500 fallbacks.
"""

import os
import sys
from typing import List

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# Add project root to path for sibling package imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

from schemas.models import (
    CustomerRecord,
    CrossSellOpportunity,
    SegmentSummary,
    ProductPenetration,
    NarrativeRequest,
    NarrativeResponse,
)
from db.database import get_segment_summary, get_product_penetration, get_high_value_at_risk
from analytics.cross_sell_engine import CrossSellEngine
from models.engagement_model import predict_engagement
from genai.narrative_generator import get_narrative, GROQ_API_KEY

# ── App initialisation ────────────────────────────────────────────────────
app = FastAPI(
    title="Customer Cross-Sell & Engagement Analytics API",
    description=(
        "B2B commercial banking analytics platform — cross-sell scoring, "
        "engagement prediction, and AI-powered insight narratives."
    ),
    version="1.0.0",
)

# Allow all origins for development / portfolio demo
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── GET /health ───────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
def health_check():
    """Liveness probe — confirms the API is running."""
    return {"status": "ok", "message": "Cross-Sell Analytics API running"}


# ── GET /segments ─────────────────────────────────────────────────────────
@app.get("/segments", response_model=List[SegmentSummary], tags=["Analytics"])
def get_segments():
    """
    Return aggregated KPIs grouped by customer segment (SME / MM).
    Powers the segment comparison bar chart on the dashboard.
    """
    try:
        df = get_segment_summary()
        return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── GET /cross-sell/candidates ────────────────────────────────────────────
@app.get("/cross-sell/candidates", response_model=List[CrossSellOpportunity], tags=["Cross-Sell"])
def get_cross_sell_candidates_endpoint(limit: int = Query(100, ge=1, le=1000)):
    """
    Return scored and ranked cross-sell opportunities.

    Each candidate includes a recommended product and composite
    opportunity score. Use ?limit=N to control result size.
    """
    try:
        engine = CrossSellEngine()
        top = engine.get_top_opportunities(n=limit)
        return top.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── GET /product-penetration ─────────────────────────────────────────────
@app.get("/product-penetration", response_model=List[ProductPenetration], tags=["Analytics"])
def get_product_penetration_endpoint():
    """
    Return adoption rate for each product in the catalogue.
    Feeds the horizontal bar chart showing penetration gaps.
    """
    try:
        df = get_product_penetration()
        return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── GET /high-value-at-risk ──────────────────────────────────────────────
@app.get("/high-value-at-risk", tags=["Risk"])
def get_high_value_at_risk_endpoint():
    """
    Return top 200 high-spend customers with elevated churn risk.
    These are priority retention targets for the customer success team.
    """
    try:
        df = get_high_value_at_risk()
        return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── POST /predict/engagement ─────────────────────────────────────────────
@app.post("/predict/engagement", tags=["ML"])
def predict_engagement_endpoint(customer: CustomerRecord):
    """
    Score a single customer's engagement probability using the
    trained RandomForest model.

    Returns the raw probability and a boolean prediction (threshold 0.5).
    """
    try:
        features = {
            "annual_revenue": customer.annual_revenue,
            "monthly_spend": customer.monthly_spend,
            "last_login_days": customer.last_login_days,
            "support_tickets_last_90d": customer.support_tickets_last_90d,
            "payment_on_time_pct": customer.payment_on_time_pct,
            "tenure_years": customer.tenure_years,
            "num_products": customer.num_products,
        }
        proba = predict_engagement(features)
        return {
            "customer_id": customer.customer_id,
            "engagement_probability": proba,
            "engaged_prediction": proba >= 0.5,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── POST /narrative ───────────────────────────────────────────────────────
@app.post("/narrative", response_model=NarrativeResponse, tags=["GenAI"])
def generate_narrative_endpoint(request: NarrativeRequest):
    """
    Generate an executive insight narrative from analytics summary data.

    Uses Groq's LLaMA3-8b model when an API key is configured;
    otherwise returns a deterministic mock narrative.
    """
    try:
        narrative = get_narrative(request.summary_data)
        source = "groq" if GROQ_API_KEY else "mock"
        return NarrativeResponse(
            narrative=narrative,
            source=source,
            tokens_used=len(narrative.split()) if source == "groq" else 0,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Entrypoint (for direct execution) ────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
