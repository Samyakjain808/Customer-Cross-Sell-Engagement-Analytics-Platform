"""
Pydantic v2 Validation Schemas
================================
Strict data contracts for every entity flowing through the API.
Field validators enforce business-rule constraints (e.g. revenue > 0,
payment percentage 0–100) so that invalid data is rejected at the
boundary rather than silently corrupting downstream analytics.
"""

from typing import Literal
from pydantic import BaseModel, Field, field_validator


# ── 1. Customer Record ────────────────────────────────────────────────────
class CustomerRecord(BaseModel):
    """
    Validated representation of a single SME/MM customer.
    Used as the request body for the engagement prediction endpoint.
    """
    customer_id: str = Field(..., description="Unique customer UUID")
    segment: Literal["SME", "MM"] = Field(..., description="Customer segment")
    annual_revenue: float = Field(..., gt=0, description="Annual revenue in USD (must be > 0)")
    employee_count: int = Field(..., ge=1, description="Number of employees (≥ 1)")
    monthly_spend: float = Field(..., ge=0, description="Monthly platform spend in USD (≥ 0)")
    last_login_days: int = Field(..., ge=0, le=365, description="Days since last login (0–365)")
    support_tickets_last_90d: int = Field(..., ge=0, le=50, description="Support tickets in last 90 days (0–50)")
    payment_on_time_pct: float = Field(..., ge=0, le=100, description="On-time payment percentage (0–100)")
    tenure_years: float = Field(..., gt=0, description="Customer tenure in years (> 0)")
    num_products: int = Field(..., ge=1, le=6, description="Number of products held (1–6)")

    @field_validator("customer_id")
    @classmethod
    def customer_id_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("customer_id must not be empty")
        return v


# ── 2. Cross-Sell Opportunity ─────────────────────────────────────────────
class CrossSellOpportunity(BaseModel):
    """
    A scored cross-sell opportunity with a recommended product.
    Returned by the /cross-sell/candidates endpoint.
    """
    customer_id: str
    segment: str
    recommended_product: str
    opportunity_score: float = Field(..., ge=0.0, le=1.0, description="Composite score (0–1)")
    annual_revenue: float
    monthly_spend: float

    @field_validator("opportunity_score")
    @classmethod
    def round_score(cls, v: float) -> float:
        """Ensure consistent 4-decimal-place precision for downstream consumers."""
        return round(v, 4)


# ── 3. Segment Summary ───────────────────────────────────────────────────
class SegmentSummary(BaseModel):
    """
    Aggregated KPIs for a customer segment (SME or MM).
    Returned by the /segments endpoint.
    """
    segment: str
    avg_monthly_spend: float
    avg_num_products: float
    customer_count: int
    avg_churn_risk: float


# ── 4. Product Penetration ────────────────────────────────────────────────
class ProductPenetration(BaseModel):
    """
    Adoption metrics for a single product in the catalogue.
    Returned by the /product-penetration endpoint.
    """
    product_name: str
    penetration_count: int
    penetration_pct: float


# ── 5. Narrative Request ──────────────────────────────────────────────────
class NarrativeRequest(BaseModel):
    """
    Request body for the /narrative endpoint.
    summary_data carries the analytics context the LLM uses for narration.
    """
    summary_data: dict
    max_tokens: int = 400


# ── 6. Narrative Response ─────────────────────────────────────────────────
class NarrativeResponse(BaseModel):
    """
    Response from the /narrative endpoint.
    source indicates whether the narrative came from Groq or the mock fallback.
    """
    narrative: str
    source: Literal["groq", "mock"]
    tokens_used: int = 0
