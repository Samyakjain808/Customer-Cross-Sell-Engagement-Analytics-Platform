"""
Pytest Test Suite — Cross-Sell Analytics Pipeline
====================================================
Ten tests covering data quality, label logic, Pydantic validation,
ML scoring, recommendation rules, API endpoints, and narrative fallback.

Run with:  pytest tests/test_pipeline.py -v
"""

import os
import sys
import pytest
import pandas as pd

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

from schemas.models import CustomerRecord
from pydantic import ValidationError
from analytics.cross_sell_engine import CrossSellEngine
from genai.narrative_generator import mock_narrative


# ── Paths ──────────────────────────────────────────────────────────────────
CSV_PATH = os.path.join(PROJECT_ROOT, "data", "customers.csv")


# ── Fixtures ──────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def customers_df() -> pd.DataFrame:
    """Load the generated customer CSV once for the test module."""
    assert os.path.exists(CSV_PATH), f"CSV not found at {CSV_PATH}. Run data/generate_data.py first."
    return pd.read_csv(CSV_PATH)


@pytest.fixture(scope="module")
def cross_sell_engine() -> CrossSellEngine:
    """Initialise the cross-sell engine once for the test module."""
    return CrossSellEngine()


# ── Test 1: Data shape ───────────────────────────────────────────────────
def test_data_shape(customers_df):
    """Verify the dataset has exactly 50,000 rows and all required columns."""
    assert len(customers_df) == 50_000, f"Expected 50,000 rows, got {len(customers_df)}"

    required_columns = [
        "customer_id", "segment", "annual_revenue", "employee_count",
        "products_held", "num_products", "monthly_spend", "last_login_days",
        "support_tickets_last_90d", "payment_on_time_pct", "tenure_years",
        "churn_risk_score", "engaged",
    ]
    for col in required_columns:
        assert col in customers_df.columns, f"Missing column: {col}"


# ── Test 2: No nulls in critical columns ─────────────────────────────────
def test_no_nulls(customers_df):
    """Critical columns must have zero null values — data quality gate."""
    critical_cols = [
        "customer_id", "segment", "annual_revenue",
        "monthly_spend", "engaged", "churn_risk_score",
    ]
    for col in critical_cols:
        null_count = customers_df[col].isnull().sum()
        assert null_count == 0, f"Column '{col}' has {null_count} null values"


# ── Test 3: Engaged label logic ──────────────────────────────────────────
def test_engaged_label_logic(customers_df):
    """
    Every row where engaged==1 must satisfy ALL three conditions:
      - last_login_days < 30
      - support_tickets_last_90d < 3
      - payment_on_time_pct > 85

    This validates the label generation logic in generate_data.py
    and ensures model training data is consistent.
    """
    engaged = customers_df[customers_df["engaged"] == 1]
    assert len(engaged) > 0, "No engaged customers found — check data generation"

    violations = engaged[
        (engaged["last_login_days"] >= 30)
        | (engaged["support_tickets_last_90d"] >= 3)
        | (engaged["payment_on_time_pct"] <= 85)
    ]
    assert len(violations) == 0, (
        f"Found {len(violations)} engaged rows violating label conditions"
    )


# ── Test 4: Pydantic validation — valid record ───────────────────────────
def test_pydantic_valid():
    """A well-formed customer record should pass validation without errors."""
    record = CustomerRecord(
        customer_id="test-uuid-1234",
        segment="SME",
        annual_revenue=500_000.0,
        employee_count=25,
        monthly_spend=15_000.0,
        last_login_days=10,
        support_tickets_last_90d=1,
        payment_on_time_pct=92.5,
        tenure_years=3.5,
        num_products=2,
    )
    assert record.customer_id == "test-uuid-1234"
    assert record.segment == "SME"


# ── Test 5: Pydantic validation — invalid record ─────────────────────────
def test_pydantic_invalid():
    """Negative monthly_spend must be rejected by the field validator."""
    with pytest.raises(ValidationError):
        CustomerRecord(
            customer_id="test-uuid-bad",
            segment="SME",
            annual_revenue=500_000.0,
            employee_count=25,
            monthly_spend=-500.0,   # ← invalid: must be >= 0
            last_login_days=10,
            support_tickets_last_90d=1,
            payment_on_time_pct=92.5,
            tenure_years=3.5,
            num_products=2,
        )


# ── Test 6: Opportunity score range ──────────────────────────────────────
def test_opportunity_score_range(cross_sell_engine):
    """All opportunity scores must be clipped to [0.0, 1.0]."""
    top = cross_sell_engine.get_top_opportunities()
    assert len(top) > 0, "No opportunities returned"
    assert top["opportunity_score"].min() >= 0.0, "Score below 0.0 found"
    assert top["opportunity_score"].max() <= 1.0, "Score above 1.0 found"


# ── Test 7: Product recommendation logic ─────────────────────────────────
def test_recommend_product_logic(cross_sell_engine):
    """Verify each rule branch in the recommendation engine."""

    # Rule 1: Large Corp Card holder → BLOC
    row1 = pd.Series({
        "annual_revenue": 2_000_000,
        "employee_count": 100,
        "products_held": "Corporate Card,BCA",
        "num_products": 2,
    })
    assert cross_sell_engine.recommend_product(row1) == "BLOC"

    # Rule 2: 50+ employees without AP Automation → AP Automation
    row2 = pd.Series({
        "annual_revenue": 300_000,
        "employee_count": 60,
        "products_held": "BCA",
        "num_products": 1,
    })
    assert cross_sell_engine.recommend_product(row2) == "AP Automation"

    # Rule 3: Single product customer (small) → Blueprint
    row3 = pd.Series({
        "annual_revenue": 100_000,
        "employee_count": 5,
        "products_held": "BCA",
        "num_products": 1,
    })
    assert cross_sell_engine.recommend_product(row3) == "Blueprint"

    # Rule 4: Default fallback → BCA
    row4 = pd.Series({
        "annual_revenue": 300_000,
        "employee_count": 10,
        "products_held": "Corporate Card,Blueprint",
        "num_products": 2,
    })
    assert cross_sell_engine.recommend_product(row4) == "BCA"


# ── Test 8: API health endpoint ──────────────────────────────────────────
def test_api_health():
    """FastAPI /health endpoint must return 200 with correct payload."""
    from fastapi.testclient import TestClient
    from api.main import app

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


# ── Test 9: API segments endpoint ────────────────────────────────────────
def test_api_segments():
    """FastAPI /segments endpoint must return a non-empty list."""
    from fastapi.testclient import TestClient
    from api.main import app

    client = TestClient(app)
    response = client.get("/segments")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) > 0


# ── Test 10: Mock narrative fallback ──────────────────────────────────────
def test_mock_narrative():
    """Mock narrative must return a substantial, well-formed string."""
    narrative = mock_narrative()
    assert isinstance(narrative, str)
    assert len(narrative) > 100, "Mock narrative is too short"
    # Verify it mentions key business terms
    assert "cross-sell" in narrative.lower() or "opportunity" in narrative.lower()
