"""
SQLite Database Layer — SQL Segmentation & Analytics Queries
=============================================================
Wraps sqlite3 connections to db/customers.db and exposes four
analytical query functions that return pandas DataFrames. Each query
mirrors what an analyst would run against a cloud data warehouse
(BigQuery / Snowflake / Redshift) in a production GCS workflow.
"""

import os
import sqlite3
import pandas as pd

# Path to the SQLite database (populated by data/generate_data.py)
DB_PATH = os.path.join(os.path.dirname(__file__), "customers.db")

# Canonical product catalogue — used for penetration analysis
PRODUCT_CATALOGUE = [
    "Corporate Card",
    "BCA",
    "BLOC",
    "Blueprint",
    "AP Automation",
    "Business Loan",
]


def _get_connection() -> sqlite3.Connection:
    """Return a fresh connection to the customers database."""
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. Run data/generate_data.py first."
        )
    return sqlite3.connect(DB_PATH)


# ── Query 1: Cross-Sell Candidates ─────────────────────────────────────────
def get_cross_sell_candidates() -> pd.DataFrame:
    """
    Identify customers ripe for cross-selling additional products.

    Criteria (business logic):
      - Fewer than 3 products → room to expand wallet share
      - Revenue > $200K → sufficient scale to benefit from additional products
      - On-time payment > 80% → creditworthy, low servicing risk
      - Does NOT already hold AP Automation or BLOC → highest-uplift products

    Returns top 1,000 ranked by monthly_spend (highest first) to prioritise
    accounts with the most transaction volume — a proxy for engagement depth.
    """
    conn = _get_connection()
    query = """
        SELECT *
        FROM customers
        WHERE num_products < 3
          AND annual_revenue > 200000
          AND payment_on_time_pct > 80
          AND products_held NOT LIKE '%AP Automation%'
          AND products_held NOT LIKE '%BLOC%'
        ORDER BY monthly_spend DESC
        LIMIT 1000
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


# ── Query 2: Segment Summary ──────────────────────────────────────────────
def get_segment_summary() -> pd.DataFrame:
    """
    Aggregate KPIs by customer segment (SME vs Mid-Market).

    Returns average spend, product depth, customer count, and mean churn
    risk — the four metrics most commonly reviewed in quarterly business
    reviews with segment leads.
    """
    conn = _get_connection()
    query = """
        SELECT
            segment,
            ROUND(AVG(monthly_spend), 2)      AS avg_monthly_spend,
            ROUND(AVG(num_products), 2)        AS avg_num_products,
            COUNT(*)                           AS customer_count,
            ROUND(AVG(churn_risk_score), 2)    AS avg_churn_risk
        FROM customers
        GROUP BY segment
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


# ── Query 3: Product Penetration ──────────────────────────────────────────
def get_product_penetration() -> pd.DataFrame:
    """
    Compute adoption rate for each product in the catalogue.

    Uses LIKE matching on the comma-delimited products_held column.
    In a production warehouse this would be a normalised junction table;
    the LIKE approach works fine for the denormalised synthetic data.
    """
    conn = _get_connection()

    # Total customer count for denominator
    total = pd.read_sql_query("SELECT COUNT(*) AS cnt FROM customers", conn)["cnt"][0]

    results = []
    for product in PRODUCT_CATALOGUE:
        count_query = f"""
            SELECT COUNT(*) AS penetration_count
            FROM customers
            WHERE products_held LIKE '%{product}%'
        """
        count = pd.read_sql_query(count_query, conn)["penetration_count"][0]
        results.append({
            "product_name": product,
            "penetration_count": int(count),
            "penetration_pct": round(count / total * 100, 2),
        })

    conn.close()
    return pd.DataFrame(results)


# ── Query 4: High-Value At-Risk Customers ─────────────────────────────────
def get_high_value_at_risk() -> pd.DataFrame:
    """
    Surface the most dangerous retention targets: high spenders with
    elevated churn risk.

    Business rationale: losing a $50K+/mo customer costs far more to
    replace than retain. This list feeds directly into the retention
    team's outreach queue, sorted by risk severity (worst first).
    """
    conn = _get_connection()
    query = """
        SELECT *
        FROM customers
        WHERE monthly_spend > 50000
          AND churn_risk_score > 0.65
        ORDER BY churn_risk_score DESC
        LIMIT 200
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


# ── Quick sanity-check when run directly ──────────────────────────────────
if __name__ == "__main__":
    print("Cross-sell candidates :", len(get_cross_sell_candidates()))
    print("Segment summary:\n", get_segment_summary().to_string(index=False))
    print("Product penetration:\n", get_product_penetration().to_string(index=False))
    print("High-value at risk   :", len(get_high_value_at_risk()))
