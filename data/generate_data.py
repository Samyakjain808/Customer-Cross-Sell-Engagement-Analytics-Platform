"""
Synthetic SME Customer Data Generator
======================================
Generates 50,000 realistic SME/MM (Small-Medium Enterprise / Mid-Market)
customer records simulating a commercial banking portfolio. Each customer
has product holdings, spend behaviour, engagement signals, and a derived
churn risk score — the foundation for cross-sell and engagement analytics.
"""

import uuid
import random
import os
import sqlite3
import numpy as np
import pandas as pd

# ── Configuration ──────────────────────────────────────────────────────────
NUM_CUSTOMERS = 50_000
RANDOM_SEED = 42

# Fixed product catalogue — mirrors a typical commercial card/payments suite
PRODUCT_CATALOGUE = [
    "Corporate Card",
    "BCA",           # Business Checking Account
    "BLOC",          # Business Line of Credit
    "Blueprint",     # Spend management / analytics tool
    "AP Automation", # Accounts Payable automation
    "Business Loan",
]

# Output paths (relative to project root)
CSV_OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "customers.csv")
DB_OUTPUT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "customers.db")


def generate_customers(n: int = NUM_CUSTOMERS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate *n* synthetic SME customer records.

    Revenue follows a log-normal distribution to model the heavy right tail
    seen in real SME portfolios (many small firms, fewer large ones).
    Monthly spend is correlated with revenue but includes noise to simulate
    varying capital intensity across industries.
    """
    np.random.seed(seed)
    random.seed(seed)

    rows = []
    for _ in range(n):
        customer_id = str(uuid.uuid4())

        # Segment split — roughly 70% SME, 30% Mid-Market
        segment = np.random.choice(["SME", "MM"], p=[0.7, 0.3])

        # Revenue: log-normal gives realistic right-skew ($50K – $10M)
        if segment == "SME":
            annual_revenue = np.clip(
                np.random.lognormal(mean=12.5, sigma=0.8), 50_000, 5_000_000
            )
        else:
            annual_revenue = np.clip(
                np.random.lognormal(mean=13.5, sigma=0.7), 200_000, 10_000_000
            )
        annual_revenue = round(annual_revenue, 2)

        # Headcount correlates loosely with revenue
        if segment == "SME":
            employee_count = int(np.clip(np.random.exponential(20), 1, 200))
        else:
            employee_count = int(np.clip(np.random.exponential(80), 10, 500))

        # Product holdings — larger firms tend to hold more products
        max_products = min(6, max(1, int(np.random.poisson(2.5 if segment == "MM" else 1.8))))
        num_products = np.clip(max_products, 1, 6)
        products_held = random.sample(PRODUCT_CATALOGUE, num_products)

        # Monthly spend scales with revenue + noise
        spend_ratio = np.random.uniform(0.005, 0.08)
        monthly_spend = round(np.clip(annual_revenue * spend_ratio, 500, 500_000), 2)

        # Engagement signals
        last_login_days = int(np.clip(np.random.exponential(45), 0, 365))
        support_tickets_last_90d = int(np.random.poisson(1.5))
        support_tickets_last_90d = min(support_tickets_last_90d, 10)
        payment_on_time_pct = round(np.clip(np.random.normal(88, 8), 50, 100), 2)
        tenure_years = round(np.clip(np.random.exponential(4), 0.5, 15), 1)

        # Churn risk score — composite of behavioural red flags
        # Higher login gap, more tickets, lower payment reliability → higher risk
        churn_risk_score = (
            0.3 * (last_login_days / 365)
            + 0.25 * (support_tickets_last_90d / 10)
            + 0.25 * (1 - payment_on_time_pct / 100)
            + 0.1 * (1 / (num_products + 1))       # fewer products → higher risk
            + 0.1 * (1 - min(tenure_years, 10) / 10) # short tenure → higher risk
        )
        churn_risk_score = round(np.clip(churn_risk_score, 0.0, 1.0), 4)

        # Engaged label — strict three-gate rule
        engaged = int(
            last_login_days < 30
            and support_tickets_last_90d < 3
            and payment_on_time_pct > 85
        )

        rows.append({
            "customer_id": customer_id,
            "segment": segment,
            "annual_revenue": annual_revenue,
            "employee_count": employee_count,
            "products_held": ",".join(products_held),  # stored as comma-delimited string
            "num_products": num_products,
            "monthly_spend": monthly_spend,
            "last_login_days": last_login_days,
            "support_tickets_last_90d": support_tickets_last_90d,
            "payment_on_time_pct": payment_on_time_pct,
            "tenure_years": tenure_years,
            "churn_risk_score": churn_risk_score,
            "engaged": engaged,
        })

    return pd.DataFrame(rows)


def save_to_csv(df: pd.DataFrame, path: str = CSV_OUTPUT_PATH) -> None:
    """Persist DataFrame to CSV for downstream consumption."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[CSV] Saved {len(df):,} rows x {len(df.columns)} columns -> {path}")
    print(f"  Columns: {list(df.columns)}")


def save_to_sqlite(df: pd.DataFrame, db_path: str = DB_OUTPUT_PATH) -> None:
    """Load DataFrame into SQLite — simulates writing to a data warehouse."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    df.to_sql("customers", conn, if_exists="replace", index=False)
    conn.close()
    print(f"[SQLite] Loaded {len(df):,} rows into table 'customers' -> {db_path}")
    print(f"  Columns: {list(df.columns)}")


# ── Main entrypoint ───────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Customer Cross-Sell Analytics — Data Generator")
    print("=" * 60)
    customers = generate_customers()
    save_to_csv(customers)
    save_to_sqlite(customers)
    print("\n[OK] Data generation complete.")
    print(f"  Total records : {len(customers):,}")
    print(f"  Segments      : {customers['segment'].value_counts().to_dict()}")
    print(f"  Engaged (1)   : {customers['engaged'].sum():,} "
          f"({customers['engaged'].mean() * 100:.1f}%)")
