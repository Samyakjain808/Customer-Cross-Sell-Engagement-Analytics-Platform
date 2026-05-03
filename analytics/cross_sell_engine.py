"""
Cross-Sell Opportunity Engine
==============================
Combines SQL-sourced candidate data with rule-based product recommendation
logic and a composite opportunity score. This is the core "action layer"
that converts raw analytics into prioritised sales plays.

Opportunity Score formula:
  (monthly_spend / annual_revenue)   ← capital intensity signal
  × (payment_on_time_pct / 100)      ← creditworthiness gate
  × (1 - churn_risk_score)           ← retention safety margin

Higher scores indicate accounts that are active, creditworthy, and stable
— the ideal cross-sell profile.
"""

import os
import sys
import numpy as np
import pandas as pd

# Add project root to path so we can import sibling packages
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from db.database import get_cross_sell_candidates


class CrossSellEngine:
    """Orchestrates cross-sell candidate scoring and product recommendation."""

    def __init__(self):
        """Load cross-sell candidates from the database on initialisation."""
        self.candidates = self.load_candidates()

    def load_candidates(self) -> pd.DataFrame:
        """
        Fetch pre-filtered cross-sell candidates from the SQL layer.

        These customers already pass the base eligibility filters:
        num_products < 3, revenue > $200K, on-time > 80%, no AP Auto/BLOC.
        """
        self.candidates = get_cross_sell_candidates()
        return self.candidates

    def score_opportunities(self) -> pd.DataFrame:
        """
        Add a composite opportunity_score to each candidate.

        The score multiplies three normalised signals so that only accounts
        strong across ALL dimensions rank highly — a single weak signal
        pulls the entire score down (multiplicative gating).
        """
        df = self.candidates.copy()

        df["opportunity_score"] = (
            (df["monthly_spend"] / df["annual_revenue"])
            * (df["payment_on_time_pct"] / 100)
            * (1 - df["churn_risk_score"])
        )

        # Clip to [0, 1] — spend/revenue ratio can theoretically exceed 1
        df["opportunity_score"] = np.clip(df["opportunity_score"], 0.0, 1.0)
        df["opportunity_score"] = df["opportunity_score"].round(4)

        self.candidates = df
        return df

    def recommend_product(self, row: pd.Series) -> str:
        """
        Rule-based product recommendation using firmographic signals.

        Decision tree logic (priority order):
          1. Large Corp Card holders → upgrade to BLOC (line of credit)
          2. Mid-size firms without AP Automation → efficiency play
          3. Single-product customers → Blueprint for analytics/visibility
          4. Everyone else → BCA (checking account — universal entry product)
        """
        products = row.get("products_held", "")

        if row["annual_revenue"] > 1_000_000 and "Corporate Card" in products:
            return "BLOC"
        elif row["employee_count"] > 50 and "AP Automation" not in products:
            return "AP Automation"
        elif row["num_products"] == 1:
            return "Blueprint"
        else:
            return "BCA"

    def get_top_opportunities(self, n: int = 100) -> pd.DataFrame:
        """
        End-to-end pipeline: score → recommend → rank → return top N.

        This is the primary method called by the API and dashboard.
        """
        self.score_opportunities()

        self.candidates["recommended_product"] = self.candidates.apply(
            self.recommend_product, axis=1
        )

        result = (
            self.candidates
            .sort_values("opportunity_score", ascending=False)
            .head(n)
            [["customer_id", "segment", "annual_revenue",
              "monthly_spend", "recommended_product", "opportunity_score"]]
            .reset_index(drop=True)
        )

        return result

    def export_to_csv(self, path: str = None) -> None:
        """Save top 1,000 opportunities to CSV for offline review / CRM import."""
        if path is None:
            path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)), "data", "cross_sell_output.csv"
            )
        top = self.get_top_opportunities(n=1000)
        top.to_csv(path, index=False)
        print(f"[OK] Exported {len(top):,} cross-sell opportunities -> {path}")


# ── Quick test when run directly ──────────────────────────────────────────
if __name__ == "__main__":
    engine = CrossSellEngine()
    top = engine.get_top_opportunities(n=10)
    print("\nTop 10 Cross-Sell Opportunities:")
    print(top.to_string(index=False))
    engine.export_to_csv()
