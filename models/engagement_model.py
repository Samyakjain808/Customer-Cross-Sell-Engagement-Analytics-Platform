"""
ML Engagement Scoring Model
============================
Trains a RandomForestClassifier to predict whether a customer is
"engaged" based on seven behavioural and firmographic features.

The engaged label is defined as:
  last_login_days < 30 AND support_tickets_last_90d < 3
  AND payment_on_time_pct > 85

This model powers the /predict/engagement API endpoint, enabling
real-time scoring of individual accounts during sales conversations.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "customers.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "engagement_model.pkl")

# The seven features used for prediction — chosen because they are
# directly observable in CRM / transaction systems and avoid label leakage
FEATURE_COLUMNS = [
    "annual_revenue",
    "monthly_spend",
    "last_login_days",
    "support_tickets_last_90d",
    "payment_on_time_pct",
    "tenure_years",
    "num_products",
]

TARGET_COLUMN = "engaged"


def train_model() -> None:
    """
    Train and persist the engagement prediction model.

    Uses 80/20 stratified split to preserve class balance.
    Prints a full classification report and ranked feature importances.
    """
    print("=" * 60)
    print("  Engagement Model — Training Pipeline")
    print("=" * 60)

    # Load training data
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} records from {DATA_PATH}")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # 80/20 split with fixed seed for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")
    print(f"Class distribution (train): {dict(y_train.value_counts())}")

    # Train RandomForest — 100 trees balances accuracy vs inference speed
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    # Evaluation
    y_pred = clf.predict(X_test)
    print("\n-- Classification Report --")
    print(classification_report(y_test, y_pred, target_names=["Not Engaged", "Engaged"]))

    # Feature importances — helps the growth team understand model drivers
    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLUMNS)
    importances = importances.sort_values(ascending=False)
    print("-- Feature Importances --")
    for feat, imp in importances.items():
        print(f"  {feat:<30s} {imp:.4f}")

    # Persist model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"\n[OK] Model saved -> {MODEL_PATH}")


def predict_engagement(customer_dict: dict) -> float:
    """
    Score a single customer's engagement probability.

    Parameters
    ----------
    customer_dict : dict
        Must contain the 7 feature keys defined in FEATURE_COLUMNS.

    Returns
    -------
    float
        Probability of being engaged, rounded to 4 decimal places (0–1).
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run this script first to train."
        )

    clf = joblib.load(MODEL_PATH)

    # Build a single-row DataFrame in the exact column order the model expects
    features = pd.DataFrame([{col: customer_dict[col] for col in FEATURE_COLUMNS}])

    # predict_proba returns [[P(not_engaged), P(engaged)]] — we want P(engaged)
    proba = clf.predict_proba(features)[0][1]
    return round(float(proba), 4)


# ── Main entrypoint ───────────────────────────────────────────────────────
if __name__ == "__main__":
    train_model()
