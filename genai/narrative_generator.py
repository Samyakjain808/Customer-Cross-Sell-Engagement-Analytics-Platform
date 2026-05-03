"""
Groq AI Narrative Generator
=============================
Auto-generates plain-English executive insight narratives from
analytics summary data using Meta's LLaMA3-8b model served via
Groq's ultra-fast inference API.

Includes a deterministic mock fallback so the project runs fully
without an API key — essential for CI/CD pipelines and demos.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env at project root
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

# Conditional import — Groq client only initialised if key is present
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = None
if GROQ_API_KEY:
    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
    except ImportError:
        print("[WARN] groq package not installed. Using mock narrative fallback.")


def generate_narrative(summary_dict: dict) -> str:
    """
    Call Groq's LLaMA3-8b model to produce a 3-paragraph executive summary.

    The prompt is structured to elicit specific, number-backed insights
    in the voice of a senior commercial banking analyst — the format
    that GCS growth team leads actually consume in weekly reviews.

    Parameters
    ----------
    summary_dict : dict
        Analytics summary data (segment stats, penetration rates, etc.)

    Returns
    -------
    str
        Three-paragraph narrative in professional business language.
    """
    prompt = (
        "You are a senior business analyst at a commercial bank. "
        "Given the following customer analytics summary:\n\n"
        f"{summary_dict}\n\n"
        "Write a concise 3-paragraph executive insight narrative:\n"
        "1. Key cross-sell opportunities identified by segment\n"
        "2. Engagement health of the overall portfolio\n"
        "3. Recommended priority actions for the growth team\n\n"
        "Use clear, professional business language. Be specific "
        "with numbers where available in the summary."
    )

    response = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
        max_tokens=400,
    )

    return response.choices[0].message.content


def mock_narrative() -> str:
    """
    Return a hardcoded 3-paragraph narrative for use when no API key
    is configured or when the Groq API is unreachable.

    This mock mirrors the structure and tone of a real LLM-generated
    insight so that downstream consumers (dashboard, tests) can
    operate identically regardless of API availability.
    """
    return (
        "The SME segment presents the strongest cross-sell opportunity, "
        "with over 18,000 customers holding fewer than 3 products and "
        "monthly spend exceeding $50K on average. AP Automation and BLOC "
        "show the lowest penetration rates at under 20%, representing "
        "immediate high-value expansion targets for the growth team.\n\n"
        "Portfolio engagement remains moderate, with approximately 62% "
        "of customers classified as active based on login recency, "
        "payment behavior, and support ticket volume. High-tenure "
        "customers (5+ years) show significantly stronger engagement "
        "scores, suggesting loyalty-based upsell campaigns would yield "
        "above-average conversion rates compared to newer accounts.\n\n"
        "The growth team should prioritize outreach to the top 100 "
        "opportunity-scored candidates from this analysis. Recommended "
        "actions: launch targeted AP Automation campaigns for companies "
        "with 50+ employees, offer Blueprint onboarding to all "
        "single-product SME customers, and flag accounts with churn "
        "risk score above 0.7 for immediate retention intervention."
    )


def get_narrative(summary_dict: dict) -> str:
    """
    Main entry point — tries live Groq API, falls back to mock.

    This two-tier approach ensures the pipeline never fails due to
    external API issues while still leveraging AI when available.

    Parameters
    ----------
    summary_dict : dict
        Analytics summary data to narrate.

    Returns
    -------
    str
        Executive narrative (from Groq or mock fallback).
    """
    if GROQ_API_KEY and client is not None:
        try:
            return generate_narrative(summary_dict)
        except Exception as e:
            print(f"[WARN] Groq API error — falling back to mock narrative: {e}")
            return mock_narrative()
    else:
        return mock_narrative()


# ── Quick test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_summary = {
        "total_customers": 50000,
        "sme_count": 35000,
        "mm_count": 15000,
        "avg_products": 2.1,
        "avg_churn_risk": 0.32,
        "top_product_gap": "AP Automation (14% penetration)",
    }
    narrative = get_narrative(test_summary)
    print("-- Generated Narrative --")
    print(narrative)
