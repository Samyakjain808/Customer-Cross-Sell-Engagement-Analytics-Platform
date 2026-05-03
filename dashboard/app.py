"""
Plotly Dash Interactive Dashboard
===================================
Five-panel analytics dashboard that visualises KPIs, product
penetration, spend-vs-churn scatter, segment comparisons, and
top cross-sell opportunities — all sourced from the FastAPI backend.

Run with:  python dashboard/app.py
Open:      http://localhost:8050
"""

import os
import sys
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import dash
from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc

# Add project root to path for data loading
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

# ── Configuration ──────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"
CSV_PATH = os.path.join(PROJECT_ROOT, "data", "customers.csv")


# ── Data fetching helpers ─────────────────────────────────────────────────
def fetch_json(endpoint: str):
    """GET data from the FastAPI backend. Returns empty list on failure."""
    try:
        resp = requests.get(f"{API_BASE}{endpoint}", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"[WARN] Could not fetch {endpoint}: {e}")
        return []


def load_customers_csv() -> pd.DataFrame:
    """Load raw customer data from CSV for the scatter plot."""
    if os.path.exists(CSV_PATH):
        return pd.read_csv(CSV_PATH)
    return pd.DataFrame()


# ── Fetch all data upfront ────────────────────────────────────────────────
segments_data = fetch_json("/segments")
cross_sell_data = fetch_json("/cross-sell/candidates?limit=20")
penetration_data = fetch_json("/product-penetration")
customers_df = load_customers_csv()


# ── Panel 1: KPI Cards ───────────────────────────────────────────────────
total_customers = len(customers_df) if not customers_df.empty else 0
total_cross_sell = len(fetch_json("/cross-sell/candidates?limit=1000"))

# Average engagement score (mean of 'engaged' column)
avg_engagement = round(customers_df["engaged"].mean() * 100, 1) if not customers_df.empty else 0

# Segment with highest avg monthly spend
top_segment = "N/A"
if segments_data:
    top_segment = max(segments_data, key=lambda x: x.get("avg_monthly_spend", 0)).get("segment", "N/A")


def make_kpi_card(title: str, value: str, color: str) -> dbc.Card:
    """Create a styled KPI card component."""
    return dbc.Card(
        dbc.CardBody([
            html.H6(title, className="card-title text-muted mb-1",
                     style={"fontSize": "0.85rem", "fontWeight": "600"}),
            html.H3(value, className="mb-0",
                     style={"color": color, "fontWeight": "700"}),
        ]),
        className="shadow-sm",
        style={"borderLeft": f"4px solid {color}", "borderRadius": "8px"},
    )


kpi_row = dbc.Row([
    dbc.Col(make_kpi_card("Total Customers", f"{total_customers:,}", "#2c3e50"), width=3),
    dbc.Col(make_kpi_card("Cross-Sell Candidates", f"{total_cross_sell:,}", "#27ae60"), width=3),
    dbc.Col(make_kpi_card("Avg Engagement", f"{avg_engagement}%", "#2980b9"), width=3),
    dbc.Col(make_kpi_card("Top Segment (Spend)", top_segment, "#8e44ad"), width=3),
], className="mb-4 g-3")


# ── Panel 2: Product Penetration Bar Chart ────────────────────────────────
if penetration_data:
    pen_df = pd.DataFrame(penetration_data)
    fig_penetration = px.bar(
        pen_df.sort_values("penetration_pct"),
        x="penetration_pct",
        y="product_name",
        orientation="h",
        title="Product Penetration Rate (%)",
        labels={"penetration_pct": "Penetration (%)", "product_name": "Product"},
        color="penetration_pct",
        color_continuous_scale=["#a8e6cf", "#1abc9c", "#16a085"],
    )
    fig_penetration.update_layout(
        showlegend=False,
        coloraxis_showscale=False,
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=40, b=10),
        height=350,
    )
else:
    fig_penetration = go.Figure()
    fig_penetration.update_layout(title="Product Penetration Rate (%) — No data")


# ── Panel 3: Scatter Plot — Spend vs Churn Risk ──────────────────────────
if not customers_df.empty:
    # Sample 5,000 rows for performance (50K points is too heavy for browser)
    scatter_df = customers_df.sample(n=min(5000, len(customers_df)), random_state=42)
    fig_scatter = px.scatter(
        scatter_df,
        x="monthly_spend",
        y="churn_risk_score",
        color="segment",
        size="num_products",
        title="Monthly Spend vs Churn Risk by Segment",
        labels={
            "monthly_spend": "Monthly Spend ($)",
            "churn_risk_score": "Churn Risk Score",
            "segment": "Segment",
        },
        color_discrete_map={"SME": "#3498db", "MM": "#e67e22"},
        opacity=0.6,
        size_max=12,
    )
    # Red dashed line at the high-risk threshold (0.65)
    fig_scatter.add_hline(
        y=0.65,
        line_dash="dash",
        line_color="red",
        line_width=2,
        annotation_text="High-Risk Threshold (0.65)",
        annotation_position="top left",
        annotation_font_color="red",
    )
    fig_scatter.update_layout(
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=40, b=10),
        height=420,
    )
else:
    fig_scatter = go.Figure()
    fig_scatter.update_layout(title="Spend vs Churn Risk — No data")


# ── Panel 4: Segment Comparison Bar Chart ─────────────────────────────────
if segments_data:
    seg_df = pd.DataFrame(segments_data)
    fig_segments = px.bar(
        seg_df,
        x="segment",
        y="avg_monthly_spend",
        title="Avg Monthly Spend by Segment",
        labels={"avg_monthly_spend": "Avg Monthly Spend ($)", "segment": "Segment"},
        color="segment",
        color_discrete_map={"SME": "#3498db", "MM": "#e67e22"},
        text_auto=".2s",
    )
    fig_segments.update_layout(
        showlegend=False,
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=40, b=10),
        height=350,
    )
else:
    fig_segments = go.Figure()
    fig_segments.update_layout(title="Avg Monthly Spend by Segment — No data")


# ── Panel 5: Cross-Sell Opportunities Table ───────────────────────────────
table_columns = [
    {"name": "Customer ID", "id": "customer_id"},
    {"name": "Segment", "id": "segment"},
    {"name": "Recommended Product", "id": "recommended_product"},
    {"name": "Opportunity Score", "id": "opportunity_score"},
    {"name": "Annual Revenue ($)", "id": "annual_revenue"},
    {"name": "Monthly Spend ($)", "id": "monthly_spend"},
]


# ── Dash App Layout ──────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="Cross-Sell Analytics Dashboard",
)

app.layout = dbc.Container([
    # Header
    html.Div([
        html.H2(
            "📊 Customer Cross-Sell & Engagement Analytics",
            className="text-center mb-0 mt-3",
            style={"fontWeight": "700", "color": "#2c3e50"},
        ),
        html.P(
            "B2B Commercial Banking Portfolio Intelligence Platform",
            className="text-center text-muted mb-4",
            style={"fontSize": "0.95rem"},
        ),
    ]),

    # Panel 1 — KPI Cards
    kpi_row,

    # Panel 2 & 4 — Charts side by side
    dbc.Row([
        dbc.Col(
            dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_penetration, id="penetration-chart")),
                     className="shadow-sm", style={"borderRadius": "8px"}),
            width=6,
        ),
        dbc.Col(
            dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_segments, id="segments-chart")),
                     className="shadow-sm", style={"borderRadius": "8px"}),
            width=6,
        ),
    ], className="mb-4 g-3"),

    # Panel 3 — Scatter plot (full width)
    dbc.Row([
        dbc.Col(
            dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_scatter, id="scatter-chart")),
                     className="shadow-sm", style={"borderRadius": "8px"}),
            width=12,
        ),
    ], className="mb-4"),

    # Panel 5 — Data Table
    dbc.Row([
        dbc.Col(
            dbc.Card(dbc.CardBody([
                html.H5("Top 20 Cross-Sell Opportunities",
                         style={"fontWeight": "600", "color": "#2c3e50"}),
                dash_table.DataTable(
                    id="cross-sell-table",
                    columns=table_columns,
                    data=cross_sell_data,
                    page_size=10,
                    style_table={"overflowX": "auto"},
                    style_header={
                        "backgroundColor": "#2c3e50",
                        "color": "white",
                        "fontWeight": "600",
                        "textAlign": "center",
                    },
                    style_cell={
                        "textAlign": "center",
                        "padding": "10px",
                        "fontSize": "0.85rem",
                    },
                    style_data_conditional=[
                        {
                            "if": {"row_index": "odd"},
                            "backgroundColor": "#f8f9fa",
                        },
                    ],
                    style_as_list_view=True,
                ),
            ]), className="shadow-sm", style={"borderRadius": "8px"}),
            width=12,
        ),
    ], className="mb-4"),

    # Footer
    html.Hr(),
    html.P(
        "Built with Plotly Dash • Data sourced from FastAPI backend at localhost:8000",
        className="text-center text-muted mb-4",
        style={"fontSize": "0.8rem"},
    ),

], fluid=True, style={"backgroundColor": "#f5f6fa", "minHeight": "100vh"})


# ── Run the dashboard ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Dashboard starting on http://localhost:8050")
    print("Make sure the FastAPI backend is running on http://localhost:8000")
    app.run(debug=True, port=8050)
