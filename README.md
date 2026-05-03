# Customer Cross-Sell & Engagement Analytics Platform

> **B2B Commercial Banking Analytics** — End-to-end data pipeline simulating cross-sell opportunity scoring, ML-powered engagement prediction, and AI-generated executive narratives for SME and Mid-Market customer segments. Inspired by American Express GCS AIM team workflows.

---

## 🏗️ Architecture

```
┌──────────────────┐
│  generate_data.py│──▶ customers.csv
│  (50K synthetic  │──▶ SQLite DB (customers.db)
│   SME records)   │         │
└──────────────────┘         │
                             ▼
              ┌──────────────────────────┐
              │     SQL Analytics Layer  │
              │  ┌────────────────────┐  │
              │  │ Cross-sell queries │  │
              │  │ Segment summaries  │  │
              │  │ Product penetration│  │
              │  │ High-value at-risk │  │
              │  └────────────────────┘  │
              └──────────┬───────────────┘
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
   ┌────────────┐ ┌────────────┐ ┌──────────────┐
   │ ML Model   │ │ Cross-Sell │ │ Groq AI      │
   │ (Random    │ │ Engine     │ │ (LLaMA3-8b)  │
   │  Forest)   │ │ (Scoring + │ │ Narrative    │
   │ Engagement │ │  Rules)    │ │ Generator    │
   └─────┬──────┘ └─────┬──────┘ └──────┬───────┘
         │               │               │
         └───────────────┼───────────────┘
                         ▼
              ┌──────────────────────┐
              │    FastAPI Backend   │
              │    (7 REST APIs)     │
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │  Plotly Dash         │
              │  Interactive         │
              │  Dashboard (5 panels)│
              └──────────────────────┘
```

---

## 🚀 Quickstart

### Prerequisites
- Python 3.10+
- (Optional) Free Groq API key from [console.groq.com](https://console.groq.com)

### Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic data (50K customers → CSV + SQLite)
python data/generate_data.py

# 3. Train the engagement ML model
python models/engagement_model.py

# 4. Start the FastAPI backend (port 8000)
uvicorn api.main:app --reload

# 5. In a new terminal — start the dashboard (port 8050)
python dashboard/app.py
```

**Access:**
- 📊 Dashboard: [http://localhost:8050](http://localhost:8050)
- 📡 API Docs (Swagger): [http://localhost:8000/docs](http://localhost:8000/docs)

### Run Tests
```bash
pytest tests/test_pipeline.py -v
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness probe — confirms API is running |
| `GET` | `/segments` | Aggregated KPIs by customer segment (SME / MM) |
| `GET` | `/cross-sell/candidates?limit=100` | Scored & ranked cross-sell opportunities |
| `GET` | `/product-penetration` | Adoption rate for each product in the catalogue |
| `GET` | `/high-value-at-risk` | Top 200 high-spend customers with elevated churn risk |
| `POST` | `/predict/engagement` | ML engagement probability for a single customer |
| `POST` | `/narrative` | AI-generated executive insight narrative |

---

## 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| **Python 3.10+** | Core language |
| **SQLite** | Lightweight data warehouse simulation |
| **Pandas / NumPy** | Data manipulation and feature engineering |
| **Scikit-learn** | RandomForest engagement classification model |
| **FastAPI** | High-performance async REST API framework |
| **Plotly / Dash** | Interactive data visualisation dashboard |
| **Groq (LLaMA3-8b)** | Ultra-fast LLM inference for narrative generation |
| **Pydantic v2** | Request/response validation with field-level constraints |
| **Pytest** | Unit and integration test framework |

---

## 🤖 Groq AI Integration

Narrative generation uses **Meta's LLaMA3-8b** model served via **Groq's ultra-fast inference API**. The system generates 3-paragraph executive insight summaries covering cross-sell opportunities, engagement health, and recommended actions.

A **mock fallback** is included so the project runs fully without an API key. Set your key in `.env`:

```env
GROQ_API_KEY=gsk_your-key-here
```

Get a free key at [console.groq.com](https://console.groq.com).

---

## 📁 Project Structure

```
cross_sell_analytics/
│
├── data/
│   └── generate_data.py          # Synthetic SME customer data generator
│
├── db/
│   └── database.py               # SQLite setup + SQL segmentation queries
│
├── models/
│   └── engagement_model.py       # ML engagement scoring (RandomForest)
│
├── analytics/
│   └── cross_sell_engine.py      # Cross-sell opportunity identifier
│
├── genai/
│   └── narrative_generator.py    # Groq AI insight narrative generator
│
├── api/
│   └── main.py                   # FastAPI app with all endpoints
│
├── dashboard/
│   └── app.py                    # Plotly Dash interactive dashboard
│
├── schemas/
│   └── models.py                 # Pydantic validation schemas
│
├── tests/
│   └── test_pipeline.py          # Pytest unit tests
│
├── .env                          # GROQ_API_KEY (gitignored)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📊 Dashboard Panels

1. **KPI Cards** — Total customers, cross-sell candidates, avg engagement, top segment
2. **Product Penetration** — Horizontal bar chart showing adoption rates
3. **Spend vs Churn Risk** — Scatter plot with high-risk threshold line
4. **Segment Comparison** — Bar chart comparing avg monthly spend
5. **Top Opportunities Table** — Paginated cross-sell recommendations

---

## 📝 License

This is a portfolio/demonstration project. Built for educational and showcase purposes.
