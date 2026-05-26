# Travel Fare Intelligence Monitor

> Anomaly detection and drift monitoring for flight fare data — built with DuckDB, scikit-learn, and Streamlit.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/KKThella/travel-price-intelligence/actions/workflows/ci.yml/badge.svg?branch=main)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-red)

---

## Architecture

```mermaid
flowchart LR
    A[Synthetic Data Generator\ndata/synthetic.py] -->|flight_prices.csv| B[(DuckDB\nflights.db)]
    B -->|SQL queries| C[Intelligence Engine]
    C --> D[Z-Score Detector]
    C --> E[Isolation Forest]
    C --> F[KS-Test Drift Monitor]
    D --> G[Streamlit Dashboard\napp.py]
    E --> G
    F --> G
    G --> H[Price Trend Tab]
    G --> I[Drift Monitor Tab]
    G --> J[Model Eval Tab]
    G --> K[SQL Log Tab]
```

---

## Problem Statement

Airlines and travel platforms operate in one of the most volatile pricing environments in commerce. Fare changes are driven by fuel cost fluctuations, demand surges, competitor moves, booking lead time, and seasonality — often simultaneously. At scale, no revenue management team can manually monitor thousands of route-carrier combinations for abnormal fare movements.

This project implements a lightweight pricing intelligence system that automatically flags abnormal fare movements (anomalies) and detects when price distributions structurally shift (drift) — both critical signals for revenue management teams and consumer fare-alert products like Hopper. The system ingests rolling flight price data, applies two complementary anomaly detection methods, and surfaces a KS-test drift signal when a route's pricing regime has fundamentally changed.

The distinction between anomaly and drift matters in practice. A one-day price spike is an anomaly — it could be a flash sale, a data quality error, or a temporary competitor move. A drift event is structurally different: it means the route's baseline price distribution has shifted, which might reflect a new competitor entering the market, a permanent fuel surcharge, or a route restructuring. Catching both signals at different time scales is what separates a real fare intelligence system from a simple price alert.

---

## How Anomaly Detection Maps to Pricing Intelligence

| Signal | Method | Real-World Use Case |
|--------|--------|---------------------|
| Sudden price spike or drop | Z-Score (rolling 30d baseline) | Flash sale detection, data quality errors, competitor price dumps |
| Multivariate price outlier | Isolation Forest | Unusual carrier+route+season combos that escape univariate detection |
| Distribution regime shift | KS-test (7d vs 30d window) | Market repricing events, fuel surcharges, new route competition |

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/KKThella/travel-price-intelligence.git
cd travel-price-intelligence

# 2. Install dependencies (requires uv)
uv sync --extra dev

# 3. Generate synthetic data & launch dashboard
uv run streamlit run app.py
```

> Data is generated automatically on first launch if `data/flight_prices.csv` doesn't exist.

---

## Running Tests & Lint

```bash
uv run pytest tests/ -v     # 19 tests
uv run ruff check .          # lint
```

---

## Data Layer

Raw flight price data is ingested into DuckDB at startup via `data/loader.py`:

- **`raw_flights` table** — source of truth, loaded directly from `flight_prices.csv`
- **`price_time_series` view** — adds computed columns on top of `raw_flights`: `route` (origin+destination pair), `day_of_week`, `month`, and `year` — used by all downstream detection logic
- **Named SQL constants** — every query is defined as a named constant in `intelligence/sql_queries.py` and logged at execution time, making the full query history visible in the SQL Log tab of the dashboard

---

## Dashboard Tabs

| Tab | What you see |
|-----|-------------|
| Price Trends | Line chart per route with Z-score (red) and IF (orange) anomaly overlays |
| Drift Monitor | Distribution histogram: 7d current vs 30d baseline, KS stat + p-value |
| Model Evaluation | Precision/Recall/F1 metrics, confusion matrix, threshold curve |
| SQL Log | Last 10 DuckDB queries executed this session |

---

## Live Demo

```
Streamlit Community Cloud — link TBD
```

---

## License

MIT
