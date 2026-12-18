# Intelligent Sales Forecasting & Business Intelligence System

An end-to-end analytics product: raw sales data → cleaning → relational SQL database → ML forecasting → interactive Streamlit dashboard.

**Stack:** Python · Pandas · NumPy · Scikit-learn · Statsmodels · SQLite + SQL · Plotly · Streamlit

---

## 1. Quick start

```bash
# 1. (optional but recommended) create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. build the database and train the models (about 10 seconds)
python run_pipeline.py

# 4. launch the dashboard
streamlit run app.py
```

Open http://localhost:8501. Step 3 is optional — if the database or models are missing, the dashboard builds them automatically on first launch.

**Use your own data:** put a CSV with these columns anywhere and run
`python run_pipeline.py --csv path/to/your_sales.csv`

`order_id, order_date, customer_id, customer_name, product_id, product_name, category, region, quantity, unit_price`

Regenerate the sample dataset with `python run_pipeline.py --regen`.

---

## 2. Project structure

```
sales_bi/
├── app.py                # Streamlit dashboard (5 pages)
├── data_processing.py    # sample data, cleaning, EDA, feature engineering
├── database.py           # SQLite schema + loaders
├── sql_queries.py        # 9 analytical SQL queries
├── model_training.py     # models, chronological evaluation, persistence
├── forecasting.py        # segment / group forecasts, yearly totals, growth
├── visualization.py      # Plotly chart builders
├── run_pipeline.py       # one-command ETL + training
├── requirements.txt
├── .streamlit/config.toml
├── data/                 # sales_data.csv, sales.db, cleaning_report.json
└── models/               # saved .joblib models, metrics CSVs, summary.json
```

---

## 3. How each module works

### `data_processing.py`
- **`generate_sample_data()`** creates ~80k realistic orders (2021–2024): 20 products in 5 categories, 5 regions, 600 customers, yearly trends per product and region, strong Q4 seasonality, price inflation and noise. It deliberately injects dirt: duplicate rows, mixed date formats (`2024-03-05` and `05/03/2024`), inconsistent casing and whitespace, and missing values.
- **`clean_data()`** parses mixed date formats, trims and normalises text, removes duplicate rows and repeated order IDs, fills missing prices (product/month median), quantities (product median), categories (via product ID) and regions (via the customer's usual region), drops invalid rows, and computes `revenue`. It returns a cleaning report.
- **`run_eda()`** summarises shape, date range, shares and correlations.
- **`build_monthly_series()`** aggregates to monthly revenue/units/orders and zero-fills empty months.
- **`add_features()`** adds month, year, quarter, cyclical month encoding, lags (1, 2, 3, 6, 12 months) and rolling mean/std. Every lag and rolling feature is built from `shift()`, so a row only sees the past.

### `database.py`
Creates four tables — `regions`, `customers`, `products`, `sales` — with primary keys, foreign keys and indexes. `load_sales_from_db()` rebuilds the flat analysis table with INNER JOINs, so the dashboard and the models run on data read **from SQL**. `run_query()` opens the database read-only.

### `sql_queries.py`
Nine queries covering INNER/LEFT JOIN, GROUP BY/ORDER BY, SUM/AVG/COUNT/MIN/MAX, `RANK()`, `ROW_NUMBER()`, `LAG()`, CTEs, scalar and nested subqueries, `HAVING` and conditional aggregation. They answer: top-selling products, highest-revenue categories, monthly and yearly revenue with growth, regional comparison, customer purchasing patterns, declining products, best product per region and above-average customers. Custom queries are limited to `SELECT`/`WITH` on a read-only connection.

### `model_training.py`
| Model | Role |
|---|---|
| Linear Regression (scaled) | ML |
| Decision Tree Regressor | ML |
| Random Forest Regressor | ML |
| Holt-Winters exponential smoothing | time-series model |
| Seasonal Naive | baseline for reference, never selected |

- **Chronological split:** the last 6 months are the test set; everything earlier is training.
- **No leakage:** test predictions are produced *recursively* from the training history alone — each predicted month feeds the next step's lag features, exactly as when forecasting the real future. The models never see a test-period actual.
- **Metrics:** MAE, MSE, RMSE, MAPE. The model with the lowest RMSE among the four candidates is selected automatically, then refit on the full history for future forecasts.
- **Persistence:** fitted models are saved to `models/*.joblib` together with metrics and a data fingerprint; they are retrained automatically when the data changes.

### `forecasting.py`
- `forecast_segment()` — filter by product / category / region, evaluate all models on that segment, pick the best (or honour a manual override), forecast N months with an approximate 95% range derived from hold-out RMSE.
- `yearly_forecast()` — calendar-year totals combining actual and forecast months.
- `forecast_by_group()` — product-wise demand, category-wise sales and regional performance.
- `growth_opportunities()` — next-12-month forecast versus last 12 actual months, per group.

### `visualization.py`
Plotly figure builders with a single consistent palette (blue = actual, amber = forecast, green/red = growth/decline). Every chart takes a DataFrame computed from the data.

### `app.py`
| Page | Contents |
|---|---|
| Overview | KPI cards (revenue, units, AOV, best product, growth %), monthly trend, yearly bars, category and region charts |
| Sales Analysis | Trends and seasonality heatmap, category mix, regional performance, product comparison |
| Forecasting | Product / category / region / horizon / metric / model selectors; actual vs predicted; future forecast with range; yearly totals; model comparison and feature importance; product demand; category and region forecasts; CSV download |
| Business Insights | Auto-generated insights, top 10 and bottom 10 products, growth and decline, regional opportunities, customer segments |
| SQL Explorer | Run the 9 queries (SQL shown beside results) or write your own |

---

## 4. Design decisions worth mentioning in an interview

- **Why recursive evaluation?** One-step-ahead scoring with true lags flatters ML models. Recursive hold-out scoring matches how forecasts are actually used.
- **Why does Linear Regression win on the sample data?** The series has a clear trend. Trees cannot extrapolate beyond the target range they were trained on, so they under-predict growth. Holt-Winters is a close second. On other data the winner can differ — the selection is automatic.
- **Seasonal Naive baseline:** a forecast is only useful if it beats "same month last year". It is shown so you can check that.
- **Small segments:** a single product in a single region is noisy; the app requires at least 12 months with sales and reports when it cannot forecast.
- **Limitations:** forecasts assume the historical trend and seasonality continue; they do not model promotions, price changes or external shocks. The ± range is an approximation, not a formal prediction interval.

---

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the virtual environment and re-run `pip install -r requirements.txt` |
| Dashboard shows stale data after replacing the CSV | Run `python run_pipeline.py --csv your.csv`, or press **Retrain models / rebuild** in the sidebar |
| Port in use | `streamlit run app.py --server.port 8502` |
| Warning "fewer than 12 months with sales" | The selected product/region combination is too sparse; broaden the filters |
