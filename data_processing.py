"""
data_processing.py
------------------
Everything related to getting data into a clean, model-ready shape:

* generate_sample_data()  - builds a realistic synthetic sales dataset
* load_raw_data()         - loads CSV (generating the sample if it is missing)
* clean_data()            - missing values, duplicates, format fixes, datetimes
* run_eda()               - lightweight exploratory data analysis summary
* build_monthly_series()  - aggregates transactions to a monthly series
* add_features()          - calendar, lag and rolling features (leak-free)
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_CSV = DATA_DIR / "sales_data.csv"

REQUIRED_COLUMNS = [
    "order_id", "order_date", "customer_id", "customer_name", "product_id",
    "product_name", "category", "region", "quantity", "unit_price",
]

# --------------------------------------------------------------------------- #
# Sample data generation
# --------------------------------------------------------------------------- #
_PRODUCTS = [
    # (name, category, base price, base monthly popularity, yearly trend)
    ("Laptop Pro 15", "Electronics", 1250, 1.0, 0.10),
    ("Smartphone X", "Electronics", 800, 1.6, 0.14),
    ("Wireless Earbuds", "Electronics", 120, 2.4, 0.08),
    ("4K Monitor", "Electronics", 380, 0.9, 0.03),
    ("Smart Watch", "Electronics", 260, 1.2, 0.18),
    ("Office Chair Ergo", "Furniture", 310, 1.0, 0.05),
    ("Standing Desk", "Furniture", 520, 0.7, 0.12),
    ("Bookshelf Oak", "Furniture", 170, 0.8, -0.06),
    ("Sofa 3-Seater", "Furniture", 890, 0.4, -0.10),
    ("Running Shoes", "Apparel", 95, 2.2, 0.06),
    ("Winter Jacket", "Apparel", 140, 1.0, 0.02),
    ("Denim Jeans", "Apparel", 60, 2.0, -0.08),
    ("Cotton T-Shirt", "Apparel", 25, 3.2, -0.12),
    ("Blender Max", "Home & Kitchen", 85, 1.3, 0.04),
    ("Air Fryer", "Home & Kitchen", 110, 1.8, 0.20),
    ("Coffee Machine", "Home & Kitchen", 190, 1.1, 0.07),
    ("Cookware Set", "Home & Kitchen", 150, 0.9, -0.04),
    ("Notebook Pack", "Stationery", 12, 3.5, -0.03),
    ("Gel Pen Box", "Stationery", 9, 3.0, -0.15),
    ("Desk Organizer", "Stationery", 22, 1.5, 0.01),
]

_REGIONS = {  # region: (size factor, growth per year)
    "North": (1.00, 0.06),
    "South": (1.25, 0.10),
    "East": (0.85, 0.02),
    "West": (1.10, 0.12),
    "Central": (0.60, -0.04),
}

# month -> seasonal multiplier (festive Q4 peak, mild summer bump)
_SEASONALITY = {1: 0.85, 2: 0.80, 3: 0.92, 4: 0.95, 5: 1.00, 6: 1.02,
                7: 1.00, 8: 1.03, 9: 1.05, 10: 1.18, 11: 1.35, 12: 1.45}


def generate_sample_data(
    start: str = "2021-01-01",
    end: str = "2024-12-31",
    seed: int = 42,
    inject_dirt: bool = True,
) -> pd.DataFrame:
    """Create a realistic multi-year transactional sales dataset.

    Demand per (product, region, month) = popularity x region size x
    seasonality x (1 + trend)^years x noise, then orders are sampled
    around that expectation. A small amount of "dirt" (duplicates, missing
    values, inconsistent text/date formats) is injected so the cleaning
    pipeline has something real to do.
    """
    rng = np.random.default_rng(seed)
    months = pd.period_range(start, end, freq="M")
    n_customers = 600
    first = ["Aarav", "Vivaan", "Aditya", "Diya", "Ananya", "Ishaan", "Meera",
             "Rohan", "Kavya", "Arjun", "Sara", "Zoya", "Neha", "Kabir",
             "Riya", "Dev", "Tara", "Veer", "Isha", "Yash"]
    last = ["Sharma", "Verma", "Khan", "Patel", "Singh", "Gupta", "Iyer",
            "Nair", "Reddy", "Mehta", "Joshi", "Das", "Bose", "Malik", "Rao"]
    customers = pd.DataFrame({
        "customer_id": [f"C{1000 + i}" for i in range(n_customers)],
        "customer_name": [f"{rng.choice(first)} {rng.choice(last)}" for _ in range(n_customers)],
        "home_region": rng.choice(list(_REGIONS), n_customers,
                                  p=[0.2, 0.26, 0.17, 0.25, 0.12]),
    })
    by_region = {r: g for r, g in customers.groupby("home_region")}

    rows = []
    order_no = 100000
    for period in months:
        years_elapsed = (period.year - months[0].year) + (period.month - 1) / 12
        season = _SEASONALITY[period.month]
        for pid, (pname, cat, price, pop, ptrend) in enumerate(_PRODUCTS, start=1):
            for region, (size, rtrend) in _REGIONS.items():
                growth = max(0.2, (1 + ptrend) ** years_elapsed * (1 + rtrend) ** years_elapsed)
                expected_orders = 9 * pop * size * season * growth
                n_orders = rng.poisson(expected_orders)
                if n_orders == 0:
                    continue
                pool = by_region[region]
                picked = pool.sample(n_orders, replace=True,
                                     random_state=int(rng.integers(0, 1_000_000)))
                days = rng.integers(1, period.days_in_month + 1, n_orders)
                inflation = 1 + 0.02 * years_elapsed
                for (cid, cname, _), day in zip(picked.itertuples(index=False), days):
                    order_no += 1
                    qty = int(rng.choice([1, 1, 1, 2, 2, 3, 4], p=[.3, .2, .15, .15, .1, .06, .04]))
                    unit_price = round(price * inflation * rng.normal(1.0, 0.04), 2)
                    rows.append((f"ORD{order_no}", pd.Timestamp(period.year, period.month, int(day)),
                                 cid, cname, f"P{pid:03d}", pname, cat, region, qty, unit_price))

    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    if inject_dirt:
        df["order_date"] = df["order_date"].dt.strftime("%Y-%m-%d")
        n = len(df)
        # Mixed date formats
        alt = rng.choice(n, int(n * 0.03), replace=False)
        df.loc[alt, "order_date"] = pd.to_datetime(df.loc[alt, "order_date"]).dt.strftime("%d/%m/%Y")
        # Messy text casing / whitespace
        messy = rng.choice(n, int(n * 0.02), replace=False)
        df.loc[messy, "region"] = df.loc[messy, "region"].str.upper() + " "
        messy = rng.choice(n, int(n * 0.02), replace=False)
        df.loc[messy, "category"] = df.loc[messy, "category"].str.lower()
        # Missing values
        df.loc[rng.choice(n, int(n * 0.01), replace=False), "quantity"] = np.nan
        df.loc[rng.choice(n, int(n * 0.01), replace=False), "unit_price"] = np.nan
        df.loc[rng.choice(n, int(n * 0.005), replace=False), "region"] = np.nan
        df.loc[rng.choice(n, int(n * 0.005), replace=False), "customer_name"] = np.nan
        # Duplicate rows
        dup = df.sample(int(n * 0.01), random_state=seed)
        df = pd.concat([df, dup], ignore_index=True)
    return df


def ensure_sample_csv(path: Path = RAW_CSV, force: bool = False) -> Path:
    """Write the sample dataset to disk if no dataset exists yet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if force or not path.exists():
        logger.info("Generating sample dataset at %s", path)
        generate_sample_data().to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- #
# Loading and cleaning
# --------------------------------------------------------------------------- #
def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw CSV. Generates the sample dataset if it does not exist."""
    path = Path(path) if path else RAW_CSV
    if not path.exists():
        ensure_sample_csv(path)
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - defensive
        raise RuntimeError(f"Could not read {path}: {exc}") from exc
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse a column that mixes ISO (YYYY-MM-DD) and day-first (DD/MM/YYYY)."""
    s = series.astype(str).str.strip()
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return iso.fillna(dmy)


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw transactions. Returns (clean_df, report)."""
    report: dict = {"rows_raw": int(len(df))}
    df = df.copy()

    # 1. Standardise text columns
    for col in ["customer_name", "product_name", "category", "region"]:
        df[col] = df[col].astype("string").str.strip()
    df["region"] = df["region"].str.title()
    df["category"] = df["category"].str.title()
    df["order_id"] = df["order_id"].astype("string").str.strip()

    # 2. Dates
    df["order_date"] = _parse_dates(df["order_date"])
    report["bad_dates_dropped"] = int(df["order_date"].isna().sum())
    df = df.dropna(subset=["order_date"])

    # 3. Duplicates (exact duplicates and repeated order ids)
    before = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="order_id", keep="first")
    report["duplicates_removed"] = int(before - len(df))

    # 4. Numeric columns
    for col in ["quantity", "unit_price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5. Missing values
    report["missing_before"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    # Product catalogue lookup: fill price/name/category from the product id
    price_by_prod_month = df.groupby(["product_id", df["order_date"].dt.to_period("M")])["unit_price"].transform("median")
    df["unit_price"] = df["unit_price"].fillna(price_by_prod_month)
    df["unit_price"] = df["unit_price"].fillna(df.groupby("product_id")["unit_price"].transform("median"))
    df["quantity"] = df["quantity"].fillna(df.groupby("product_id")["quantity"].transform("median")).round()
    df["quantity"] = df["quantity"].fillna(1)
    cat_map = df.dropna(subset=["category"]).groupby("product_id")["category"].agg(lambda s: s.mode().iloc[0])
    df["category"] = df["category"].fillna(df["product_id"].map(cat_map))
    # region: use the customer's most common region
    reg_map = df.dropna(subset=["region"]).groupby("customer_id")["region"].agg(lambda s: s.mode().iloc[0])
    df["region"] = df["region"].fillna(df["customer_id"].map(reg_map)).fillna("Unknown")
    df["customer_name"] = df["customer_name"].fillna("Unknown")
    df = df.dropna(subset=["unit_price"])

    # 6. Invalid values
    bad = (df["quantity"] <= 0) | (df["unit_price"] <= 0)
    report["invalid_rows_dropped"] = int(bad.sum())
    df = df[~bad]

    # 7. Derived columns
    df["quantity"] = df["quantity"].astype(int)
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)
    df = df.sort_values("order_date").reset_index(drop=True)
    for col in ["customer_name", "product_name", "category", "region", "order_id"]:
        df[col] = df[col].astype(str)

    report["rows_clean"] = int(len(df))
    report["date_min"] = str(df["order_date"].min().date())
    report["date_max"] = str(df["order_date"].max().date())
    return df, report


def run_eda(df: pd.DataFrame) -> dict:
    """Small EDA summary used by the dashboard and README."""
    monthly = df.groupby(df["order_date"].dt.to_period("M"))["revenue"].sum()
    return {
        "shape": df.shape,
        "date_range": (df["order_date"].min(), df["order_date"].max()),
        "n_products": df["product_id"].nunique(),
        "n_customers": df["customer_id"].nunique(),
        "n_regions": df["region"].nunique(),
        "revenue_describe": df["revenue"].describe().round(2).to_dict(),
        "monthly_revenue_cv": float(monthly.std() / monthly.mean()),
        "category_share": (df.groupby("category")["revenue"].sum() / df["revenue"].sum()).round(4).to_dict(),
        "region_share": (df.groupby("region")["revenue"].sum() / df["revenue"].sum()).round(4).to_dict(),
        "numeric_correlation": df[["quantity", "unit_price", "revenue"]].corr().round(3).to_dict(),
    }


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def build_monthly_series(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Aggregate transactions to month level (optionally per group).

    Every month between first and last date appears for every group
    (zero-filled) so lag features line up properly.
    """
    by = by or []
    d = df.copy()
    d["month"] = d["order_date"].dt.to_period("M").dt.to_timestamp()
    g = d.groupby(by + ["month"]).agg(
        revenue=("revenue", "sum"),
        units=("quantity", "sum"),
        orders=("order_id", "nunique"),
    ).reset_index()
    all_months = pd.date_range(d["month"].min(), d["month"].max(), freq="MS")
    if by:
        keys = g[by].drop_duplicates()
        idx = keys.merge(pd.DataFrame({"month": all_months}), how="cross")
        g = idx.merge(g, on=by + ["month"], how="left")
    else:
        g = pd.DataFrame({"month": all_months}).merge(g, on="month", how="left")
    g[["revenue", "units", "orders"]] = g[["revenue", "units", "orders"]].fillna(0)
    return g.sort_values(by + ["month"]).reset_index(drop=True)


LAGS = (1, 2, 3, 6, 12)
FEATURE_COLUMNS = (
    ["month_num", "year", "quarter", "time_idx", "month_sin", "month_cos"]
    + [f"lag_{k}" for k in LAGS]
    + ["roll_mean_3", "roll_mean_6", "roll_std_3"]
)


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["month_num"] = f["month"].dt.month
    f["year"] = f["month"].dt.year
    f["quarter"] = f["month"].dt.quarter
    f["time_idx"] = (f["year"] - 2000) * 12 + f["month_num"]
    f["month_sin"] = np.sin(2 * np.pi * f["month_num"] / 12)
    f["month_cos"] = np.cos(2 * np.pi * f["month_num"] / 12)
    return f


def add_features(monthly: pd.DataFrame, target: str = "revenue") -> pd.DataFrame:
    """Add calendar + lag/rolling features for a single monthly series.

    All lag and rolling features use ``shift(1)`` first, so a row only sees
    information from *previous* months. That is what prevents leakage.
    """
    f = add_calendar_features(monthly.sort_values("month").reset_index(drop=True))
    for k in LAGS:
        f[f"lag_{k}"] = f[target].shift(k)
    shifted = f[target].shift(1)
    f["roll_mean_3"] = shifted.rolling(3).mean()
    f["roll_mean_6"] = shifted.rolling(6).mean()
    f["roll_std_3"] = shifted.rolling(3).std()
    return f
