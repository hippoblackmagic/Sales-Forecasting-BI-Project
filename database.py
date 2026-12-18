"""
database.py
-----------
Builds the relational SQLite database (regions, customers, products, sales)
from the cleaned transactions and exposes small helpers for running SQL.

Schema (3NF-style):

    regions(region_id PK, region_name)
    customers(customer_id PK, customer_name, region_id FK)
    products(product_id PK, product_name, category, list_price)
    sales(sale_id PK, order_id, order_date, customer_id FK, product_id FK,
          region_id FK, quantity, unit_price, revenue)
"""
from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent / "data" / "sales.db"

SCHEMA = """
DROP TABLE IF EXISTS sales;
DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS regions;

CREATE TABLE regions (
    region_id   INTEGER PRIMARY KEY,
    region_name TEXT NOT NULL UNIQUE
);
CREATE TABLE customers (
    customer_id   TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    region_id     INTEGER REFERENCES regions(region_id)
);
CREATE TABLE products (
    product_id   TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category     TEXT NOT NULL,
    list_price   REAL
);
CREATE TABLE sales (
    sale_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id    TEXT NOT NULL UNIQUE,
    order_date  TEXT NOT NULL,
    customer_id TEXT REFERENCES customers(customer_id),
    product_id  TEXT REFERENCES products(product_id),
    region_id   INTEGER REFERENCES regions(region_id),
    quantity    INTEGER NOT NULL,
    unit_price  REAL NOT NULL,
    revenue     REAL NOT NULL
);
CREATE INDEX idx_sales_date    ON sales(order_date);
CREATE INDEX idx_sales_product ON sales(product_id);
CREATE INDEX idx_sales_region  ON sales(region_id);
CREATE INDEX idx_sales_cust    ON sales(customer_id);
"""


@contextmanager
def get_connection(db_path: str | Path = DB_PATH):
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def build_database(df: pd.DataFrame, db_path: str | Path = DB_PATH) -> Path:
    """(Re)create the database from a cleaned transactions DataFrame."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    regions = (pd.DataFrame({"region_name": sorted(df["region"].unique())})
               .reset_index(drop=True))
    regions["region_id"] = regions.index + 1
    region_id = dict(zip(regions["region_name"], regions["region_id"]))

    cust_region = (df.groupby("customer_id")["region"]
                   .agg(lambda s: s.mode().iloc[0]).map(region_id))
    customers = (df.groupby("customer_id")["customer_name"]
                 .agg(lambda s: s.mode().iloc[0]).reset_index())
    customers["region_id"] = customers["customer_id"].map(cust_region)

    products = (df.groupby("product_id")
                .agg(product_name=("product_name", "first"),
                     category=("category", "first"),
                     list_price=("unit_price", "median"))
                .reset_index())
    products["list_price"] = products["list_price"].round(2)

    sales = df[["order_id", "order_date", "customer_id", "product_id", "region",
                "quantity", "unit_price", "revenue"]].copy()
    sales["region_id"] = sales["region"].map(region_id)
    sales["order_date"] = sales["order_date"].dt.strftime("%Y-%m-%d")
    sales = sales.drop(columns="region")[["order_id", "order_date", "customer_id",
                                          "product_id", "region_id", "quantity",
                                          "unit_price", "revenue"]]

    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)
        regions[["region_id", "region_name"]].to_sql("regions", conn, if_exists="append", index=False)
        customers[["customer_id", "customer_name", "region_id"]].to_sql("customers", conn, if_exists="append", index=False)
        products[["product_id", "product_name", "category", "list_price"]].to_sql("products", conn, if_exists="append", index=False)
        sales.to_sql("sales", conn, if_exists="append", index=False)
    logger.info("Database built at %s (%d sales rows)", db_path, len(sales))
    return db_path


def run_query(sql: str, params: tuple | dict = (), db_path: str | Path = DB_PATH) -> pd.DataFrame:
    """Run a SQL query and return a DataFrame.

    The connection is opened in read-only mode, so even a crafted statement
    (e.g. ``WITH ... DELETE``) cannot modify the database.
    """
    if not Path(db_path).exists():
        raise FileNotFoundError(f"Database not found at {db_path}. Run the pipeline first.")
    try:
        conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
        try:
            return pd.read_sql_query(sql, conn, params=params)
        finally:
            conn.close()
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        raise RuntimeError(f"SQL error: {exc}") from exc


def load_sales_from_db(db_path: str | Path = DB_PATH) -> pd.DataFrame:
    """Rebuild the flat, analysis-ready table from the relational tables
    (this is the 'load from SQL database' path)."""
    sql = """
    SELECT s.order_id, s.order_date, s.customer_id, c.customer_name,
           s.product_id, p.product_name, p.category, r.region_name AS region,
           s.quantity, s.unit_price, s.revenue
    FROM sales s
    INNER JOIN products  p ON p.product_id  = s.product_id
    INNER JOIN customers c ON c.customer_id = s.customer_id
    INNER JOIN regions   r ON r.region_id   = s.region_id
    """
    df = run_query(sql, db_path=db_path)
    df["order_date"] = pd.to_datetime(df["order_date"])
    return df
