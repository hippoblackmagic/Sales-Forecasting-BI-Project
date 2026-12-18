"""
sql_queries.py
--------------
A library of analytical SQL queries (SQLite dialect) that demonstrate:
INNER / LEFT JOIN, GROUP BY / ORDER BY, SUM/AVG/COUNT/MIN/MAX,
window functions (RANK, ROW_NUMBER, LAG), subqueries, CTEs and filtering.

Each entry in QUERIES has a title, description, the SQL, and the SQL
features it shows - the dashboard renders these in the "SQL Explorer" page.
"""
from __future__ import annotations

import pandas as pd

from database import run_query

QUERIES: dict[str, dict] = {
    "top_products": {
        "title": "Top-selling products",
        "features": "INNER JOIN, GROUP BY, ORDER BY, SUM, COUNT, RANK()",
        "description": "Products ranked by revenue with units sold and order counts.",
        "sql": """
SELECT RANK() OVER (ORDER BY SUM(s.revenue) DESC) AS rank,
       p.product_name,
       p.category,
       SUM(s.quantity)            AS units_sold,
       COUNT(DISTINCT s.order_id) AS orders,
       ROUND(SUM(s.revenue), 2)   AS revenue
FROM sales s
INNER JOIN products p ON p.product_id = s.product_id
GROUP BY p.product_id
ORDER BY revenue DESC
LIMIT 10;
""",
    },
    "category_revenue": {
        "title": "Highest-revenue categories",
        "features": "INNER JOIN, GROUP BY, SUM, AVG, MIN, MAX, subquery",
        "description": "Revenue by category with share of total (scalar subquery) and order-value stats.",
        "sql": """
SELECT p.category,
       ROUND(SUM(s.revenue), 2)                                        AS revenue,
       ROUND(100.0 * SUM(s.revenue) / (SELECT SUM(revenue) FROM sales), 2) AS pct_of_total,
       ROUND(AVG(s.revenue), 2)                                        AS avg_order_value,
       ROUND(MIN(s.revenue), 2)                                        AS min_order,
       ROUND(MAX(s.revenue), 2)                                        AS max_order
FROM sales s
INNER JOIN products p ON p.product_id = s.product_id
GROUP BY p.category
ORDER BY revenue DESC;
""",
    },
    "monthly_revenue": {
        "title": "Monthly revenue with month-over-month growth",
        "features": "GROUP BY, strftime, LAG() window function",
        "description": "Monthly revenue plus MoM % change computed with LAG().",
        "sql": """
WITH monthly AS (
    SELECT strftime('%Y-%m', order_date) AS month,
           SUM(revenue)                  AS revenue
    FROM sales
    GROUP BY month
)
SELECT month,
       ROUND(revenue, 2) AS revenue,
       ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY month))
             / LAG(revenue) OVER (ORDER BY month), 2) AS mom_growth_pct
FROM monthly
ORDER BY month;
""",
    },
    "yearly_revenue": {
        "title": "Yearly revenue with year-over-year growth",
        "features": "GROUP BY, SUM, COUNT, LAG()",
        "description": "Annual revenue, orders and YoY growth.",
        "sql": """
WITH yearly AS (
    SELECT strftime('%Y', order_date) AS year,
           SUM(revenue)               AS revenue,
           COUNT(*)                   AS orders,
           SUM(quantity)              AS units
    FROM sales
    GROUP BY year
)
SELECT year,
       ROUND(revenue, 2) AS revenue,
       orders,
       units,
       ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY year))
             / LAG(revenue) OVER (ORDER BY year), 2) AS yoy_growth_pct
FROM yearly
ORDER BY year;
""",
    },
    "regional_comparison": {
        "title": "Regional sales comparison",
        "features": "INNER JOIN, GROUP BY, SUM, AVG, COUNT DISTINCT, RANK()",
        "description": "Region ranking by revenue, customers served and revenue per customer.",
        "sql": """
SELECT RANK() OVER (ORDER BY SUM(s.revenue) DESC) AS rank,
       r.region_name,
       ROUND(SUM(s.revenue), 2)                    AS revenue,
       COUNT(DISTINCT s.customer_id)               AS customers,
       ROUND(SUM(s.revenue) / COUNT(DISTINCT s.customer_id), 2) AS revenue_per_customer,
       ROUND(AVG(s.revenue), 2)                    AS avg_order_value
FROM sales s
INNER JOIN regions r ON r.region_id = s.region_id
GROUP BY r.region_id
ORDER BY revenue DESC;
""",
    },
    "customer_patterns": {
        "title": "Customer purchasing patterns (top customers)",
        "features": "LEFT JOIN, GROUP BY, ROW_NUMBER(), MIN, MAX, AVG",
        "description": "Top customers with first/last purchase, frequency and average spend. "
                       "LEFT JOIN keeps customers with no purchases.",
        "sql": """
SELECT ROW_NUMBER() OVER (ORDER BY COALESCE(SUM(s.revenue), 0) DESC) AS rank,
       c.customer_name,
       c.customer_id,
       COUNT(s.sale_id)                    AS orders,
       ROUND(COALESCE(SUM(s.revenue), 0), 2) AS total_spent,
       ROUND(AVG(s.revenue), 2)            AS avg_order,
       MIN(s.order_date)                   AS first_purchase,
       MAX(s.order_date)                   AS last_purchase
FROM customers c
LEFT JOIN sales s ON s.customer_id = c.customer_id
GROUP BY c.customer_id
ORDER BY total_spent DESC
LIMIT 15;
""",
    },
    "declining_products": {
        "title": "Products with declining sales",
        "features": "CTE, INNER JOIN, GROUP BY, conditional aggregation, HAVING, filtering",
        "description": "Compares each product's most recent 12 months with the 12 months before; "
                       "returns those with a revenue drop.",
        "sql": """
WITH bounds AS (
    SELECT date(MAX(order_date), 'start of month', '-11 months') AS recent_start,
           date(MAX(order_date), 'start of month', '-23 months') AS prior_start
    FROM sales
),
per_product AS (
    SELECT p.product_name,
           p.category,
           SUM(CASE WHEN s.order_date >= b.recent_start THEN s.revenue ELSE 0 END) AS recent_12m,
           SUM(CASE WHEN s.order_date >= b.prior_start
                     AND s.order_date <  b.recent_start THEN s.revenue ELSE 0 END) AS prior_12m
    FROM sales s
    INNER JOIN products p ON p.product_id = s.product_id
    CROSS JOIN bounds b
    GROUP BY p.product_id
)
SELECT product_name,
       category,
       ROUND(prior_12m, 2)  AS prior_12m_revenue,
       ROUND(recent_12m, 2) AS recent_12m_revenue,
       ROUND(100.0 * (recent_12m - prior_12m) / prior_12m, 2) AS change_pct
FROM per_product
WHERE prior_12m > 0 AND recent_12m < prior_12m
ORDER BY change_pct ASC;
""",
    },
    "top_product_per_region": {
        "title": "Best product in each region",
        "features": "CTE, INNER JOIN, GROUP BY, ROW_NUMBER() PARTITION BY",
        "description": "Uses ROW_NUMBER() partitioned by region to pick the #1 product everywhere.",
        "sql": """
WITH ranked AS (
    SELECT r.region_name,
           p.product_name,
           SUM(s.revenue) AS revenue,
           ROW_NUMBER() OVER (PARTITION BY r.region_name ORDER BY SUM(s.revenue) DESC) AS rn
    FROM sales s
    INNER JOIN products p ON p.product_id = s.product_id
    INNER JOIN regions  r ON r.region_id  = s.region_id
    GROUP BY r.region_name, p.product_name
)
SELECT region_name, product_name, ROUND(revenue, 2) AS revenue
FROM ranked
WHERE rn = 1
ORDER BY revenue DESC;
""",
    },
    "above_average_customers": {
        "title": "Customers spending above average",
        "features": "Subquery in HAVING, GROUP BY, COUNT, SUM",
        "description": "Customers whose total spend exceeds the average customer total (nested subquery).",
        "sql": """
SELECT c.customer_name,
       c.customer_id,
       COUNT(*)                 AS orders,
       ROUND(SUM(s.revenue), 2) AS total_spent
FROM sales s
INNER JOIN customers c ON c.customer_id = s.customer_id
GROUP BY c.customer_id
HAVING SUM(s.revenue) > (
    SELECT AVG(total) FROM (
        SELECT SUM(revenue) AS total FROM sales GROUP BY customer_id
    )
)
ORDER BY total_spent DESC
LIMIT 15;
""",
    },
}


def run_named_query(key: str, db_path=None) -> pd.DataFrame:
    """Execute one of the library queries by key."""
    if key not in QUERIES:
        raise KeyError(f"Unknown query '{key}'. Options: {list(QUERIES)}")
    kwargs = {"db_path": db_path} if db_path else {}
    return run_query(QUERIES[key]["sql"], **kwargs)


def run_custom_query(sql: str, db_path=None) -> pd.DataFrame:
    """Run a user-supplied query. Only single SELECT/WITH statements are allowed."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("Query is empty.")
    if ";" in cleaned:
        raise ValueError("Only a single statement is allowed.")
    if cleaned.split(None, 1)[0].upper() not in {"SELECT", "WITH"}:
        raise ValueError("Only SELECT / WITH queries are allowed.")
    kwargs = {"db_path": db_path} if db_path else {}
    return run_query(cleaned, **kwargs)
