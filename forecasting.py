"""
forecasting.py
--------------
Turns trained models into business forecasts:

    * forecast_segment()      one filtered view (product / category / region):
                              evaluates all models, picks the best, forecasts ahead
    * forecast_by_group()     product-wise demand, category-wise sales, regional sales
    * yearly_forecast()       calendar-year revenue = actuals + forecast months
    * growth_opportunities()  forecast-vs-last-12-months growth per group
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from data_processing import build_monthly_series
from model_training import (CANDIDATES, evaluate_models, fit_model,
                            recursive_forecast, feature_importance)

logger = logging.getLogger(__name__)

ALL = "All"


def filter_sales(df: pd.DataFrame, product: str = ALL, category: str = ALL,
                 region: str = ALL, date_range: tuple | None = None) -> pd.DataFrame:
    """Apply the dashboard filters to the transaction table."""
    out = df
    if product and product != ALL:
        out = out[out["product_name"] == product]
    if category and category != ALL:
        out = out[out["category"] == category]
    if region and region != ALL:
        out = out[out["region"] == region]
    if date_range:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        out = out[(out["order_date"] >= start) & (out["order_date"] <= end)]
    return out


def _monthly_for(df: pd.DataFrame, full_index_from: pd.DataFrame | None = None) -> pd.DataFrame:
    """Monthly series for a (possibly filtered) frame, padded to the full
    date range of the unfiltered data so sparse segments keep their zeros."""
    m = build_monthly_series(df)
    if full_index_from is not None and not full_index_from.empty:
        idx = pd.date_range(full_index_from["order_date"].min().to_period("M").to_timestamp(),
                            full_index_from["order_date"].max().to_period("M").to_timestamp(),
                            freq="MS")
        m = (m.set_index("month").reindex(idx).fillna(0.0)
             .rename_axis("month").reset_index())
    return m


def forecast_segment(df: pd.DataFrame, product: str = ALL, category: str = ALL,
                     region: str = ALL, horizon: int = 12, target: str = "revenue",
                     test_months: int = 6, model_name: str | None = None) -> dict:
    """Full evaluate -> select best -> forecast pipeline for one segment.

    ``model_name`` lets the user override the automatic choice.
    """
    seg = filter_sales(df, product, category, region)
    if seg.empty:
        raise ValueError("No sales match the selected filters.")
    monthly = _monthly_for(seg, df)
    if (monthly[target] > 0).sum() < 12:
        raise ValueError("This selection has fewer than 12 months with sales - "
                         "not enough history to forecast reliably.")

    ev = evaluate_models(monthly, target, test_months)
    chosen = model_name if model_name in CANDIDATES else ev["best_model"]
    final_model = fit_model(chosen, monthly, target)           # refit on all history
    fc = recursive_forecast(chosen, final_model, monthly, horizon, target)

    rmse = float(ev["results"].set_index("Model").loc[chosen, "RMSE"]) \
        if chosen in set(ev["results"]["Model"]) else 0.0
    fc["lower"] = np.clip(fc["forecast"] - 1.96 * rmse, 0, None)
    fc["upper"] = fc["forecast"] + 1.96 * rmse

    return {
        "monthly": monthly,
        "evaluation": ev,
        "model_name": chosen,
        "auto_selected": chosen == ev["best_model"],
        "forecast": fc,
        "importance": feature_importance(final_model, chosen),
        "target": target,
        "n_transactions": len(seg),
    }


def yearly_forecast(monthly: pd.DataFrame, forecast: pd.DataFrame,
                    target: str = "revenue") -> pd.DataFrame:
    """Combine actual history and forecast months into calendar-year totals."""
    a = monthly[["month", target]].rename(columns={target: "value"}).assign(kind="Actual")
    f = forecast[["month", "forecast"]].rename(columns={"forecast": "value"}).assign(kind="Forecast")
    both = pd.concat([a, f], ignore_index=True)
    both["year"] = both["month"].dt.year
    out = (both.pivot_table(index="year", columns="kind", values="value",
                            aggfunc="sum", fill_value=0.0)
           .reindex(columns=["Actual", "Forecast"], fill_value=0.0).reset_index())
    out["Total"] = out["Actual"] + out["Forecast"]
    months = both.groupby("year")["month"].nunique().values
    out["months_covered"] = months
    out["status"] = np.where(out["Forecast"] == 0, "Actual",
                             np.where(out["Actual"] == 0, "Forecast", "Actual + Forecast"))
    out["yoy_pct"] = out["Total"].pct_change() * 100
    return out


def forecast_by_group(df: pd.DataFrame, group_col: str, model_name: str,
                      horizon: int = 12, target: str = "units",
                      region: str = ALL, category: str = ALL) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast every member of a dimension (product_name / category / region)
    with the same model type. Returns (history_long, forecast_long)."""
    base = filter_sales(df, category=category, region=region)
    hist_rows, fc_rows, skipped = [], [], []
    for key, g in base.groupby(group_col):
        monthly = _monthly_for(g, df)
        if (monthly[target] > 0).sum() < 12:
            skipped.append(key)
            continue
        try:
            model = fit_model(model_name, monthly, target)
            fc = recursive_forecast(model_name, model, monthly, horizon, target)
        except Exception as exc:
            logger.warning("Forecast failed for %s=%s: %s", group_col, key, exc)
            skipped.append(key)
            continue
        hist_rows.append(monthly[["month", target]].rename(columns={target: "value"}).assign(group=key))
        fc_rows.append(fc.rename(columns={"forecast": "value"}).assign(group=key))
    if not fc_rows:
        raise ValueError("Not enough history to forecast any group for these filters.")
    hist, fc = pd.concat(hist_rows, ignore_index=True), pd.concat(fc_rows, ignore_index=True)
    hist.attrs["skipped"], fc.attrs["skipped"] = skipped, skipped
    return hist, fc


def growth_opportunities(history: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    """Compare each group's next-12-month forecast with its last 12 actual months."""
    h = history.sort_values("month")
    last12 = h.groupby("group").tail(12).groupby("group")["value"].sum()
    nxt = forecast.groupby("group").head(12).groupby("group")["value"].sum()
    out = pd.DataFrame({"last_12m_actual": last12, "next_12m_forecast": nxt}).dropna()
    out["expected_growth_pct"] = (out["next_12m_forecast"] / out["last_12m_actual"].replace(0, np.nan) - 1) * 100
    out["absolute_change"] = out["next_12m_forecast"] - out["last_12m_actual"]
    return out.sort_values("expected_growth_pct", ascending=False).reset_index()
