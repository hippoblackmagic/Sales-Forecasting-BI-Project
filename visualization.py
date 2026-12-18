"""
visualization.py
----------------
All Plotly figure builders used by the dashboard. Every function takes a
DataFrame (already computed from the data) and returns a ``go.Figure`` -
no numbers are hard-coded anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Palette: one hue per role so colours keep their meaning across pages
BLUE = "#2563EB"      # actuals / primary
AMBER = "#F59E0B"     # forecasts / predictions
GREEN = "#16A34A"     # growth / positive
RED = "#DC2626"       # decline / negative
SLATE = "#64748B"     # secondary text, baselines
CATEGORICAL = ["#2563EB", "#F59E0B", "#10B981", "#8B5CF6", "#EF4444",
               "#06B6D4", "#EC4899", "#84CC16", "#F97316", "#6366F1"]
MODEL_COLORS = {"Linear Regression": "#2563EB", "Decision Tree": "#8B5CF6",
                "Random Forest": "#10B981", "Holt-Winters": "#F59E0B",
                "Seasonal Naive": "#94A3B8"}


def _style(fig: go.Figure, title: str | None = None, height: int = 380,
           legend: bool = True, ytitle: str | None = None, xtitle: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.0, font=dict(size=16, color="#0F172A")) if title else None,
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1) if legend else None,
        showlegend=legend,
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False, title=xtitle)
    fig.update_yaxes(gridcolor="#E2E8F0", zeroline=False, title=ytitle)
    return fig


def _pad_x(fig: go.Figure, values, pad: float = 1.2) -> None:
    """Leave room on the right for outside bar labels."""
    vals = [float(v) for v in values if pd.notna(v)]
    if vals and max(vals) > 0:
        fig.update_xaxes(range=[0, max(vals) * pad])


def money(v: float) -> str:
    """Compact currency string: 1.2K / 3.4M / 5.6B."""
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{v / 1e6:,.2f}M"
    if a >= 1e3:
        return f"{v / 1e3:,.1f}K"
    return f"{v:,.0f}"


# --------------------------------------------------------------------------- #
# Sales analysis
# --------------------------------------------------------------------------- #
def monthly_trend(monthly: pd.DataFrame, target: str = "revenue", title: str | None = None) -> go.Figure:
    m = monthly.copy()
    m["rolling"] = m[target].rolling(3, min_periods=1).mean()
    fig = go.Figure()
    fig.add_bar(x=m["month"], y=m[target], name="Monthly", marker_color="#BFDBFE",
                hovertemplate="%{y:,.0f}")
    fig.add_scatter(x=m["month"], y=m["rolling"], name="3-month average",
                    line=dict(color=BLUE, width=3), hovertemplate="%{y:,.0f}")
    return _style(fig, title or f"Monthly {target}", ytitle=target.title())


def yearly_bar(yearly: pd.DataFrame, title: str = "Yearly revenue") -> go.Figure:
    """yearly: columns year, revenue (optional yoy_pct)."""
    fig = go.Figure(go.Bar(
        x=yearly["year"].astype(str), y=yearly["revenue"], marker_color=BLUE,
        text=[money(v) for v in yearly["revenue"]], textposition="outside",
        hovertemplate="%{x}: %{y:,.0f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    return _style(fig, title, legend=False, ytitle="Revenue")


def seasonality_heatmap(df: pd.DataFrame) -> go.Figure:
    d = df.assign(year=df["order_date"].dt.year, month=df["order_date"].dt.month)
    pv = d.pivot_table(index="year", columns="month", values="revenue", aggfunc="sum")
    pv.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][:len(pv.columns)] \
        if len(pv.columns) == 12 else pv.columns
    fig = go.Figure(go.Heatmap(z=pv.values, x=list(pv.columns), y=pv.index.astype(str),
                               colorscale="Blues", hovertemplate="%{y} %{x}: %{z:,.0f}<extra></extra>",
                               colorbar=dict(title="Revenue")))
    fig.update_layout(hovermode="closest")
    return _style(fig, "Seasonality: revenue by month and year", legend=False, height=300)


def category_revenue(cat: pd.DataFrame) -> go.Figure:
    """cat: columns category, revenue."""
    cat = cat.sort_values("revenue", ascending=True)
    fig = go.Figure(go.Bar(
        y=cat["category"], x=cat["revenue"], orientation="h", marker_color=BLUE,
        text=[money(v) for v in cat["revenue"]], textposition="outside",
        hovertemplate="%{y}: %{x:,.0f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0")
    fig.update_yaxes(showgrid=False)
    _pad_x(fig, cat["revenue"])
    return _style(fig, "Revenue by category", legend=False, height=340)


def category_share_donut(cat: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Pie(labels=cat["category"], values=cat["revenue"], hole=0.55,
                           marker=dict(colors=CATEGORICAL), textinfo="percent",
                           hovertemplate="%{label}: %{value:,.0f} (%{percent})<extra></extra>"))
    fig.update_layout(hovermode="closest")
    return _style(fig, "Category share", height=340)


def region_performance(reg: pd.DataFrame) -> go.Figure:
    reg = reg.sort_values("revenue", ascending=False)
    fig = go.Figure(go.Bar(
        x=reg["region"], y=reg["revenue"], marker_color=BLUE,
        text=[money(v) for v in reg["revenue"]], textposition="outside",
        hovertemplate="%{x}: %{y:,.0f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    return _style(fig, "Revenue by region", legend=False, height=340, ytitle="Revenue")


def region_trend(df: pd.DataFrame) -> go.Figure:
    d = df.assign(month=df["order_date"].dt.to_period("M").dt.to_timestamp())
    g = d.groupby(["month", "region"])["revenue"].sum().reset_index()
    fig = px.line(g, x="month", y="revenue", color="region", color_discrete_sequence=CATEGORICAL)
    fig.update_traces(line=dict(width=2))
    return _style(fig, "Regional revenue trend", ytitle="Revenue")


def product_comparison(df: pd.DataFrame, products: list[str], target: str = "revenue") -> go.Figure:
    d = df[df["product_name"].isin(products)].copy()
    d["month"] = d["order_date"].dt.to_period("M").dt.to_timestamp()
    val = "revenue" if target == "revenue" else "quantity"
    g = d.groupby(["month", "product_name"])[val].sum().reset_index()
    fig = px.line(g, x="month", y=val, color="product_name", color_discrete_sequence=CATEGORICAL)
    fig.update_traces(line=dict(width=2))
    return _style(fig, "Product comparison over time",
                  ytitle="Revenue" if target == "revenue" else "Units")


def product_bar(prod: pd.DataFrame, title: str, color: str = BLUE, n: int = 10) -> go.Figure:
    """prod: columns product_name, revenue."""
    p = prod.head(n).iloc[::-1]
    fig = go.Figure(go.Bar(
        y=p["product_name"], x=p["revenue"], orientation="h", marker_color=color,
        text=[money(v) for v in p["revenue"]], textposition="outside",
        hovertemplate="%{y}: %{x:,.0f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0")
    fig.update_yaxes(showgrid=False)
    _pad_x(fig, p["revenue"])
    return _style(fig, title, legend=False, height=max(300, 34 * len(p) + 90))


# --------------------------------------------------------------------------- #
# Forecasting
# --------------------------------------------------------------------------- #
def actual_vs_predicted(monthly: pd.DataFrame, predictions: dict[str, pd.DataFrame],
                        models: list[str], target: str = "revenue") -> go.Figure:
    """History + hold-out predictions for the selected models."""
    fig = go.Figure()
    monthly = monthly.tail(24)                       # focus on the recent past
    fig.add_scatter(x=monthly["month"], y=monthly[target], name="Actual",
                    line=dict(color="#0F172A", width=3), hovertemplate="%{y:,.0f}")
    for name in models:
        if name in predictions:
            p = predictions[name]
            fig.add_scatter(x=p["month"], y=p["predicted"], name=name, mode="lines+markers",
                            line=dict(color=MODEL_COLORS.get(name, AMBER), width=2, dash="dash"),
                            hovertemplate="%{y:,.0f}")
    if predictions:
        any_p = next(iter(predictions.values()))
        fig.add_vrect(x0=any_p["month"].min(), x1=any_p["month"].max(),
                      fillcolor="#FEF3C7", opacity=0.35, line_width=0,
                      annotation_text="Hold-out test period", annotation_position="top left")
    _style(fig, "Actual vs predicted (hold-out)", ytitle=target.title())
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0))
    return fig


def forecast_chart(monthly: pd.DataFrame, fc: pd.DataFrame, target: str = "revenue",
                   title: str | None = None, history_months: int = 36) -> go.Figure:
    h = monthly.tail(history_months)
    fig = go.Figure()
    fig.add_scatter(x=fc["month"], y=fc["upper"], mode="lines", line=dict(width=0), showlegend=False,
                    hoverinfo="skip")
    fig.add_scatter(x=fc["month"], y=fc["lower"], mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(245,158,11,0.18)", name="Approx. 95% range",
                    hoverinfo="skip")
    fig.add_scatter(x=h["month"], y=h[target], name="Actual", line=dict(color=BLUE, width=3),
                    hovertemplate="%{y:,.0f}")
    join_x = [h["month"].iloc[-1]] + list(fc["month"])
    join_y = [h[target].iloc[-1]] + list(fc["forecast"])
    fig.add_scatter(x=join_x, y=join_y, name="Forecast", mode="lines+markers",
                    line=dict(color=AMBER, width=3, dash="dash"), hovertemplate="%{y:,.0f}")
    return _style(fig, title or f"{target.title()} forecast", ytitle=target.title())


def yearly_forecast_chart(yearly: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=yearly["year"].astype(str), y=yearly["Actual"], name="Actual", marker_color=BLUE,
                hovertemplate="%{y:,.0f}")
    fig.add_bar(x=yearly["year"].astype(str), y=yearly["Forecast"], name="Forecast", marker_color=AMBER,
                hovertemplate="%{y:,.0f}")
    fig.update_layout(barmode="stack")
    return _style(fig, "Yearly total: actual + forecast", ytitle="Revenue")


def metrics_chart(results: pd.DataFrame, metric: str = "RMSE") -> go.Figure:
    r = results.sort_values(metric, ascending=False)
    colors = [GREEN if b else "#CBD5E1" for b in r["Best"]]
    fig = go.Figure(go.Bar(y=r["Model"], x=r[metric], orientation="h", marker_color=colors,
                           text=[f"{v:,.2f}" for v in r[metric]], textposition="outside",
                           hovertemplate="%{y}: %{x:,.2f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0")
    fig.update_yaxes(showgrid=False)
    return _style(fig, f"{metric} by model (lower is better)", legend=False, height=300)


def importance_chart(imp: pd.DataFrame, n: int = 10) -> go.Figure:
    i = imp.head(n).iloc[::-1]
    fig = go.Figure(go.Bar(y=i["feature"], x=i["importance"], orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor="#E2E8F0")
    fig.update_yaxes(showgrid=False)
    return _style(fig, "What drives the forecast (feature importance)", legend=False, height=340)


def group_forecast_lines(history: pd.DataFrame, forecast: pd.DataFrame, groups: list[str],
                         ytitle: str, title: str) -> go.Figure:
    fig = go.Figure()
    for i, g in enumerate(groups):
        color = CATEGORICAL[i % len(CATEGORICAL)]
        h = history[history["group"] == g].tail(24)
        f = forecast[forecast["group"] == g]
        fig.add_scatter(x=h["month"], y=h["value"], name=g, legendgroup=g,
                        line=dict(color=color, width=2.5), hovertemplate="%{y:,.0f}")
        if len(h) and len(f):
            fig.add_scatter(x=[h["month"].iloc[-1]] + list(f["month"]),
                            y=[h["value"].iloc[-1]] + list(f["value"]), legendgroup=g,
                            showlegend=False, line=dict(color=color, width=2.5, dash="dash"),
                            hovertemplate="%{y:,.0f}")
    return _style(fig, title, ytitle=ytitle)


def next_period_bar(growth: pd.DataFrame, label_col: str, value_title: str, title: str,
                    n: int = 15) -> go.Figure:
    """Last-12-month actual vs next-12-month forecast per group."""
    g = growth.sort_values("next_12m_forecast", ascending=False).head(n)
    fig = go.Figure()
    fig.add_bar(x=g[label_col], y=g["last_12m_actual"], name="Last 12 months (actual)",
                marker_color=BLUE, hovertemplate="%{y:,.0f}")
    fig.add_bar(x=g[label_col], y=g["next_12m_forecast"], name="Next 12 months (forecast)",
                marker_color=AMBER, hovertemplate="%{y:,.0f}")
    fig.update_layout(barmode="group")
    return _style(fig, title, ytitle=value_title)


def growth_diverging(df: pd.DataFrame, label_col: str, value_col: str, title: str,
                     n: int | None = None) -> go.Figure:
    d = df.dropna(subset=[value_col]).sort_values(value_col)
    if n:
        d = pd.concat([d.head(n // 2), d.tail(n - n // 2)]).drop_duplicates()
    colors = [GREEN if v >= 0 else RED for v in d[value_col]]
    fig = go.Figure(go.Bar(y=d[label_col], x=d[value_col], orientation="h", marker_color=colors,
                           text=[f"{v:+.1f}%" for v in d[value_col]], textposition="outside",
                           hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", ticksuffix="%", zeroline=True,
                     zerolinecolor="#94A3B8")
    fig.update_yaxes(showgrid=False)
    return _style(fig, title, legend=False, height=max(300, 30 * len(d) + 90))


def region_category_heatmap(df: pd.DataFrame) -> go.Figure:
    pv = df.pivot_table(index="region", columns="category", values="revenue", aggfunc="sum", fill_value=0)
    fig = go.Figure(go.Heatmap(z=pv.values, x=list(pv.columns), y=list(pv.index), colorscale="Blues",
                               hovertemplate="%{y} / %{x}: %{z:,.0f}<extra></extra>",
                               colorbar=dict(title="Revenue")))
    fig.update_layout(hovermode="closest")
    return _style(fig, "Revenue: region x category", legend=False, height=320)
