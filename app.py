"""
app.py - Intelligent Sales Forecasting & Business Intelligence System
---------------------------------------------------------------------
Streamlit dashboard. Run with:   streamlit run app.py

Pages: Overview | Sales Analysis | Forecasting | Business Insights | SQL Explorer
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import data_processing as dp
import database as db
import forecasting as fc
import model_training as mt
import run_pipeline as rp
import sql_queries as sq
import visualization as viz

st.set_page_config(page_title="Sales Forecasting & BI", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.kpi {background:#fff; border:1px solid #E2E8F0; border-radius:12px; padding:16px 18px;
      box-shadow:0 1px 2px rgba(15,23,42,.04); height:100%;}
.kpi .label {font-size:.78rem; color:#64748B; text-transform:uppercase; letter-spacing:.05em; font-weight:600;}
.kpi .value {font-size:1.65rem; font-weight:700; color:#0F172A; margin-top:4px; line-height:1.2;}
.kpi .sub {font-size:.82rem; margin-top:4px; color:#64748B;}
.kpi .up {color:#16A34A; font-weight:600;} .kpi .down {color:#DC2626; font-weight:600;}
.insight {background:#EFF6FF; border-left:4px solid #2563EB; border-radius:6px;
          padding:10px 14px; margin:6px 0; color:#1E293B; font-size:.93rem;}
.insight.warn {background:#FEF2F2; border-left-color:#DC2626;}
.insight.good {background:#F0FDF4; border-left-color:#16A34A;}
section[data-testid="stSidebar"] {background:#0F172A;}
section[data-testid="stSidebar"] * {color:#E2E8F0;}
section[data-testid="stSidebar"] .stRadio label {font-size:1rem;}
section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] [data-testid="stDateInput"] *,
section[data-testid="stSidebar"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] [data-baseweb="input"] *,
section[data-testid="stSidebar"] button, section[data-testid="stSidebar"] button * {color:#0F172A !important;}
</style>
""", unsafe_allow_html=True)


def kpi(col, label: str, value: str, sub: str = "", delta: float | None = None):
    cls = ""
    if delta is not None:
        cls = "up" if delta >= 0 else "down"
        sub = f"<span class='{cls}'>{'▲' if delta >= 0 else '▼'} {abs(delta):.1f}%</span> {sub}"
    col.markdown(f"<div class='kpi'><div class='label'>{label}</div>"
                 f"<div class='value'>{value}</div><div class='sub'>{sub}</div></div>",
                 unsafe_allow_html=True)


def insight(text: str, kind: str = ""):
    st.markdown(f"<div class='insight {kind}'>{text}</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Data access (cached)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def bootstrap() -> bool:
    """First launch: build database and train models if they are missing/stale."""
    if not rp.pipeline_is_ready():
        rp.run()
    return True


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return db.load_sales_from_db()


@st.cache_data(show_spinner=False)
def cached_segment(data_key: str, product, category, region, horizon, target, model_name, _df):
    return fc.forecast_segment(_df, product, category, region, horizon, target,
                               model_name=None if model_name == "Auto (best)" else model_name)


@st.cache_data(show_spinner=False)
def cached_groups(data_key: str, group_col, model_name, horizon, target, region, category, _df):
    return fc.forecast_by_group(_df, group_col, model_name, horizon, target, region, category)


def growth_pct(d: pd.DataFrame) -> tuple[float | None, str]:
    """Latest 12 months vs the 12 before; falls back to latest vs previous month."""
    m = dp.build_monthly_series(d)
    if len(m) >= 24:
        cur, prev = m["revenue"].tail(12).sum(), m["revenue"].iloc[-24:-12].sum()
        label = "last 12 months vs prior 12"
    elif len(m) >= 2:
        cur, prev = m["revenue"].iloc[-1], m["revenue"].iloc[-2]
        label = "latest month vs previous"
    else:
        return None, ""
    return (None if prev == 0 else (cur / prev - 1) * 100), label


def product_table(d: pd.DataFrame) -> pd.DataFrame:
    return (d.groupby("product_name")
            .agg(revenue=("revenue", "sum"), units=("quantity", "sum"), orders=("order_id", "nunique"),
                 category=("category", "first"))
            .reset_index().sort_values("revenue", ascending=False))


# --------------------------------------------------------------------------- #
# Boot
# --------------------------------------------------------------------------- #
try:
    with st.spinner("First launch: building the database and training models (about 10-20 seconds)..."):
        bootstrap()
    data = load_data()
except Exception as exc:
    st.error(f"Could not prepare the data: {exc}")
    st.info("Try running `python run_pipeline.py --regen` in the terminal, then refresh this page.")
    st.stop()

DATA_KEY = mt.data_fingerprint(data)
summary = mt.load_saved_summary() or {}

# --------------------------------------------------------------------------- #
# Sidebar: navigation + global filters
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 📈 Sales Intelligence")
    st.caption("Forecasting & Business Intelligence")
    page = st.radio("Navigate", ["Overview", "Sales Analysis", "Forecasting",
                                 "Business Insights", "SQL Explorer"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Filters**")
    st.caption("Apply to Overview, Sales Analysis and Insights")
    dmin, dmax = data["order_date"].min().date(), data["order_date"].max().date()
    date_range = st.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    sel_cats = st.multiselect("Category", sorted(data["category"].unique()))
    sel_regions = st.multiselect("Region", sorted(data["region"].unique()))
    st.divider()
    st.caption(f"Data: {len(data):,} orders · {dmin:%b %Y} – {dmax:%b %Y}")
    if st.button("Retrain models / rebuild", width="stretch"):
        with st.spinner("Re-running pipeline..."):
            rp.run()
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

# Apply global filters
if isinstance(date_range, tuple) and len(date_range) == 2:
    d0, d1 = date_range
else:
    d0 = d1 = date_range[0] if isinstance(date_range, tuple) else date_range
df = fc.filter_sales(data, date_range=(d0, d1))
if sel_cats:
    df = df[df["category"].isin(sel_cats)]
if sel_regions:
    df = df[df["region"].isin(sel_regions)]
if df.empty:
    st.warning("No data for the selected filters. Widen the date range or clear the category / region filters.")
    st.stop()

# =========================================================================== #
# OVERVIEW
# =========================================================================== #
if page == "Overview":
    st.title("Business Overview")
    st.caption("Headline performance for the selected filters")

    total_rev, total_units = df["revenue"].sum(), int(df["quantity"].sum())
    aov = df.groupby("order_id")["revenue"].sum().mean()
    best = product_table(df).iloc[0]
    g, g_label = growth_pct(df)

    c = st.columns(5)
    kpi(c[0], "Total revenue", viz.money(total_rev), f"{df['order_id'].nunique():,} orders")
    kpi(c[1], "Units sold", f"{total_units:,}", f"{df['product_id'].nunique()} products")
    kpi(c[2], "Avg order value", f"{aov:,.0f}", f"{df['customer_id'].nunique():,} customers")
    kpi(c[3], "Best product", best["product_name"], f"{viz.money(best['revenue'])} revenue")
    kpi(c[4], "Sales growth", f"{g:+.1f}%" if g is not None else "n/a", g_label, delta=g)

    st.write("")
    monthly = dp.build_monthly_series(df)
    left, right = st.columns([2, 1])
    with left:
        st.plotly_chart(viz.monthly_trend(monthly, "revenue", "Monthly revenue"), width="stretch")
    with right:
        yearly = df.groupby(df["order_date"].dt.year)["revenue"].sum().reset_index()
        yearly.columns = ["year", "revenue"]
        st.plotly_chart(viz.yearly_bar(yearly), width="stretch")

    l2, r2 = st.columns(2)
    cat = df.groupby("category")["revenue"].sum().reset_index()
    reg = df.groupby("region")["revenue"].sum().reset_index()
    l2.plotly_chart(viz.category_revenue(cat), width="stretch")
    r2.plotly_chart(viz.region_performance(reg), width="stretch")

# =========================================================================== #
# SALES ANALYSIS
# =========================================================================== #
elif page == "Sales Analysis":
    st.title("Sales Analysis")
    t1, t2, t3, t4 = st.tabs(["Trends", "Categories", "Regions", "Products"])

    with t1:
        monthly = dp.build_monthly_series(df)
        metric = st.radio("Metric", ["revenue", "units"], horizontal=True)
        st.plotly_chart(viz.monthly_trend(monthly, metric, f"Monthly {metric}"), width="stretch")
        a, b = st.columns(2)
        yearly = df.groupby(df["order_date"].dt.year).agg(revenue=("revenue", "sum")).reset_index()
        yearly.columns = ["year", "revenue"]
        yearly["yoy_pct"] = yearly["revenue"].pct_change() * 100
        a.plotly_chart(viz.yearly_bar(yearly), width="stretch")
        with b:
            st.markdown("**Year-over-year**")
            st.dataframe(yearly.assign(revenue=yearly["revenue"].round(0))
                         .rename(columns={"yoy_pct": "YoY %"}).round(1),
                         hide_index=True, width="stretch")
        st.plotly_chart(viz.seasonality_heatmap(df), width="stretch")

    with t2:
        cat = df.groupby("category").agg(revenue=("revenue", "sum"), units=("quantity", "sum"),
                                         orders=("order_id", "nunique")).reset_index()
        a, b = st.columns(2)
        a.plotly_chart(viz.category_revenue(cat), width="stretch")
        b.plotly_chart(viz.category_share_donut(cat), width="stretch")
        cat["share_%"] = cat["revenue"] / cat["revenue"].sum() * 100
        st.dataframe(cat.sort_values("revenue", ascending=False).round(1), hide_index=True, width="stretch")

    with t3:
        reg = df.groupby("region").agg(revenue=("revenue", "sum"), units=("quantity", "sum"),
                                       customers=("customer_id", "nunique"),
                                       orders=("order_id", "nunique")).reset_index()
        reg["revenue_per_customer"] = reg["revenue"] / reg["customers"]
        a, b = st.columns(2)
        a.plotly_chart(viz.region_performance(reg), width="stretch")
        b.plotly_chart(viz.region_category_heatmap(df), width="stretch")
        st.plotly_chart(viz.region_trend(df), width="stretch")
        st.dataframe(reg.sort_values("revenue", ascending=False).round(1), hide_index=True, width="stretch")

    with t4:
        pt = product_table(df)
        defaults = list(pt["product_name"].head(4))
        chosen = st.multiselect("Compare products", list(pt["product_name"]), default=defaults)
        mtr = st.radio("Measure", ["revenue", "units"], horizontal=True, key="pc_measure")
        if chosen:
            st.plotly_chart(viz.product_comparison(df, chosen, mtr), width="stretch")
        else:
            st.info("Pick at least one product to compare.")
        st.plotly_chart(viz.product_bar(pt, "Product revenue ranking", n=len(pt)), width="stretch")

# =========================================================================== #
# FORECASTING
# =========================================================================== #
elif page == "Forecasting":
    st.title("Sales Forecasting")
    st.caption("Select a segment — every model is trained on the past and tested on the most recent "
               "months it never saw, then the best one forecasts the future.")

    with st.container(border=True):
        c1, c2, c3, c4, c5, c6 = st.columns([1.3, 1.2, 1, 1, 1, 1.2])
        product = c1.selectbox("Product", [fc.ALL] + sorted(data["product_name"].unique()))
        category = c2.selectbox("Category", [fc.ALL] + sorted(data["category"].unique()))
        region = c3.selectbox("Region", [fc.ALL] + sorted(data["region"].unique()))
        target = c4.selectbox("Forecast", ["revenue", "units"], format_func=str.title)
        horizon = c5.select_slider("Months ahead", options=[3, 6, 9, 12, 18, 24], value=12)
        model_pick = c6.selectbox("Model", ["Auto (best)"] + mt.CANDIDATES)

    try:
        with st.spinner("Training and evaluating models..."):
            res = cached_segment(DATA_KEY, product, category, region, horizon, target, model_pick, data)
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Forecast failed: {exc}")
        st.stop()

    ev, monthly, fcast, name = res["evaluation"], res["monthly"], res["forecast"], res["model_name"]
    mt_row = ev["results"].set_index("Model").loc[name]
    unit = "" if target == "revenue" else " units"
    fmt = viz.money

    c = st.columns(5)
    kpi(c[0], "Selected model", name, "auto-selected (lowest RMSE)" if res["auto_selected"] else "manual override")
    kpi(c[1], "Hold-out MAPE", f"{mt_row['MAPE']:.1f}%", f"RMSE {fmt(mt_row['RMSE'])}")
    kpi(c[2], "Next month", f"{fmt(fcast['forecast'].iloc[0])}{unit}", f"{fcast['month'].iloc[0]:%b %Y}")
    kpi(c[3], f"Next {horizon} months", f"{fmt(fcast['forecast'].sum())}{unit}", "total forecast")
    last_h = monthly[target].tail(horizon).sum()
    ch = (fcast["forecast"].sum() / last_h - 1) * 100 if last_h else None
    kpi(c[4], f"vs last {horizon} months", f"{ch:+.1f}%" if ch is not None else "n/a",
        f"{fmt(last_h)}{unit} actual", delta=ch)

    st.write("")
    t1, t2, t3, t4 = st.tabs(["Forecast", "Model comparison", "Product demand", "Category & region"])

    with t1:
        st.plotly_chart(viz.forecast_chart(monthly, fcast, target,
                                           f"{target.title()} forecast — next {horizon} months ({name})"),
                        width="stretch")
        st.caption("Shaded band = approximate 95% range, based on the model's error on the hold-out months.")
        a, b = st.columns([1, 1])
        if target == "revenue":
            yf = fc.yearly_forecast(monthly, fcast, target)
            a.plotly_chart(viz.yearly_forecast_chart(yf), width="stretch")
            with b:
                st.markdown("**Yearly revenue (actual + forecast)**")
                show = yf[["year", "Actual", "Forecast", "Total", "yoy_pct", "status"]].rename(
                    columns={"yoy_pct": "YoY %"})
                st.dataframe(show.round(1), hide_index=True, width="stretch")
        else:
            a.info("Yearly totals are shown when forecasting revenue.")
        out = fcast.assign(month=fcast["month"].dt.strftime("%Y-%m")).round(2)
        st.dataframe(out, hide_index=True, width="stretch")
        st.download_button("⬇ Download forecast (CSV)", out.to_csv(index=False).encode(),
                           file_name=f"forecast_{target}.csv", mime="text/csv")

    with t2:
        st.markdown(f"**Chronological split** — trained on data up to "
                    f"**{ev['train_end']:%b %Y}** ({ev['n_train']} months), tested on "
                    f"**{ev['test_start']:%b %Y} – {ev['test_end']:%b %Y}** ({ev['n_test']} months).")
        insight("Test predictions are generated recursively from the training period only — the models "
                "never see test-period actuals, so there is no future-data leakage.")
        res_tbl = ev["results"].copy()
        res_tbl["Model"] = res_tbl.apply(lambda r: f"🏆 {r['Model']}" if r["Best"] else r["Model"], axis=1)
        st.dataframe(res_tbl.drop(columns="Best").style.format(
            {"MAE": "{:,.1f}", "MSE": "{:,.0f}", "RMSE": "{:,.1f}", "MAPE": "{:.2f}%"}),
            hide_index=True, width="stretch")
        st.caption("Seasonal Naive (repeat last year) is a baseline for reference and is never selected as best.")
        a, b = st.columns(2)
        metric = a.selectbox("Compare by", ["RMSE", "MAE", "MAPE", "MSE"])
        a.plotly_chart(viz.metrics_chart(ev["results"], metric), width="stretch")
        shown = b.multiselect("Models on chart", list(ev["predictions"]),
                              default=[ev["best_model"]] + [m for m in ["Seasonal Naive"] if m in ev["predictions"]])
        b.plotly_chart(viz.actual_vs_predicted(monthly, ev["predictions"], shown, target), width="stretch")
        if res["importance"] is not None:
            st.plotly_chart(viz.importance_chart(res["importance"]), width="stretch")

    with t3:
        pcol1, pcol2 = st.columns([1, 2])
        default_model = (summary.get("targets", {}).get("units", {}).get("best_model", "Linear Regression"))
        gm = pcol1.selectbox("Model for product demand", mt.CANDIDATES,
                             index=mt.CANDIDATES.index(default_model) if default_model in mt.CANDIDATES else 0,
                             key="pd_model")
        try:
            with st.spinner("Forecasting demand for every product..."):
                h, f = cached_groups(DATA_KEY, "product_name", gm, horizon, "units", region, category, data)
            growth = fc.growth_opportunities(h, f)
            top = list(growth.sort_values("next_12m_forecast", ascending=False)["group"].head(5))
            picks = pcol2.multiselect("Products on chart", sorted(f["group"].unique()), default=top)
            st.plotly_chart(viz.group_forecast_lines(h, f, picks, "Units", "Product demand forecast (units)"),
                            width="stretch")
            gshow = growth.rename(columns={"group": "product", "last_12m_actual": "last 12m units",
                                           "next_12m_forecast": "next 12m forecast units",
                                           "expected_growth_pct": "growth %", "absolute_change": "change"})
            st.dataframe(gshow.round(1), hide_index=True, width="stretch")
            if h.attrs.get("skipped"):
                st.caption(f"Skipped (too little history): {', '.join(h.attrs['skipped'])}")
        except ValueError as exc:
            st.warning(str(exc))

    with t4:
        gm2 = st.selectbox("Model", mt.CANDIDATES, key="cr_model",
                           index=mt.CANDIDATES.index(summary.get("targets", {}).get("revenue", {})
                                                     .get("best_model", "Linear Regression"))
                           if summary.get("targets", {}).get("revenue", {}).get("best_model") in mt.CANDIDATES else 0)
        a, b = st.columns(2)
        for col, gcol, label, filt in [(a, "category", "Category-wise sales", {"region": region}),
                                       (b, "region", "Regional sales performance", {"category": category})]:
            with col:
                try:
                    h, f = cached_groups(DATA_KEY, gcol, gm2, horizon, "revenue",
                                         filt.get("region", fc.ALL), filt.get("category", fc.ALL), data)
                    st.plotly_chart(viz.group_forecast_lines(h, f, sorted(f["group"].unique()),
                                                             "Revenue", f"{label} — forecast"),
                                    width="stretch")
                    gr = fc.growth_opportunities(h, f)
                    st.dataframe(gr.rename(columns={"group": gcol, "expected_growth_pct": "growth %"}).round(1),
                                 hide_index=True, width="stretch")
                except ValueError as exc:
                    st.warning(str(exc))

# =========================================================================== #
# BUSINESS INSIGHTS
# =========================================================================== #
elif page == "Business Insights":
    st.title("Business Insights")
    st.caption("Automatically derived from the data and forecasts for the selected filters")

    pt = product_table(df)
    # Product growth: last 12 months vs the 12 before (relative to the filtered data end)
    end = df["order_date"].max()
    cut1, cut2 = end - pd.DateOffset(months=12), end - pd.DateOffset(months=24)
    recent = df[df["order_date"] > cut1].groupby("product_name")["revenue"].sum()
    prior = df[(df["order_date"] > cut2) & (df["order_date"] <= cut1)].groupby("product_name")["revenue"].sum()
    pg = pd.DataFrame({"recent": recent, "prior": prior}).dropna()
    pg = pg[pg["prior"] > 0]
    pg["growth_pct"] = (pg["recent"] / pg["prior"] - 1) * 100
    pg = pg.reset_index().rename(columns={"index": "product_name"})
    has_growth = not pg.empty

    # Headline insights
    cat_share = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
    reg_rev = df.groupby("region")["revenue"].sum().sort_values(ascending=False)
    insight(f"<b>{cat_share.index[0]}</b> is the biggest category, bringing in "
            f"{cat_share.iloc[0] / cat_share.sum():.0%} of revenue.")
    insight(f"<b>{reg_rev.index[0]}</b> leads regions ({reg_rev.iloc[0] / reg_rev.sum():.0%} of revenue); "
            f"<b>{reg_rev.index[-1]}</b> is the smallest ({reg_rev.iloc[-1] / reg_rev.sum():.0%}).")
    if has_growth:
        up, dn = pg.sort_values("growth_pct").iloc[-1], pg.sort_values("growth_pct").iloc[0]
        insight(f"Fastest-growing product: <b>{up['product_name']}</b> ({up['growth_pct']:+.1f}%).", "good")
        if dn["growth_pct"] < 0:
            insight(f"Steepest decline: <b>{dn['product_name']}</b> ({dn['growth_pct']:+.1f}%) — "
                    f"review pricing, promotion or discontinuation.", "warn")
    mm = df.groupby(df["order_date"].dt.month)["revenue"].sum()
    insight(f"Peak month is <b>{pd.Timestamp(2000, int(mm.idxmax()), 1):%B}</b> "
            f"and the slowest is <b>{pd.Timestamp(2000, int(mm.idxmin()), 1):%B}</b> — plan stock and campaigns around it.")

    t1, t2, t3, t4 = st.tabs(["Top & low performers", "Growth & decline", "Regional opportunities", "Customers"])

    with t1:
        a, b = st.columns(2)
        a.plotly_chart(viz.product_bar(pt, "Top 10 products by revenue", viz.BLUE, 10), width="stretch")
        low = pt.sort_values("revenue").head(10).sort_values("revenue", ascending=False)
        b.plotly_chart(viz.product_bar(low, "Lowest 10 products by revenue", viz.RED, 10), width="stretch")
        st.dataframe(pt.round(0), hide_index=True, width="stretch")

    with t2:
        if has_growth:
            st.plotly_chart(viz.growth_diverging(pg, "product_name", "growth_pct",
                                                 "Product growth: last 12 months vs prior 12"), width="stretch")
            declining = pg[pg["growth_pct"] < 0].sort_values("growth_pct")
            st.markdown(f"**{len(declining)} product(s) declining**")
            st.dataframe(declining.rename(columns={"recent": "recent 12m", "prior": "prior 12m",
                                                   "growth_pct": "change %"}).round(1),
                         hide_index=True, width="stretch")
        else:
            st.info("Growth/decline needs at least 24 months of data in the selected date range.")

    with t3:
        st.markdown("Forecast revenue by region for the next 12 months vs the last 12 actual months.")
        try:
            gm = summary.get("targets", {}).get("revenue", {}).get("best_model", "Linear Regression")
            h, f = cached_groups(DATA_KEY, "region", gm, 12, "revenue", fc.ALL, fc.ALL, data)
            gr = fc.growth_opportunities(h, f)
            share = reg_rev.rename("revenue").reset_index()
            share["share_%"] = share["revenue"] / share["revenue"].sum() * 100
            gr = gr.merge(share.rename(columns={"region": "group"}), on="group", how="left")
            a, b = st.columns(2)
            a.plotly_chart(viz.next_period_bar(gr, "group", "Revenue", "Last 12m actual vs next 12m forecast"),
                           width="stretch")
            b.plotly_chart(viz.growth_diverging(gr, "group", "expected_growth_pct", "Expected growth by region"),
                           width="stretch")
            best_r = gr.iloc[0]
            small_fast = gr[gr["share_%"] < gr["share_%"].median()].sort_values("expected_growth_pct").iloc[-1:]
            insight(f"<b>{best_r['group']}</b> shows the strongest expected growth "
                    f"({best_r['expected_growth_pct']:+.1f}%, +{viz.money(best_r['absolute_change'])}).", "good")
            if not small_fast.empty:
                s = small_fast.iloc[0]
                insight(f"<b>{s['group']}</b> is a smaller market ({s['share_%']:.0f}% of revenue) "
                        f"growing {s['expected_growth_pct']:+.1f}% — a candidate for targeted investment.")
            weak = gr.sort_values("expected_growth_pct").iloc[0]
            insight(f"<b>{weak['group']}</b> has the weakest outlook ({weak['expected_growth_pct']:+.1f}%) — "
                    f"investigate demand drivers before adding capacity.", "warn" if weak["expected_growth_pct"] < 5 else "")
            st.dataframe(gr.rename(columns={"group": "region", "expected_growth_pct": "growth %"}).round(1),
                         hide_index=True, width="stretch")
        except ValueError as exc:
            st.warning(str(exc))
        st.plotly_chart(viz.region_category_heatmap(df), width="stretch")

    with t4:
        cust = (df.groupby(["customer_id", "customer_name"])
                .agg(orders=("order_id", "nunique"), revenue=("revenue", "sum"),
                     last_purchase=("order_date", "max")).reset_index())
        cust["segment"] = pd.qcut(cust["revenue"].rank(method="first"), 4,
                                  labels=["Bronze", "Silver", "Gold", "Platinum"])
        seg = cust.groupby("segment", observed=True).agg(customers=("customer_id", "count"),
                                                          revenue=("revenue", "sum")).reset_index()
        seg["revenue_share_%"] = seg["revenue"] / seg["revenue"].sum() * 100
        a, b = st.columns([1, 2])
        a.markdown("**Customer value segments (spend quartiles)**")
        a.dataframe(seg.round(1), hide_index=True, width="stretch")
        top_share = cust.nlargest(max(1, len(cust) // 10), "revenue")["revenue"].sum() / cust["revenue"].sum()
        a.markdown(f"Top 10% of customers generate **{top_share:.0%}** of revenue.")
        b.markdown("**Top customers**")
        b.dataframe(cust.sort_values("revenue", ascending=False).head(15)
                    .assign(last_purchase=lambda d: d["last_purchase"].dt.date).round(0),
                    hide_index=True, width="stretch")

# =========================================================================== #
# SQL EXPLORER
# =========================================================================== #
elif page == "SQL Explorer":
    st.title("SQL Business Intelligence")
    st.caption("Queries run against the relational SQLite database "
               "(regions, customers, products, sales). The Overview and Analysis pages use the same data.")
    rep = rp.load_cleaning_report()
    with st.expander("Database schema & data-cleaning report"):
        st.code(db.SCHEMA.split("CREATE INDEX")[0].replace("DROP TABLE IF EXISTS sales;\nDROP TABLE IF EXISTS customers;\n"
                                                           "DROP TABLE IF EXISTS products;\nDROP TABLE IF EXISTS regions;\n", "").strip(),
                language="sql")
        if rep:
            st.json({k: v for k, v in rep.items() if k != "eda"})

    keys = list(sq.QUERIES)
    key = st.selectbox("Analytical query", keys, format_func=lambda k: sq.QUERIES[k]["title"])
    q = sq.QUERIES[key]
    st.markdown(f"{q['description']}  \n**SQL features:** `{q['features']}`")
    st.code(q["sql"].strip(), language="sql")
    try:
        result = sq.run_named_query(key)
        st.dataframe(result, hide_index=True, width="stretch")
        num = result.select_dtypes("number").columns.difference(["rank"])
        lab = result.select_dtypes(exclude="number").columns
        if len(num) and len(lab) and 1 < len(result) <= 60:
            ycol = [c for c in num if "revenue" in c or "spent" in c or "pct" in c] or list(num)
            st.bar_chart(result.set_index(lab[0])[ycol[0]])
    except Exception as exc:
        st.error(f"Query failed: {exc}")

    st.divider()
    st.markdown("#### Write your own query")
    custom = st.text_area("SELECT / WITH only", height=140,
                          value="SELECT r.region_name, COUNT(*) AS orders, ROUND(SUM(s.revenue),2) AS revenue\n"
                                "FROM sales s JOIN regions r ON r.region_id = s.region_id\n"
                                "GROUP BY r.region_name ORDER BY revenue DESC")
    if st.button("Run query"):
        try:
            st.dataframe(sq.run_custom_query(custom), hide_index=True, width="stretch")
        except Exception as exc:
            st.error(str(exc))
