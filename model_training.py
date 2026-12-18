"""
model_training.py
-----------------
Trains and compares the forecasting models on a monthly series:

    * Linear Regression      (scaled lag/calendar features)
    * Decision Tree Regressor
    * Random Forest Regressor
    * Holt-Winters           (statsmodels exponential smoothing, the time-series model)
    * Seasonal Naive         (baseline for reference only - never selected as "best")

Leakage control
---------------
* The split is chronological: the last N months are held out as the test set.
* Lag / rolling features are built with shift(), so a row only sees the past.
* Test-set predictions are produced *recursively* from the training history
  only - the model never sees a single test-period actual, exactly as it
  would behave when forecasting the real future.
"""
from __future__ import annotations

import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from data_processing import FEATURE_COLUMNS, add_features, build_monthly_series

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent / "models"
MIN_MONTHS = 24
ML_MODELS = ["Linear Regression", "Decision Tree", "Random Forest"]
TS_MODEL = "Holt-Winters"
BASELINE = "Seasonal Naive"
CANDIDATES = ML_MODELS + [TS_MODEL]          # eligible for "best model"


def make_model(name: str):
    """Fresh, untrained estimator for a model name."""
    if name == "Linear Regression":
        return Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    if name == "Decision Tree":
        return DecisionTreeRegressor(max_depth=5, min_samples_leaf=2, random_state=42)
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=2,
                                     random_state=42, n_jobs=-1)
    raise KeyError(f"Not an sklearn model: {name}")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    nonzero = y_true != 0
    mape = (np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
            if nonzero.any() else float("nan"))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAPE": float(mape),
    }


# --------------------------------------------------------------------------- #
# Fitting / predicting helpers
# --------------------------------------------------------------------------- #
def _fit_holt_winters(y: pd.Series):
    """Fit exponential smoothing; degrade gracefully for short series."""
    n = len(y)
    y = y.astype(float)
    seasonal = "add" if n >= 24 else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            y.values, trend="add", damped_trend=True, seasonal=seasonal,
            seasonal_periods=12 if seasonal else None,
            initialization_method="estimated",
        )
        return model.fit(optimized=True)


def fit_model(name: str, history: pd.DataFrame, target: str):
    """Train ``name`` on a history frame with columns [month, target]."""
    if name == TS_MODEL:
        return _fit_holt_winters(history.sort_values("month")[target])
    feats = add_features(history, target).dropna(subset=FEATURE_COLUMNS)
    if len(feats) < 8:
        raise ValueError("Not enough history to train (need roughly 20+ months).")
    model = make_model(name)
    model.fit(feats[FEATURE_COLUMNS], feats[target])
    return model


def _next_months(last_month: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(last_month + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")


def recursive_forecast(name: str, model, history: pd.DataFrame, horizon: int,
                       target: str) -> pd.DataFrame:
    """Forecast ``horizon`` months ahead. Returns DataFrame [month, forecast].

    ML models are rolled forward one month at a time: each prediction is fed
    back as the "actual" for the next step's lag features.
    """
    history = history.sort_values("month").reset_index(drop=True)
    months = _next_months(history["month"].iloc[-1], horizon)

    if name == TS_MODEL:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = np.asarray(model.forecast(horizon), dtype=float)
    elif name == BASELINE:
        vals = history[target].values
        preds = np.array([vals[-12 + (i % 12)] if len(vals) >= 12 else vals[-1]
                          for i in range(horizon)], dtype=float)
    else:
        work = history[["month", target]].copy()
        preds = []
        for m in months:
            work = pd.concat([work, pd.DataFrame({"month": [m], target: [np.nan]})],
                             ignore_index=True)
            row = add_features(work, target).iloc[[-1]][FEATURE_COLUMNS]
            p = float(model.predict(row)[0])
            p = max(p, 0.0)                      # sales cannot be negative
            work.loc[work.index[-1], target] = p
            preds.append(p)
        preds = np.array(preds)
    return pd.DataFrame({"month": months, "forecast": np.clip(preds, 0, None)})


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_models(monthly: pd.DataFrame, target: str = "revenue",
                    test_months: int = 6) -> dict:
    """Chronological hold-out evaluation of every model.

    Returns a dict with:
        results      DataFrame of metrics per model (sorted by RMSE)
        predictions  {model: DataFrame[month, actual, predicted]} on the test set
        best_model   name of the best *candidate* model (lowest RMSE)
        train_end / test_start / test_end   split boundaries
    """
    monthly = monthly[["month", target]].sort_values("month").reset_index(drop=True)
    n = len(monthly)
    if n < MIN_MONTHS:
        raise ValueError(f"Need at least {MIN_MONTHS} months of history, found {n}.")
    test_months = int(min(max(test_months, 3), max(3, n // 5)))

    train, test = monthly.iloc[:-test_months], monthly.iloc[-test_months:]
    rows, preds = [], {}
    for name in ML_MODELS + [TS_MODEL, BASELINE]:
        try:
            model = None if name == BASELINE else fit_model(name, train, target)
            fc = recursive_forecast(name, model, train, test_months, target)
            m = compute_metrics(test[target].values, fc["forecast"].values)
        except Exception as exc:                 # one bad model must not kill the run
            logger.warning("Model %s failed: %s", name, exc)
            continue
        rows.append({"Model": name, **m})
        preds[name] = pd.DataFrame({"month": test["month"].values,
                                    "actual": test[target].values,
                                    "predicted": fc["forecast"].values})
    if not rows:
        raise RuntimeError("All models failed to train.")
    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    eligible = results[results["Model"].isin(CANDIDATES)]
    best = eligible.iloc[0]["Model"]
    results["Best"] = results["Model"] == best
    return {
        "results": results,
        "predictions": preds,
        "best_model": best,
        "train_end": train["month"].iloc[-1],
        "test_start": test["month"].iloc[0],
        "test_end": test["month"].iloc[-1],
        "n_train": len(train),
        "n_test": len(test),
        "target": target,
    }


def feature_importance(model, name: str) -> pd.DataFrame | None:
    """Importance (trees) or |scaled coefficient| (linear) for the dashboard."""
    if name == "Linear Regression":
        vals = np.abs(model.named_steps["model"].coef_)
    elif name in ("Decision Tree", "Random Forest"):
        vals = model.feature_importances_
    else:
        return None
    df = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": vals})
    df["importance"] = df["importance"] / df["importance"].sum()
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def data_fingerprint(df: pd.DataFrame) -> str:
    """Cheap fingerprint so saved models are retrained when the data changes."""
    return f"{len(df)}|{df['order_date'].max().date()}|{round(float(df['revenue'].sum()), 2)}"


def train_and_save(df: pd.DataFrame, models_dir: Path = MODELS_DIR,
                   test_months: int = 6) -> dict:
    """Evaluate all models for revenue and units, refit each on the full
    history, and persist everything under ``models/``."""
    models_dir.mkdir(parents=True, exist_ok=True)
    monthly = build_monthly_series(df)
    summary = {"trained_at": datetime.now().isoformat(timespec="seconds"),
               "fingerprint": data_fingerprint(df), "targets": {}}
    for target in ("revenue", "units"):
        ev = evaluate_models(monthly, target, test_months)
        for name in CANDIDATES:
            if name in ev["predictions"]:
                model = fit_model(name, monthly, target)       # refit on ALL history
                joblib.dump(model, models_dir / f"{target}_{name.replace(' ', '_').lower()}.joblib")
        ev["results"].to_csv(models_dir / f"metrics_{target}.csv", index=False)
        pd.concat(
            [p.assign(model=n) for n, p in ev["predictions"].items()]
        ).to_csv(models_dir / f"test_predictions_{target}.csv", index=False)
        summary["targets"][target] = {
            "best_model": ev["best_model"],
            "test_start": str(ev["test_start"].date()),
            "test_end": str(ev["test_end"].date()),
            "n_train": ev["n_train"], "n_test": ev["n_test"],
        }
    (models_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Models saved to %s", models_dir)
    return summary


def load_saved_summary(models_dir: Path = MODELS_DIR) -> dict | None:
    f = models_dir / "summary.json"
    return json.loads(f.read_text()) if f.exists() else None


def load_saved_model(name: str, target: str = "revenue", models_dir: Path = MODELS_DIR):
    f = models_dir / f"{target}_{name.replace(' ', '_').lower()}.joblib"
    if not f.exists():
        raise FileNotFoundError(f"No saved model at {f}. Run `python run_pipeline.py`.")
    return joblib.load(f)


def models_are_current(df: pd.DataFrame, models_dir: Path = MODELS_DIR) -> bool:
    s = load_saved_summary(models_dir)
    return bool(s) and s.get("fingerprint") == data_fingerprint(df)
