"""
run_pipeline.py
---------------
One-command ETL + training pipeline:

    raw CSV  ->  clean  ->  SQLite database  ->  train / evaluate / save models

Usage:
    python run_pipeline.py              # generate sample data if missing, build everything
    python run_pipeline.py --regen      # regenerate the sample dataset first
    python run_pipeline.py --csv my_sales.csv   # use your own data (same columns)
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import data_processing as dp
import database as db
import model_training as mt

logger = logging.getLogger(__name__)
REPORT_PATH = dp.DATA_DIR / "cleaning_report.json"


def run(csv_path: str | Path | None = None, regenerate: bool = False) -> dict:
    t0 = time.time()
    if regenerate:
        dp.ensure_sample_csv(force=True)
    raw = dp.load_raw_data(csv_path)
    clean, report = dp.clean_data(raw)
    if clean.empty:
        raise ValueError("No valid rows left after cleaning - check the input file.")
    db.build_database(clean)
    # Models are trained on the data exactly as stored in the database
    df = db.load_sales_from_db()
    summary = mt.train_and_save(df)
    report["eda"] = {k: v for k, v in dp.run_eda(df).items()
                     if k in ("n_products", "n_customers", "n_regions", "monthly_revenue_cv")}
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str))
    report["seconds"] = round(time.time() - t0, 1)
    return {"cleaning": report, "models": summary}


def load_cleaning_report() -> dict | None:
    return json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else None


def pipeline_is_ready() -> bool:
    """True when the database and saved models both exist and match."""
    if not (db.DB_PATH.exists() and mt.load_saved_summary()):
        return False
    try:
        return mt.models_are_current(db.load_sales_from_db())
    except Exception:
        return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    ap = argparse.ArgumentParser(description="Build database and train forecasting models.")
    ap.add_argument("--csv", help="Path to a sales CSV (default: data/sales_data.csv)")
    ap.add_argument("--regen", action="store_true", help="Regenerate the sample dataset")
    args = ap.parse_args()
    out = run(args.csv, args.regen)
    c, m = out["cleaning"], out["models"]
    print("\n=== Pipeline complete ===")
    print(f"Rows: {c['rows_raw']:,} raw -> {c['rows_clean']:,} clean "
          f"({c['duplicates_removed']:,} duplicates removed)")
    print(f"Date range: {c['date_min']} to {c['date_max']}")
    for t, info in m["targets"].items():
        print(f"Best {t} model: {info['best_model']}  (test {info['test_start']} -> {info['test_end']})")
    print(f"Done in {c['seconds']}s. Launch the dashboard with:  streamlit run app.py")
