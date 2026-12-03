"""Command-line entry point:  python -m src.train [--data path.csv] [--n-rows 5000]

Runs the complete workflow and writes data, model, charts and results.json.
"""
import argparse
import json

from . import config as C
from .data import generate_dataset, load_data
from .features import build_preprocessor, split_xy, train_test
from .dashboard import build_payload, write_dashboard
from .models import save_model, train_and_compare
from .retention import roi_simulation, score_dataframe, segment_customers
from .viz import business_plots, eda_plots, model_plots


def run(data_path=None, n_rows=5000) -> dict:
    # 1. DATA ---------------------------------------------------------------
    if data_path:
        df = load_data(data_path)
    else:
        df = generate_dataset(n_rows)
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(C.RAW_DATA_PATH, index=False)
    print(f"[1/6] data ready: {df.shape[0]} rows, {df.shape[1]} columns, churn rate {df.churn.mean():.1%}")

    # 2. EDA ----------------------------------------------------------------
    eda_plots(df)
    print("[2/6] EDA charts saved")

    # 3. FEATURES + SPLIT ----------------------------------------------------
    X, y = split_xy(df)
    X_tr, X_te, y_tr, y_te = train_test(X, y)
    pre, num_cols, cat_cols = build_preprocessor(X)
    print(f"[3/6] split {len(X_tr)} train / {len(X_te)} test; {len(num_cols)} numeric + {len(cat_cols)} categorical features")

    # 4. MODELS ---------------------------------------------------------------
    results, fitted, probs = train_and_compare(pre, X_tr, X_te, y_tr, y_te)
    best = results["ROC-AUC"].idxmax()
    best_pred = (probs[best] >= 0.5).astype(int)
    top = model_plots(results, y_te, probs, best, best_pred, fitted)
    print("[4/6] model comparison:\n" + results.to_string())
    print(f"      best model by ROC-AUC: {best}")

    # 5. SCORING + RETENTION ---------------------------------------------------
    scored = score_dataframe(fitted[best], df, X)
    scored = segment_customers(scored)
    business_plots(scored)
    roi = roi_simulation(scored)
    scored.to_csv(C.SCORED_DATA_PATH, index=False)
    save_model(fitted[best])
    print(f"[5/6] scored customers; high-risk={roi['high_count']}, campaign net gain=${roi['net_gain']:,.2f}")

    # 5b. INTERACTIVE DASHBOARD -------------------------------------------------
    payload = build_payload(scored, results, y_te, probs, best, best_pred, top, fitted)
    path = write_dashboard(payload)
    write_dashboard(payload, C.ROOT / "docs" / "index.html")   # copy served by GitHub Pages
    print(f"      dashboard written to {path} (and docs/index.html for GitHub Pages)")

    # 6. RESULTS FILE -----------------------------------------------------------
    out = {
        "rows": int(len(df)), "churn_rate": float(df.churn.mean()), "best_model": best,
        "metrics": results.reset_index().to_dict(orient="records"),
        "top_features": top.round(4).to_dict(),
        "risk_counts": scored["risk"].value_counts().to_dict(),
        "roi": roi,
    }
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULTS_PATH.write_text(json.dumps(out, indent=2, default=str))
    print(f"[6/6] results written to {C.RESULTS_PATH}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the churn model and generate all outputs.")
    ap.add_argument("--data", help="Path to a real CSV with the required columns (optional).")
    ap.add_argument("--n-rows", type=int, default=5000, help="Rows of demo data to generate.")
    a = ap.parse_args()
    run(a.data, a.n_rows)
