# 🎬 Netflix Customer Churn Analytics & Retention Optimization

End-to-end machine-learning project that **predicts which streaming subscribers are about to cancel**, explains **why**, and recommends **which retention action to take and whether it is worth the money**.

> **Data note:** real Netflix customer data is confidential, so the repo generates a 5,000-customer dataset in the structure of public Netflix churn datasets (`src/data.py`). Results below are from that demo data. To use real data run `python -m src.train --data your.csv` (required columns are listed in `src/config.py`).

![Model comparison](reports/figures/08_model_comparison.png)

## 📊 Interactive dashboard (no server needed)
`python -m src.train` also writes **`reports/dashboard.html`** - open it in any browser. Six tabs:
**Overview** (KPIs, churn by plan / tenure / inactivity / payment failures / country) · **Churn drivers** (feature importance, correlations) ·
**Models** (metrics table, grouped bars, ROC curves, confusion matrix) · **Retention** (risk tiers, segments, recommended actions, live ROI simulator) ·
**High-risk customers** (filterable table with the action per customer) · **What-if predictor** (change a profile, see the risk move).
Static PNG versions of all charts are in `reports/figures/`. A Streamlit version (`app/streamlit_app.py`) is also included.

## What it does
| Stage | What happens | Code |
|---|---|---|
| 1. Data | Generate demo data or load + validate a CSV | `src/data.py` |
| 2. EDA | 7 charts: churn vs plan, tenure, inactivity, payment failures, watch time, correlations | `src/viz.py` |
| 3. Features | Scaling + one-hot encoding inside a leak-free `Pipeline` | `src/features.py` |
| 4. Models | Logistic Regression, Decision Tree, KNN, Random Forest, Gradient Boosting, 5-fold CV | `src/models.py` |
| 5. Retention | Risk tiers, rule-based actions, K-Means segments, ROI simulation | `src/retention.py` |
| 6. App | Streamlit dashboard: overview, single-customer prediction, high-risk list, ROI simulator | `app/streamlit_app.py` |

## Results (demo data, 20 % hold-out test set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | 5-fold CV AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.771 | 0.482 | 0.801 | 0.602 | 0.871 | 0.857 |
| Decision Tree | 0.729 | 0.426 | 0.732 | 0.538 | 0.794 | 0.792 |
| K-Nearest Neighbors | 0.811 | 0.721 | 0.204 | 0.318 | 0.795 | 0.794 |
| Random Forest | 0.823 | 0.584 | 0.630 | 0.606 | 0.866 | 0.859 |
| **Gradient Boosting** | **0.838** | **0.673** | 0.486 | 0.565 | **0.872** | 0.857 |

* Top churn drivers (Random Forest importance): weekly watch hours, days since last login, tenure, payment failures, recommendation click rate.
* Churn is highest in the first 6 months and after 30+ days of inactivity.
* Campaign simulation (assumptions: $3.50/offer, 30 % success, 12 months saved): 531 high-risk customers → cost $1,858.50, revenue saved $26,764.88, **net gain $24,906.38**.
* Tier-wise churn rates are measured on all records (including training rows) so they are optimistic; the table above is the unbiased test-set result.

## Quick start
```bash
git clone https://github.com/<your-username>/netflix-churn-retention.git
cd netflix-churn-retention
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                    # generates data, trains models, saves charts + model (~1 min)
pytest -q                              # 14 tests
open reports/dashboard.html            # the interactive dashboard (double-click on Windows)
streamlit run app/streamlit_app.py     # opens the dashboard in your browser
```

## Project structure
```
netflix-churn-retention/
├── src/                 # all logic (importable, testable)
│   ├── config.py        # paths, thresholds, business assumptions
│   ├── data.py          # data generation / loading / validation
│   ├── features.py      # preprocessing + stratified split
│   ├── models.py        # 5 models, training, cross-validation, save/load
│   ├── evaluation.py    # metrics
│   ├── retention.py     # risk tiers, actions, segmentation, ROI
│   ├── viz.py           # charts
│   └── train.py         # CLI: runs the whole workflow
├── app/streamlit_app.py # dashboard (no ML logic inside)
├── tests/test_churn.py  # unit + end-to-end tests
├── data/                # generated CSVs
├── reports/             # results.json + figures/
├── docs/METHODOLOGY.md  # every step and the reasoning behind it
└── .github/workflows/ci.yml
```

## Design decisions (interview talking points)
* **Pipeline + ColumnTransformer** → scaler/encoder fitted on train only (no data leakage); saved model accepts raw rows.
* **ROC-AUC for model selection** + precision/recall/F1 because only ~21 % of customers churn; accuracy alone is misleading.
* **`class_weight="balanced"`** to make missed churners costlier during training.
* **Probability → tier → action**: the output is a decision, not just a score; actions follow the *cause* of risk.
* **ROI simulator** with adjustable assumptions so the business can see if a campaign pays off.
* **Logic outside the UI** → the dashboard only calls `src/` functions, which are unit-tested.

## Limitations & next steps
Demo data is synthetic; single-snapshot features (no time series); action success rate is an assumption. Next: real dataset, SHAP explanations, uplift modelling, XGBoost/LightGBM tuning, scheduled batch scoring, Docker deployment.

## Author
Nidhi Singh · BCA (AI/ML), AKS University, Satna · MIT License
