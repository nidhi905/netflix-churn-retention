# Methodology – every step and the logic behind it

## 0. The business problem
A streaming subscriber can cancel in one click. Winning a new customer costs several times more than keeping one, so the goal is to **find customers likely to leave *before* they do, and act on the right cause at the right cost**.
This is a *binary classification* problem (`churn` = 1/0) followed by a *decision* problem (what to do about it).

## 1. Data (`src/data.py`)
**What:** one row per customer, 17 features + `customer_id` + target `churn`.
**Feature groups and why they matter**
| Group | Columns | Reasoning |
|---|---|---|
| Engagement | `avg_watch_hours_week`, `genre_diversity`, `recommendation_click_rate`, `downloads_per_month` | Low usage = low perceived value |
| Recency | `last_login_days` | Inactivity is the earliest warning sign |
| Relationship | `tenure_months`, `num_profiles` | Long-standing / shared accounts are sticky |
| Money | `subscription_type`, `monthly_fee`, `payment_method`, `discount_used`, `payment_failures` | Price sensitivity and *involuntary* churn (failed cards) |
| Service | `support_tickets` | Many tickets = frustration |
| Demographics | `age`, `gender`, `country`, `primary_device` | Context, weaker signals |

**Why a generator?** Real company data is private. `generate_dataset` draws features from realistic distributions (gamma/exponential for right-skewed usage) and draws churn from a logistic formula (`sigmoid(z)`) plus interaction effects (e.g., low watch time *and* long inactivity). Because the true rule is known, the pipeline can be tested end to end. `validate_dataframe`/`load_data` let you plug in a real CSV safely (missing columns, non-binary target, duplicate IDs all raise clear errors).

## 2. Exploratory analysis (`src/viz.py::eda_plots`)
Each chart answers one question:
1. *Is churn imbalanced?* → yes (~21 %), so accuracy alone is unreliable.
2. *Which plan churns most?* → Premium (high price, high expectations, and the most revenue lost per churner).
3. *When do people leave?* → first 6 months (onboarding problem).
4. *What does inactivity do?* → churn climbs steeply after 2+ weeks without login.
5. *Do payment failures matter?* → strongly (involuntary churn, fixable).
6. *Watch time?* → churners are concentrated at low hours.
7. *Correlations?* → individually moderate ⇒ a multi-feature model is needed.

## 3. Features & split (`src/features.py`)
* **Drop `customer_id`** – an identifier carries no behaviour and would let a tree memorise customers.
* **Stratified 80/20 split** – both sets keep the same churn share, so the test score is trustworthy.
* **StandardScaler (numeric)** – puts hours (0–45) and fees (9–18) on one scale; essential for KNN and Logistic Regression.
* **OneHotEncoder (categorical)** – turns `country="India"` into 0/1 columns; `handle_unknown="ignore"` prevents crashes on new categories.
* **Everything inside a `Pipeline`** – the scaler/encoder statistics are learned from *training data only* (no leakage) and are stored with the model, so predicting needs only a raw row.

## 4. Models (`src/models.py`)
| Model | Idea | Why included |
|---|---|---|
| Logistic Regression | weighted sum → sigmoid | fast, interpretable baseline |
| Decision Tree (depth 6) | yes/no questions | readable rules; depth cap prevents overfitting |
| KNN (k = 15) | vote of 15 most similar customers | distance-based contrast |
| Random Forest (300 trees) | average of many decorrelated trees | robust; gives feature importance |
| Gradient Boosting (250 trees, lr 0.05) | trees fix previous errors | captures interactions; usually most accurate |

`class_weight="balanced"` (LR, Tree, RF) penalises missing a churner more, raising recall.
**Selection:** best **ROC-AUC** (ranking quality at every threshold, unaffected by imbalance). **5-fold stratified CV** on the training set confirms the score is stable (CV AUC ≈ test AUC → no overfitting).

## 5. Evaluation (`src/evaluation.py`)
* **Precision** = of flagged customers, how many truly leave (cost: wasted offers).
* **Recall** = of real churners, how many we catch (cost: lost revenue).
* **F1** = balance of the two. **ROC-AUC** = threshold-free ranking.
Reading the results: KNN has high precision but recall ≈ 0.20 – it misses most churners, so it is unsuitable. Logistic Regression catches 80 % of churners but raises more false alarms. The business can move the 0.5 threshold depending on how expensive an offer is compared with a lost customer.

## 6. Retention optimisation (`src/retention.py`)
1. **Risk tier:** p ≥ 0.60 High, 0.30–0.60 Medium, else Low (thresholds in `config.py`).
2. **Action rules (priority order):** payment failures ≥ 2 → payment-recovery reminder (fixable involuntary churn); inactive ≥ 20 days → re-engagement email; tickets ≥ 3 → care call-back; otherwise targeted discount. Low risk → loyalty rewards (don't waste discounts on safe customers).
3. **Segmentation:** K-Means (k = 4) on standardised tenure, watch time, recency, fee and churn probability; clusters named by average risk (e.g., *At-Risk Low Engagers*).
4. **ROI:** `cost = offers × cost_per_offer`; `saved = Σ monthly_fee × months × success_rate` for High-risk customers; `net = saved − cost`. Assumptions are editable in the dashboard.

## 7. Dashboard (`app/streamlit_app.py`)
Four pages – Overview (KPIs, comparison, charts), Predict a customer (form → probability, tier, action), High-risk customers (filter + CSV download), ROI simulator (sliders). The app calls only `src/` functions.

## 8. Testing (`tests/test_churn.py`)
14 tests: data shape/validity/reproducibility, bad-data rejection, stratification, feature types, tier boundaries, rule priority, ROI arithmetic (hand-computed), all five models beat random, scoring ranges, risky > loyal probability, and **unseen category does not crash**, and the browser scorer matches scikit-learn.

## 9. Honest limitations
* Synthetic demo data – performance on real data will differ; retrain and re-validate.
* Tier-wise churn rates are computed on all rows (incl. training) – optimistic; use the test-set table.
* One snapshot per customer (no time series); offer success rate is an assumption.

## 10. How to describe it on a resume (truthfully)
* *Built an end-to-end churn prediction and retention-optimization system in Python (scikit-learn, Pandas, Streamlit): compared 5 classifiers with stratified cross-validation, reaching ROC-AUC 0.87 on a held-out test set (demo dataset).*
* *Designed leak-free preprocessing pipelines, risk tiers, K-Means customer segments and a rule-based retention recommender with an ROI simulator.*
* *Shipped a Streamlit dashboard, 13 automated tests and a GitHub Actions CI workflow.*
Say "synthetic/demo data" in interviews unless you swap in a real dataset.
