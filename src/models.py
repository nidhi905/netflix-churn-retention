"""Step 3 - Models: define, train and compare five classifiers.

LOGIC
-----
No single algorithm is best for every dataset, so five are compared on identical data:

* Logistic Regression  - simple, fast, interpretable baseline.
* Decision Tree        - human-readable rules; depth is capped to avoid memorising.
* K-Nearest Neighbors  - classifies by similarity to other customers.
* Random Forest        - many decorrelated trees averaged -> stable, gives feature importance.
* Gradient Boosting    - trees built sequentially, each fixing earlier errors -> often most accurate.

Churners are the minority (~20%). class_weight="balanced" makes a missed churner
more costly during training, which improves recall.
Each model is wrapped in Pipeline([preprocessor, classifier]) so scaling/encoding
are learned from training data only (no leakage) and the saved file accepts raw rows.
"""
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import CV_FOLDS, MODEL_PATH, RANDOM_STATE
from .evaluation import compute_metrics


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20,
                                                class_weight="balanced", random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=250, learning_rate=0.05,
                                                        max_depth=3, random_state=RANDOM_STATE),
    }


def train_and_compare(preprocessor, X_tr, X_te, y_tr, y_te):
    """Train every model, evaluate on the hold-out test set and with 5-fold CV.

    Returns (results_df, fitted_pipelines, test_probabilities).
    The best model is chosen by ROC-AUC: it measures how well the model *ranks*
    churners above non-churners at every threshold and is not distorted by class imbalance.
    """
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted, probs = [], {}, {}
    for name, model in get_models().items():
        pipe = Pipeline([("pre", clone(preprocessor)), ("clf", model)])
        pipe.fit(X_tr, y_tr)
        prob = pipe.predict_proba(X_te)[:, 1]
        row = {"Model": name, **compute_metrics(y_te, prob)}
        # CV on training data only -> checks the score is stable, not a lucky split
        cv_pipe = Pipeline([("pre", clone(preprocessor)), ("clf", clone(model))])
        row["CV ROC-AUC"] = cross_val_score(cv_pipe, X_tr, y_tr, cv=skf, scoring="roc_auc").mean()
        rows.append(row)
        fitted[name], probs[name] = pipe, prob
    results = pd.DataFrame(rows).set_index("Model").round(4)
    return results, fitted, probs


def save_model(pipe, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)


def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.train` first.")
    return joblib.load(path)
