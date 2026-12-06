"""
evaluation.py
-------------
Ranking and calibration metrics, CV scoring on train, and the model
comparison table (CV mean on train next to the single val score).
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score, brier_score_loss, make_scorer, roc_auc_score,
)
from sklearn.model_selection import cross_validate

from src.config import TOP_FRACTION

METRIC_LABELS = {
    "roc_auc": "ROC AUC",
    "pr_auc": "PR AUC",
    "brier": "Brier",
    "top_decile_lift": "Top-decile lift",
}


def top_decile_lift(y_true, y_prob, top_fraction: float = TOP_FRACTION) -> float:
    """Churn rate in the top 10% by score, divided by the overall churn rate."""
    y_true = np.asarray(y_true)
    n_top = max(int(round(len(y_true) * top_fraction)), 1)
    top_idx = np.argsort(-np.asarray(y_prob), kind="stable")[:n_top]
    return y_true[top_idx].mean() / y_true.mean()


def score_predictions(y_true, y_prob) -> dict:
    """All four metrics for one set of predicted probabilities."""
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "top_decile_lift": top_decile_lift(y_true, y_prob),
    }


CV_SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "brier": "neg_brier_score",
    "top_decile_lift": make_scorer(top_decile_lift, response_method="predict_proba"),
}


def cv_scores(model, X, y, cv) -> dict:
    """Mean of each metric across the shared CV folds on train (Brier sign flipped back)."""
    res = cross_validate(clone(model), X, y, cv=cv, scoring=CV_SCORING, n_jobs=-1)
    out = {m: res[f"test_{m}"].mean() for m in CV_SCORING}
    out["brier"] = -out["brier"]
    return out


def fit_and_predict(models: dict, X_train, y_train, X_eval) -> tuple:
    """Fit every model on train; return (fitted models, DataFrame of P(churn) on X_eval)."""
    fitted, probs = {}, {}
    for name, model in models.items():
        fitted[name] = clone(model).fit(X_train, y_train)
        probs[name] = fitted[name].predict_proba(X_eval)[:, 1]
    return fitted, pd.DataFrame(probs, index=X_eval.index)


def comparison_table(cv_results: dict, val_probs: pd.DataFrame, y_val) -> pd.DataFrame:
    """Rows = models; columns = metric x (cv, val). Higher is better except Brier."""
    rows = {}
    for name in val_probs.columns:
        val = score_predictions(y_val, val_probs[name])
        rows[name] = {
            (METRIC_LABELS[m], src): vals[m]
            for m in METRIC_LABELS
            for src, vals in [("cv", cv_results[name]), ("val", val)]
        }
    table = pd.DataFrame(rows).T
    table.columns = pd.MultiIndex.from_tuples(table.columns, names=["metric", "data"])
    return table


# ---------------------------------------------------------------------------
# Locked model: operating point and val vs test
# ---------------------------------------------------------------------------

def classification_table(y_true, flag) -> pd.DataFrame:
    """sklearn classification report for a 0/1 flag, as a DataFrame."""
    from sklearn.metrics import classification_report
    rep = classification_report(y_true, np.asarray(flag).astype(int),
                                target_names=["Stayed", "Churned"], output_dict=True, zero_division=0)
    acc = rep.pop("accuracy")
    out = pd.DataFrame(rep).T.rename(columns={"f1-score": "f1"})
    out.loc["accuracy"] = [np.nan, np.nan, acc, out.loc["macro avg", "support"]]
    return out.astype({"support": int})


def operating_point(y_true, flag) -> dict:
    """Counts, precision, and recall for one targeting flag."""
    from sklearn.metrics import precision_score, recall_score
    flag = np.asarray(flag).astype(int)
    return {
        "flagged": int(flag.sum()),
        "share_flagged": flag.mean(),
        "precision": precision_score(y_true, flag, zero_division=0),
        "recall": recall_score(y_true, flag, zero_division=0),
    }


def locked_model_summary(results: dict) -> pd.DataFrame:
    """results: {'val': {metric: value}, 'test': {...}}. Adds a test minus val gap column."""
    out = pd.DataFrame(results)
    out["test - val"] = out["test"] - out["val"]
    return out
