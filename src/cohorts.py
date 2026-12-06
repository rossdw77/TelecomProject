"""
cohorts.py
----------
Which customer groups churn more, where the model ranks best, and where the
money sits. Cohorts use only what is known before scoring; bands for numeric
variables are cut on train and reused unchanged on holdout data.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Leakage audit: every column, whether it may define a cohort, and why
# ---------------------------------------------------------------------------

LEAKAGE_AUDIT = {
    "customer_id": ("no", "identifier"),
    "customer_status": ("no", "the outcome itself"),
    "churn_category": ("no", "only exists after a customer churns"),
    "churn_reason": ("no", "only exists after a customer churns"),
    "total_charges / total_revenue / other totals": ("no", "tenure x rate; replaced by per-month versions"),
    "zip_code": ("no", "dropped: high cardinality, 1,600+ levels"),
    "tenure_in_months": ("yes", "known for every active customer at scoring time"),
    "monthly_rev": ("yes", "average bill to date; known at scoring time"),
    "age, gender, married": ("yes", "account attributes"),
    "number_of_referrals": ("yes", "account history to date"),
    "service and product columns": ("yes", "current subscriptions"),
    "payment_method": ("yes", "current account setting"),
}


def leakage_audit() -> pd.DataFrame:
    return pd.DataFrame(LEAKAGE_AUDIT, index=["usable for cohorts", "why"]).T


# ---------------------------------------------------------------------------
# Bands for numeric variables (cut on train)
# ---------------------------------------------------------------------------

TENURE_BINS = [3, 12, 24, 48, 72]
TENURE_LABELS = ["4-12", "13-24", "25-48", "49-72"]
REFERRAL_BINS = [-1, 0, 2, 100]
REFERRAL_LABELS = ["0", "1-2", "3+"]


def fit_band_edges(X_train: pd.DataFrame) -> dict:
    """Quantile cut points learned on train only (revenue and age terciles)."""
    edges = {}
    for col in ["monthly_rev", "age"]:
        q = X_train[col].quantile([1 / 3, 2 / 3]).to_list()
        edges[col] = [-np.inf, *q, np.inf]
    return edges


def add_bands(X: pd.DataFrame, edges: dict) -> pd.DataFrame:
    """Banded versions of the numeric cohort candidates."""
    out = pd.DataFrame(index=X.index)
    out["tenure_band"] = pd.cut(X["tenure_in_months"], TENURE_BINS, labels=TENURE_LABELS)
    out["referral_band"] = pd.cut(X["number_of_referrals"], REFERRAL_BINS, labels=REFERRAL_LABELS)
    rev = edges["monthly_rev"]
    out["revenue_band"] = pd.cut(X["monthly_rev"], rev,
                                 labels=[f"low (<${rev[1]:.0f})", f"mid", f"high (>${rev[2]:.0f})"])
    out["age_band"] = pd.cut(X["age"], edges["age"], labels=["young", "middle", "older"])
    out["n_services"] = X["n_services"].clip(upper=6).astype(str).replace({"6": "6+"})
    return out


def cohort_frame(X: pd.DataFrame, edges: dict) -> pd.DataFrame:
    """All cohort candidates: categorical features as-is plus the banded numerics."""
    return pd.concat([X[CATEGORICAL_FEATURES], add_bands(X, edges)], axis=1)


# ---------------------------------------------------------------------------
# Screen: which variables separate churn and revenue the most (run on train)
# ---------------------------------------------------------------------------

def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Strength of association between two categoricals, 0 (none) to 1 (perfect)."""
    from scipy.stats import chi2_contingency
    table = pd.crosstab(a, b)
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def cohort_screen(cohorts: pd.DataFrame, y: pd.Series, monthly_rev: pd.Series, min_size: int = 100) -> pd.DataFrame:
    """One row per candidate variable: churn-rate spread across its levels (levels with at least
    min_size customers), Cramer's V with churn, and the highest-churn level with its share of churned revenue."""
    rows = []
    churn_rev = monthly_rev * y
    for col in cohorts.columns:
        g = pd.DataFrame({"lvl": cohorts[col].astype(str), "y": y, "crev": churn_rev}).groupby("lvl")
        stats = g.agg(n=("y", "size"), churn=("y", "mean"), crev=("crev", "sum"))
        stats = stats[stats["n"] >= min_size]
        if len(stats) < 2:
            continue
        top = stats["churn"].idxmax()
        rows.append({
            "variable": col,
            "levels": len(stats),
            "churn_min": stats["churn"].min(),
            "churn_max": stats["churn"].max(),
            "spread": stats["churn"].max() - stats["churn"].min(),
            "cramers_v": _cramers_v(cohorts[col].astype(str), y),
            "highest_churn_level": top,
            "its_share_of_churned_revenue": stats.loc[top, "crev"] / churn_rev.sum(),
        })
    return pd.DataFrame(rows).set_index("variable").sort_values("cramers_v", ascending=False)


# ---------------------------------------------------------------------------
# Report: model performance and economics within each cohort (run on holdout)
# ---------------------------------------------------------------------------

def cohort_report(cohort: pd.Series, y, p, flag, value, contrib) -> pd.DataFrame:
    """Per level of one cohort variable.

    value:   V per customer (12-month margin if saved)
    contrib: per-customer net value under the targeting rule (0 if not offered)
    value_recall = share of churners' V that received an offer (recall weighted by dollars).
    """
    d = pd.DataFrame({"lvl": cohort.astype(str).to_numpy(), "y": np.asarray(y), "p": np.asarray(p),
                      "flag": np.asarray(flag, dtype=bool), "V": np.asarray(value), "net": np.asarray(contrib)})
    rows = {}
    for lvl, g in d.groupby("lvl"):
        churn = g["y"] == 1
        rows[lvl] = {
            "customers": len(g),
            "churn_rate": churn.mean(),
            "avg_V": g["V"].mean(),
            "auc": roc_auc_score(g["y"], g["p"]) if 0 < churn.sum() < len(g) else np.nan,
            "share_offered": g["flag"].mean(),
            "precision": churn[g["flag"]].mean() if g["flag"].any() else np.nan,
            "recall": g["flag"][churn].mean() if churn.any() else np.nan,
            "value_recall": g.loc[churn & g["flag"], "V"].sum() / g.loc[churn, "V"].sum() if churn.any() else np.nan,
            "net_value": g["net"].sum(),
            "net_per_customer": g["net"].mean(),
        }
    out = pd.DataFrame(rows).T
    out["share_of_net"] = out["net_value"] / out["net_value"].sum()
    return out.astype({"customers": int})
