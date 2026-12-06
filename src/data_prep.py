"""
data_prep.py
------------
Loading, cleaning, structural-missing fill, feature engineering, and the
one-time train/val/test split. Functions return new frames and never mutate
their input.
"""

import re
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_FILE, RANDOM_STATE, TEST_SIZE, VAL_SIZE,
    TARGET, STATUS_COL, STATUS_MAP, TENURE_COL, MIN_TENURE,
    SERVICE_DEPENDENT_COLS, NO_SERVICE_LABEL, SERVICE_COLS,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, FEATURES, SIDE_COLS, LEAKY_OR_ID_COLS,
)


# ---------------------------------------------------------------------------
# Load and clean
# ---------------------------------------------------------------------------

def load_raw(path: str = RAW_DATA_FILE) -> pd.DataFrame:
    """Read the raw customer CSV."""
    return pd.read_csv(path)


def to_snake_case(name: str) -> str:
    """'Avg Monthly GB Download' -> 'avg_monthly_gb_download'."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Snake-case the columns and add the 0/1 target (NaN for Joined)."""
    out = df.rename(columns=to_snake_case)
    out[TARGET] = out[STATUS_COL].map(STATUS_MAP)
    return out


def filter_population(df: pd.DataFrame, min_tenure: int = MIN_TENURE) -> pd.DataFrame:
    """Drop Joined (no outcome) and customers below min_tenure (churners by construction)."""
    has_outcome = df[TARGET].notna()
    established = df[TENURE_COL] >= min_tenure
    out = df.loc[has_outcome & established].copy()
    out[TARGET] = out[TARGET].astype(int)

    print(f"Raw rows:                         {len(df):,}")
    print(f"Dropped, Joined (no outcome):     {(~has_outcome).sum():,}")
    print(f"Dropped, churners tenure < {min_tenure}:     {(has_outcome & ~established).sum():,}")
    print(f"Modeling population:              {len(out):,}  (churn rate {out[TARGET].mean():.1%})")
    return out


# ---------------------------------------------------------------------------
# Structural missingness
# ---------------------------------------------------------------------------

def structural_missing_check(df: pd.DataFrame) -> pd.DataFrame:
    """Share of NaN in each child column, split by whether the parent service is Yes or No."""
    rows = []
    for parent, children in SERVICE_DEPENDENT_COLS.items():
        for child in children:
            nan_share = df[child].isna().groupby(df[parent]).mean()
            rows.append({
                "parent": parent,
                "column": child,
                "nan_count": int(df[child].isna().sum()),
                "nan_share_if_service_yes": nan_share.get("Yes", float("nan")),
                "nan_share_if_service_no": nan_share.get("No", float("nan")),
            })
    return pd.DataFrame(rows)


def fill_structural_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Categoricals become 'No service', numerics become 0. Fails if any feature NaN remains."""
    out = df.copy()
    for children in SERVICE_DEPENDENT_COLS.values():
        for col in children:
            if pd.api.types.is_numeric_dtype(out[col]):
                out[col] = out[col].fillna(0)
            else:
                out[col] = out[col].fillna(NO_SERVICE_LABEL)
    raw_feature_cols = [c for c in FEATURES if c in out.columns]
    leftover = out[raw_feature_cols].isna().sum()
    assert leftover.sum() == 0, f"Unexpected NaNs remain:\n{leftover[leftover > 0]}"
    return out


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-month versions of the cumulative totals, plus a service count."""
    out = df.copy()
    tenure = out[TENURE_COL]   # >= MIN_TENURE after filtering, so no divide-by-zero
    out["monthly_rev"] = out["total_revenue"] / tenure
    out["refunds_per_month"] = out["total_refunds"] / tenure
    out["extra_data_per_month"] = out["total_extra_data_charges"] / tenure
    out["n_services"] = (out[SERVICE_COLS] == "Yes").sum(axis=1)
    return out


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

@dataclass
class Split:
    """One partition: features, target, and side columns sharing the same index."""
    X: pd.DataFrame
    y: pd.Series
    side: pd.DataFrame


def split_data(df: pd.DataFrame, random_state: int = RANDOM_STATE) -> dict:
    """Stratified 60/20/20 train/val/test, done once. Returns {'train', 'val', 'test'} -> Split."""
    assert not set(FEATURES) & set(LEAKY_OR_ID_COLS), "Leaky or ID column in FEATURES"

    train_idx, temp_idx = train_test_split(
        df.index, test_size=TEST_SIZE + VAL_SIZE,
        stratify=df[TARGET], random_state=random_state,
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=TEST_SIZE / (TEST_SIZE + VAL_SIZE),
        stratify=df.loc[temp_idx, TARGET], random_state=random_state,
    )
    return {
        name: Split(
            X=df.loc[idx, FEATURES].copy(),
            y=df.loc[idx, TARGET].copy(),
            side=df.loc[idx, SIDE_COLS].copy(),
        )
        for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]
    }


def split_summary(splits: dict) -> pd.DataFrame:
    """Rows, columns, churners and churn rate for each split."""
    return pd.DataFrame([
        {
            "split": name,
            "rows": len(s.y),
            "features": s.X.shape[1],
            "churners": int(s.y.sum()),
            "churn_rate": round(s.y.mean(), 4),
        }
        for name, s in splits.items()
    ]).set_index("split")


def feature_lists() -> pd.DataFrame:
    """The final numeric and categorical features, side by side."""
    n = max(len(NUMERIC_FEATURES), len(CATEGORICAL_FEATURES))
    pad = lambda xs: xs + [""] * (n - len(xs))
    return pd.DataFrame({"numeric": pad(NUMERIC_FEATURES), "categorical": pad(CATEGORICAL_FEATURES)})
