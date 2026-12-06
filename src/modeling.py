"""
modeling.py
-----------
One shared preprocessor and the model builders. Every model is a full
Pipeline (preprocess + classifier), so CV folds never leak scaling or
encoding information from the held-out fold.
"""

from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, RANDOM_STATE, N_SPLITS, XGB_SEARCH_ITER,
)


def make_cv(random_state: int = RANDOM_STATE) -> StratifiedKFold:
    """The one CV splitter every model is tuned and scored with."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=random_state)


def build_preprocessor() -> ColumnTransformer:
    """Scale numerics, one-hot categoricals, drop anything not listed (explicitly)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ---------------------------------------------------------------------------
# Logistic regression
# ---------------------------------------------------------------------------

def build_logit(cv=None) -> Pipeline:
    """L2 logistic regression; the penalty strength C is picked by inner CV on log loss."""
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegressionCV(
            Cs=20, cv=cv or make_cv(), scoring="neg_log_loss", max_iter=5000,
        )),
    ])


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

XGB_PARAM_DISTRIBUTIONS = {
    "clf__max_depth": randint(2, 7),                 # 2-6
    "clf__learning_rate": loguniform(0.01, 0.3),
    "clf__n_estimators": randint(100, 801),          # 100-800
    "clf__subsample": uniform(0.6, 0.4),             # 0.6-1.0
    "clf__colsample_bytree": uniform(0.5, 0.5),      # 0.5-1.0
}


def build_xgb() -> Pipeline:
    """Untuned XGBoost pipeline; the search sets the hyperparameters."""
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])


def tune_xgb(X, y, cv=None, n_iter: int = XGB_SEARCH_ITER) -> RandomizedSearchCV:
    """Small random search scored on average precision (PR AUC). Refits the best on all of X."""
    search = RandomizedSearchCV(
        build_xgb(), XGB_PARAM_DISTRIBUTIONS, n_iter=n_iter,
        scoring="average_precision", cv=cv or make_cv(),
        random_state=RANDOM_STATE, n_jobs=-1, refit=True,
    )
    return search.fit(X, y)


def build_calibrated(base_pipeline: Pipeline, method: str, cv=None) -> CalibratedClassifierCV:
    """Wrap a tuned pipeline so its probabilities are recalibrated with inner CV (sigmoid or isotonic)."""
    return CalibratedClassifierCV(estimator=clone(base_pipeline), method=method, cv=cv or make_cv())


def best_params_table(search: RandomizedSearchCV):
    """Best XGB hyperparameters, with the clf__ prefix stripped."""
    import pandas as pd
    return pd.Series({k.replace("clf__", ""): v for k, v in search.best_params_.items()}, name="best")
