"""
test_design.py
--------------
Sizing the randomized offer test that estimates the save rate.
Analytic sample size for two proportions, and a bootstrap simulation that
resamples real holdout customers (with their real outcomes) to estimate power.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def required_n_per_arm(base_rate: float, save_rate: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Customers per arm to detect control churn base_rate vs treated churn base_rate x (1 - save_rate)."""
    p1, p2 = base_rate, base_rate * (1 - save_rate)
    z_a, z_b = norm.ppf(1 - alpha / 2), norm.ppf(power)
    p_bar = (p1 + p2) / 2
    n = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p1 - p2) ** 2
    return int(np.ceil(n))


def decile_of(p) -> np.ndarray:
    """Score decile, 1 = riskiest."""
    ranks = pd.Series(np.asarray(p)).rank(method="first", ascending=False)
    return pd.qcut(ranks, 10, labels=range(1, 11)).astype(int).to_numpy()


def sizing_table(p, y, top_deciles=(1, 2, 3), save_rates=(0.10, 0.20, 0.25)) -> pd.DataFrame:
    """Churn rate in the top k deciles and the n per arm needed for each save rate."""
    dec, y = decile_of(p), np.asarray(y)
    rows = []
    for k in top_deciles:
        base = y[dec <= k].mean()
        row = {"population": f"top {k} decile{'s' if k > 1 else ''}", "churn_rate": base}
        for s in save_rates:
            row[f"n per arm, save {s:.0%}"] = required_n_per_arm(base, s)
        rows.append(row)
    return pd.DataFrame(rows).set_index("population")


def simulate_power(y_pool, strata, save_rate: float, n_per_arm: int,
                   n_sims: int = 1000, alpha: float = 0.05, seed: int = 42) -> float:
    """Share of simulated tests that detect the effect.

    Each simulation draws 2 x n_per_arm customers with replacement from the pool (real outcomes),
    randomizes offer vs no offer within each stratum (score decile), cancels each treated churn
    with probability save_rate, and runs a two-sided two-proportion z-test.
    """
    rng = np.random.default_rng(seed)
    y_pool, strata = np.asarray(y_pool), np.asarray(strata)
    detected = 0
    for _ in range(n_sims):
        idx = rng.integers(0, len(y_pool), size=2 * n_per_arm)
        y, st = y_pool[idx], strata[idx]
        # stratified randomization: shuffle within stratum, alternate offer / no offer
        order = np.lexsort((rng.random(len(idx)), st))
        treat = np.zeros(len(idx), dtype=bool)
        treat[order[::2]] = True
        churn = y.copy()
        churn[treat & (rng.random(len(idx)) < save_rate)] = 0
        p_c, p_t = churn[~treat].mean(), churn[treat].mean()
        n_c, n_t = (~treat).sum(), treat.sum()
        pooled = churn.mean()
        se = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
        z = (p_c - p_t) / se if se > 0 else 0.0
        detected += 2 * (1 - norm.cdf(abs(z))) < alpha and p_t < p_c
    return detected / n_sims


def power_curve(y_pool, strata, save_rates, n_grid, n_sims: int = 1000) -> pd.DataFrame:
    """Simulated power for every save rate x n per arm."""
    rows = [{"save_rate": s, "n_per_arm": n, "power": simulate_power(y_pool, strata, s, n, n_sims)}
            for s in save_rates for n in n_grid]
    return pd.DataFrame(rows)
