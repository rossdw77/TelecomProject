"""
economics.py
------------
Turns churn probabilities into dollars. A Scenario holds the business
assumptions; net_value scores any targeting flag under a scenario; the rule
functions (threshold, expected value, top-k) produce flags to compare.

Accounting, per customer:
    flagged churner      value = save_rate x V     cost = offer_cost
    flagged non-churner  value = 0                 cost = redemption_rate x offer_cost
    not flagged          0 (lost revenue from missed churners is the baseline, not a model cost)
where V = monthly_rev x margin x horizon.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    HORIZON_MONTHS, OFFER_COST, FP_REDEMPTION_RATE, BY_REASON,
    SAVE_RATE_BY_CATEGORY, SAVE_RATE_BY_OTHER_REASON, THRESHOLDS, TOP_K_FRACTIONS,
)


# ---------------------------------------------------------------------------
# Scenario and per-customer inputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Scenario:
    """One set of business assumptions. save_rate is a float or BY_REASON."""
    margin: float
    save_rate: object
    offer_cost: float = OFFER_COST
    redemption_rate: float = FP_REDEMPTION_RATE
    horizon: int = HORIZON_MONTHS

    @property
    def label(self) -> str:
        s = "by reason" if self.save_rate == BY_REASON else f"{self.save_rate:.0%} flat"
        return f"margin {self.margin:.0%}, save {s}"


def customer_value(side: pd.DataFrame, scn: Scenario) -> np.ndarray:
    """V: margin dollars a saved customer is worth over the horizon."""
    return side["monthly_rev"].to_numpy() * scn.margin * scn.horizon


def save_rates(side: pd.DataFrame, scn: Scenario) -> np.ndarray:
    """Save rate per customer. Flat: one number. By reason: from churn category,
    or churn reason inside "Other". Non-churners get 0 (they never produce saved value)."""
    if scn.save_rate != BY_REASON:
        return np.full(len(side), float(scn.save_rate))
    cat, reason = side["churn_category"], side["churn_reason"]
    s = cat.map(SAVE_RATE_BY_CATEGORY)
    is_other = cat == "Other"
    s[is_other] = reason[is_other].map(SAVE_RATE_BY_OTHER_REASON)
    unmapped = cat.notna() & s.isna()
    assert not unmapped.any(), f"Churners with no save rate: {side.loc[unmapped, ['churn_category', 'churn_reason']].drop_duplicates()}"
    return s.fillna(0).to_numpy(dtype=float)


def average_save_rate(side: pd.DataFrame, y: pd.Series, scn: Scenario) -> float:
    """The save rate used for targeting, when the churn reason is not yet known.
    By reason: mean over churners in the data passed in (use train, i.e. history)."""
    if scn.save_rate != BY_REASON:
        return float(scn.save_rate)
    return float(save_rates(side, scn)[y.to_numpy() == 1].mean())


def break_even_probability(V, s: float, scn: Scenario):
    """p* where expected value of an offer is zero: r*c / (s*V - c + r*c). Above 1 means never worth it."""
    c, r = scn.offer_cost, scn.redemption_rate
    denom = s * np.asarray(V) - c + r * c
    return np.where(denom > 0, r * c / np.where(denom > 0, denom, 1), np.inf)


# ---------------------------------------------------------------------------
# Core: score one targeting flag
# ---------------------------------------------------------------------------

def net_value(flag, y, side: pd.DataFrame, scn: Scenario) -> dict:
    """Saved value, offer spend, net value, and counts for a boolean flag."""
    flag = np.asarray(flag, dtype=bool)
    churn = np.asarray(y) == 1
    tp, fp = flag & churn, flag & ~churn
    saved = float((save_rates(side, scn) * customer_value(side, scn))[tp].sum())
    spend = float(tp.sum() * scn.offer_cost + fp.sum() * scn.redemption_rate * scn.offer_cost)
    return {
        "flagged": int(flag.sum()),
        "churners_flagged": int(tp.sum()),
        "non_churners_flagged": int(fp.sum()),
        "saved_value": round(saved),
        "offer_spend": round(spend),
        "net_value": round(saved - spend),
    }


# ---------------------------------------------------------------------------
# Targeting rules
# ---------------------------------------------------------------------------

def threshold_sweep(p, y, side, scn: Scenario, thresholds=THRESHOLDS) -> pd.DataFrame:
    """Net value at every probability threshold (flag if p >= t)."""
    p = np.asarray(p)
    rows = [{"threshold": t, **net_value(p >= t, y, side, scn)} for t in thresholds]
    return pd.DataFrame(rows).set_index("threshold")


def expected_value(p, side, scn: Scenario, s_avg: float) -> np.ndarray:
    """EV_i = p_i (s V_i - c) - (1 - p_i) r c, using the average save rate."""
    p = np.asarray(p)
    V = customer_value(side, scn)
    c, r = scn.offer_cost, scn.redemption_rate
    return p * (s_avg * V - c) - (1 - p) * r * c


def top_k_flag(score, fraction: float) -> np.ndarray:
    """Flag the top `fraction` of customers by score (budget constraint)."""
    score = np.asarray(score)
    k = int(round(len(score) * fraction))
    flag = np.zeros(len(score), dtype=bool)
    flag[np.argsort(-score, kind="stable")[:k]] = True
    return flag


def compare_rules(p, y, side, scn: Scenario, s_avg: float) -> pd.DataFrame:
    """Every targeting rule for one model under one scenario, plus both baselines."""
    n = len(y)
    ev = expected_value(p, side, scn, s_avg)
    sweep = threshold_sweep(p, y, side, scn)
    best_t = sweep["net_value"].idxmax()

    rules = {
        "Target nobody": np.zeros(n, dtype=bool),
        "Target everyone": np.ones(n, dtype=bool),
        f"Best threshold ({best_t:.2f})": np.asarray(p) >= best_t,
        "EV > 0": ev > 0,
    }
    for f in TOP_K_FRACTIONS:
        rules[f"Top {f:.0%} by probability"] = top_k_flag(p, f)
        rules[f"Top {f:.0%} by EV"] = top_k_flag(ev, f)
    return pd.DataFrame({name: net_value(flag, y, side, scn) for name, flag in rules.items()}).T


def best_by_model(probs: pd.DataFrame, y, side, scn: Scenario, s_avg: float) -> pd.DataFrame:
    """Best-threshold and EV-rule net value for each model under one scenario."""
    rows = {}
    for name in probs.columns:
        sweep = threshold_sweep(probs[name], y, side, scn)
        ev_flag = expected_value(probs[name], side, scn, s_avg) > 0
        rows[name] = {
            "best_threshold": sweep["net_value"].idxmax(),
            "best_threshold_net": sweep["net_value"].max(),
            "ev_rule_net": net_value(ev_flag, y, side, scn)["net_value"],
            "ev_rule_flagged": int(ev_flag.sum()),
        }
    return pd.DataFrame(rows).T.astype({"best_threshold_net": int, "ev_rule_net": int, "ev_rule_flagged": int})


# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------

def sensitivity_grid(probs, y, side, save_scenarios, margins, s_avg_by_reason: float) -> pd.DataFrame:
    """Long table: one row per (save scenario, margin, model) with best-threshold and EV-rule net value."""
    rows = []
    for s in save_scenarios:
        for m in margins:
            scn = Scenario(margin=m, save_rate=s)
            s_avg = s_avg_by_reason if s == BY_REASON else float(s)
            res = best_by_model(probs, y, side, scn, s_avg)
            everyone = net_value(np.ones(len(y), dtype=bool), y, side, scn)["net_value"]
            for model, r in res.iterrows():
                rows.append({"save_rate": s, "margin": m, "model": model,
                             "target_everyone": everyone, **r.to_dict()})
    return pd.DataFrame(rows)


def winner_table(grid: pd.DataFrame, value_col: str = "best_threshold_net") -> pd.DataFrame:
    """Rows = save scenario, columns = margin; each cell '$net  (winning model)'.
    Also returns the spread between best and worst model, to show how much the choice matters."""
    def fmt_save(s):
        return "by reason" if s == BY_REASON else f"{s:.0%}"

    def cell(g):
        best = g.loc[g[value_col].idxmax()]
        if best[value_col] <= 0:
            return "$0  target nobody"
        spread = g[value_col].max() - g[value_col].min()
        return f"${best[value_col]:,.0f}  {best['model']}  (spread ${spread:,.0f})"

    out = grid.groupby(["save_rate", "margin"], sort=False).apply(cell, include_groups=False).unstack("margin")
    out.index = [fmt_save(s) for s in out.index]
    out.columns = [f"margin {m:.0%}" for m in out.columns]
    out.index.name = "save rate"
    return out


def ranking_flat_vs_reason(probs, y, side, margin: float, s_avg_by_reason: float) -> pd.DataFrame:
    """Same average save rate, two distributions: flat for everyone vs by churn reason.
    Shows whether WHO is saveable (not how many) changes the model ranking."""
    flat = Scenario(margin=margin, save_rate=round(s_avg_by_reason, 4))
    reason = Scenario(margin=margin, save_rate=BY_REASON)
    a = best_by_model(probs, y, side, flat, s_avg_by_reason)
    b = best_by_model(probs, y, side, reason, s_avg_by_reason)
    out = pd.DataFrame({
        "flat: best threshold": a["best_threshold_net"],
        "flat: EV rule": a["ev_rule_net"],
        "by reason: best threshold": b["best_threshold_net"],
        "by reason: EV rule": b["ev_rule_net"],
    }).astype(int)
    for col in list(out.columns):
        out[col.replace(":", " rank:")] = out[col].rank(ascending=False).astype(int)
    return out


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def assumptions_table() -> pd.Series:
    """The cost assumptions as one readable table (values live in config)."""
    from src.config import MARGINS, FLAT_SAVE_RATES
    reason = {**SAVE_RATE_BY_CATEGORY, **SAVE_RATE_BY_OTHER_REASON}
    return pd.Series({
        "Horizon": f"{HORIZON_MONTHS} months",
        "Margin": ", ".join(f"{m:.0%}" for m in MARGINS),
        "Offer cost": f"${OFFER_COST} per redeemed offer",
        "Redemption, non-churners": f"{FP_REDEMPTION_RATE:.0%} (churners 100%)",
        "Save rate, flat": ", ".join(f"{s:.0%}" for s in FLAT_SAVE_RATES),
        "Save rate, by reason": ", ".join(f"{k} {v:.0%}" for k, v in reason.items()),
        "Customer value V": "monthly_rev x margin x horizon",
    }, name="assumption")


def value_snapshot(side, scn: Scenario, s: float) -> pd.Series:
    """Average V, s*V, break-even probability for the average customer, and share of customers
    for whom an offer can ever pay (s*V > c)."""
    V = customer_value(side, scn)
    return pd.Series({
        "avg V ($)": round(V.mean(), 1),
        "avg s x V ($)": round(s * V.mean(), 1),
        "break-even p, avg customer": round(float(break_even_probability(V.mean(), s, scn)), 3),
        "share where an offer can pay": round(float((s * V > scn.offer_cost).mean()), 3),
    })


def save_rate_by_risk(p, y, side, n_groups: int = 3) -> pd.DataFrame:
    """Among churners: average by-reason save rate within risk groups of the model score.
    Flat means reason and risk are unrelated; falling means the riskiest are the least saveable."""
    churn = np.asarray(y) == 1
    s = save_rates(side, Scenario(margin=0, save_rate=BY_REASON))[churn]
    groups = pd.qcut(np.asarray(p)[churn], n_groups, labels=["low", "mid", "high"][:n_groups] if n_groups == 3 else None)
    return (pd.DataFrame({"risk_group": groups, "save_rate": s})
            .groupby("risk_group", observed=True)["save_rate"].agg(avg_save_rate="mean", churners="size"))


def add_recall_precision(sweep: pd.DataFrame, y) -> pd.DataFrame:
    """Add recall and precision columns to a threshold_sweep result."""
    out = sweep.copy()
    out["recall"] = out["churners_flagged"] / int(np.asarray(y).sum())
    out["precision"] = out["churners_flagged"] / out["flagged"].where(out["flagged"] > 0)
    return out


def ev_rule_across_scenarios(sets: dict, save_scenarios, margin: float, s_avg_by_reason: float) -> pd.DataFrame:
    """EV > 0 net value for each save scenario (rows) and each data set (columns).
    sets: {name: (y, p, side)}, e.g. {'val': (...), 'test': (...)}."""
    rows = {}
    for s in save_scenarios:
        scn = Scenario(margin=margin, save_rate=s)
        s_target = s_avg_by_reason if s == BY_REASON else float(s)
        rows[scn.label] = {
            name: net_value(expected_value(p, side, scn, s_target) > 0, y, side, scn)["net_value"]
            for name, (y, p, side) in sets.items()
        }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Impact at scale: per-customer contributions, bootstrap, and the value ladder
# ---------------------------------------------------------------------------

def customer_contribution(flag, y, side, scn: Scenario) -> np.ndarray:
    """Net value each customer adds under a flag. Sums to net_value(...)['net_value']."""
    flag = np.asarray(flag, dtype=bool)
    churn = np.asarray(y) == 1
    gain = save_rates(side, scn) * customer_value(side, scn)
    return np.where(flag & churn, gain - scn.offer_cost,
                    np.where(flag & ~churn, -scn.redemption_rate * scn.offer_cost, 0.0))


def bootstrap_mean(x, n_boot: int = 2000, seed: int = 42) -> np.ndarray:
    """Bootstrap distribution of the mean of x (resample customers with replacement)."""
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    return x[idx].mean(axis=1)


def impact_at_scale(p, y, side, save_rates_list, offer_costs, margin: float,
                    base_size: int = 100_000, n_boot: int = 2000) -> pd.DataFrame:
    """EV > 0 net value for a base of `base_size` customers, with a bootstrap 95% CI,
    for every save rate x offer cost. The EV rule is re-run for each scenario."""
    rows = []
    for s in save_rates_list:
        for c in offer_costs:
            scn = Scenario(margin=margin, save_rate=s, offer_cost=c)
            flag = expected_value(p, side, scn, s) > 0
            contrib = customer_contribution(flag, y, side, scn)
            boot = bootstrap_mean(contrib, n_boot) * base_size
            rows.append({
                "save_rate": s, "offer_cost": c,
                "offered_per_base": round(flag.mean() * base_size),
                "net_value": contrib.mean() * base_size,
                "ci_low": np.percentile(boot, 2.5),
                "ci_high": np.percentile(boot, 97.5),
            })
    return pd.DataFrame(rows)


def format_impact(impact: pd.DataFrame) -> pd.DataFrame:
    """Rows = save rate, columns = offer cost; cells '$net  [low, high]' in $K."""
    k = lambda v: f"{'-' if v < 0 else ''}${abs(v) / 1e3:,.0f}K"
    cell = impact.apply(lambda r: f"{k(r.net_value)}  [{k(r.ci_low)}, {k(r.ci_high)}]", axis=1)
    out = impact.assign(cell=cell).pivot(index="save_rate", columns="offer_cost", values="cell")
    out.index = [f"save {s:.0%}" for s in out.index]
    out.columns = [f"offer ${c}" for c in out.columns]
    return out


def value_ladder(p, y, side, scn: Scenario, base_size: int = 100_000) -> pd.Series:
    """The side math from offers to net value for one scenario, scaled to base_size customers."""
    flag = expected_value(p, side, scn, float(scn.save_rate)) > 0
    churn = np.asarray(y) == 1
    scale = base_size / len(flag)
    V = customer_value(side, scn)
    offered, churners_offered = flag.sum() * scale, (flag & churn).sum() * scale
    stayers_offered = offered - churners_offered
    saved = churners_offered * scn.save_rate
    avg_V_saved = V[flag & churn].mean()
    saved_margin = saved * avg_V_saved
    spend_churners = churners_offered * scn.offer_cost
    spend_stayers = stayers_offered * scn.redemption_rate * scn.offer_cost
    return pd.Series({
        "customers in base": base_size,
        "offers sent (EV > 0)": round(offered),
        "  of which would have churned": round(churners_offered),
        "  of which would have stayed": round(stayers_offered),
        f"customers saved (x {scn.save_rate:.0%} save rate)": round(saved),
        "avg 12-month margin per saved customer ($)": round(avg_V_saved),
        "saved margin ($)": round(saved_margin),
        f"offer spend on churners (x ${scn.offer_cost:.0f}) ($)": round(spend_churners),
        f"offer spend on stayers (x {scn.redemption_rate:.0%} redeem x ${scn.offer_cost:.0f}) ($)": round(spend_stayers),
        "net value ($)": round(saved_margin - spend_churners - spend_stayers),
    }, name=scn.label)
