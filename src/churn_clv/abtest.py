"""A/B test analysis of a retention campaign, on a SIMULATED experiment over real customers.

Olist ran no experiment, so we build one with a known answer and show the analysis recovers it:
  * population: real customers active before 2018-03-01; control outcomes are what they really did next 180 days
  * treatment: a 10%-off win-back coupon. We inject a TRUE relative lift in return rate (default +30%), new
    returners spend like real returners, and treated returners pay 10% less (the coupon).
Everything downstream (power, SRM, z-test, Welch, bootstrap, CUPED, decision) is the standard real-world workflow.
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize, proportions_ztest

from .config import SEED
from .db import query

POP_SQL = """
WITH pre AS (
    SELECT customer, sum(payment_value) AS pre_spend FROM order_facts
    WHERE purchased_at < $cutoff::TIMESTAMP GROUP BY customer
),
post AS (
    SELECT customer, sum(payment_value) AS revenue FROM order_facts
    WHERE purchased_at >= $cutoff::TIMESTAMP AND purchased_at < $cutoff::TIMESTAMP + INTERVAL 180 DAY GROUP BY customer
)
SELECT customer, coalesce(pre_spend, 0) AS pre_spend, coalesce(revenue, 0) AS revenue, (post.customer IS NOT NULL)::INT AS converted
FROM pre LEFT JOIN post USING (customer)
"""


def population(cutoff: str = "2018-03-01", con=None) -> pd.DataFrame:
    return query(POP_SQL, con, cutoff=cutoff).set_index("customer").sort_index()


def required_n(p0: float, rel_lift: float, alpha=0.05, power=0.8) -> int:
    """Customers per arm to detect p0 -> p0*(1+rel_lift) with a two-sided test."""
    es = proportion_effectsize(p0 * (1 + rel_lift), p0)
    return int(np.ceil(NormalIndPower().solve_power(es, alpha=alpha, power=power, ratio=1.0)))


def simulate(pop: pd.DataFrame, true_lift=0.30, discount=0.10, seed=SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pop.copy()
    d["group"] = np.where(rng.random(len(d)) < 0.5, "treatment", "control")
    t = d.group == "treatment"
    p0 = d.converted.mean()
    # Extra conversions among treated non-returners so that P(convert | treated) = p0 * (1 + true_lift).
    q = p0 * true_lift / (1 - p0)
    new = t & (d.converted == 0) & (rng.random(len(d)) < q)
    d.loc[new, "revenue"] = rng.choice(pop.revenue[pop.converted == 1].values, new.sum())
    d.loc[new, "converted"] = 1
    d.loc[t, "revenue"] *= 1 - discount
    return d


def srm(d: pd.DataFrame, expected=0.5) -> dict:
    """Sample-ratio mismatch: is the split what we designed? A tiny p-value means broken assignment; stop."""
    n = d.group.value_counts().reindex(["control", "treatment"]).values
    chi2, p = stats.chisquare(n, [n.sum() * (1 - expected), n.sum() * expected])
    return {"control": int(n[0]), "treatment": int(n[1]), "chi2": round(float(chi2), 3), "p_value": round(float(p), 4)}


def conversion_test(d: pd.DataFrame) -> dict:
    c, t = d[d.group == "control"].converted, d[d.group == "treatment"].converted
    z, p = proportions_ztest([t.sum(), c.sum()], [len(t), len(c)])
    lo, hi = confint_proportions_2indep(t.sum(), len(t), c.sum(), len(c), method="wald")
    return {"control_rate": round(c.mean(), 5), "treatment_rate": round(t.mean(), 5),
            "abs_lift": round(t.mean() - c.mean(), 5), "rel_lift": round(t.mean() / c.mean() - 1, 4),
            "ci95_abs": [round(lo, 5), round(hi, 5)], "z": round(float(z), 3), "p_value": float(p)}


def bootstrap_diff(a, b, n=2000, seed=SEED) -> list:
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return [round(float(x), 4) for x in np.percentile(diffs, [2.5, 97.5])]


def revenue_test(d: pd.DataFrame, col="revenue") -> dict:
    c, t = d[d.group == "control"][col], d[d.group == "treatment"][col]
    w = stats.ttest_ind(t, c, equal_var=False)
    return {"control_mean": round(c.mean(), 4), "treatment_mean": round(t.mean(), 4), "diff": round(t.mean() - c.mean(), 4),
            "welch_t": round(float(w.statistic), 3), "p_value": float(w.pvalue), "bootstrap_ci95": bootstrap_diff(t, c)}


def cuped(d: pd.DataFrame, metric="revenue", covariate="pre_spend") -> pd.Series:
    """CUPED: subtract the part of the metric that pre-period behaviour already predicts. Same mean, less variance."""
    x = d[covariate]
    theta = np.cov(d[metric], x)[0, 1] / x.var()
    return d[metric] - theta * (x - x.mean())


def replicate(pop: pd.DataFrame, true_lift=0.30, n=300) -> dict:
    """Re-run the whole experiment with n different random splits: how often does the test detect the true
    effect (empirical power), and is the estimated lift unbiased? One run can miss; the method should not."""
    lifts, hits = [], 0
    for seed in range(n):
        r = conversion_test(simulate(pop, true_lift, seed=seed))
        lifts.append(r["rel_lift"])
        hits += r["p_value"] < 0.05
    return {"runs": n, "empirical_power": round(hits / n, 3), "mean_rel_lift": round(float(np.mean(lifts)), 4),
            "rel_lift_p5_p95": [round(float(x), 4) for x in np.percentile(lifts, [5, 95])]}


def run(true_lift=0.30, discount=0.10, cost_per_contact=0.5, con=None) -> dict:
    pop = population(con=con)
    p0 = float(pop.converted.mean())
    d = simulate(pop, true_lift, discount)
    d["revenue_cuped"] = cuped(d)
    raw, adj = revenue_test(d), revenue_test(d, "revenue_cuped")
    conv = conversion_test(d)
    per_arm = len(d) // 2
    net = raw["diff"] - cost_per_contact  # incremental revenue per contacted customer minus messaging cost
    return {
        "simulated": True, "true_rel_lift": true_lift, "discount": discount, "customers": len(d), "baseline_rate": round(p0, 5),
        "power": {"n_per_arm_for_true_lift": required_n(p0, true_lift), "n_per_arm_for_10pct_lift": required_n(p0, 0.10),
                  "n_per_arm_available": per_arm},
        "replications": replicate(pop, true_lift),
        "aa_test": replicate(pop, 0.0),  # no true effect: share of significant runs = false-positive rate
        "srm": srm(d), "conversion": conv, "revenue": raw, "revenue_cuped": adj,
        "cuped_variance_reduction": round(1 - d.revenue_cuped.var() / d.revenue.var(), 4),
        "decision": {"net_value_per_customer": round(net, 4),
                     "ship": bool(conv["p_value"] < 0.05 and net > 0)},
    }
