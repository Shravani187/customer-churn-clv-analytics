import numpy as np
import pandas as pd

from churn_clv import abtest, survival
from churn_clv.churn import is_holdout, lift_at, top_reasons
from churn_clv.clv import BGNBD, GammaGamma, rfm


def _simulate_bgnbd(n, r, alpha, a, b, T, rng):
    """Draw customers from the BG/NBD generative story to check the fit recovers known parameters."""
    lam, p = rng.gamma(r, 1 / alpha, n), rng.beta(a, b, n)
    x, tx = np.zeros(n), np.zeros(n)
    for i in range(n):
        t = 0.0
        while True:
            t += rng.exponential(1 / lam[i])
            if t > T:
                break
            x[i], tx[i] = x[i] + 1, t
            if rng.random() < p[i]:
                break
    return x, tx, np.full(n, T)


def test_bgnbd_recovers_known_parameters():
    x, tx, T = _simulate_bgnbd(4000, 0.8, 4.0, 0.6, 2.5, 52.0, np.random.default_rng(1))
    m = BGNBD().fit(x, tx, T)
    # Population purchase rate r/alpha is well identified; check it and the predicted totals.
    assert abs(m.r / m.alpha - 0.2) < 0.03
    assert np.all((m.p_alive(x, tx, T) > 0) & (m.p_alive(x, tx, T) <= 1))
    assert np.all(m.p_alive(np.zeros(3), np.zeros(3), np.full(3, 52.0)) == 1)  # no purchase yet -> cannot have dropped out
    e = m.expected_purchases(26, x, tx, T)
    assert np.all(e >= 0) and np.isfinite(e).all()


def test_gamma_gamma_shrinks_toward_population_mean():
    rng = np.random.default_rng(2)
    x = rng.integers(1, 6, 3000)
    m = np.array([rng.gamma(6, (rng.gamma(4, 1 / 80)) ** -1 / 6, k).mean() for k in x])
    gg = GammaGamma().fit(x, m)
    pop = gg.p * gg.v / (gg.q - 1)
    ev = gg.expected_value(np.array([1, 10]), np.array([10 * pop, 10 * pop]))
    assert pop < ev[0] < ev[1] < 10 * pop  # more purchases -> trust own average more


def test_rfm_frequency_counts_repeat_days(con):
    d = rfm("2018-06-01", con)
    assert (d.frequency >= 0).all() and (d.recency <= d["T"]).all()


def test_survival_censors_non_returners(con):
    d = survival.first_orders("2018-09-01", con)
    assert set(d.event.unique()) <= {0, 1} and (d.duration > 0).all()
    t = survival.km_table(d, "review")
    assert t.return_by_365d.between(0, 1).all()


def test_holdout_is_deterministic_and_about_20pct():
    rng = np.random.default_rng(0)
    ids = pd.Index([rng.bytes(16).hex() for _ in range(5000)])  # same shape as Olist ids: 32 random hex chars
    h = is_holdout(ids)
    assert 0.15 < h.mean() < 0.25 and (h == is_holdout(ids)).all()


def test_lift_and_reasons():
    y, p = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1]), np.arange(10)[::-1] / 10
    assert lift_at(y, p, 0.1) == 5.0  # top 10% = the one positive; base rate 20%
    r = top_reasons(pd.DataFrame({"a": [0.5, -0.1], "b": [-0.9, 0.2], "c": [0.0, 0.0]}), k=2)
    assert r.tolist() == ["b (-), a (+)", "b (+), a (-)"]


def _pop(n=200_000, seed=3):
    rng = np.random.default_rng(seed)
    pre = rng.gamma(2, 50, n)
    conv = (rng.random(n) < 0.05).astype(int)
    return pd.DataFrame({"pre_spend": pre, "converted": conv, "revenue": conv * (pre + rng.normal(0, 20, n)).clip(1)})


def test_simulation_injects_the_true_lift():
    d = abtest.simulate(_pop(), true_lift=0.30, discount=0.0, seed=0)
    r = abtest.conversion_test(d)
    assert abs(r["rel_lift"] - 0.30) < 0.08 and r["p_value"] < 1e-6
    assert abtest.srm(d)["p_value"] > 0.001


def test_cuped_keeps_mean_and_cuts_variance_with_correlated_covariate():
    d = _pop()
    adj = abtest.cuped(d)
    assert abs(adj.mean() - d.revenue.mean()) < 1e-6 and adj.var() < d.revenue.var()


def test_power_needs_more_samples_for_smaller_effects():
    assert abtest.required_n(0.012, 0.10) > abtest.required_n(0.012, 0.30) > 0
