"""Probabilistic customer lifetime value: BG/NBD (how often) x Gamma-Gamma (how much), fitted by maximum likelihood.

Implemented from the papers with scipy, so every formula is visible:
  Fader, Hardie & Lee (2005) "Counting Your Customers the Easy Way" (BG/NBD)
  Fader, Hardie & Lee (2005) "RFM and CLV: Using Iso-value Curves" (Gamma-Gamma spend model)
Time unit: weeks. Values are revenue (BRL); Olist has no margin data, so this is revenue CLV, not profit.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1

from .db import connect, query

RFM_SQL = """
SELECT customer,
       count(DISTINCT purchased_at::DATE) - 1                                              AS frequency,  -- repeat purchase days
       date_diff('day', min(purchased_at), max(purchased_at)) / 7.0                         AS recency,    -- t_x, weeks
       date_diff('day', min(purchased_at), $cutoff::TIMESTAMP) / 7.0                        AS T,          -- age, weeks
       sum(payment_value) / count(DISTINCT purchased_at::DATE)                              AS avg_value
FROM order_facts
WHERE purchased_at < $cutoff::TIMESTAMP AND payment_value IS NOT NULL
GROUP BY customer
"""


def rfm(cutoff: str, con=None) -> pd.DataFrame:
    own = con is None
    con = con or connect()
    try:
        return query(RFM_SQL, con, cutoff=cutoff).set_index("customer").sort_index()
    finally:
        if own:
            con.close()


@dataclass
class BGNBD:
    r: float = 1.0
    alpha: float = 1.0
    a: float = 1.0
    b: float = 1.0

    @staticmethod
    def _ll(params, x, tx, T):
        r, alpha, a, b = np.exp(params)
        A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
        A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
        A3 = -(r + x) * np.log(alpha + T)
        with np.errstate(divide="ignore", invalid="ignore"):
            A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + tx), -np.inf)
        return A1 + A2 + np.logaddexp(A3, A4)

    def fit(self, x, tx, T):
        x, tx, T = map(np.asarray, (x, tx, T))
        res = minimize(lambda p: -self._ll(p, x, tx, T).sum(), np.zeros(4), method="Nelder-Mead",
                       options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
        self.r, self.alpha, self.a, self.b = np.exp(res.x)
        self.converged = bool(res.success)
        return self

    def p_alive(self, x, tx, T):
        x, tx, T = map(np.asarray, (x, tx, T))
        ratio = np.where(x > 0, self.a / (self.b + x - 1) * ((self.alpha + T) / (self.alpha + tx)) ** (self.r + x), 0.0)
        return 1.0 / (1.0 + ratio)

    def expected_purchases(self, t, x, tx, T):
        """E[number of purchases in the next t weeks | history]."""
        x, tx, T = map(np.asarray, (x, tx, T))
        r, alpha, a, b = self.r, self.alpha, self.a, self.b
        hyp = hyp2f1(r + x, b + x, a + b + x - 1, t / (alpha + T + t))
        first = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp)
        return first * self.p_alive(x, tx, T)


@dataclass
class GammaGamma:
    p: float = 1.0
    q: float = 2.0
    v: float = 1.0

    def fit(self, x, m):
        """x = number of purchases (>= 1), m = average value per purchase. Fit on repeat customers only."""
        x, m = np.asarray(x, float), np.asarray(m, float)

        def nll(params):
            p, q, v = np.exp(params)
            ll = (gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(v)
                  + (p * x - 1) * np.log(m) + p * x * np.log(x) - (p * x + q) * np.log(x * m + v))
            return -ll.sum()
        res = minimize(nll, np.log([1.0, 3.0, 50.0]), method="Nelder-Mead", options={"maxiter": 4000})
        self.p, self.q, self.v = np.exp(res.x)
        self.converged = bool(res.success)
        return self

    def expected_value(self, x, m):
        """Shrinks each customer's observed average toward the population mean; x = 0 gets the population mean."""
        x, m = np.asarray(x, float), np.asarray(m, float)
        pop = self.p * self.v / (self.q - 1)
        w = self.p * x / (self.p * x + self.q - 1)
        return np.where(x > 0, (1 - w) * pop + w * m, pop)


def fit_and_predict(cutoff: str, horizon_weeks: float = 26, con=None):
    """Fit both models on history before `cutoff`; return per-customer predictions and the fitted models."""
    d = rfm(cutoff, con)
    bg = BGNBD().fit(d.frequency, d.recency, d["T"])
    rep = d[d.frequency > 0]
    # Gamma-Gamma uses the number of purchases and their mean value; assumes spend is independent of frequency.
    gg = GammaGamma().fit(rep.frequency + 1, rep.avg_value)
    out = d.assign(
        p_alive=bg.p_alive(d.frequency, d.recency, d["T"]),
        exp_purchases=bg.expected_purchases(horizon_weeks, d.frequency, d.recency, d["T"]),
        exp_value=gg.expected_value(d.frequency + 1, d.avg_value),
    )
    out["clv"] = out.exp_purchases * out.exp_value
    return out, bg, gg


def validate(cutoff: str = "2018-03-01", horizon_weeks: float = 26, con=None) -> dict:
    """Calibration/holdout check: fit before `cutoff`, compare predictions with what customers actually did next."""
    from scipy.stats import spearmanr
    pred, bg, gg = fit_and_predict(cutoff, horizon_weeks, con)
    actual = query(f"""SELECT customer, count(DISTINCT purchased_at::DATE) AS n, sum(payment_value) AS rev FROM order_facts
        WHERE purchased_at >= $cutoff::TIMESTAMP AND purchased_at < $cutoff::TIMESTAMP + INTERVAL {int(horizon_weeks * 7)} DAY
        GROUP BY customer""", con, cutoff=cutoff).set_index("customer")
    j = pred.join(actual, how="left").fillna({"n": 0, "rev": 0})
    top = j.clv >= j.clv.quantile(0.9)
    return {
        "cutoff": cutoff, "horizon_weeks": horizon_weeks, "customers": len(j),
        "bgnbd": {k: round(float(getattr(bg, k)), 4) for k in ("r", "alpha", "a", "b")},
        "gamma_gamma": {k: round(float(getattr(gg, k)), 4) for k in ("p", "q", "v")},
        "purchases": {"predicted": round(float(j.exp_purchases.sum()), 1), "actual": int(j.n.sum())},
        "revenue": {"predicted": round(float(j.clv.sum()), 0), "actual": round(float(j.rev.sum()), 0)},
        "top_decile_share_of_repeat_revenue": round(float(j.rev[top].sum() / j.rev.sum()), 3),
        "spearman_clv_vs_revenue": round(float(spearmanr(j.clv, j.rev).correlation), 3),
        "deciles": j.assign(dec=pd.qcut(j.clv.rank(method="first"), 10, labels=False) + 1)
                    .groupby("dec").agg(predicted=("exp_purchases", "sum"), actual=("n", "sum"),
                                        clv=("clv", "sum"), revenue=("rev", "sum")).round(1).reset_index().to_dict("records"),
    }
