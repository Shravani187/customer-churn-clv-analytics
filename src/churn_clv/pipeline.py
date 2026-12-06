"""Run every model end to end and write the small artifacts the dashboard and API read (no raw data needed there).

    PYTHONPATH=src python -m churn_clv.pipeline
"""
import json

import pandas as pd

from . import abtest, churn, clv, survival
from .config import ARTIFACTS, DATA_END
from .db import connect, query
from .features import build_features


def _dump(name, obj):
    (ARTIFACTS / name).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    print("churn model ...");  _dump("churn_metrics.json", churn.run())
    con = connect()
    try:
        print("scoring customers as of", DATA_END, "...")
        feats = build_features(DATA_END, con=con)  # the label column is meaningless here (no future yet)
        bundle = churn.load()
        contribs = churn.explain(feats, bundle)
        imp = contribs.abs().mean().sort_values(ascending=False)
        _dump("churn_importance.json", imp.round(5).head(15).to_dict())
        # shortcut: scores with the model trained on 2017 snapshots; retrain on all labelled snapshots before real use.
        value, _, _ = clv.fit_and_predict(DATA_END, con=con)
        scores = pd.DataFrame({
            "state": feats.state, "last_category": feats.last_category, "frequency": feats.frequency,
            "recency_days": feats.recency_days, "monetary": feats.monetary.round(2), "avg_review": feats.avg_review,
            "ever_late": feats.ever_late, "p_return": churn.score(feats, bundle).round(5),
            "reasons": churn.top_reasons(contribs),
        }).join(value[["p_alive", "exp_purchases", "exp_value", "clv"]].round(4))
        scores["clv_decile"] = pd.qcut(scores.clv.rank(method="first"), 10, labels=False) + 1
        scores.reset_index().to_parquet(ARTIFACTS / "customer_scores.parquet", index=False)

        print("CLV validation ...");  _dump("clv_validation.json", clv.validate(con=con))
        print("survival ...")
        _dump("survival.json", survival.run(con=con))
        d = survival.first_orders(con=con)
        pd.concat([survival.km_curves(d, "delivery").rename(columns={"delivery": "group"}).assign(by="delivery"),
                   survival.km_curves(d, "review").rename(columns={"review": "group"}).assign(by="review")]
                  ).to_parquet(ARTIFACTS / "km_curves.parquet", index=False)
        print("A/B test (simulated) ...");  _dump("abtest.json", abtest.run(con=con))

        print("dashboard aggregates ...")
        _dump("kpis.json", query("01_kpis.sql", con).iloc[0].to_dict())
        query("02_monthly_revenue.sql", con).to_parquet(ARTIFACTS / "monthly_revenue.parquet", index=False)
        query("03_cohort_retention.sql", con).to_parquet(ARTIFACTS / "cohort_retention.parquet", index=False)
        query("06_delivery_vs_review.sql", con).to_parquet(ARTIFACTS / "delivery_vs_review.parquet", index=False)
    finally:
        con.close()
    print("done ->", ARTIFACTS)


if __name__ == "__main__":
    main()
