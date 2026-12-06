"""Customer retention & value dashboard. Reads only precomputed files in artifacts/ (run the pipeline first)."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

A = Path(__file__).resolve().parents[1] / "artifacts"
st.set_page_config(page_title="Olist retention & CLV", layout="wide")


@st.cache_data
def load_json(name):
    return json.loads((A / name).read_text(encoding="utf-8"))


@st.cache_data
def load_pq(name):
    return pd.read_parquet(A / name)


st.title("Customer retention, churn & lifetime value")
st.caption("Olist Brazilian e-commerce public dataset (2016-09 to 2018-08), CC BY-NC-SA 4.0. Scores as of 2018-09-01.")
overview, cohorts, lookup, ab = st.tabs(["Overview", "Cohorts & survival", "Customer lookup", "A/B test (simulated)"])

with overview:
    k = load_json("kpis.json")
    c = st.columns(5)
    c[0].metric("Revenue (BRL)", f"{k['revenue'] / 1e6:.2f}M")
    c[1].metric("Customers", f"{int(k['customers']):,}")
    c[2].metric("Avg order value", f"R${k['avg_order_value']:.0f}")
    c[3].metric("Avg review", f"{k['avg_review']:.2f}")
    c[4].metric("Late deliveries", f"{k['pct_late_deliveries']}%")
    m = load_pq("monthly_revenue.parquet").query("orders > 100")
    st.plotly_chart(px.line(m, x="month", y="revenue", title="Monthly revenue"), width="stretch")
    left, right = st.columns(2)
    dvr = load_pq("delivery_vs_review.parquet")
    left.plotly_chart(px.bar(dvr, x="delivery", y="avg_review", title="Avg review by delivery timeliness"), width="stretch")
    right.plotly_chart(px.bar(dvr, x="delivery", y="repeat_rate_pct", title="Repeat rate % by delivery timeliness"), width="stretch")
    st.info("97% of customers buy once. Late delivery crushes reviews; the naive repeat rate hides its effect on returning, "
            "but survival analysis (next tab) shows a real drop that runs through the bad review. Growth here is "
            "acquisition-driven, so retention spend must be targeted.")

with cohorts:
    c = load_pq("cohort_retention.parquet")
    c = c[(c.cohort_size > 500) & c.month_number.between(1, 12)]
    c["cohort"] = pd.to_datetime(c.cohort).dt.strftime("%Y-%m")
    heat = c.pivot(index="cohort", columns="month_number", values="retention_pct")
    st.plotly_chart(px.imshow(heat, text_auto=".1f", color_continuous_scale="Blues", aspect="auto",
                              labels={"x": "months after first purchase", "y": "cohort", "color": "% active"},
                              title="Monthly cohort retention (%)"), width="stretch")
    km, s = load_pq("km_curves.parquet"), load_json("survival.json")
    by = st.radio("Split time-to-second-purchase by first order's", ["delivery", "review"], horizontal=True)
    st.plotly_chart(px.line(km[km.by == by], x="day", y="returned", color="group",
                            labels={"returned": "share returned", "day": "days since first order"},
                            title="Kaplan-Meier cumulative return curve"), width="stretch")
    st.write(f"Log-rank p-value: {s['logrank_' + by]['p_value']:.2g}")
    st.subheader("Cox proportional hazards (hazard ratio > 1 = returns sooner)")
    st.dataframe(pd.DataFrame(s["cox"]), hide_index=True)

with lookup:
    sc = load_pq("customer_scores.parquet")
    st.write("Look up a customer. 6-month CLV = expected purchases (BG/NBD) x expected order value (Gamma-Gamma); "
             "p(return) comes from the separate XGBoost churn model.")
    cid = st.text_input("Customer id (customer_unique_id)", value=sc.sort_values("clv", ascending=False).customer.iloc[0])
    row = sc[sc.customer == cid.strip()]
    if row.empty:
        st.warning("Customer not found.")
    else:
        r = row.iloc[0]
        c = st.columns(4)
        c[0].metric("P(return in 180 days)", f"{r.p_return:.1%}", f"{r.p_return / sc.p_return.mean():.1f}x average", delta_color="off")
        c[1].metric("Expected purchases (26 wk)", f"{r.exp_purchases:.2f}")
        c[2].metric("6-month CLV", f"R${r.clv:.2f}")
        c[3].metric("CLV decile", int(r.clv_decile))
        st.write(f"**Top drivers of the churn score** (+ raises, - lowers the return probability): {r.reasons}")
        st.dataframe(row.drop(columns=["reasons"]).T.rename(columns={row.index[0]: "value"}))
    st.subheader("Top 50 customers by 6-month CLV")
    st.dataframe(sc.nlargest(50, "clv")[["customer", "state", "frequency", "recency_days", "monetary", "p_return", "clv", "reasons"]],
                 hide_index=True)
    imp = pd.Series(load_json("churn_importance.json")).sort_values()
    st.plotly_chart(px.bar(imp, orientation="h", title="What drives the churn model (mean |SHAP|)"), width="stretch")
    m = load_json("churn_metrics.json")["test"]
    st.caption(f"Model quality on an out-of-time test (2018-03): ROC-AUC {m['xgboost']['roc_auc']}, "
               f"top-10% lift {m['xgboost']['lift_top10']}x, Brier {m['xgboost']['brier']}. Weak but real signal; see README.")

with ab:
    r = load_json("abtest.json")
    st.warning("Simulated experiment: real customers and outcomes as control, a KNOWN +30% lift injected for treatment, "
               "so we can check the analysis recovers the truth.")
    c = st.columns(4)
    cv = r["conversion"]
    c[0].metric("Control return rate", f"{cv['control_rate']:.2%}")
    c[1].metric("Treatment return rate", f"{cv['treatment_rate']:.2%}", f"{cv['rel_lift']:+.1%}")
    c[2].metric("p-value", f"{cv['p_value']:.3f}")
    c[3].metric("SRM p-value", f"{r['srm']['p_value']:.2f}")
    st.write(f"95% CI for the absolute lift: [{cv['ci95_abs'][0]:+.3%}, {cv['ci95_abs'][1]:+.3%}]. "
             f"Power analysis: {r['power']['n_per_arm_for_true_lift']:,} per arm needed for a 30% lift, "
             f"{r['power']['n_per_arm_for_10pct_lift']:,} for 10%; we have {r['power']['n_per_arm_available']:,}.")
    rep, aa = r["replications"], r["aa_test"]
    st.write(f"This run is a **false negative**. Over {rep['runs']} re-randomised runs: power {rep['empirical_power']:.0%}, "
             f"mean estimated lift {rep['mean_rel_lift']:.1%} (true 30%); A/A false-positive rate {aa['empirical_power']:.1%}.")
    st.dataframe(pd.DataFrame({"raw": r["revenue"], "CUPED": r["revenue_cuped"]}).astype(str))
    st.write(f"CUPED variance reduction: {r['cuped_variance_reduction']:.2%} (pre-period spend barely predicts future spend here).")
    d = r["decision"]
    (st.success if d["ship"] else st.error)(f"Decision: {'SHIP' if d['ship'] else 'DO NOT SHIP broadly'}; net value per contacted customer "
                                            f"R${d['net_value_per_customer']:.2f}. Next: target top CLV deciles only.")
