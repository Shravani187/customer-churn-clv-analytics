"""Generate the analysis notebooks from code (reviewable diffs) and execute them so outputs are embedded.

    PYTHONPATH=src python scripts/build_notebooks.py
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
SETUP = """import sys, json, warnings; sys.path.insert(0, '../src'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from churn_clv.db import query, connect
sns.set_theme(style='whitegrid'); pd.set_option('display.width', 140)"""

NOTEBOOKS = {
"01_eda": [
("md", "# 01 - Exploratory data analysis\nOlist Brazilian e-commerce, 2016-09 to 2018-08. One row per order in the `order_facts` view (canceled/unavailable excluded); a *customer* is `customer_unique_id`, the person, not the per-order id."),
("code", SETUP),
("code", "pd.Series(query('01_kpis.sql').iloc[0])"),
("md", "## Revenue over time\nStrong growth through 2017 (Black Friday spike in Nov 2017), then a plateau in 2018."),
("code", "m = query('02_monthly_revenue.sql')\nm = m[m.orders > 100]\nax = m.plot(x='month', y='revenue', figsize=(10,3.5), legend=False, title='Monthly revenue (BRL)'); ax.set_xlabel('')"),
("md", "## How many customers come back?\nThe single most important fact for this project."),
("code", "f = query('''select n_orders, count(*) customers from (select customer, count(distinct purchased_at::date) n_orders from order_facts group by 1) group by 1 order by 1''')\nf['share'] = (f.customers / f.customers.sum()).round(4)\nf.head(6)"),
("md", "About 97% of customers buy exactly once. So 'churn' here really means *does a first-time buyer ever return*, a hard prediction problem with a ~1-2% positive rate."),
("code", "o = query('select payment_value, review_score, days_late, installments, payment_type from order_facts')\nfig, ax = plt.subplots(1, 3, figsize=(14, 3.5))\nsns.histplot(np.log10(o.payment_value.dropna()+1), bins=50, ax=ax[0]).set(title='log10 order value', xlabel='')\nsns.countplot(x=o.review_score.round(), ax=ax[1]).set(title='Review score', xlabel='')\nsns.histplot(o.days_late.clip(-40, 40).dropna(), bins=80, ax=ax[2]).set(title='Days late (negative = early)', xlabel='')\nplt.tight_layout()"),
("md", "## Delivery, reviews and repeat purchase"),
("code", "query('06_delivery_vs_review.sql')"),
("md", "Late delivery wrecks the review (4.2 to 1.7 stars), yet the naive repeat rate is *higher* for 8+ days late. That table ignores censoring and timing; notebook 02 tests it properly with survival models."),
("code", "query('07_category_performance.sql').head(10)"),
("code", "query('08_state_performance.sql').head(10)"),
("md", "## RFM segments (as of 2018-03-01)"),
("code", "con = connect()\ncon.execute('create temp view rfm as ' + (open('../sql/04_rfm_segments.sql').read()).replace('$cutoff', \"'2018-03-01'\"))\nquery('05_segment_summary.sql', con)"),
],
"02_cohorts_survival": [
("md", "# 02 - Cohort retention and survival analysis\nRetention by first-purchase cohort, then time-to-second-purchase with Kaplan-Meier, log-rank tests and a Cox proportional-hazards model. Survival analysis handles **censoring**: someone who bought last month simply has not had time to come back yet."),
("code", SETUP + "\nfrom churn_clv import survival"),
("code", "c = query('03_cohort_retention.sql')\np = c[(c.cohort_size > 500) & (c.month_number.between(1, 12))].pivot(index='cohort', columns='month_number', values='retention_pct')\np.index = pd.to_datetime(p.index).strftime('%Y-%m')\nplt.figure(figsize=(12, 5)); sns.heatmap(p, annot=True, fmt='.1f', cmap='Blues', cbar_kws={'label': '% active'}); plt.title('Monthly cohort retention (%)'); plt.ylabel('first purchase month')"),
("md", "Retention after month 0 is well under 1% for every cohort: there is no 'loyal core' that a typical subscription-style churn model assumes."),
("code", "d = survival.first_orders()\nprint(len(d), 'first-time customers with a delivered, reviewed first order;', d.event.sum(), 'returned')"),
("code", "fig, ax = plt.subplots(1, 2, figsize=(13, 4))\nfor a, by in zip(ax, ['delivery', 'review']):\n    k = survival.km_curves(d, by)\n    sns.lineplot(data=k, x='day', y='returned', hue=by, ax=a)\n    a.set(title=f'Cumulative return rate by first-order {by}', ylabel='share returned', xlabel='days since first order')\nplt.tight_layout()"),
("code", "display(survival.km_table(d, 'delivery')); print('log-rank:', survival.logrank(d, 'delivery'))\ndisplay(survival.km_table(d, 'review')); print('log-rank:', survival.logrank(d, 'review'))"),
("md", "## Cox model: which first-order factors change the return hazard, holding the others fixed?"),
("code", "cx = survival.cox(d); cx"),
("code", "cx2 = cx.set_index('covariate')\nplt.figure(figsize=(7, 4)); plt.errorbar(cx2.hazard_ratio, cx2.index, xerr=[cx2.hazard_ratio - cx2.ci_low, cx2.ci_high - cx2.hazard_ratio], fmt='o'); plt.axvline(1, color='grey', ls='--'); plt.title('Hazard ratios (95% CI); >1 = returns sooner')"),
("md", "**Reading it:** Kaplan-Meier shows late customers return less (log-rank p<0.05), the opposite of the naive table in notebook 01. In the Cox model a 1-2 star first review lowers the return hazard by ~15% (significant). Lateness has no significant effect *once review is controlled for*: delivery hurts retention through the bad experience the review captures. More instalments and living in SP go with returning more. Effects are real but small; the base rate is what dominates."),
],
"03_churn_model": [
("md", "# 03 - Repeat-purchase model\nLabel: does a customer order again in the next 180 days? Features use only data before each snapshot date (point-in-time), so nothing leaks from the future."),
("code", SETUP + "\nfrom churn_clv import churn\nfrom churn_clv.features import build_features"),
("md", "## Leakage I hit and fixed\nThe first version stacked monthly snapshots and validated on a later snapshot. Validation AUC was 0.81 but test AUC 0.56, and early stopping never triggered. Cause: the *same customer's* future order sat inside training label windows and the validation window, so the model memorised customers. Fix: hold out 20% of customers by id hash across every snapshot. Validation and test now agree."),
("code", "m = json.load(open('../artifacts/churn_metrics.json')); pd.DataFrame({(s, k): v for s in ['valid', 'test'] for k, v in m[s].items()}).T"),
("code", "print('rows', m['rows'], 'positives', m['positives'], 'best iteration', m['best_iteration'])"),
("md", "AUC around 0.58 with roughly 1.9x lift in the top decile. A weak but real signal: the dataset has a ~1.2% positive rate and almost no repeat history per customer. XGBoost does not beat the logistic baseline on ranking; I keep it because its probabilities are calibrated (Brier 0.012 against 0.165 for the class-weighted logistic), which matters when multiplying by CLV."),
("code", "test = build_features('2018-03-01'); p = churn.score(test)\ndec = pd.qcut(p.rank(method='first'), 10, labels=range(1, 11))\ng = test.returned.groupby(dec).agg(['mean', 'sum'])\nax = (g['mean'] * 100).plot.bar(figsize=(8, 3.5), title='Actual 180-day return rate by predicted decile (test, 2018-03)'); ax.axhline(test.returned.mean() * 100, color='red', ls='--'); ax.set_ylabel('%')"),
("md", "## Why does the model score someone the way it does? (TreeSHAP)"),
("code", "imp = pd.Series(json.load(open('../artifacts/churn_importance.json')))\nimp.sort_values().plot.barh(figsize=(7, 5), title='Mean |SHAP| (log-odds)')"),
("code", "c = churn.explain(test)\nfor f in ['recency_days', 'avg_days_late', 'freight_share']:\n    plt.figure(figsize=(5, 3)); plt.scatter(test[f], c[f], s=2, alpha=.3); plt.title(f'SHAP dependence: {f}'); plt.ylabel('contribution')"),
("code", "test.assign(p_return=p, reasons=churn.top_reasons(c)).sort_values('p_return', ascending=False)[['frequency', 'recency_days', 'monetary', 'avg_review', 'p_return', 'reasons']].head(8)"),
],
"04_clv": [
("md", "# 04 - Customer lifetime value (BG/NBD + Gamma-Gamma)\nBG/NBD models *how often* a customer buys and when they silently drop out; Gamma-Gamma models *how much* they spend per order. Both are implemented from the Fader-Hardie papers with `scipy` in `src/churn_clv/clv.py` (the `lifetimes` package is unmaintained). Revenue-based: Olist has no margin data."),
("code", SETUP + "\nfrom churn_clv import clv"),
("code", "v = json.load(open('../artifacts/clv_validation.json'))\nprint('BG/NBD', v['bgnbd']); print('Gamma-Gamma', v['gamma_gamma'])\npd.DataFrame({'purchases': v['purchases'], 'revenue': v['revenue']})"),
("md", "**Calibration/holdout check:** fit on everything before 2018-03-01, predict the next 26 weeks, compare with what actually happened. Total purchases and revenue are predicted within a few percent: good for forecasting and budgeting."),
("code", "dd = pd.DataFrame(v['deciles']).set_index('dec')\nax = dd[['predicted', 'actual']].plot.bar(figsize=(9, 3.5), title='Purchases in holdout by predicted CLV decile'); ax.set_xlabel('CLV decile')"),
("code", "print('Spearman(CLV, actual revenue):', v['spearman_clv_vs_revenue'], '| top-decile share of repeat revenue:', v['top_decile_share_of_repeat_revenue'])"),
("md", "Per-customer ranking is weak (most customers have one order, so there is little to tell them apart), but the top decile still brings ~2x its share of repeat revenue. Note BG/NBD sets P(alive)=1 for one-time buyers by construction: dropout can only happen after a purchase."),
("code", "s = pd.read_parquet('../artifacts/customer_scores.parquet')\nfig, ax = plt.subplots(1, 2, figsize=(12, 3.5))\nsns.histplot(np.log10(s.clv.dropna() + 0.01), bins=60, ax=ax[0]).set(title='log10 6-month CLV (BRL), as of 2018-09-01')\ns.groupby('clv_decile').clv.sum().plot.bar(ax=ax[1], title='Total expected value by CLV decile')\nplt.tight_layout()"),
],
"05_ab_test": [
("md", "# 05 - A/B test: win-back coupon (SIMULATED)\n> **This experiment is simulated.** Olist never ran one. Real customers and their real next-180-day behaviour form the control outcomes; the treatment adds a **known** +30% relative lift in return rate and a 10% discount on treated buyers. Because the true answer is known, we can check that the analysis recovers it."),
("code", SETUP + "\nfrom churn_clv import abtest"),
("code", "r = json.load(open('../artifacts/abtest.json'))\nprint('baseline 180-day return rate:', r['baseline_rate']); r['power']"),
("md", "## 1. Power analysis before launch\nAt a 1.2% base rate a +10% lift needs ~137k customers per arm, more than we have. A +30% lift needs ~17k, so the test is only worth running if we expect a large effect."),
("code", "pd.Series(r['srm'])"),
("md", "## 2. Sample-ratio mismatch check\nThe split is not significantly different from 50/50 (p > 0.05), so assignment is trusted."),
("code", "pd.Series(r['conversion'])"),
("md", "## 3. Primary metric: return rate (two-proportion z-test)\nThis particular run **misses** the true effect: estimated +7.8%, p = 0.30. That is a false negative, and it is left in on purpose. Re-running the same experiment with 300 random splits shows the run was unlucky, not that the method is broken:"),
("code", "pd.DataFrame({'true lift 30%': r['replications'], 'A/A (no effect)': r['aa_test']})"),
("md", "Across replications the mean estimate is unbiased (29.9% against the true 30%) and power is ~94%. With no real effect, ~7.7% of runs are significant (target 5%; about 2 standard errors high with 300 runs). One experiment is one draw: report the confidence interval, not just the p-value."),
("code", "pd.DataFrame({'raw': r['revenue'], 'CUPED': r['revenue_cuped']})"),
("md", "## 4. Revenue per customer: Welch t-test, bootstrap CI, CUPED\nCUPED (adjusting for pre-period spend) reduced variance by only ~0.02%, because past spend barely predicts future spend when almost nobody repeats. CUPED works only with a covariate that correlates with the metric; here it does not, and that is worth knowing before relying on it."),
("code", "pd.Series(r['decision'])"),
("md", "## 5. Decision\nEven with the true +30% lift, a coupon sent to everyone loses money: the discount is given to customers who would have returned anyway, plus R$0.50 per message. **Don't ship broadly.** Next test: target only the top CLV/p_return deciles, where incremental revenue per contact is highest."),
],
}

ep = ExecutePreprocessor(timeout=900, kernel_name="python3")
for name, cells in NOTEBOOKS.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in cells]
    ep.preprocess(nb, {"metadata": {"path": str(NB)}})
    nbf.write(nb, NB / f"{name}.ipynb")
    print("built", name)
