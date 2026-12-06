# Customer Churn, Lifetime Value & Retention Experiments

End-to-end customer analytics on **~99k real orders** from Olist, a Brazilian e-commerce marketplace: SQL analytics, survival analysis, a leakage-safe churn model with SHAP explanations, probabilistic CLV (BG/NBD + Gamma-Gamma written from the papers), and a fully worked A/B test. Ships as a Streamlit dashboard, a FastAPI scoring service, tested code and CI.

**Live dashboard:** https://olist-customer-retention-clv.streamlit.app  
**Live API:** https://customer-churn-clv-api.onrender.com/docs (free tier: the first request after idle takes ~50 s)

**Business question:** *Which customers will come back, what are they worth, and is a win-back coupon worth sending?*

| Concept | Where |
|---|---|
| SQL (CTEs, window functions, cohorts, RFM with NTILE) | [`sql/`](sql) on DuckDB |
| EDA and visualisation | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) |
| Probability and statistics: survival (Kaplan-Meier, log-rank, Cox PH) | [`02_cohorts_survival`](notebooks/02_cohorts_survival.ipynb), [`survival.py`](src/churn_clv/survival.py) |
| ML: point-in-time features, out-of-time validation, XGBoost against a logistic baseline, calibration, SHAP | [`03_churn_model`](notebooks/03_churn_model.ipynb), [`churn.py`](src/churn_clv/churn.py) |
| Maximum-likelihood estimation: BG/NBD + Gamma-Gamma CLV | [`04_clv`](notebooks/04_clv.ipynb), [`clv.py`](src/churn_clv/clv.py) |
| Experimentation: power, SRM, z-test, Welch, bootstrap, CUPED, A/A | [`05_ab_test`](notebooks/05_ab_test.ipynb), [`abtest.py`](src/churn_clv/abtest.py) |
| Dashboard and API | [`app/streamlit_app.py`](app/streamlit_app.py), [`api/main.py`](api/main.py) |
| Engineering: package, pytest on synthetic data, GitHub Actions, Docker | [`tests/`](tests), [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`Dockerfile`](Dockerfile) |

## Key results
All numbers come from running the code in this repo (`artifacts/*.json`).

**1. Almost nobody comes back, so this is an acquisition business.** Of 94,990 customers, 97% bought once. Cohort retention after month 0 stays under 1% for every cohort.

**2. Late delivery hurts retention, but only through the bad review.**
- A naive repeat-rate table says it doesn't matter: 8+ days late repeat at 2.9%, against 2.4% on time.
- That table ignores censoring.
- Kaplan-Meier on 92,671 first orders gives the real picture: by day 365, 3.0% of on-time customers have returned, against 2.2% of those 8+ days late (log-rank p = 0.026).
- In a Cox model that also includes the first review, lateness loses significance. A 1-2 star review lowers the return hazard by **15%** (HR 0.85, 95% CI 0.75-0.95).
- Takeaway: fixing the experience after a late delivery matters more than the lateness itself.

**3. Churn model: a weak but real, honestly measured signal.**

| Out-of-time test (2018-03 snapshot, 56,630 customers, 1.18% return) | ROC-AUC | PR-AUC | Top-10% lift | Brier |
|---|---|---|---|---|
| Logistic regression (balanced) | 0.577 | 0.022 | 1.91x | 0.165 |
| XGBoost (shipped) | 0.577 | 0.019 | 1.93x | **0.012** |

XGBoost ranks no better than the baseline. It is shipped because its probabilities are calibrated (Brier 0.012 against 0.165), which matters when scores are multiplied by value. Top drivers (mean |SHAP|): recency, average lateness, tenure, review score, freight share.

**4. CLV forecasts the total accurately.** Fitted before 2018-03-01 and checked on the next 26 weeks:
- 733 purchases predicted against **721 actual**.
- R$114k revenue predicted against **R$107k actual** (+6%).
- The top CLV decile brought 21.8% of repeat revenue.
- Per-customer ranking is weak (Spearman 0.02) because one-order customers look alike.

**5. A/B test (simulated, with a known true lift of +30%).**
- **This seed's run missed it:** estimated +7.8%, p = 0.30, a false negative.
- Re-running the experiment over 300 random splits shows the method is fine: power 94%, mean estimate +29.9% (unbiased).
- The A/A false-positive rate was 7.7% (nominal 5%).
- CUPED cut variance by only 0.02%, because past spend does not predict future spend here.
- Decision: **don't ship a blanket coupon.** It loses R$0.64 per contacted customer, since the discount goes to people who would have returned anyway. Next step: test it on the top CLV deciles only.

## Decisions and trade-offs
- **Churn = "no order in the next 180 days"**, because Olist has no subscriptions. Features use only data before each snapshot date.
- **Leakage found and fixed.**
  - First attempt: validation AUC 0.81 against test 0.56, and early stopping never triggered.
  - Cause: one customer's future order appeared in both training label windows and the validation window.
  - Fix: a deterministic 20% customer holdout (id hash) across all snapshots. Validation and test now agree (about 0.56-0.58).
- **CLV written by hand with scipy**, not the unmaintained `lifetimes` package. A test checks the fit recovers known parameters from simulated BG/NBD data.
- **The A/B test is simulated on real data**, because Olist never ran one. Injecting a known effect is the only way to show the analysis gets the right answer, and the replications show how often one run misleads.
- **The dashboard and API read precomputed artifacts**, so the deployed app needs neither the raw data (licence, size) nor a database.

## Limitations
- Revenue CLV, not profit: there is no margin data.
- BG/NBD gives P(alive) = 1 to customers with a single order (by design of the model).
- The churn signal is weak (AUC ~0.58). Use it to rank customers for targeting, not to make per-customer promises.
- Live customers are scored with the model trained on 2017 snapshots. Retrain on every labelled snapshot before real use.
- The A/B experiment is simulated. The A/A false-positive rate is slightly above 5% (about 2 standard errors with 300 runs).

## Run it
```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; use source .venv/bin/activate on macOS/Linux
pip install -r requirements-dev.txt && pip install -e . --no-deps
pytest -q                                              # 16 tests, synthetic data, no download needed
streamlit run app/streamlit_app.py                     # dashboard, from committed artifacts
uvicorn api.main:app --reload                          # API docs at http://localhost:8000/docs
```
Full rebuild from the raw data:
1. Download the [Olist dataset from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
2. Unzip the 9 CSVs into `data/raw/`.
3. Run:
```bash
python -m churn_clv.db            # build data/olist.duckdb
python -m churn_clv.pipeline      # train, validate, score, write artifacts/
python scripts/build_notebooks.py # regenerate and execute the notebooks
```

API example:
```bash
curl https://customer-churn-clv-api.onrender.com/customers/c8460e4251689ba205045f3ea17884a1
curl -X POST https://customer-churn-clv-api.onrender.com/score -H "content-type: application/json" \
  -d '{"recency_days":30,"tenure_days":200,"frequency":2,"monetary":300,"avg_order_value":150}'
```

## Data and licence
Data: *Brazilian E-Commerce Public Dataset by Olist*, licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This repo does not redistribute the raw data. The derived artifacts are shared under the same licence for non-commercial use.
