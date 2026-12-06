"""Repeat-purchase ("will this customer come back?") model with out-of-time evaluation.

Train: monthly snapshots 2017-04..2017-08 stacked (label windows end before the test period starts).
Validate: customers held out of training (20% by customer-id hash), across all train snapshots plus 2017-09-01.
    Without that split, a customer's future order sits in both a training label window and the validation
    window, the model memorises the customer, and validation AUC is inflated (0.81 vs 0.56 on test).
Test: 2018-03-01 snapshot (all customers), never touched during development.
"""
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ARTIFACTS, SEED
from .features import TARGET, build_features, model_matrix

TRAIN_CUTOFFS = ["2017-04-01", "2017-05-01", "2017-06-01", "2017-07-01", "2017-08-01"]
VALID_CUTOFF = "2017-09-01"
TEST_CUTOFF = "2018-03-01"


def is_holdout(customers: pd.Index) -> np.ndarray:
    """Deterministic 20% customer holdout from the id hash (stable across runs and snapshots)."""
    return np.array([int(c[:8], 16) % 5 == 0 for c in customers])


def snapshots(cutoffs) -> pd.DataFrame:
    return pd.concat([build_features(c).assign(cutoff=c) for c in cutoffs])


def lift_at(y, p, frac=0.1) -> float:
    """How many times more returners the top `frac` of scores contains than a random pick."""
    n = max(1, int(len(p) * frac))
    top = np.argsort(-p)[:n]
    return float(np.mean(np.asarray(y)[top]) / np.mean(y))


def metrics(y, p) -> dict:
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "base_rate": round(float(np.mean(y)), 4),
        "lift_top10": round(lift_at(y, p, 0.10), 2),
        "brier": round(brier_score_loss(y, p), 5),
    }


def fit_baseline(X, y):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))
    return model.fit(X, y)


def fit_xgb(X, y, X_val, y_val):
    model = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.03, max_depth=4, min_child_weight=5, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, eval_metric="aucpr", early_stopping_rounds=100,
        random_state=SEED, n_jobs=4,
    )
    # No class re-weighting: we want calibrated probabilities to multiply into expected value later.
    model.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
    return model


def run(save: bool = True) -> dict:
    pool, test = snapshots(TRAIN_CUTOFFS + [VALID_CUTOFF]), build_features(TEST_CUTOFF)
    hold = is_holdout(pool.index)
    train = pool[~hold & (pool["cutoff"] != VALID_CUTOFF)]  # 2017-09 window overlaps nothing in train only for holdout customers
    valid = pool[hold]
    Xtr, Xva, Xte = model_matrix(train), model_matrix(valid), model_matrix(test)
    ytr, yva, yte = train[TARGET], valid[TARGET], test[TARGET]

    base = fit_baseline(Xtr, ytr)
    boost = fit_xgb(Xtr, ytr, Xva, yva)
    # Baseline uses class_weight="balanced", so its probabilities are inflated; compare ranking metrics on it.
    report = {
        "rows": {"train": len(Xtr), "valid": len(Xva), "test": len(Xte)},
        "positives": {"train": int(ytr.sum()), "valid": int(yva.sum()), "test": int(yte.sum())},
        "best_iteration": int(boost.best_iteration),
        "valid": {"logistic": metrics(yva, base.predict_proba(Xva)[:, 1]), "xgboost": metrics(yva, boost.predict_proba(Xva)[:, 1])},
        "test": {"logistic": metrics(yte, base.predict_proba(Xte)[:, 1]), "xgboost": metrics(yte, boost.predict_proba(Xte)[:, 1])},
    }
    if save:
        ARTIFACTS.mkdir(exist_ok=True)
        joblib.dump({"model": boost, "columns": list(Xtr.columns)}, ARTIFACTS / "churn_xgb.joblib")
        (ARTIFACTS / "churn_metrics.json").write_text(json.dumps(report, indent=2))
    return report


def load():
    return joblib.load(ARTIFACTS / "churn_xgb.joblib")


def score(df: pd.DataFrame, bundle=None) -> pd.Series:
    """Probability of a repeat purchase in the next 180 days for a feature frame from build_features()."""
    bundle = bundle or load()
    X = model_matrix(df).reindex(columns=bundle["columns"])
    return pd.Series(bundle["model"].predict_proba(X)[:, 1], index=df.index, name="p_return")


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))


def explain(df: pd.DataFrame, bundle=None) -> pd.DataFrame:
    """Exact TreeSHAP contributions (log-odds) per customer and feature, from XGBoost's built-in pred_contribs."""
    bundle = bundle or load()
    X = model_matrix(df).reindex(columns=bundle["columns"])
    contribs = bundle["model"].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return pd.DataFrame(contribs[:, :-1], index=df.index, columns=bundle["columns"])  # last column is the bias


def top_reasons(contribs: pd.DataFrame, k: int = 3) -> pd.Series:
    """The k features that move each customer's score most, as 'feature (+/-)' strings."""
    names, vals = contribs.columns.to_numpy(), contribs.to_numpy()
    idx = np.argsort(-np.abs(vals), axis=1)[:, :k]
    return pd.Series([", ".join(f"{names[j]} ({'+' if v[j] > 0 else '-'})" for j in row) for row, v in zip(idx, vals)],
                     index=contribs.index, name="reasons")
