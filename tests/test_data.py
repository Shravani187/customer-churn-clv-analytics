from churn_clv.db import query
from churn_clv.features import build_features, model_matrix


def test_order_facts_excludes_canceled_and_uses_person_id(con):
    f = query("SELECT * FROM order_facts", con)
    assert (f.order_status != "canceled").all()
    assert f.customer.nunique() < len(f)  # repeat buyers collapse onto one person
    assert f.customer.str.len().eq(32).all()


def test_features_are_point_in_time(con):
    cutoff = "2017-09-01"
    a = build_features(cutoff, con=con)
    later = query("SELECT min(purchased_at) AS t FROM order_facts WHERE purchased_at >= $c::TIMESTAMP", con, c=cutoff).t[0]
    assert later is not None  # there is future data that must not leak in
    hist = query("SELECT customer, count(*) AS n FROM order_facts WHERE purchased_at < $c::TIMESTAMP GROUP BY 1", con, c=cutoff)
    assert set(a.index) == set(hist.customer)
    assert (a.frequency == hist.set_index("customer").n.reindex(a.index)).all()
    assert (a.recency_days >= 0).all() and (a.tenure_days >= a.recency_days).all()


def test_label_is_any_order_in_horizon(con):
    cutoff = "2017-09-01"
    a = build_features(cutoff, horizon_days=180, con=con)
    fut = set(query("""SELECT DISTINCT customer FROM order_facts WHERE purchased_at >= '2017-09-01'
                       AND purchased_at < TIMESTAMP '2017-09-01' + INTERVAL 180 DAY""", con).customer)
    assert set(a.index[a.returned == 1]) == fut & set(a.index)


def test_model_matrix_one_hots_sum_to_one(con):
    X = model_matrix(build_features("2018-01-01", con=con))
    assert (X.filter(like="state_").sum(axis=1) == 1).all()
    assert (X.filter(like="cat_").sum(axis=1) == 1).all()
