-- Headline KPIs over the whole dataset.
SELECT
    count(*)                                   AS orders,
    count(DISTINCT customer)                   AS customers,
    round(sum(payment_value), 0)               AS revenue,
    round(avg(payment_value), 2)               AS avg_order_value,
    round(avg(review_score), 2)                AS avg_review,
    round(100 * avg((days_late > 0)::INT), 1)  AS pct_late_deliveries
FROM order_facts;
