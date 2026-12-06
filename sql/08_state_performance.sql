-- Revenue and delivery performance by customer state (where to fix logistics first).
SELECT state, count(*) AS orders, round(sum(payment_value), 0) AS revenue,
       round(avg(date_diff('day', purchased_at, delivered_at)), 1) AS avg_delivery_days,
       round(100 * avg((days_late > 0)::INT), 1) AS pct_late,
       round(avg(review_score), 2) AS avg_review
FROM order_facts WHERE delivered_at IS NOT NULL
GROUP BY state ORDER BY revenue DESC;
