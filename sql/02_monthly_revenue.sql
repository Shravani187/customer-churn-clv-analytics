-- Monthly orders, revenue and month-over-month growth (window function: LAG).
WITH m AS (
    SELECT date_trunc('month', purchased_at) AS month, count(*) AS orders, sum(payment_value) AS revenue
    FROM order_facts
    WHERE purchased_at >= '2017-01-01' AND purchased_at < '2018-09-01'
    GROUP BY 1
)
SELECT month, orders, round(revenue, 0) AS revenue,
       round(100 * (revenue / lag(revenue) OVER (ORDER BY month) - 1), 1) AS mom_growth_pct
FROM m ORDER BY month;
