-- Monthly acquisition cohorts: % of each cohort that purchased again N months after their first order.
WITH firsts AS (
    SELECT customer, date_trunc('month', min(purchased_at)) AS cohort
    FROM order_facts GROUP BY customer
),
activity AS (
    SELECT DISTINCT f.customer, f.cohort,
           date_diff('month', f.cohort, date_trunc('month', o.purchased_at)) AS month_number
    FROM order_facts o JOIN firsts f USING (customer)
),
sizes AS (SELECT cohort, count(*) AS cohort_size FROM firsts GROUP BY cohort)
SELECT a.cohort, s.cohort_size, a.month_number,
       count(*) AS active_customers,
       round(100.0 * count(*) / s.cohort_size, 2) AS retention_pct
FROM activity a JOIN sizes s USING (cohort)
WHERE a.cohort >= '2017-01-01' AND a.cohort < '2018-09-01'
GROUP BY a.cohort, s.cohort_size, a.month_number
ORDER BY a.cohort, a.month_number;
