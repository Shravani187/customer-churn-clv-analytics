-- Does a late delivery hurt the review score and the chance of buying again?
WITH first_orders AS (
    SELECT *, row_number() OVER (PARTITION BY customer ORDER BY purchased_at) AS n
    FROM order_facts WHERE delivered_at IS NOT NULL
),
repeaters AS (SELECT customer FROM order_facts GROUP BY customer HAVING count(*) > 1)
SELECT CASE WHEN days_late <= -7 THEN 'a. 7+ days early'
            WHEN days_late <= 0  THEN 'b. on time'
            WHEN days_late <= 7  THEN 'c. 1-7 days late'
            ELSE 'd. 8+ days late' END AS delivery,
       count(*) AS first_orders,
       round(avg(review_score), 2) AS avg_review,
       round(100.0 * avg((customer IN (SELECT customer FROM repeaters))::INT), 2) AS repeat_rate_pct
FROM first_orders WHERE n = 1
GROUP BY 1 ORDER BY 1;
