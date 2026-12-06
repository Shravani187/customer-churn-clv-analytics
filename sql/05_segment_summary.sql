-- Segment sizes and value (builds on 04_rfm_segments.sql, passed in as the rfm view).
SELECT segment, count(*) AS customers,
       round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct_customers,
       round(sum(monetary), 0) AS revenue,
       round(100.0 * sum(monetary) / sum(sum(monetary)) OVER (), 1) AS pct_revenue,
       round(avg(recency_days), 0) AS avg_recency_days
FROM rfm GROUP BY segment ORDER BY revenue DESC;
