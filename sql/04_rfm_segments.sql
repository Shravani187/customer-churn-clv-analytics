-- RFM scoring with NTILE quintiles as of a snapshot date ($cutoff), then named segments.
WITH base AS (
    SELECT customer,
           date_diff('day', max(purchased_at), $cutoff::TIMESTAMP) AS recency_days,
           count(*)                                                AS frequency,
           sum(payment_value)                                      AS monetary
    FROM order_facts
    WHERE purchased_at < $cutoff::TIMESTAMP
    GROUP BY customer
),
scored AS (
    SELECT *,
           6 - ntile(5) OVER (ORDER BY recency_days) AS r,      -- recent = 5
           CASE WHEN frequency > 1 THEN 5 ELSE 1 END AS f,      -- 97% buy once, so quintiles of frequency are meaningless
           ntile(5) OVER (ORDER BY monetary)         AS m
    FROM base
)
SELECT *,
       CASE
           WHEN f = 5 AND r >= 4             THEN 'Loyal & recent'
           WHEN f = 5                         THEN 'Repeat, lapsing'
           WHEN r >= 4 AND m >= 4             THEN 'New big spender'
           WHEN r >= 4                        THEN 'New customer'
           WHEN m >= 4                        THEN 'Lapsed big spender'
           ELSE 'Lapsed one-timer'
       END AS segment
FROM scored;
