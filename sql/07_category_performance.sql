-- Top categories by revenue, with review score and freight share (joins items, products and translations).
SELECT coalesce(t.product_category_name_english, p.product_category_name, 'unknown') AS category,
       count(DISTINCT i.order_id) AS orders,
       round(sum(i.price), 0) AS revenue,
       round(100 * sum(i.freight_value) / sum(i.price + i.freight_value), 1) AS freight_share_pct,
       round(avg(r.review_score), 2) AS avg_review
FROM order_items i
JOIN products p USING (product_id)
LEFT JOIN category_translation t USING (product_category_name)
LEFT JOIN (SELECT order_id, avg(review_score) AS review_score FROM reviews GROUP BY order_id) r USING (order_id)
GROUP BY 1 ORDER BY revenue DESC LIMIT 15;
