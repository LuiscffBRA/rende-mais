SELECT
    i.order_id || '_' || CAST(i.order_item_id AS VARCHAR) AS order_item_pk,
    i.order_id,
    i.order_item_id,
    i.product_id,
    i.seller_id,
    p.product_category_name,
    COALESCE(p.weight_kg, 1.0) AS weight_kg,
    COALESCE(p.volume_liters, 2.0) AS volume_liters,
    c.customer_state,
    s.seller_state,
    CAST(o.order_purchase_timestamp AS TIMESTAMP) AS purchase_ts,
    DATE_TRUNC('week', CAST(o.order_purchase_timestamp AS TIMESTAMP))::DATE AS week_start,
    DATE_TRUNC('month', CAST(o.order_purchase_timestamp AS TIMESTAMP))::DATE AS year_month,
    CAST(i.price AS DOUBLE) AS price,
    CAST(i.freight_value AS DOUBLE) AS freight_value,
    CAST(o.lead_time_days AS DOUBLE) AS lead_time_days,
    CAST(o.is_late AS DOUBLE) AS is_late
FROM {{ source('silver', 'order_items') }} i
INNER JOIN {{ source('silver', 'orders') }} o
    ON i.order_id = o.order_id
INNER JOIN {{ source('silver', 'products') }} p
    ON i.product_id = p.product_id
INNER JOIN {{ source('silver', 'customers') }} c
    ON o.customer_id = c.customer_id
INNER JOIN {{ source('silver', 'sellers') }} s
    ON i.seller_id = s.seller_id
WHERE i.price > 0
  AND o.order_purchase_timestamp >= TIMESTAMP '2017-01-02'
  AND o.order_purchase_timestamp <= TIMESTAMP '2018-08-26'
