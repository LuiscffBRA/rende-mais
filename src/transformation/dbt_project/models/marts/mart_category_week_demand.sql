WITH base AS (
    SELECT * FROM {{ ref('stg_orders_enriched') }}
)
SELECT
    product_category_name || '|' || CAST(week_start AS VARCHAR) AS cat_week_pk,
    product_category_name,
    week_start,
    COUNT(*) AS units_sold,
    COUNT(DISTINCT order_id) AS orders_count,
    COUNT(DISTINCT product_id) AS distinct_skus,
    COUNT(DISTINCT seller_id) AS distinct_sellers,
    SUM(price) AS revenue_brl,
    AVG(price) AS avg_price,
    AVG(freight_value) AS avg_freight,
    AVG(weight_kg) AS weight_kg_mean,
    AVG(volume_liters) AS volume_liters_mean,
    AVG(lead_time_days) AS lead_time_mean,
    COALESCE(STDDEV_SAMP(lead_time_days), 0.0) AS lead_time_std,
    QUANTILE_CONT(lead_time_days, 0.90) AS lead_time_p90,
    COALESCE(AVG(is_late), 0.0) AS late_delivery_rate
FROM base
GROUP BY product_category_name, week_start
ORDER BY product_category_name, week_start
