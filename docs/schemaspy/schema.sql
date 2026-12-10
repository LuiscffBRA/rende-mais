-- Rende+ — Schema Relacional (Silver / Star Schema)

CREATE TABLE dim_customers (
            customer_id TEXT PRIMARY KEY,
            customer_unique_id TEXT NOT NULL,
            customer_zip_code_prefix INTEGER,
            customer_city TEXT,
            customer_state TEXT NOT NULL
        );

CREATE TABLE dim_macro_monthly (
            year_month TEXT PRIMARY KEY,
            incc_di REAL,
            ipca REAL,
            selic REAL
        );

CREATE TABLE dim_products (
            product_id TEXT PRIMARY KEY,
            product_category_name TEXT NOT NULL,
            weight_kg REAL,
            volume_liters REAL,
            product_photos_qty REAL
        );

CREATE TABLE dim_sellers (
            seller_id TEXT PRIMARY KEY,
            seller_zip_code_prefix INTEGER,
            seller_city TEXT,
            seller_state TEXT NOT NULL
        );

CREATE TABLE dim_weather_daily (
            uf TEXT NOT NULL,
            date TEXT NOT NULL,
            temp_max_c REAL,
            temp_min_c REAL,
            temp_mean_c REAL,
            temp_amplitude_c REAL,
            precip_mm REAL,
            humidity_pct REAL,
            radiation_mj REAL,
            PRIMARY KEY (uf, date)
        );

CREATE TABLE fact_order_items (
            order_id TEXT NOT NULL,
            order_item_id INTEGER NOT NULL,
            product_id TEXT NOT NULL,
            seller_id TEXT NOT NULL,
            price REAL NOT NULL,
            freight_value REAL NOT NULL,
            PRIMARY KEY (order_id, order_item_id),
            FOREIGN KEY (order_id) REFERENCES fact_orders(order_id),
            FOREIGN KEY (product_id) REFERENCES dim_products(product_id),
            FOREIGN KEY (seller_id) REFERENCES dim_sellers(seller_id)
        );

CREATE TABLE fact_orders (
            order_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            order_status TEXT NOT NULL,
            order_purchase_timestamp TEXT NOT NULL,
            lead_time_days REAL,
            is_late REAL,
            FOREIGN KEY (customer_id) REFERENCES dim_customers(customer_id)
        );
