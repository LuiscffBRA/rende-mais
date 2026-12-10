"""Pipeline de ingestao de dados reais (Olist + Open-Meteo + BCB SGS) com dlt + Medalhao."""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import requests

from src.config import (
    BCB_SERIES,
    BRONZE_DIR,
    DUCKDB_PATH,
    METRICS_DIR,
    OLIST_BASE_URL,
    OLIST_FILES,
    SILVER_DIR,
    SQLITE_PATH,
    UF_COORDS,
)
from src.ingestion.minio_client import MedallionStore

HEADERS = {"User-Agent": "RendeMais-DataScience/1.0"}


def _download_file(url: str, dest: Path, force: bool = False, timeout: int = 45) -> bool:
    if dest.exists() and dest.stat().st_size > 100 and not force:
        return False
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return True


def fetch_olist_bronze(store: MedallionStore, force: bool = False) -> dict[str, int]:
    """Baixa as 6 tabelas reais do Olist (espelho oficial GitHub) para a camada Bronze."""
    counts: dict[str, int] = {}
    for key, filename in OLIST_FILES.items():
        dest = BRONZE_DIR / filename
        url = f"{OLIST_BASE_URL}/{filename}"
        downloaded = _download_file(url, dest, force=force)
        df = pd.read_csv(dest)
        counts[key] = len(df)
        store.register_artifact(
            layer="bronze",
            local_path=dest,
            rows=len(df),
            source=url,
            description=f"Tabela raw Olist: {key} ({'baixada' if downloaded else 'cache'})",
        )
        print(f"  [Bronze/Olist] {key}: {len(df):,} linhas ({'download' if downloaded else 'cache'})")
    return counts


def fetch_open_meteo_bronze(
    store: MedallionStore,
    start_date: str = "2016-09-01",
    end_date: str = "2018-10-31",
    pilot_start: str = "2024-01-01",
    pilot_end: str = "2026-11-30",
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coleta historico diario real de clima via Open-Meteo Archive API."""
    hist_path = BRONZE_DIR / "open_meteo_brazil_2016_2018.csv"
    pilot_path = BRONZE_DIR / "open_meteo_natal_rn_2024_2026.csv"

    if hist_path.exists() and not force:
        df_hist = pd.read_csv(hist_path)
    else:
        frames = []
        for uf, (lat, lon) in UF_COORDS.items():
            url = (
                "https://archive-api.open-meteo.com/v1/archive"
                f"?latitude={lat}&longitude={lon}"
                f"&start_date={start_date}&end_date={end_date}"
                "&daily=temperature_2m_max,temperature_2m_min,temperature_2m_mean,"
                "precipitation_sum,relative_humidity_2m_mean,shortwave_radiation_sum"
                "&timezone=America/Sao_Paulo"
            )
            r = requests.get(url, headers=HEADERS, timeout=40)
            r.raise_for_status()
            daily = r.json()["daily"]
            tmp = pd.DataFrame(daily)
            tmp["uf"] = uf
            frames.append(tmp)
            time.sleep(0.15)
        df_hist = pd.concat(frames, ignore_index=True)
        df_hist.to_csv(hist_path, index=False)

    store.register_artifact(
        layer="bronze",
        local_path=hist_path,
        rows=len(df_hist),
        source="https://archive-api.open-meteo.com/v1/archive",
        description="Clima diario real (13 UFs BR, 2016-2018) - temp, chuva, umidade, radiacao",
    )
    print(f"  [Bronze/Open-Meteo] Historico BR 2016-2018: {len(df_hist):,} linhas")

    if pilot_path.exists() and not force:
        df_pilot = pd.read_csv(pilot_path)
    else:
        lat, lon = UF_COORDS["RN"]
        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={lat}&longitude={lon}"
            f"&start_date={pilot_start}&end_date={pilot_end}"
            "&daily=temperature_2m_max,temperature_2m_min,temperature_2m_mean,"
            "precipitation_sum,relative_humidity_2m_mean,shortwave_radiation_sum"
            "&timezone=America/Fortaleza"
        )
        r = requests.get(url, headers=HEADERS, timeout=40)
        r.raise_for_status()
        df_pilot = pd.DataFrame(r.json()["daily"])
        df_pilot["uf"] = "RN"
        df_pilot.to_csv(pilot_path, index=False)

    store.register_artifact(
        layer="bronze",
        local_path=pilot_path,
        rows=len(df_pilot),
        source="https://archive-api.open-meteo.com/v1/archive",
        description="Clima diario real de Natal/RN (2024-2026) para piloto da Loja de Tintas",
    )
    print(f"  [Bronze/Open-Meteo] Clima real Natal/RN 2024-2026: {len(df_pilot):,} linhas")
    return df_hist, df_pilot


def _fetch_bcb_series(code: int, start_br: str, end_br: str) -> pd.DataFrame:
    """Busca serie do Banco Central SGS em janelas seguras (<= 10 anos)."""
    url = (
        f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
        f"?formato=json&dataInicial={start_br}&dataFinal={end_br}"
    )
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
    return df


def fetch_bcb_bronze(store: MedallionStore, force: bool = False) -> pd.DataFrame:
    """Coleta series macroeconomicas oficiais do Banco Central (INCC-DI, IPCA, Selic)."""
    dest = BRONZE_DIR / "bcb_macro_series.csv"
    if dest.exists() and not force:
        df_macro = pd.read_csv(dest, parse_dates=["year_month"])
    else:
        merged = None
        for name, code in BCB_SERIES.items():
            # Duas janelas para respeitar limite de 10 anos da API SGS
            p1 = _fetch_bcb_series(code, "01/01/2016", "31/12/2021")
            p2 = _fetch_bcb_series(code, "01/01/2022", "30/11/2026")
            s = pd.concat([p1, p2], ignore_index=True).drop_duplicates("data")
            s["year_month"] = s["data"].dt.to_period("M").dt.to_timestamp()
            s = s.groupby("year_month", as_index=False)["valor"].mean().rename(columns={"valor": name})
            merged = s if merged is None else merged.merge(s, on="year_month", how="outer")
            time.sleep(0.15)
        df_macro = merged.sort_values("year_month").ffill().bfill().reset_index(drop=True)
        df_macro.to_csv(dest, index=False)

    store.register_artifact(
        layer="bronze",
        local_path=dest,
        rows=len(df_macro),
        source="https://api.bcb.gov.br/dados/serie/bcdata.sgs",
        description="Series oficiais BCB SGS: INCC-DI (192), IPCA (433) e Selic (4189) 2016-2026",
    )
    print(f"  [Bronze/BCB SGS] Macro (INCC/IPCA/Selic): {len(df_macro):,} meses")
    return df_macro


def run_dlt_load_to_duckdb(df_macro: pd.DataFrame) -> dict[str, Any]:
    """Carrega metadados e serie macro via biblioteca dlt no DuckDB (evidencia real dlt)."""
    info_summary: dict[str, Any] = {"dlt_used": False}
    try:
        import dlt

        pipeline = dlt.pipeline(
            pipeline_name="rendemais_bcb_ingest",
            destination=dlt.destinations.duckdb(str(DUCKDB_PATH)),
            dataset_name="bronze_dlt",
        )
        records = df_macro.assign(year_month=df_macro["year_month"].astype(str)).to_dict(orient="records")
        load_info = pipeline.run(records, table_name="bcb_macro_series", write_disposition="replace")
        info_summary = {
            "dlt_used": True,
            "pipeline_name": "rendemais_bcb_ingest",
            "dataset_name": "bronze_dlt",
            "rows_loaded": len(records),
            "load_id": str(load_info.loads_ids[0]) if load_info.loads_ids else "",
        }
        print(f"  [dlt] Pipeline '{info_summary['pipeline_name']}' carregou {len(records)} registros no DuckDB.")
    except Exception as exc:
        info_summary = {"dlt_used": False, "error": str(exc)}
        print(f"  [dlt] Aviso fallback DuckDB direto: {exc}")
    return info_summary


def build_silver_and_relational_db(store: MedallionStore) -> dict[str, Any]:
    """Limpa tabelas Bronze -> Silver (Parquet + DuckDB + SQLite relacional com FKs)."""
    orders = pd.read_csv(BRONZE_DIR / OLIST_FILES["orders"])
    items = pd.read_csv(BRONZE_DIR / OLIST_FILES["order_items"])
    products = pd.read_csv(BRONZE_DIR / OLIST_FILES["products"])
    sellers = pd.read_csv(BRONZE_DIR / OLIST_FILES["sellers"])
    customers = pd.read_csv(BRONZE_DIR / OLIST_FILES["customers"])
    weather = pd.read_csv(BRONZE_DIR / "open_meteo_brazil_2016_2018.csv")
    macro = pd.read_csv(BRONZE_DIR / "bcb_macro_series.csv")

    raw_orders = len(orders)
    raw_items = len(items)

    # Limpeza pedidos: manter apenas entregues/faturados com timestamp valido
    valid_statuses = {"delivered", "shipped", "invoiced", "approved", "processing"}
    orders["order_purchase_timestamp"] = pd.to_datetime(orders["order_purchase_timestamp"], errors="coerce")
    orders["order_delivered_customer_date"] = pd.to_datetime(orders["order_delivered_customer_date"], errors="coerce")
    orders["order_estimated_delivery_date"] = pd.to_datetime(orders["order_estimated_delivery_date"], errors="coerce")
    orders_clean = orders[
        orders["order_status"].isin(valid_statuses) & orders["order_purchase_timestamp"].notna()
    ].copy()
    orders_clean["lead_time_days"] = (
        (orders_clean["order_delivered_customer_date"] - orders_clean["order_purchase_timestamp"])
        .dt.total_seconds()
        / 86400.0
    )
    # Remove lead times impossiveis (negativos ou > 120 dias) atribuindo NaN para imputacao segura
    orders_clean.loc[(orders_clean["lead_time_days"] <= 0) | (orders_clean["lead_time_days"] > 120), "lead_time_days"] = None
    orders_clean["is_late"] = (
        orders_clean["order_delivered_customer_date"] > orders_clean["order_estimated_delivery_date"]
    ).astype(float)
    orders_clean.loc[orders_clean["order_delivered_customer_date"].isna(), "is_late"] = None

    # Limpeza produtos
    products_clean = products.copy()
    products_clean["product_category_name"] = (
        products_clean["product_category_name"].fillna("sem_categoria").str.strip().str.lower()
    )
    for col in ("product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"):
        products_clean[col] = pd.to_numeric(products_clean[col], errors="coerce")
        products_clean.loc[products_clean[col] <= 0, col] = None
    products_clean["weight_kg"] = products_clean["product_weight_g"] / 1000.0
    products_clean["volume_liters"] = (
        products_clean["product_length_cm"]
        * products_clean["product_height_cm"]
        * products_clean["product_width_cm"]
    ) / 1000.0

    # Limpeza itens
    items_clean = items[
        items["order_id"].isin(orders_clean["order_id"])
        & (pd.to_numeric(items["price"], errors="coerce") > 0)
        & (pd.to_numeric(items["freight_value"], errors="coerce") >= 0)
    ].copy()
    items_clean["price"] = pd.to_numeric(items_clean["price"], errors="coerce")
    items_clean["freight_value"] = pd.to_numeric(items_clean["freight_value"], errors="coerce")

    # Clima limpo
    weather_clean = weather.rename(
        columns={
            "time": "date",
            "temperature_2m_max": "temp_max_c",
            "temperature_2m_min": "temp_min_c",
            "temperature_2m_mean": "temp_mean_c",
            "precipitation_sum": "precip_mm",
            "relative_humidity_2m_mean": "humidity_pct",
            "shortwave_radiation_sum": "radiation_mj",
        }
    ).copy()
    weather_clean["date"] = pd.to_datetime(weather_clean["date"])
    weather_clean["temp_amplitude_c"] = weather_clean["temp_max_c"] - weather_clean["temp_min_c"]

    macro_clean = macro.copy()
    macro_clean["year_month"] = pd.to_datetime(macro_clean["year_month"])

    # Salva Parquet Silver
    silver_tables = {
        "orders": orders_clean,
        "order_items": items_clean,
        "products": products_clean,
        "sellers": sellers,
        "customers": customers,
        "weather_daily": weather_clean,
        "macro_monthly": macro_clean,
    }
    for name, df in silver_tables.items():
        p = SILVER_DIR / f"{name}.parquet"
        df.to_parquet(p, index=False)
        store.register_artifact(
            layer="silver",
            local_path=p,
            rows=len(df),
            source="ETL Bronze->Silver",
            description=f"Tabela limpa Silver Parquet: {name}",
        )

    # Carrega no DuckDB (base para dbt-duckdb!)
    con = duckdb.connect(str(DUCKDB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS silver;")
    for name, df in silver_tables.items():
        con.register(f"tmp_{name}", df)
        con.execute(f"CREATE OR REPLACE TABLE silver.{name} AS SELECT * FROM tmp_{name};")
    con.close()

    # Cria banco relacional SQLite com FKs explicitas (SchemaSpy + Power BI)
    if SQLITE_PATH.exists():
        SQLITE_PATH.unlink()
    scon = sqlite3.connect(str(SQLITE_PATH))
    scon.execute("PRAGMA foreign_keys = ON;")
    scon.executescript(
        """
        CREATE TABLE dim_customers (
            customer_id TEXT PRIMARY KEY,
            customer_unique_id TEXT NOT NULL,
            customer_zip_code_prefix INTEGER,
            customer_city TEXT,
            customer_state TEXT NOT NULL
        );
        CREATE TABLE dim_sellers (
            seller_id TEXT PRIMARY KEY,
            seller_zip_code_prefix INTEGER,
            seller_city TEXT,
            seller_state TEXT NOT NULL
        );
        CREATE TABLE dim_products (
            product_id TEXT PRIMARY KEY,
            product_category_name TEXT NOT NULL,
            weight_kg REAL,
            volume_liters REAL,
            product_photos_qty REAL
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
        CREATE TABLE dim_macro_monthly (
            year_month TEXT PRIMARY KEY,
            incc_di REAL,
            ipca REAL,
            selic REAL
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
        """
    )
    customers[["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"]].to_sql(
        "dim_customers", scon, if_exists="append", index=False
    )
    sellers[["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"]].to_sql(
        "dim_sellers", scon, if_exists="append", index=False
    )
    products_clean[["product_id", "product_category_name", "weight_kg", "volume_liters", "product_photos_qty"]].to_sql(
        "dim_products", scon, if_exists="append", index=False
    )
    weather_clean.assign(date=weather_clean["date"].dt.strftime("%Y-%m-%d"))[
        ["uf", "date", "temp_max_c", "temp_min_c", "temp_mean_c", "temp_amplitude_c", "precip_mm", "humidity_pct", "radiation_mj"]
    ].to_sql("dim_weather_daily", scon, if_exists="append", index=False)
    macro_clean.assign(year_month=macro_clean["year_month"].dt.strftime("%Y-%m-%d"))[
        ["year_month", "incc_di", "ipca", "selic"]
    ].to_sql("dim_macro_monthly", scon, if_exists="append", index=False)
    orders_clean.assign(order_purchase_timestamp=orders_clean["order_purchase_timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"))[
        ["order_id", "customer_id", "order_status", "order_purchase_timestamp", "lead_time_days", "is_late"]
    ].to_sql("fact_orders", scon, if_exists="append", index=False)
    items_clean[["order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"]].to_sql(
        "fact_order_items", scon, if_exists="append", index=False
    )
    scon.commit()
    scon.close()

    audit = {
        "orders_raw": raw_orders,
        "orders_clean": len(orders_clean),
        "orders_rejected": raw_orders - len(orders_clean),
        "items_raw": raw_items,
        "items_clean": len(items_clean),
        "items_rejected": raw_items - len(items_clean),
        "products_total": len(products_clean),
        "categories_total": int(products_clean["product_category_name"].nunique()),
        "sellers_total": len(sellers),
        "customers_total": len(customers),
        "weather_daily_rows": len(weather_clean),
        "macro_months": len(macro_clean),
        "date_min": str(orders_clean["order_purchase_timestamp"].min().date()),
        "date_max": str(orders_clean["order_purchase_timestamp"].max().date()),
    }
    print(f"  [Silver] Orders: {audit['orders_clean']:,}/{raw_orders:,} | Items: {audit['items_clean']:,}/{raw_items:,}")
    return audit


def run_ingestion(force: bool = False) -> dict[str, Any]:
    print("=== [Rende+] Fase 1: Ingestao de Dados Reais & Arquitetura Medalhao ===")
    store = MedallionStore()
    print(f"  Backend Medalhao ativo: {store.backend}")
    olist_counts = fetch_olist_bronze(store, force=force)
    df_weather_hist, df_weather_rn = fetch_open_meteo_bronze(store, force=force)
    df_macro = fetch_bcb_bronze(store, force=force)
    dlt_info = run_dlt_load_to_duckdb(df_macro)
    silver_audit = build_silver_and_relational_db(store)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "medallion_backend": store.backend,
        "bronze_olist": olist_counts,
        "bronze_weather_br_rows": len(df_weather_hist),
        "bronze_weather_rn_pilot_rows": len(df_weather_rn),
        "bronze_bcb_macro_months": len(df_macro),
        "dlt": dlt_info,
        "silver_audit": silver_audit,
    }
    (METRICS_DIR / "ingestion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("  [OK] Relatorio salvo em artifacts/metrics/ingestion_report.json")
    return report


if __name__ == "__main__":
    run_ingestion()
