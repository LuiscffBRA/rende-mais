"""Job distribuido demonstrativo (Dask multi-core + template PySpark para cluster)."""
from __future__ import annotations

import json
import time

import dask.dataframe as dd

from src.config import METRICS_DIR, SILVER_DIR


def run_distributed_aggregation() -> dict:
    """Executa agregacao distribuida multi-core com Dask sobre a camada Silver."""
    t0 = time.perf_counter()
    items = dd.read_parquet(SILVER_DIR / "order_items.parquet")
    products = dd.read_parquet(SILVER_DIR / "products.parquet")[["product_id", "product_category_name", "weight_kg"]]
    merged = items.merge(products, on="product_id", how="inner")
    summary = (
        merged.groupby("product_category_name")
        .agg({"price": ["count", "sum", "mean"], "freight_value": "mean", "weight_kg": "mean"})
        .compute()
    )
    elapsed_dask = time.perf_counter() - t0
    summary.columns = ["units", "revenue_brl", "avg_price", "avg_freight", "avg_weight_kg"]
    summary = summary.sort_values("revenue_brl", ascending=False).reset_index()

    pyspark_available = False
    try:
        import pyspark  # noqa: F401
        pyspark_available = True
    except Exception:
        pyspark_available = False

    out = {
        "engine_executed": "dask_multicore",
        "pyspark_installed": pyspark_available,
        "elapsed_seconds": round(elapsed_dask, 4),
        "categories_processed": len(summary),
        "top5_categories_revenue": summary.head(5).to_dict(orient="records"),
        "note_cuml": "GPU local AMD RX 5700 XT (sem CUDA); cuML/RAPIDS configurado como celula opcional para Google Colab GPU T4.",
    }
    (METRICS_DIR / "distributed_job_report.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  [Dask/Distribuido] {len(summary)} categorias agregadas em {elapsed_dask:.3f}s (PySpark instalado={pyspark_available}).")
    return out


# Referencia PySpark pronta para cluster (executar com: spark-submit src/transformation/spark_job.py --spark)
def run_pyspark_job() -> None:
    from pyspark.sql import SparkSession, functions as F

    spark = SparkSession.builder.appName("RendeMais-SilverToGold").master("local[*]").getOrCreate()
    items = spark.read.parquet(str(SILVER_DIR / "order_items.parquet"))
    products = spark.read.parquet(str(SILVER_DIR / "products.parquet"))
    agg = (
        items.join(products, on="product_id", how="inner")
        .groupBy("product_category_name")
        .agg(
            F.count("*").alias("units"),
            F.sum("price").alias("revenue_brl"),
            F.avg("price").alias("avg_price"),
            F.avg("freight_value").alias("avg_freight"),
        )
        .orderBy(F.desc("revenue_brl"))
    )
    agg.show(10, truncate=False)
    spark.stop()


if __name__ == "__main__":
    import sys

    if "--spark" in sys.argv:
        run_pyspark_job()
    else:
        run_distributed_aggregation()
