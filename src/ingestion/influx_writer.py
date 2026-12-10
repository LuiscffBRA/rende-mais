"""Exportador de series temporais para InfluxDB (com export Line Protocol local)."""
from __future__ import annotations

import json
import pandas as pd

from src.config import (
    INFLUXDB_BUCKET,
    INFLUXDB_ENABLED,
    INFLUXDB_ORG,
    INFLUXDB_TOKEN,
    INFLUXDB_URL,
    METRICS_DIR,
    PILOT_DIR,
    SILVER_DIR,
)


def export_timeseries_to_influx() -> dict:
    """Gera arquivo InfluxDB Line Protocol e envia ao container se ativo."""
    sales = pd.read_csv(PILOT_DIR / "vendas_semanais_tintas_simulado.csv", parse_dates=["data_semana"])
    agg = (
        sales.groupby(["data_semana", "categoria"], as_index=False)
        .agg(
            units=("quantidade_vendida", "sum"),
            revenue=("receita_brl", "sum"),
            temp_mean=("temp_mean_c", "mean"),
            precip_mm=("precip_sum_mm", "mean"),
            humidity=("humidity_mean_pct", "mean"),
        )
        .sort_values("data_semana")
    )

    lines = []
    for r in agg.itertuples(index=False):
        cat_tag = str(r.categoria).replace(" ", r"\ ").replace(",", r"\,")
        ts_ns = int(pd.Timestamp(r.data_semana).value)
        lines.append(
            f"demanda_semanal,loja=piloto_natal_rn,categoria={cat_tag} "
            f"units={int(r.units)}i,revenue={r.revenue:.2f},"
            f"temp_mean={r.temp_mean:.2f},precip_mm={r.precip_mm:.2f},humidity={r.humidity:.2f} {ts_ns}"
        )

    lp_path = SILVER_DIR / "influx_demanda_clima.lp"
    lp_path.write_text("\n".join(lines), encoding="utf-8")

    pushed = False
    if INFLUXDB_ENABLED:
        try:
            from influxdb_client import InfluxDBClient
            from influxdb_client.client.write_api import SYNCHRONOUS

            with InfluxDBClient(url=INFLUXDB_URL, token=INFLUXDB_TOKEN, org=INFLUXDB_ORG, timeout=3000) as client:
                write_api = client.write_api(write_options=SYNCHRONOUS)
                write_api.write(bucket=INFLUXDB_BUCKET, org=INFLUXDB_ORG, record=lines)
                pushed = True
        except Exception:
            pushed = False

    res = {
        "line_protocol_file": str(lp_path),
        "points_generated": len(lines),
        "pushed_to_influxdb": pushed,
        "influxdb_url": INFLUXDB_URL,
        "bucket": INFLUXDB_BUCKET,
    }
    (METRICS_DIR / "influx_export.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  [InfluxDB] {len(lines)} pontos em Line Protocol ({'enviado' if pushed else 'fallback local'}).")
    return res


if __name__ == "__main__":
    export_timeseries_to_influx()
