"""Exporta tabelas Gold prontas para Power BI e Apache Superset + catalogo OpenMetadata."""
from __future__ import annotations

import json
import pandas as pd

from src.config import GOLD_DIR, GOVERNANCE_DIR, METRICS_DIR, PILOT_DIR, POWERBI_DIR
from src.optimization.trigger_level import TriggerInput, compute_trigger_decision


def export_bi_and_governance() -> dict:
    """Gera CSVs/Parquets prontos para Power BI / Superset + lista de compras atual da loja piloto."""
    print("=== [Rende+] Exportando BI (Power BI / Superset) & Catalogo OpenMetadata ===")
    cat = pd.read_csv(PILOT_DIR / "catalogo_loja_tintas_simulado.csv")
    sales = pd.read_csv(PILOT_DIR / "vendas_semanais_tintas_simulado.csv", parse_dates=["data_semana"])
    ho_p = pd.read_parquet(METRICS_DIR / "holdout_preds_pilot.parquet")
    ho_p["week_start"] = pd.to_datetime(ho_p["week_start"])
    latest_w = ho_p["week_start"].max()
    last_preds = ho_p[ho_p["week_start"] == latest_w].set_index("series_id")

    # Lista de compras semanal recomendada para os 60 SKUs da Loja de Tintas Piloto
    order_rows = []
    for r in cat.itertuples(index=False):
        sku = r.codigo_sku
        if sku in last_preds.index:
            yhat = float(last_preds.loc[sku, "pred_champion_rende"])
            p90 = float(last_preds.loc[sku, "pred_p90"])
            p50 = float(last_preds.loc[sku, "pred_p50"])
            sig = max((p90 - p50) / 1.2815, yhat * 0.2, 0.3)
        else:
            sub = sales[sales["codigo_sku"] == sku]["quantidade_vendida"].tail(8)
            yhat = max(float(sub.mean()), 0.5)
            sig = max(float(sub.std(ddof=0)), 0.4)

        dec = compute_trigger_decision(
            TriggerInput(
                sku=sku,
                forecast_weekly=yhat,
                forecast_std_weekly=sig,
                current_stock=float(r.estoque_atual),
                in_transit_stock=float(r.em_transito),
                lead_time_days=float(r.lead_time_medio_dias),
                lead_time_std_days=float(r.lead_time_std_dias),
                moq_units=int(r.lote_minimo_compra),
                box_multiple=int(r.multiplo_caixa),
                unit_cost_brl=float(r.custo_compra_unit),
                unit_price_brl=float(r.preco_venda_unit),
                selic_annual_pct=11.25,
                cross_sell_margin_loss_brl=float(r.margem_unit_brl) * 0.20,
                days_to_expire=float(r.dias_ate_vencimento),
            )
        )
        order_rows.append(
            {
                "codigo_sku": sku,
                "descricao_produto": r.descricao_produto,
                "marca": r.marca,
                "categoria": r.categoria,
                "fornecedor": r.fornecedor,
                "estoque_atual": int(r.estoque_atual),
                "em_transito": int(r.em_transito),
                "demanda_prevista_sem": round(yhat, 2),
                "incerteza_sigma": round(sig, 2),
                "safety_stock": dec.safety_stock,
                "trigger_level": dec.trigger_level,
                "lote_minimo_moq": int(r.lote_minimo_compra),
                "multiplo_caixa": int(r.multiplo_caixa),
                "cobertura_dias_atual": dec.days_of_supply_before,
                "cobertura_dias_pos_compra": dec.days_of_supply_after,
                "qtd_regra_fixa_manual": dec.naive_order_qty,
                "qtd_recomendada_rendemais": dec.recommended_order_qty,
                "acao": dec.action,
                "custo_pedido_rendemais_brl": round(dec.recommended_order_qty * float(r.custo_compra_unit), 2),
                "caixa_economizado_vs_manual_brl": dec.cash_saved_vs_naive_brl,
                "prob_ruptura_se_adiar_pct": dec.stockout_prob_if_defer,
                "dias_ate_vencimento": int(r.dias_ate_vencimento),
                "alerta_validade": dec.shelf_life_risk_flag,
                "justificativa": dec.reason,
            }
        )

    df_orders = pd.DataFrame(order_rows).sort_values(
        ["acao", "prob_ruptura_se_adiar_pct"], ascending=[True, False]
    )
    df_orders.to_csv(POWERBI_DIR / "lista_compras_semanal_tintas.csv", index=False)
    df_orders.to_excel(POWERBI_DIR / "lista_compras_semanal_tintas.xlsx", index=False)

    # Copia tabelas principais p/ Power BI / Superset
    pd.read_csv(METRICS_DIR / "model_summary_real.csv").to_csv(POWERBI_DIR / "bi_modelos_regressao_real.csv", index=False)
    pd.read_csv(METRICS_DIR / "model_summary_pilot.csv").to_csv(POWERBI_DIR / "bi_modelos_regressao_pilot.csv", index=False)
    pd.read_csv(METRICS_DIR / "ablation_test_real.csv").to_csv(POWERBI_DIR / "bi_ablacao_real.csv", index=False)
    pd.read_csv(METRICS_DIR / "ablation_test_pilot.csv").to_csv(POWERBI_DIR / "bi_ablacao_pilot.csv", index=False)
    pd.read_csv(METRICS_DIR / "clusters_real.csv").to_csv(POWERBI_DIR / "bi_clusters_real.csv", index=False)
    pd.read_csv(METRICS_DIR / "clusters_pilot.csv").to_csv(POWERBI_DIR / "bi_clusters_pilot.csv", index=False)
    sales.to_csv(POWERBI_DIR / "bi_vendas_tintas_piloto.csv", index=False)

    guide = """# Guia Rápido — Power BI & Apache Superset (Rende+)

## Power BI Desktop
1. Abra o Power BI Desktop → **Obter Dados → Pasta** (ou **Texto/CSV**).
2. Aponte para `docs/powerbi_export/` e carregue:
   - `lista_compras_semanal_tintas.csv` (Decisão semanal Trigger Level + MOQ)
   - `bi_vendas_tintas_piloto.csv` (Série histórica + clima real Natal/RN + BCB)
   - `bi_modelos_regressao_real.csv` e `bi_ablacao_real.csv` (Benchmark científico Olist)
   - `bi_clusters_pilot.csv` (Segmentação K-Means + PCA)
3. Relacione `codigo_sku` entre `lista_compras_semanal_tintas` e `bi_vendas_tintas_piloto`.
4. Também é possível conectar direto via **SQLite ODBC** em `data/rendemais.db` (Star Schema).

## Apache Superset (Docker)
```powershell
docker compose --profile enterprise up -d superset
# Acesse http://localhost:8088 (CSVs montados em /app/data)
```
"""
    (POWERBI_DIR / "README_BI.md").write_text(guide, encoding="utf-8")

    # Metadados de Governanca (formato compativel com catalogo OpenMetadata)
    catalog_meta = {
        "service": "rendemais_lakehouse",
        "owner": "Luis Carlos (Cientista de Dados / Founder Rende+)",
        "domain": "Retail Supply Chain & Demand Forecasting",
        "classification_policy": "LGPD_Compliant — Zero dados pessoais (PII) em tabelas Gold/Piloto",
        "lineage": [
            {"from": "api.olist_github", "to": "s3://bronze/olist_*.csv", "tool": "dlt_pipeline"},
            {"from": "api.open_meteo", "to": "s3://bronze/open_meteo_*.csv", "tool": "dlt_pipeline"},
            {"from": "api.bcb_sgs", "to": "duckdb.bronze_dlt.bcb_macro_series", "tool": "dlt"},
            {"from": "s3://bronze/*", "to": "s3://silver/*.parquet", "tool": "python_etl"},
            {"from": "duckdb.silver.*", "to": "duckdb.main_dbt_gold.mart_category_week_demand", "tool": "dbt-duckdb"},
            {"from": "s3://silver/*.parquet", "to": "s3://gold/gold_olist_demand_panel.parquet", "tool": "feature_engineering"},
            {"from": "s3://gold/*", "to": "mlflow.RendeMais-real", "tool": "train_regression"},
            {"from": "mlflow.RendeMais-pilot", "to": "powerbi_export/lista_compras_semanal_tintas.xlsx", "tool": "trigger_level"},
        ],
        "quality_rules": [
            "dbt not_null + unique em order_item_pk e cat_week_pk",
            "Zero temporal leakage verificado via pytest",
            "Invariante MOQ/multiplo validada em 2.500 cenarios Monte Carlo",
            "Monitoramento semanal de Data/Target Drift (PSI + KS-Test + River ADWIN)",
        ],
    }
    (GOVERNANCE_DIR / "openmetadata_catalog.json").write_text(
        json.dumps(catalog_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "skus_evaluated": len(df_orders),
        "buy_now_count": int((df_orders["acao"] == "COMPRAR").sum()),
        "validity_alert_count": int((df_orders["acao"] == "ALERTA_VALIDADE").sum()),
        "defer_count": int((df_orders["acao"] == "ADIAR").sum()),
        "total_order_rendemais_brl": round(float(df_orders["custo_pedido_rendemais_brl"].sum()), 2),
        "total_cash_saved_this_week_brl": round(float(df_orders["caixa_economizado_vs_manual_brl"].sum()), 2),
    }
    (METRICS_DIR / "weekly_order_summary_pilot.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  [BI] Lista semanal: {summary['buy_now_count']} COMPRAR | {summary['defer_count']} ADIAR | {summary['validity_alert_count']} ALERTA_VALIDADE | Caixa salvo=R$ {summary['total_cash_saved_this_week_brl']:,.2f}")
    return summary


if __name__ == "__main__":
    export_bi_and_governance()
