# Guia Rápido — Power BI & Apache Superset (Rende+)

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
