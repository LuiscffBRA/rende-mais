# Rende+ — Script 1-clique para reproduzir o pipeline completo no Windows PowerShell
param(
    [switch]$SkipIngest,
    [switch]$LaunchApp,
    [switch]$StartDockerCore
)

$ErrorActionPreference = "Stop"
$Py = ".\.venv\Scripts\python.exe"
$Dbt = ".\.venv\Scripts\dbt.exe"

if ($StartDockerCore) {
    Write-Host ">>> Subindo containers Docker (profile core: MinIO, Postgres, MLflow)..." -ForegroundColor Cyan
    docker compose --profile core up -d
}

if (-not $SkipIngest) {
    Write-Host ">>> [1/10] Ingestao real (Olist + Open-Meteo + BCB SGS + dlt)..." -ForegroundColor Cyan
    & $Py -m src.ingestion.dlt_pipeline
    & $Py -m src.ingestion.pilot_paint_store
    & $Py -m src.ingestion.influx_writer
    & $Py -m src.ingestion.schemaspy_export
}

Write-Host ">>> [2/10] dbt run & dbt test (DuckDB)..." -ForegroundColor Cyan
& $Dbt run --project-dir src\transformation\dbt_project --profiles-dir src\transformation\dbt_project
& $Dbt test --project-dir src\transformation\dbt_project --profiles-dir src\transformation\dbt_project

Write-Host ">>> [3/10] Feature Engineering (Set A Leroy vs Set B +12 Secretas)..." -ForegroundColor Cyan
& $Py -m src.transformation.feature_engineering
& $Py -m src.transformation.spark_job

Write-Host ">>> [4/10] Nao supervisionado (K-Means, Apriori, Isolation Forest)..." -ForegroundColor Cyan
& $Py -m src.ml.unsupervised

Write-Host ">>> [5/10] Regressao + CV Temporal + Ablacao + MLflow..." -ForegroundColor Cyan
& $Py -m src.ml.train_regression

Write-Host ">>> [6/10] Bateria completa de Testes Estatisticos..." -ForegroundColor Cyan
& $Py -m src.ml.statistical_tests

Write-Host ">>> [7/10] Series Temporais, River Online, ML Federado, SHAP & WebML..." -ForegroundColor Cyan
& $Py -m src.ml.train_timeseries
& $Py -m src.ml.online_river
& $Py -m src.ml.federated_flower
& $Py -m src.ml.explainability
& $Py -m src.ml.export_webml

Write-Host ">>> [8/10] Motor Trigger Level, Backtest ROI (Bootstrap) & 2.500 Stress-Tests..." -ForegroundColor Cyan
& $Py -m src.optimization.roi_backtest

Write-Host ">>> [9/10] Modulos especializados (Qdrant, Grafo Neo4j, Drift & BI Export)..." -ForegroundColor Cyan
& $Py -m src.specialized.vector_npi
& $Py -m src.specialized.graph_kits
& $Py -m src.observability.drift_monitor
& $Py -m src.export_bi

Write-Host ">>> [10/10] Slides & Testes automatizados (pytest)..." -ForegroundColor Cyan
& $Py presentation\generate_slides.py
& .\.venv\Scripts\pytest.exe -q

Write-Host ">>> Pipeline Rende+ concluido com sucesso!" -ForegroundColor Green
if ($LaunchApp) {
    Write-Host ">>> Abrindo Streamlit em http://localhost:8501 ..." -ForegroundColor Yellow
    & .\.venv\Scripts\streamlit.exe run app\Home.py --server.port 8501
}
