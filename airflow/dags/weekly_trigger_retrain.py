"""DAG semanal do Apache Airflow — rotina automatizada inspirada no caso Leroy Merlin.

Executa toda segunda-feira as 05h00:
  1. Ingestao Bronze (dlt + Open-Meteo + BCB SGS + ERP Loja)
  2. Transformacao dbt (Silver -> Gold + testes de qualidade)
  3. Feature Engineering (Set A Leroy + 12 Features Secretas Rende+)
  4. Monitoramento de Drift (PSI + KS-Test) e Retreino/Atualizacao MLflow
  5. Calculo semanal do Trigger Level + MOQ e exportacao da Lista de Compras
"""
from __future__ import annotations

from datetime import datetime, timedelta

try:
    from airflow import DAG
    from airflow.operators.bash import BashOperator
except ImportError:
    DAG = None
    BashOperator = None


if DAG is not None:
    default_args = {
        "owner": "luis-carlos-rendemais",
        "depends_on_past": False,
        "email_on_failure": False,
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
    }

    with DAG(
        dag_id="rendemais_weekly_trigger_level",
        description="Pipeline semanal Rende+ (estilo Leroy Merlin): ETL -> dbt -> Regressao -> Drift -> Trigger Level",
        default_args=default_args,
        schedule="0 5 * * 1",
        start_date=datetime(2026, 1, 1),
        catchup=False,
        tags=["rende+", "regressao", "trigger-level", "medalhao", "mlops"],
    ) as dag:
        t_ingest = BashOperator(
            task_id="ingest_bronze_silver_dlt",
            bash_command="cd /opt/airflow && python -m src.ingestion.dlt_pipeline",
        )
        t_dbt_run = BashOperator(
            task_id="dbt_run_marts",
            bash_command="cd /opt/airflow && dbt run --project-dir src/transformation/dbt_project --profiles-dir src/transformation/dbt_project",
        )
        t_dbt_test = BashOperator(
            task_id="dbt_quality_tests",
            bash_command="cd /opt/airflow && dbt test --project-dir src/transformation/dbt_project --profiles-dir src/transformation/dbt_project",
        )
        t_features = BashOperator(
            task_id="feature_engineering_gold",
            bash_command="cd /opt/airflow && python -m src.transformation.feature_engineering",
        )
        t_train = BashOperator(
            task_id="train_regression_mlflow",
            bash_command="cd /opt/airflow && python -m src.ml.train_regression",
        )
        t_drift = BashOperator(
            task_id="observability_drift_check",
            bash_command="cd /opt/airflow && python -m src.observability.drift_monitor",
        )
        t_trigger = BashOperator(
            task_id="compute_trigger_level_orders",
            bash_command="cd /opt/airflow && python -m src.optimization.roi_backtest",
        )
        t_bi = BashOperator(
            task_id="export_bi_superset_powerbi",
            bash_command="cd /opt/airflow && python -m src.export_bi",
        )

        t_ingest >> t_dbt_run >> t_dbt_test >> t_features >> [t_train, t_drift]
        t_train >> t_trigger >> t_bi
