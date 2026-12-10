"""Configuracoes centrais do projeto Rende+."""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=False)

DATA_DIR = ROOT_DIR / "data"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
PILOT_DIR = DATA_DIR / "pilot_paint_store"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
WEBML_DIR = ARTIFACTS_DIR / "webml"

DOCS_DIR = ROOT_DIR / "docs"
SCHEMASPY_DIR = DOCS_DIR / "schemaspy"
POWERBI_DIR = DOCS_DIR / "powerbi_export"
GOVERNANCE_DIR = DOCS_DIR / "governance"

DUCKDB_PATH = DATA_DIR / "rendemais.duckdb"
SQLITE_PATH = DATA_DIR / "rendemais.db"

for _d in (
    BRONZE_DIR,
    SILVER_DIR,
    GOLD_DIR,
    PILOT_DIR,
    MODELS_DIR,
    METRICS_DIR,
    FIGURES_DIR,
    WEBML_DIR,
    SCHEMASPY_DIR,
    POWERBI_DIR,
    GOVERNANCE_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = int(os.getenv("RENDE_RANDOM_SEED", "42"))

# Brand palette — Rende+ (Azul Petroleo + Laranja Tinta + Verde Lucro)
BRAND = {
    "name": "Rende+",
    "tagline": "Inteligencia Preditiva de Estoque & Recompra",
    "primary": "#0F3D5E",      # Azul petroleo profundo
    "secondary": "#1A6B8A",    # Teal corporativo
    "accent": "#F26419",       # Laranja tinta / acao
    "gold": "#F6AE2D",         # Amarelo alerta / destaque
    "success": "#1B998B",      # Verde economia / margem
    "danger": "#D62828",       # Vermelho ruptura / risco
    "dark": "#0B1F2E",
    "light": "#F4F7FA",
    "muted": "#5C6F7E",
}

# Endpoints externos
OLIST_BASE_URL = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets"
OLIST_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# Coordenadas de referencia por macro-regiao / UF principal (Open-Meteo real)
UF_COORDS = {
    "SP": (-23.5505, -46.6333),
    "RJ": (-22.9068, -43.1729),
    "MG": (-19.9167, -43.9345),
    "PR": (-25.4284, -49.2733),
    "SC": (-27.5954, -48.5480),
    "RS": (-30.0346, -51.2177),
    "RN": (-5.7945, -35.2110),   # Natal / Macaiba (piloto loja de tintas!)
    "BA": (-12.9714, -38.5014),
    "PE": (-8.0476, -34.8770),
    "CE": (-3.7172, -38.5433),
    "GO": (-16.6869, -49.2648),
    "DF": (-15.7975, -47.8919),
    "ES": (-20.3155, -40.3128),
}

# Categorias DIY / Casa & Construcao no catalogo Olist
CONSTRUCTION_CATEGORIES = {
    "construcao_ferramentas_construcao",
    "construcao_ferramentas_ferramentas",
    "construcao_ferramentas_iluminacao",
    "construcao_ferramentas_jardim",
    "construcao_ferramentas_seguranca",
    "casa_construcao",
    "ferramentas_jardim",
    "casa_conforto",
    "casa_conforto_2",
    "moveis_decoracao",
    "moveis_sala",
    "moveis_cozinha_area_de_servico_jantar_e_jardim",
    "moveis_escritorio",
    "moveis_quarto",
    "utilidades_domesticas",
    "climatizacao",
    "sinalizacao_e_seguranca",
    "eletrodomesticos",
    "eletrodomesticos_2",
    "portateis_casa_forno_e_cafe",
}

# Series Banco Central do Brasil (SGS)
BCB_SERIES = {
    "incc_di": 192,    # INCC-DI variacao % mensal (FGV) — construcao civil
    "ipca": 433,       # IPCA variacao % mensal (IBGE)
    "selic": 4189,     # Taxa Selic acumulada no mes anualizada % a.a.
}

# Flags de integracao Docker (auto-fallback se indisponivel)
MINIO_ENABLED = os.getenv("MINIO_ENABLED", "false").lower() == "true"
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "http://localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "rendemais")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "rendemais123")

MLRUNS_DIR = ROOT_DIR / "mlruns"
MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').resolve().as_posix()}",
)

INFLUXDB_ENABLED = os.getenv("INFLUXDB_ENABLED", "false").lower() == "true"
INFLUXDB_URL = os.getenv("INFLUXDB_URL", "http://localhost:8086")
INFLUXDB_TOKEN = os.getenv("INFLUXDB_TOKEN", "rendemais-super-token")
INFLUXDB_ORG = os.getenv("INFLUXDB_ORG", "rendemais")
INFLUXDB_BUCKET = os.getenv("INFLUXDB_BUCKET", "demanda_clima")

QDRANT_ENABLED = os.getenv("QDRANT_ENABLED", "false").lower() == "true"
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

NEO4J_ENABLED = os.getenv("NEO4J_ENABLED", "false").lower() == "true"
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "rendemais123")

ELASTIC_ENABLED = os.getenv("ELASTIC_ENABLED", "false").lower() == "true"
ELASTIC_URL = os.getenv("ELASTIC_URL", "http://localhost:9200")

# Conjuntos de features para o Estudo de Ablacao
FEATURES_PUBLIC_LEROY = [
    "units_lag_1",
    "units_lag_2",
    "units_lag_4",
    "rev_lag_1",
    "rev_lag_2",
    "rev_lag_4",
    "units_ma_4",
    "units_ma_8",
    "rev_ma_4",
    "rev_ma_8",
    "avg_price",
    "lead_time_mean",
    "moq_units",
    "box_multiple",
    "month",
    "week_of_year",
    "quarter",
    "is_year_end",
    "holiday_count",
    "temp_mean_c",
    "precip_sum_mm",
    "is_construction",
]

FEATURES_SECRET_RENDE = [
    # S1: Intermitencia Syntetos-Boylan
    "adi_weeks",
    "cv2_demand",
    # S2: Memoria climatica pos-chuva (efeito infiltracao vs pintura)
    "precip_roll_2w",
    "precip_roll_4w",
    "precip_lag_1w",
    "precip_lag_2w",
    "dry_days_week",
    "is_waterproofing",
    "post_rain_x_waterproof",
    "rain_x_paint_ext",
    # S3: Indice de secagem de tinta (umidade x temp x amplitude)
    "humidity_mean_pct",
    "temp_amplitude_c",
    "drying_index",
    # S4: Pulso de pagamento BR (5o dia util, vale dia 20, 13o)
    "payday_pulse",
    "has_13th_salary_effect",
    # S5: Macro construcao civil (INCC-DI & IPCA defasados)
    "incc_lag1_pct",
    "ipca_lag1_pct",
    # S6: Custo financeiro dinamico (Selic no galpao)
    "selic_annual_pct",
    "weekly_holding_cost_rate",
    # S7: Confiabilidade real do fornecedor (volatilidade e P90)
    "lead_time_std",
    "lead_time_p90",
    "late_delivery_rate",
    # S8: Elasticidade e canibalizacao relativa
    "price_ratio_ma8",
    "price_ratio_macro",
    "freight_share",
    "weight_kg_mean",
    "volume_liters_mean",
    # S9: Momentum de kit de obra (Apriori / co-compra)
    "cross_sell_momentum",
    # S10: Pressao de validade / MOQ vs giro
    "moq_to_demand_ratio",
    "shelf_life_pressure",
    # S11: Regime, memoria longa & aceleracao (ewm + expanding mean <= t-1)
    "units_ewm_3",
    "units_ewm_12",
    "units_expanding_mean",
    "units_median_8",
    "ewm_accel_ratio",
    "units_std_4",
    "rev_std_4",
    "trend_slope_4w",
    "month_sin",
    "month_cos",
    "week_sin",
    "week_cos",
    # S12: Sinal de demanda censurada / anomalia historica
    "zero_streak_weeks",
    "anomaly_score_hist",
]

FEATURES_FULL = FEATURES_PUBLIC_LEROY + FEATURES_SECRET_RENDE
TARGET_COL = "target_units"
TARGET_REV_COL = "target_revenue"
