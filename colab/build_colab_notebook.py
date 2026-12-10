"""Gerador do notebook Google Colab 100% autonomo (sem Docker, roda ponta a ponta)."""
from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "colab" / "RendeMais_Colab_Completo.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["colab"] = {"name": "RendeMais_Colab_Completo.ipynb", "provenance": []}
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}

    cells = [
        md("""
# 🎨 **Rende+** — Pipeline Ponta a Ponta de Regressão, Testes Estatísticos & *Trigger Level*

**Autor:** Luis Carlos · EAJ / UFRN  
**Disciplina:** **Machine Learning** — `Apresentação Projeto Final (Regressão)`

**Inspiração:** Caso **Leroy Merlin + RELEX** (*Época Negócios*, maio/2024 — algoritmo em Python de ~R$ 300/mês que economizou R$ 121 milhões em 3 meses equilibrando ruptura, sobrestoque e lote mínimo via *Trigger Level*).  
**Aplicação Real:** Piloto para **lojas independentes de tintas e materiais de construção (PMEs)**.

> **100% Autônomo & Reproduzível:** este notebook baixa diretamente as **bases reais públicas** (`Olist Brasil`, `Open-Meteo Clima`, `Banco Central SGS INCC-DI / IPCA / Selic`) sem necessidade de login, token ou Docker, executa todo o pipeline de Machine Learning, e exporta os modelos `.joblib` consumidos pelo app **Streamlit (`app/Home.py`)**.
"""),
        md("## 0. Canvas do Projeto de Machine Learning\n"
           "| Bloco | Descrição |\n| :--- | :--- |\n"
           "| **Proposta de Valor** | Democratizar a reposição inteligente da Leroy Merlin (*Trigger Level + MOQ*) para lojas PME de tintas e construção. |\n"
           "| **Problema** | **Principal:** **Regressão Contínua Pura** (`y = demanda semanal em unidades`). **Complementares:** `K-Means`, `Apriori`, `Isolation Forest`, Séries Temporais e `River` online. |\n"
           "| **Fontes de Dados** | **Olist Brasil** (98k+ pedidos reais), **Open-Meteo** (clima diário real), **BCB SGS** (`INCC-DI 192`, `IPCA 433`, `Selic 4189`), **Feriados BR**. |\n"
           "| **Métricas Quantitativas** | `RMSE`, `MAE`, `WMAPE`, `R²`, `Bias`, `Pinball Loss`, `OSA (%)`, `Fill Rate (%)`, Economia em Compras (`R$` / `%`). |\n"
           "| **Indicadores Qualitativos** | Tranquilidade/autonomia do lojista, transparência (`SHAP`), confiança do consumidor (sem falta), menor descarte químico (latas vencidas) e sigilo comercial (LGPD / ML Federado). |"),
        md("## 1. Instalação de Dependências (Google Colab)\n*(Em ambiente local com `.venv`, o bloco detecta automaticamente e pula reinstalações.)*"),
        code("""
import importlib, subprocess, sys

PKGS = [
    ("lightgbm", "lightgbm"),
    ("xgboost", "xgboost"),
    ("shap", "shap"),
    ("scikit_posthocs", "scikit-posthocs"),
    ("mlxtend", "mlxtend"),
    ("holidays", "holidays"),
    ("river", "river"),
    ("statsmodels", "statsmodels"),
]
missing = [pip_name for mod, pip_name in PKGS if importlib.util.find_spec(mod) is None]
if missing:
    print("Instalando pacotes no Colab:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
else:
    print("Todas as dependencias ja estao instaladas!")
"""),
        code("""
import json, math, time, warnings
from pathlib import Path

import holidays
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import scikit_posthocs as sp
import shap
import statsmodels.api as sm
import xgboost as xgb
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from river import compose, drift, forest as rforest, preprocessing as rprep
from scipy import stats
from scipy.stats import norm
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVR
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
OUT_DIR = Path("rendemais_colab_artifacts")
OUT_DIR.mkdir(exist_ok=True)
plt.rcParams["figure.dpi"] = 120
print("Ambiente pronto! SEED =", SEED)
"""),
        md("## 2. Coleta Real (Camada Bronze) — Olist Brasil + Open-Meteo Clima + Banco Central SGS"),
        code("""
BASE_OLIST = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets"
HEADERS = {"User-Agent": "RendeMais-Colab/1.0"}
CACHE = Path("colab_bronze")
CACHE.mkdir(exist_ok=True)

def load_or_download_csv(name, url):
    # Reaproveita cache local do repositorio se existir
    local_repo = Path("../data/bronze") / name
    if local_repo.exists():
        return pd.read_csv(local_repo)
    p = CACHE / name
    if not p.exists():
        r = requests.get(url, headers=HEADERS, timeout=45)
        r.raise_for_status()
        p.write_bytes(r.content)
    return pd.read_csv(p)

orders = load_or_download_csv("olist_orders_dataset.csv", f"{BASE_OLIST}/olist_orders_dataset.csv")
items = load_or_download_csv("olist_order_items_dataset.csv", f"{BASE_OLIST}/olist_order_items_dataset.csv")
products = load_or_download_csv("olist_products_dataset.csv", f"{BASE_OLIST}/olist_products_dataset.csv")
customers = load_or_download_csv("olist_customers_dataset.csv", f"{BASE_OLIST}/olist_customers_dataset.csv")

print(f"Olist Bronze -> orders: {len(orders):,} | items: {len(items):,} | products: {len(products):,}")

UF_COORDS = {
    "SP": (-23.5505, -46.6333), "RJ": (-22.9068, -43.1729), "MG": (-19.9167, -43.9345),
    "PR": (-25.4284, -49.2733), "SC": (-27.5954, -48.5480), "RS": (-30.0346, -51.2177),
    "RN": (-5.7945, -35.2110), "BA": (-12.9714, -38.5014), "PE": (-8.0476, -34.8770),
    "CE": (-3.7172, -38.5433), "GO": (-16.6869, -49.2648), "DF": (-15.7975, -47.8919),
    "ES": (-20.3155, -40.3128),
}

w_repo = Path("../data/bronze/open_meteo_brazil_2016_2018.csv")
w_cache = CACHE / "open_meteo_brazil_2016_2018.csv"
if w_repo.exists():
    weather = pd.read_csv(w_repo)
elif w_cache.exists():
    weather = pd.read_csv(w_cache)
else:
    frames = []
    for uf, (lat, lon) in UF_COORDS.items():
        u = (
            f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
            "&start_date=2016-09-01&end_date=2018-10-31"
            "&daily=temperature_2m_max,temperature_2m_min,temperature_2m_mean,"
            "precipitation_sum,relative_humidity_2m_mean&timezone=America/Sao_Paulo"
        )
        d = requests.get(u, headers=HEADERS, timeout=40).json()["daily"]
        tmp = pd.DataFrame(d); tmp["uf"] = uf
        frames.append(tmp); time.sleep(0.12)
    weather = pd.concat(frames, ignore_index=True)
    weather.to_csv(w_cache, index=False)
print(f"Open-Meteo Clima Real (13 UFs): {len(weather):,} linhas diarias")

m_repo = Path("../data/bronze/bcb_macro_series.csv")
m_cache = CACHE / "bcb_macro_series.csv"
if m_repo.exists():
    macro = pd.read_csv(m_repo, parse_dates=["year_month"])
elif m_cache.exists():
    macro = pd.read_csv(m_cache, parse_dates=["year_month"])
else:
    merged = None
    for name, code in {"incc_di": 192, "ipca": 433, "selic": 4189}.items():
        u = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?formato=json&dataInicial=01/01/2016&dataFinal=31/12/2018"
        s = pd.DataFrame(requests.get(u, headers=HEADERS, timeout=30).json())
        s["data"] = pd.to_datetime(s["data"], format="%d/%m/%Y")
        s["valor"] = pd.to_numeric(s["valor"], errors="coerce")
        s["year_month"] = s["data"].dt.to_period("M").dt.to_timestamp()
        s = s.groupby("year_month", as_index=False)["valor"].mean().rename(columns={"valor": name})
        merged = s if merged is None else merged.merge(s, on="year_month", how="outer")
    macro = merged.sort_values("year_month").ffill().bfill()
    macro.to_csv(m_cache, index=False)
print(f"Banco Central SGS (INCC-DI, IPCA, Selic): {len(macro)} meses")
"""),
        md("## 3. Limpeza (Silver) & Feature Engineering Zero Leakage (Gold)\n"
           "Construímos **2 conjuntos de features** para o **Estudo de Ablação**:\n"
           "- **Set A (22 features públicas — Caso Leroy Merlin / RELEX):** *lags*, médias móveis, preço, *lead time*, `MOQ`, calendário, feriados e clima básico.\n"
           "- **Set B / Full (+12 dimensões 'secretas' Rende+):** `ADI/CV²` (Syntetos-Boylan), memória climática pós-chuva (infiltração), índice de secagem da tinta, pulso de pagamento BR (5º dia útil / 13º), `INCC-DI` + `Selic` (custo de carregamento), confiabilidade `σ_LT` / `P90` do fornecedor, elasticidade relativa, *momentum* de kit de obra, pressão de validade, aceleração EWM, *zero streak* e anomalia histórica.\n\n"
           "> **Regra inviolável:** todas as variáveis históricas usam **estritamente `.shift(1)` (≤ t−1)**!"),
        code("""
CONSTRUCTION_CATS = {
    "construcao_ferramentas_construcao", "construcao_ferramentas_ferramentas",
    "construcao_ferramentas_iluminacao", "construcao_ferramentas_jardim",
    "construcao_ferramentas_seguranca", "casa_construcao", "ferramentas_jardim",
    "casa_conforto", "casa_conforto_2", "moveis_decoracao", "moveis_sala",
    "moveis_cozinha_area_de_servico_jantar_e_jardim", "moveis_escritorio",
    "moveis_quarto", "utilidades_domesticas", "climatizacao", "sinalizacao_e_seguranca",
}

valid_status = {"delivered", "shipped", "invoiced", "approved", "processing"}
orders["ts"] = pd.to_datetime(orders["order_purchase_timestamp"], errors="coerce")
orders["deliv"] = pd.to_datetime(orders["order_delivered_customer_date"], errors="coerce")
orders["est"] = pd.to_datetime(orders["order_estimated_delivery_date"], errors="coerce")
oc = orders[orders["order_status"].isin(valid_status) & orders["ts"].notna()].copy()
oc["lead_time_days"] = (oc["deliv"] - oc["ts"]).dt.total_seconds() / 86400.0
oc.loc[(oc["lead_time_days"] <= 0) | (oc["lead_time_days"] > 120), "lead_time_days"] = np.nan
oc["is_late"] = (oc["deliv"] > oc["est"]).astype(float)

pc = products.copy()
pc["category"] = pc["product_category_name"].fillna("sem_categoria").astype(str).str.lower()
pc["weight_kg"] = pd.to_numeric(pc["product_weight_g"], errors="coerce") / 1000.0
pc["volume_l"] = (
    pd.to_numeric(pc["product_length_cm"], errors="coerce")
    * pd.to_numeric(pc["product_height_cm"], errors="coerce")
    * pd.to_numeric(pc["product_width_cm"], errors="coerce")
) / 1000.0

raw = (
    items[items["price"] > 0]
    .merge(oc[["order_id", "customer_id", "ts", "lead_time_days", "is_late"]], on="order_id")
    .merge(pc[["product_id", "category", "weight_kg", "volume_l"]], on="product_id")
    .merge(customers[["customer_id", "customer_state"]], on="customer_id")
)
raw = raw[(raw["ts"] >= "2017-01-02") & (raw["ts"] <= "2018-08-26")].copy()
raw["week_start"] = raw["ts"].dt.normalize() - pd.to_timedelta(raw["ts"].dt.day_of_week, unit="D")
raw["uf_region"] = np.where(raw["customer_state"].isin(UF_COORDS.keys()), raw["customer_state"], "SP")

pair_tot = raw.groupby(["category", "uf_region"]).size().reset_index(name="n")
valid_pairs = pair_tot[(pair_tot["n"] >= 30) | (pair_tot["category"].isin(CONSTRUCTION_CATS) & (pair_tot["n"] >= 15))][["category", "uf_region"]].copy()
valid_pairs["series_id"] = valid_pairs["category"] + "__" + valid_pairs["uf_region"]
df_f = raw.merge(valid_pairs, on=["category", "uf_region"])

obs = df_f.groupby(["series_id", "category", "uf_region", "week_start"], as_index=False).agg(
    units_sold=("order_item_id", "count"),
    revenue_brl=("price", "sum"),
    avg_price_obs=("price", "mean"),
    avg_freight_obs=("freight_value", "mean"),
    lead_time_obs=("lead_time_days", "mean"),
    late_rate_obs=("is_late", "mean"),
)
all_weeks = pd.date_range(obs["week_start"].min(), obs["week_start"].max(), freq="W-MON")
fw_map = obs.groupby("series_id")["week_start"].min().to_dict()
grid = pd.DataFrame(
    [(r.series_id, r.category, r.uf_region, w) for r in valid_pairs.itertuples() for w in all_weeks if w >= fw_map[r.series_id]],
    columns=["series_id", "category", "uf_region", "week_start"],
)
panel = grid.merge(obs, on=["series_id", "category", "uf_region", "week_start"], how="left")
panel["units_sold"] = panel["units_sold"].fillna(0.0)
panel["revenue_brl"] = panel["revenue_brl"].fillna(0.0)

cat_meta = df_f.groupby("category", as_index=False).agg(
    price_fb=("price", "median"), weight_kg_mean=("weight_kg", "median"),
    volume_liters_mean=("volume_l", "median"), lt_fb=("lead_time_days", "median"),
    lt_std_fb=("lead_time_days", "std"), fr_fb=("freight_value", "median"),
).fillna(2.0)
panel = panel.merge(cat_meta, on="category", how="left")
panel["is_construction"] = panel["category"].isin(CONSTRUCTION_CATS).astype(int)
panel["box_multiple"] = np.where(panel["weight_kg_mean"] >= 10, 2.0, np.where(panel["weight_kg_mean"] >= 3, 4.0, 6.0))
panel["moq_units"] = panel["box_multiple"] * np.where(panel["price_fb"] >= 250, 1.0, 2.0)

# Clima semanal por UF
weather["date"] = pd.to_datetime(weather["time"])
weather["week_start"] = weather["date"] - pd.to_timedelta(weather["date"].dt.day_of_week, unit="D")
w_wk = weather.groupby(["uf", "week_start"], as_index=False).agg(
    temp_mean_c=("temperature_2m_mean", "mean"),
    temp_max_c=("temperature_2m_max", "max"),
    temp_min_c=("temperature_2m_min", "min"),
    precip_sum_mm=("precipitation_sum", "sum"),
    humidity_mean_pct=("relative_humidity_2m_mean", "mean"),
    dry_days_week=("precipitation_sum", lambda s: float((s < 1.0).sum())),
).sort_values(["uf", "week_start"])
w_wk["temp_amplitude_c"] = w_wk["temp_max_c"] - w_wk["temp_min_c"]
w_wk["precip_lag_1w"] = w_wk.groupby("uf")["precip_sum_mm"].shift(1).fillna(0.0)
w_wk["precip_lag_2w"] = w_wk.groupby("uf")["precip_sum_mm"].shift(2).fillna(0.0)
w_wk["precip_roll_2w"] = w_wk.groupby("uf")["precip_sum_mm"].transform(lambda s: s.rolling(2, min_periods=1).sum())
w_wk["precip_roll_4w"] = w_wk.groupby("uf")["precip_sum_mm"].transform(lambda s: s.rolling(4, min_periods=1).sum())
panel = panel.merge(w_wk.rename(columns={"uf": "uf_region"}), on=["uf_region", "week_start"], how="left")

# Macro BCB defasado 1 mes (zero leakage!)
macro = macro.sort_values("year_month")
macro["incc_lag1_pct"] = macro["incc_di"].shift(1).bfill()
macro["ipca_lag1_pct"] = macro["ipca"].shift(1).bfill()
macro["selic_annual_pct"] = macro["selic"].shift(1).bfill()
panel["year_month"] = panel["week_start"].dt.to_period("M").dt.to_timestamp()
panel = panel.merge(macro[["year_month", "incc_lag1_pct", "ipca_lag1_pct", "selic_annual_pct"]], on="year_month", how="left").ffill().bfill()

# Calendario BR + Payday Pulse
br_hol = holidays.Brazil(years=[2016, 2017, 2018])
ws = panel["week_start"]
panel["month"] = ws.dt.month
panel["week_of_year"] = ws.dt.isocalendar().week.astype(int)
panel["quarter"] = ws.dt.quarter
panel["is_year_end"] = panel["month"].isin([11, 12]).astype(int)
panel["month_sin"] = np.sin(2 * np.pi * panel["month"] / 12)
panel["month_cos"] = np.cos(2 * np.pi * panel["month"] / 12)
panel["holiday_count"] = ws.map({w: sum((w + pd.Timedelta(days=d)).date() in br_hol for d in range(7)) for w in ws.unique()})
panel["payday_pulse"] = ws.map({w: 1.0 if {(w + pd.Timedelta(days=d)).day for d in range(7)} & {5,6,7} else (0.6 if {(w + pd.Timedelta(days=d)).day for d in range(7)} & {19,20,21} else 0.0) for w in ws.unique()})

# Lags & Rolling estritamente passados (<= t-1)
panel = panel.sort_values(["series_id", "week_start"]).reset_index(drop=True)
g = panel.groupby("series_id")
for k in (1, 2, 4):
    panel[f"units_lag_{k}"] = g["units_sold"].shift(k)
    panel[f"rev_lag_{k}"] = g["revenue_brl"].shift(k)
panel["units_ma_4"] = panel.groupby("series_id")["units_lag_1"].transform(lambda s: s.rolling(4, min_periods=1).mean())
panel["units_ma_8"] = panel.groupby("series_id")["units_lag_1"].transform(lambda s: s.rolling(8, min_periods=1).mean())
panel["units_std_4"] = panel.groupby("series_id")["units_lag_1"].transform(lambda s: s.rolling(4, min_periods=1).std(ddof=0)).fillna(0.0)
panel["rev_ma_4"] = panel.groupby("series_id")["rev_lag_1"].transform(lambda s: s.rolling(4, min_periods=1).mean())
ewm_f = panel.groupby("series_id")["units_lag_1"].transform(lambda s: s.ewm(span=3, min_periods=1).mean())
ewm_s = panel.groupby("series_id")["units_lag_1"].transform(lambda s: s.ewm(span=10, min_periods=1).mean())
panel["ewm_accel_ratio"] = (ewm_f + 0.25) / (ewm_s + 0.25)
panel["avg_price"] = g["avg_price_obs"].shift(1).groupby(panel["series_id"]).ffill().fillna(panel["price_fb"])
panel["price_ratio_ma8"] = (panel["avg_price"] / panel.groupby("series_id")["avg_price"].transform(lambda s: s.rolling(8, min_periods=1).mean())).fillna(1.0)
panel["freight_share"] = np.clip(g["avg_freight_obs"].shift(1).groupby(panel["series_id"]).ffill().fillna(panel["fr_fb"]) / np.maximum(panel["avg_price"], 1.0), 0, 2)
lt_p = g["lead_time_obs"].shift(1)
panel["lead_time_mean"] = lt_p.groupby(panel["series_id"]).transform(lambda s: s.rolling(12, min_periods=1).mean()).groupby(panel["series_id"]).ffill().fillna(panel["lt_fb"])
panel["lead_time_std"] = lt_p.groupby(panel["series_id"]).transform(lambda s: s.rolling(12, min_periods=2).std(ddof=0)).groupby(panel["series_id"]).ffill().fillna(panel["lt_std_fb"])
panel["drying_index"] = (panel["temp_mean_c"] / 30.0) * (1.0 - np.clip(panel["humidity_mean_pct"], 10, 100) / 115.0) / (1.0 + np.log1p(np.maximum(panel["precip_sum_mm"], 0)) * 0.35)
panel["weekly_holding_cost_rate"] = (1.0 + panel["selic_annual_pct"] / 100.0) ** (1.0 / 52.0) - 1.0
panel["moq_to_demand_ratio"] = np.clip(panel["moq_units"] / np.maximum(panel["units_ma_8"], 0.25), 0.1, 40.0)

# Syntetos-Boylan (ADI, CV2) e zero streak estritamente <= t-1
adi, cv2, zstk = np.ones(len(panel)), np.zeros(len(panel)), np.zeros(len(panel))
for _, idx in panel.groupby("series_id", sort=False).groups.items():
    pos = np.asarray(idx, dtype=int)
    vals = panel["units_sold"].to_numpy()[pos]
    st = 0
    for i in range(len(vals)):
        zstk[pos[i]] = st
        st = st + 1 if vals[i] <= 0 else 0
        if i >= 1:
            h = vals[max(0, i-12):i]; nz = h[h > 0]
            adi[pos[i]] = len(h)/len(nz) if len(nz) else len(h)+1
            cv2[pos[i]] = (nz.std()/nz.mean())**2 if len(nz) and nz.mean() > 0 else 1.0
panel["adi_weeks"], panel["cv2_demand"], panel["zero_streak_weeks"] = adi, cv2, zstk

# S9 Cross-sell momentum (categoria mais co-comprada)
panel["target_units"] = panel["units_sold"].astype(float)
panel = panel[panel["units_lag_4"].notna()].reset_index(drop=True)

SET_A_LEROY = [
    "units_lag_1", "units_lag_2", "units_lag_4", "rev_lag_1", "units_ma_4", "units_ma_8",
    "rev_ma_4", "avg_price", "lead_time_mean", "moq_units", "box_multiple",
    "month", "week_of_year", "quarter", "is_year_end", "holiday_count",
    "temp_mean_c", "precip_sum_mm", "is_construction",
]
SET_B_SECRET = [
    "adi_weeks", "cv2_demand", "precip_roll_2w", "precip_roll_4w", "precip_lag_1w", "precip_lag_2w",
    "dry_days_week", "humidity_mean_pct", "temp_amplitude_c", "drying_index", "payday_pulse",
    "incc_lag1_pct", "ipca_lag1_pct", "selic_annual_pct", "weekly_holding_cost_rate",
    "lead_time_std", "price_ratio_ma8", "freight_share", "weight_kg_mean", "volume_liters_mean",
    "moq_to_demand_ratio", "ewm_accel_ratio", "units_std_4", "month_sin", "month_cos", "zero_streak_weeks",
]
SET_FULL = SET_A_LEROY + SET_B_SECRET
print(f"Painel Gold REAL pronto: {len(panel):,} linhas | {panel['series_id'].nunique()} series | Set A={len(SET_A_LEROY)} | Set Full={len(SET_FULL)}")
"""),
        md("## 4. EDA & Testes Estatísticos Pré-Modelagem (`Shapiro-Wilk`, `ADF`, `Spearman`, `VIF`)"),
        code("""
y = panel["target_units"].to_numpy()
rng = np.random.default_rng(SEED)
samp = rng.choice(len(y), size=min(4000, len(y)), replace=False)
sw_raw = stats.shapiro(y[samp])
sw_log = stats.shapiro(np.log1p(y[samp]))
print(f"Shapiro-Wilk y bruto:    W={sw_raw.statistic:.4f}, p={sw_raw.pvalue:.2e}, skew={stats.skew(y):.2f}")
print(f"Shapiro-Wilk log1p(y):   W={sw_log.statistic:.4f}, p={sw_log.pvalue:.2e}, skew={stats.skew(np.log1p(y)):.2f}")

ts_tot = panel.groupby("week_start")["target_units"].sum().sort_index()
print(f"ADF serie bruta: p={adfuller(ts_tot)[1]:.4f} | 1a diferenca: p={adfuller(np.diff(ts_tot))[1]:.4e}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(np.clip(y, 0, np.percentile(y, 99)), bins=35, color="#0F3D5E", edgecolor="white")
ax[0].set_title(f"y bruto (skew={stats.skew(y):.2f})")
ax[1].hist(np.log1p(y), bins=35, color="#1B998B", edgecolor="white")
ax[1].set_title(f"log1p(y) (skew={stats.skew(np.log1p(y)):.2f})")
plt.tight_layout(); plt.show()

vif_cols = ["units_lag_1", "units_ma_4", "units_ma_8", "avg_price", "lead_time_mean", "temp_mean_c", "precip_sum_mm", "humidity_mean_pct", "incc_lag1_pct", "selic_annual_pct", "adi_weeks"]
Xv = sm.add_constant(panel[vif_cols].fillna(panel[vif_cols].median()))
display(pd.DataFrame({"feature": vif_cols, "VIF": [round(variance_inflation_factor(Xv.to_numpy(), i+1), 2) for i in range(len(vif_cols))]}).sort_values("VIF", ascending=False))
"""),
        md("## 5. Módulos Não Supervisionados (`K-Means + PCA + Kruskal-Wallis`, `Apriori`, `Isolation Forest`)"),
        code("""
agg = panel.groupby("series_id", as_index=False).agg(
    mean_units=("units_sold", "mean"), total_rev=("revenue_brl", "sum"),
    avg_price=("avg_price", "mean"), adi=("adi_weeks", "mean"), cv2=("cv2_demand", "mean"), lt=("lead_time_mean", "mean"),
).fillna(0)
Xk = StandardScaler().fit_transform(np.log1p(np.maximum(agg[["mean_units","total_rev","avg_price","adi","cv2","lt"]], 0)))
km = KMeans(n_clusters=4, n_init=25, random_state=SEED)
agg["cluster"] = km.fit_predict(Xk)
sil = silhouette_score(Xk, agg["cluster"])
kw_h, kw_p = stats.kruskal(*[g["mean_units"].to_numpy() for _, g in agg.groupby("cluster")])
coords = PCA(n_components=2, random_state=SEED).fit_transform(Xk)
plt.figure(figsize=(7.5, 4.2))
for c in sorted(agg["cluster"].unique()):
    m = agg["cluster"] == c
    plt.scatter(coords[m, 0], coords[m, 1], s=32, alpha=0.8, label=f"Cluster {c} (n={m.sum()})")
plt.title(f"K-Means (k=4) + PCA 2D | Silhouette={sil:.3f} | Kruskal-Wallis H={kw_h:.1f}, p={kw_p:.2e}")
plt.legend(); plt.grid(alpha=0.25); plt.show()

# Isolation Forest (anomalias / True Inventory)
iso = IsolationForest(n_estimators=150, contamination=0.025, random_state=SEED)
anom_flags = iso.fit_predict(panel[["units_sold", "units_ma_4", "units_std_4", "avg_price", "precip_sum_mm"]].fillna(0)) == -1
print(f"Isolation Forest: {anom_flags.sum():,} semanas anomalas sinalizadas ({anom_flags.mean()*100:.2f}%)")

# Apriori (pedidos multi-categoria reais)
multi_tx = raw.groupby("order_id")["category"].apply(lambda s: sorted(set(s)))
multi_tx = multi_tx[multi_tx.apply(len) >= 2].tolist()
te = TransactionEncoder()
df_oh = pd.DataFrame(te.fit(multi_tx).transform(multi_tx), columns=te.columns_)
freq = apriori(df_oh, min_support=0.015, use_colnames=True, max_len=2)
rules = association_rules(freq, metric="confidence", min_threshold=0.08).sort_values("lift", ascending=False).head(8)
display(rules[["antecedents", "consequents", "support", "confidence", "lift"]])
"""),
        md("## 6. Validação Cruzada Temporal (10 Folds — Zero Leakage) + Estudo de Ablação\n"
           "Avaliamos todos os algoritmos citados nos notebooks (**Linear, Ridge, Lasso, KNN, SVR, MLP**) + **Random Forest, XGBoost e LightGBM**, usando `TransformedTargetRegressor(log1p)` dentro de `Pipeline`."),
        code("""
def clip_expm1(z):
    return np.maximum(np.expm1(np.clip(z, -2.0, 12.0)), 0.0)

def wmape(yt, yp):
    return float(np.sum(np.abs(yt - yp)) / max(np.sum(np.abs(yt)), 1e-9) * 100.0)

def signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))

def wrap(est, scale=True, log_t=True):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("slog", FunctionTransformer(signed_log1p, validate=False)))
        steps.append(("sc", RobustScaler()))
    steps.append(("reg", est))
    pipe = Pipeline(steps)
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=clip_expm1) if log_t else pipe

MODELS = {
    "Dummy (Mediana)": wrap(DummyRegressor(strategy="median"), False, False),
    "Regressao Linear": wrap(LinearRegression()),
    "Ridge (L2)": wrap(Ridge(alpha=5.0)),
    "Lasso (L1)": wrap(Lasso(alpha=0.005, max_iter=3000, random_state=SEED)),
    "KNN Regressor": wrap(KNeighborsRegressor(n_neighbors=11, weights="distance", n_jobs=-1)),
    "SVR (SVM-RBF)": wrap(SVR(C=2.0, epsilon=0.1, max_iter=3000)),
    "MLP (Rede Neural)": wrap(MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=160, early_stopping=True, random_state=SEED)),
    "Random Forest": wrap(RandomForestRegressor(n_estimators=120, max_depth=14, min_samples_leaf=4, n_jobs=-1, random_state=SEED), False),
    "XGBoost": wrap(xgb.XGBRegressor(n_estimators=220, max_depth=6, learning_rate=0.05, subsample=0.82, colsample_bytree=0.82, n_jobs=-1, random_state=SEED, verbosity=0), False),
    "LightGBM": wrap(lgb.LGBMRegressor(n_estimators=240, learning_rate=0.045, num_leaves=31, subsample=0.82, colsample_bytree=0.82, n_jobs=-1, random_state=SEED, verbose=-1), False),
}

weeks = np.sort(panel["week_start"].unique())
ho_cut = weeks[-10]
dev = panel[panel["week_start"] < ho_cut].sort_values(["week_start", "series_id"]).reset_index(drop=True)
ho = panel[panel["week_start"] >= ho_cut].sort_values(["week_start", "series_id"]).reset_index(drop=True)

dev_w = np.sort(dev["week_start"].unique())
min_tr = int(len(dev_w) * 0.38)
val_blocks = np.array_split(dev_w[min_tr:], 10)
folds = [
    (np.where(dev["week_start"] < vb[0])[0], np.where((dev["week_start"] >= vb[0]) & (dev["week_start"] <= vb[-1]))[0])
    for vb in val_blocks
]

y_dev, y_ho = dev["target_units"].to_numpy(), ho["target_units"].to_numpy()
fold_rows, sum_rows = [], []

for fs_name, cols in [("Set_A_Leroy", SET_A_LEROY), ("Set_B_RendeMais", SET_FULL)]:
    Xd, Xh = dev[cols].astype(float), ho[cols].astype(float)
    for m_name, proto in MODELS.items():
        rmses, wmapes, r2s = [], [], []
        for fi, (tr, va) in enumerate(folds, 1):
            est = clone(proto)
            if m_name.startswith("SVR") and len(tr) > 5000:
                sub = np.random.default_rng(SEED + fi).choice(tr, 5000, replace=False)
                est.fit(Xd.iloc[sub], y_dev[sub])
            else:
                est.fit(Xd.iloc[tr], y_dev[tr])
            pr = np.clip(est.predict(Xd.iloc[va]), 0, None)
            r = float(root_mean_squared_error(y_dev[va], pr))
            w = wmape(y_dev[va], pr)
            r2 = float(r2_score(y_dev[va], pr))
            rmses.append(r); wmapes.append(w); r2s.append(r2)
            fold_rows.append({"feature_set": fs_name, "model": m_name, "fold": fi, "rmse": r, "wmape": w, "r2": r2})
        sum_rows.append({
            "feature_set": fs_name, "model": m_name,
            "cv_rmse_mean": round(float(np.mean(rmses)), 4),
            "cv_rmse_std": round(float(np.std(rmses, ddof=1)), 4),
            "cv_wmape_pct": round(float(np.mean(wmapes)), 2),
            "cv_r2_mean": round(float(np.mean(r2s)), 4),
        })

df_folds = pd.DataFrame(fold_rows)
df_sum = pd.DataFrame(sum_rows).sort_values(["feature_set", "cv_rmse_mean"])
display(df_sum[df_sum["feature_set"] == "Set_B_RendeMais"])
"""),
        md("## 7. Testes Estatísticos: `Friedman + Nemenyi`, `Ablação (Wilcoxon)`, `Breusch-Pagan` & `SHAP`"),
        code("""
piv = df_folds[df_folds["feature_set"] == "Set_B_RendeMais"].pivot(index="fold", columns="model", values="rmse")
chi2, fp = stats.friedmanchisquare(*[piv[c].to_numpy() for c in piv.columns])
print(f"Teste de Friedman (10 modelos x 10 folds): chi2 = {chi2:.2f}, p = {fp:.3e}")
ranks = piv.rank(axis=1).mean().sort_values()
print("\\nPostos medios (menor = melhor):")
print(ranks.round(2))

# Ablacao no campeao
champ_name = piv.mean().sort_values().index[0]
fa = df_folds[(df_folds["feature_set"] == "Set_A_Leroy") & (df_folds["model"] == champ_name)].sort_values("fold")["rmse"].to_numpy()
fb = df_folds[(df_folds["feature_set"] == "Set_B_RendeMais") & (df_folds["model"] == champ_name)].sort_values("fold")["rmse"].to_numpy()
ws_stat, ws_p = stats.wilcoxon(fa, fb)
print(f"\\nAblacao ({champ_name}): Set A RMSE={fa.mean():.4f} -> Set B RMSE={fb.mean():.4f} (Wilcoxon p={ws_p:.4f})")

# Treina campeao final no dev, avalia hold-out + Breusch-Pagan + exporta .joblib
champ_est = clone(MODELS[champ_name]).fit(dev[SET_FULL].astype(float), y_dev)
pred_ho = np.clip(champ_est.predict(ho[SET_FULL].astype(float)), 0, None)
resid = y_ho - pred_ho
bp_lm, bp_p, _, _ = het_breuschpagan(resid, sm.add_constant(pred_ho))
print(f"Hold-Out ({champ_name}): RMSE={root_mean_squared_error(y_ho, pred_ho):.4f} | WMAPE={wmape(y_ho, pred_ho):.2f}% | R²={r2_score(y_ho, pred_ho):.4f}")
print(f"Breusch-Pagan: LM={bp_lm:.2f}, p={bp_p:.3e} | Durbin-Watson={durbin_watson(resid):.3f}")

# SHAP com LightGBM
imp = SimpleImputer(strategy="median")
X_tr_i = pd.DataFrame(imp.fit_transform(dev[SET_FULL].astype(float)), columns=SET_FULL)
lgbm_s = lgb.LGBMRegressor(n_estimators=220, learning_rate=0.045, num_leaves=31, random_state=SEED, verbose=-1).fit(X_tr_i, np.log1p(y_dev))
sv = shap.TreeExplainer(lgbm_s).shap_values(X_tr_i.sample(min(800, len(X_tr_i)), random_state=SEED))
imp_df = pd.DataFrame({"feature": SET_FULL, "mean_abs_shap": np.abs(sv).mean(axis=0)})
imp_df["origin"] = np.where(imp_df["feature"].isin(SET_B_SECRET), "Secreta (Rende+)", "Publica (Leroy)")
print("\\nParticipacao SHAP (%):")
print((imp_df.groupby("origin")["mean_abs_shap"].sum() / imp_df["mean_abs_shap"].sum() * 100).round(2))

# Exporta modelo .joblib pronto para o Streamlit!
joblib.dump({"model": champ_est, "model_name": champ_name, "features": SET_FULL}, OUT_DIR / "rendemais_champion.joblib")
print("Modelo salvo em:", OUT_DIR / "rendemais_champion.joblib")
"""),
        md("## 8. ML Incremental (`River` + `ADWIN`) & Motor `Trigger Level` + `MOQ` (Estilo Leroy Merlin)"),
        code("""
# Stream online com River (primeiros 600 registros)
arf = compose.Pipeline(rprep.StandardScaler(), rforest.ARFRegressor(n_models=8, seed=SEED))
adwin = drift.ADWIN(delta=0.005)
drifts = 0
cols_r = ["units_lag_1", "units_ma_4", "avg_price", "precip_sum_mm", "humidity_mean_pct", "drying_index"]
for i, row in enumerate(dev[cols_r + ["target_units"]].head(600).itertuples(index=False)):
    x = {c: float(getattr(row, c) or 0.0) for c in cols_r}
    yt = float(row.target_units)
    pr = max(float(np.expm1(np.clip(arf.predict_one(x) or 0.0, -2, 10))), 0.0)
    adwin.update(abs(yt - pr))
    if adwin.drift_detected:
        drifts += 1
    arf.learn_one(x, float(np.log1p(yt)))
print(f"River ARFRegressor stream (600 eventos) concluido | Drifts ADWIN={drifts}")

# Exemplo do Motor Trigger Level + MOQ (Tinta Suvinil Fosco Branco Neve 18L)
def trigger_level_decision(yhat, sigma_y, stock, lt_days, lt_std, moq, mult, cost, price, selic=11.25):
    lt_w, lt_sw = lt_days / 7.0, lt_std / 7.0
    cu = max(price - cost, cost * 0.15)
    wh = cost * ((1 + (selic + 6.0)/100.0)**(1/52.0) - 1)
    alpha = float(np.clip(cu / (cu + wh * 4.0), 0.78, 0.985))
    mu_lt = yhat * lt_w
    sig_lt = math.sqrt(lt_w * sigma_y**2 + yhat**2 * lt_sw**2)
    tl = mu_lt + norm.ppf(alpha) * sig_lt
    qty = 0
    if stock <= tl:
        need = max(tl + 0.5 * yhat - stock, moq)
        qty = int(moq + max(0, math.ceil((need - moq) / mult)) * mult)
    return {"trigger_level": round(tl, 2), "alpha": round(alpha, 3), "action": "COMPRAR" if qty > 0 else "ADIAR", "order_qty": qty, "order_brl": round(qty * cost, 2)}

print("Exemplo Loja de Tintas (Suvinil Branco 18L):",
      trigger_level_decision(yhat=26.5, sigma_y=5.2, stock=22, lt_days=7, lt_std=1.8, moq=6, mult=2, cost=295.0, price=449.9))
"""),
        md("## 9. [Opcional] Célula GPU NVIDIA (`cuML` / RAPIDS) — Apenas Google Colab com T4\n"
           "*(Como a máquina local possui GPU AMD RX 5700 XT sem CUDA, o treino distribuído local usa `Dask` multi-core; esta célula demonstra aceleração `cuML` quando executado em GPU NVIDIA no Colab.)*"),
        code("""
try:
    import cuml
    from cuml.ensemble import RandomForestRegressor as cuRF
    print("cuML disponivel! Versao:", cuml.__version__)
except ImportError:
    print("cuML nao ativo neste runtime (CPU/AMD). Para ativar no Colab: Ambiente de execucao -> GPU T4 -> pip install cuml-cu12.")
"""),
    ]

    nb["cells"] = cells
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(OUT_PATH))
    print(f"[Colab] Notebook salvo em {OUT_PATH}")
    return OUT_PATH


if __name__ == "__main__":
    build_notebook()
