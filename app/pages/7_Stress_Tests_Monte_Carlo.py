"""Pagina 7 — Laboratorio de Stress-Tests (2.500+ Simulacoes Monte Carlo ao Vivo)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.style import apply_brand_css, check_artifacts_ready, fmt_brl, load_json, plotly_light_theme, render_sidebar_brand
from src.config import BRAND, METRICS_DIR
from src.optimization.roi_backtest import run_monte_carlo_stress_tests

st.set_page_config(page_title="Stress-Tests Monte Carlo | Rende+", page_icon="🧪", layout="wide")
apply_brand_css()
render_sidebar_brand()

st.title("🧪 Laboratório de Stress-Tests (Milhares de Simulações Monte Carlo)")
st.caption("Submete o motor `Trigger Level + MOQ` a milhares de cenários extremos de demanda (chuva/obra), atrasos de fornecedor (0,7x–1,85x), Selic (7,5%–16,5%) e validade.")

if not check_artifacts_ready():
    st.stop()

roi = load_json("roi_backtest_report.json")
mc = roi["monte_carlo_2500"]

c_btn, c_n = st.columns([1.2, 2.0])
n_custom = c_n.slider("Rodar novo lote de simulações ao vivo:", 500, 10000, 2500, 500)
if c_btn.button("🚀 Executar Stress-Test Agora", type="primary", use_container_width=True):
    with st.spinner(f"Rodando {n_custom:,} cenários Monte Carlo..."):
        mc = run_monte_carlo_stress_tests(n_scenarios=n_custom)
    st.success(f"Concluído: {n_custom:,} cenários validados com {mc['invariant_violations']} violações de MOQ!")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Cenários Testados", f"{mc['n_scenarios']:,}".replace(",", "."))
m2.metric("Violações MOQ / Negativos", mc["invariant_violations"], "Invariante 100% OK" if mc["invariant_violations"] == 0 else "Atenção")
m3.metric("Decisões ADIAR", f"{mc['pct_defer']:.1f}%")
m4.metric("Alertas de Validade", mc["validity_alerts_triggered"])
m5.metric("Economia Média / Decisão", fmt_brl(mc["mean_cash_saved_per_decision_brl"]), f"P90 = {fmt_brl(mc['p90_cash_saved_brl'])}")

sample = pd.read_csv(METRICS_DIR / "monte_carlo_sample.csv")
col_a, col_b = st.columns(2)
with col_a:
    fig1 = px.histogram(
        sample, x="cash_saved_brl", color="action", nbins=30,
        title="Distribuição de Caixa Salvo por Decisão (amostra de 200 cenários)",
        color_discrete_map={"ADIAR": BRAND["success"], "COMPRAR": BRAND["accent"], "ALERTA_VALIDADE": BRAND["danger"]},
    )
    plotly_light_theme(fig1, height=360)
    st.plotly_chart(fig1, use_container_width=True)
with col_b:
    fig2 = px.scatter(
        sample, x="lt_shock_x", y="stockout_prob_defer_pct", color="action", size="forecast_weekly",
        hover_data=["selic_pct", "naive_qty", "rende_qty"],
        title="Choque de Atraso do Fornecedor vs. Risco de Ruptura",
        color_discrete_map={"ADIAR": BRAND["success"], "COMPRAR": BRAND["accent"], "ALERTA_VALIDADE": BRAND["danger"]},
    )
    plotly_light_theme(fig2, height=360)
    st.plotly_chart(fig2, use_container_width=True)

cat_map = pd.read_csv(ROOT / "data" / "pilot_paint_store" / "catalogo_loja_tintas_simulado.csv").set_index("codigo_sku")["descricao_produto"].to_dict()
sample_disp = sample.copy()
sample_disp["Produto"] = sample_disp["sku"].map(lambda s: cat_map.get(s, s))
sample_disp = sample_disp[["scenario_id", "Produto", "selic_pct", "lt_shock_x", "forecast_weekly", "stock_cur", "trigger_level", "naive_qty", "rende_qty", "action", "cash_saved_brl", "stockout_prob_defer_pct"]].rename(
    columns={
        "scenario_id": "Cenário",
        "selic_pct": "Selic (%)",
        "lt_shock_x": "Atraso (×)",
        "forecast_weekly": "Demanda/sem",
        "stock_cur": "Estoque",
        "trigger_level": "Gatilho",
        "naive_qty": "Regra Fixa",
        "rende_qty": "Rende+",
        "action": "Ação",
        "cash_saved_brl": "Salvo (R$)",
        "stockout_prob_defer_pct": "Risco (%)",
    }
)
st.dataframe(sample_disp, use_container_width=True, hide_index=True)
