"""Rende+ — Pagina Inicial: Visao Executiva, Caso Leroy Merlin & ROI Simulado."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.style import apply_brand_css, check_artifacts_ready, fmt_brl, fmt_pt, load_json, plotly_light_theme, render_sidebar_brand
from src.config import BRAND, FIGURES_DIR, POWERBI_DIR

st.set_page_config(
    page_title="Rende+ | Inteligência Preditiva de Estoque",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_brand_css()
render_sidebar_brand()

st.markdown(
    """
    <div class="rende-hero">
      <div class="rende-badge">REGRESSÃO CONTÍNUA · MLOPS · TRIGGER LEVEL + MOQ</div>
      <h1>Rende<span style="color:#F26419;">+</span> — A tinta rende na parede, o caixa rende na loja.</h1>
      <p>Plataforma preditiva de demanda e recompra inteligente inspirada no caso <b>Leroy Merlin + RELEX</b>,
      adaptada para lojas de tintas e materiais de construção PME — com <b>12 dimensões proprietárias ("secretas")</b>
      provadas por validação cruzada temporal e testes estatísticos.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not check_artifacts_ready():
    st.stop()

reg = load_json("regression_summary.json")
stat = load_json("statistical_tests_report.json")
roi = load_json("roi_backtest_report.json")
ingest = load_json("ingestion_report.json")
weekly = load_json("weekly_order_summary_pilot.json")
shap_sum = load_json("shap_summary.json")

# KPIs Executivos
c1, c2, c3, c4, c5 = st.columns(5)
real_boot = roi["real"]["bootstrap_savings_vs_manual"]
pilot_boot = roi["pilot"]["bootstrap_savings_vs_manual"]
pilot_rende = [p for p in roi["pilot"]["policies"] if p["policy"] == "rendemais_full_set_b"][0]
real_champ = reg["real"]["champion_set_b_metrics"]

c1.metric(
    "Campeão Base Real (Olist)",
    f"{reg['real']['champion_set_b']}",
    f"R² CV = {real_champ['cv_r2_mean']:.3f}",
)
c2.metric(
    "Economia Compras (Olist Real)",
    f"{real_boot['savings_pct_point']:.1f}%",
    f"IC95%: {real_boot['savings_pct_ci95_low']:.1f}%–{real_boot['savings_pct_ci95_high']:.1f}%",
)
c3.metric(
    "Economia Piloto Tintas (3m)",
    f"{pilot_boot['savings_pct_point']:.1f}%",
    fmt_brl(pilot_boot["savings_brl_point"]),
)
c4.metric(
    "Fill Rate Piloto (Sem Falta)",
    f"{pilot_rende['fill_rate_pct']:.1f}%",
    f"OSA = {pilot_rende['osa_pct']:.1f}%",
)
c5.metric(
    "Stress-Tests Monte Carlo",
    f"{roi['monte_carlo_2500']['n_scenarios']:,}".replace(",", "."),
    f"{roi['monte_carlo_2500']['invariant_violations']} violações MOQ",
)

st.divider()

col_l, col_r = st.columns([1.25, 1.0])
with col_l:
    st.subheader("📌 Comparativo Financeiro: Manual vs. Leroy (Set A) vs. Rende+ (Set B)")
    mode = st.radio(
        "Selecione o backtest temporal (hold-out intocado):",
        ["Piloto Loja de Tintas — Natal/RN (12 sem · 3 meses)", "Base Real Olist Brasil (10 sem)"],
        horizontal=True,
    )
    tag = "pilot" if "Piloto" in mode else "real"
    pols = roi[tag]["policies"]
    label_map = {
        "regra_fixa_manual": "Regra Fixa (Manual)",
        "baseline_leroy_set_a": "Baseline Leroy (Set A)",
        "rendemais_full_set_b": "Rende+ Full (Set B + Trigger)",
    }
    df_p = pd.DataFrame(pols)
    df_p["Política"] = df_p["policy"].map(label_map)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df_p["Política"],
            y=df_p["total_purchased_brl"],
            marker_color=["#64748B", BRAND["primary"], BRAND["accent"]],
            text=[f"{fmt_brl(v)}<br>Fill: {fr:.1f}%" for v, fr in zip(df_p["total_purchased_brl"], df_p["fill_rate_pct"])],
            textposition="outside",
            name="Total Comprado (R$)",
        )
    )
    fig.update_layout(
        margin=dict(t=35, b=20, l=15, r=15),
        yaxis_title="Total Comprado em Estoque (R$)",
        yaxis_range=[0, df_p["total_purchased_brl"].max() * 1.24],
    )
    plotly_light_theme(fig, height=390)
    fig.update_traces(textfont=dict(color="#0F172A", size=12))
    st.plotly_chart(fig, use_container_width=True)

    df_disp = pd.DataFrame({
        "Política": df_p["Política"],
        "Compras": df_p["total_purchased_brl"].map(fmt_brl),
        "Estoque Médio": df_p["avg_inventory_brl"].map(fmt_brl),
        "Carregamento": df_p["holding_cost_brl"].map(fmt_brl),
        "Margem Perdida": df_p["lost_margin_stockout_brl"].map(fmt_brl),
        "Fill Rate": df_p["fill_rate_pct"].map(lambda v: f"{fmt_pt(v, 1)}%"),
        "OSA": df_p["osa_pct"].map(lambda v: f"{fmt_pt(v, 1)}%"),
        "Pedidos": df_p["orders_placed"].astype(int),
    })
    st.dataframe(df_disp, use_container_width=True, hide_index=True)

with col_r:
    st.subheader("🏆 Inspiração: Caso Leroy Merlin + RELEX")
    st.markdown(
        """
        <div class="rende-card rende-card-accent">
          <b>Referência publicada pelo Prof. Josenalde (25/11/2026):</b><br/>
          • <b>Problema:</b> recompra automática esbarrava em <b>lotes mínimos (MOQ)</b> dos fornecedores → sobrestoque ou ruptura.<br/>
          • <b>Solução:</b> algoritmo em Python + IA calculando semanalmente o <b>parâmetro de gatilho (Trigger Level)</b>.<br/>
          • <b>Resultado Leroy Merlin:</b> custo de <b>~R$ 300/mês</b> → economia reportada de <b>R$ 121 milhões em 3 meses</b> (~9% menos compras desnecessárias).
        </div>
        <div class="rende-card rende-card-success">
          <b>Como o Rende+ leva isso à Loja de Tintas PME:</b><br/>
          1. <b>22 features públicas</b> (padrão Leroy/RELEX) + <b>44 variáveis proprietárias</b> (12 dimensões "secretas": chuva pós-infiltração, índice de secagem, <code>ADI/CV²</code>, <code>INCC/Selic</code>, <code>σ_LT</code>, validade e momentum de kit!).<br/>
          2. <b>Motor Newsvendor + MOQ:</b> compara custo de <i>comprar caixa fechada hoje</i> vs. <i>adiar 1 semana</i>.<br/>
          3. <b>Explicabilidade SHAP:</b> as features secretas respondem por
             <b>""" + f"{shap_sum['pilot']['share_secret_rendemais_pct']:.1f}%" + """</b> da explicação no piloto de tintas e
             <b>""" + f"{shap_sum['real']['share_secret_rendemais_pct']:.1f}%" + """</b> na base real Olist!
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("🛒 Resumo da Semana — Loja de Tintas Piloto")
    s1, s2, s3 = st.columns(3)
    s1.metric("COMPRAR (SKUs)", f"{weekly.get('buy_now_count', 0)}")
    s2.metric("ADIAR (SKUs)", f"{weekly.get('defer_count', 0)}")
    s3.metric("Alerta Validade", f"{weekly.get('validity_alert_count', 0)}")
    st.info(
        f"💡 Só nesta semana piloto, o **Rende+** evitou **{fmt_brl(weekly.get('total_cash_saved_this_week_brl', 0))}** "
        f"em compras antecipadas desnecessárias frente à regra fixa tradicional! "
        f"Veja a lista completa na página **Piloto Loja de Tintas**."
    )

st.divider()
st.subheader("🧭 Navegação do App (Use o menu lateral)")
n1, n2, n3, n4 = st.columns(4)
n1.markdown("**1. Simulador Trigger Level**\nPrevisão ao vivo + MOQ + chuva + **SHAP individual**.")
n2.markdown("**2. Piloto Loja de Tintas**\nLista semanal + **Upload CSV do ERP** + busca fuzzy + Cold-Start vetorial.")
n3.markdown("**3. Regressão & Estatística**\n10 algoritmos + **Ablação** + **Friedman/Nemenyi** + resíduos.")
n4.markdown("**4. K-Means, Apriori & Grafo**\nCurva ABC/XYZ + `Kruskal-Wallis` + grafo de kits (`Neo4j`).")
n5, n6, n7, n8 = st.columns(4)
n5.markdown("**5. Online River & Drift**\n`ARFRegressor` + **`ADWIN`** + `Darts` + *Estoque Fantasma*.")
n6.markdown("**6. Federado & WebML**\n`FedAvg/Flower` (3 lojas) + **calculadora JS offline no browser**.")
n7.markdown("**7. Stress-Tests (2.500x)**\nMonte Carlo de demanda, chuva, atraso, MOQ e Selic.")
n8.markdown("**8. Canvas & Medalhão**\nCanvas de ML + **`SchemaSpy` ER** + `MinIO` + `dbt`/`dlt`.")
