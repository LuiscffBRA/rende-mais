"""Pagina 5 — ML Online (River + ADWIN), Series Temporais, Data Drift & Estoque Fantasma."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.style import apply_brand_css, check_artifacts_ready, load_json, render_sidebar_brand
from src.config import FIGURES_DIR, METRICS_DIR

st.set_page_config(page_title="River Online & Drift | Rende+", page_icon="📡", layout="wide")
apply_brand_css()
render_sidebar_brand()

st.title("📡 ML Online (`River`), Séries Temporais & Observabilidade")
st.caption("Atualização incremental *test-then-train*, detecção automática de *concept drift* (`ADWIN`), monitoramento `PSI/KS` e detecção de *estoque fantasma* (`Isolation Forest`).")

if not check_artifacts_ready():
    st.stop()

riv = load_json("river_online_report.json")
ts_rep = load_json("timeseries_report.json")
drift_rep = load_json("drift_observability.json")
anom = load_json("unsupervised_report.json").get("isolation_forest", {})

t1, t2, t3, t4 = st.tabs(["⚡ River Online + ADWIN", "📈 Séries Temporais (Multi-Horizonte)", "🛡️ Data/Target Drift (PSI + KS)", "👻 Estoque Fantasma (True Inventory)"])

with t1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eventos em Stream", f"{riv['events_streamed']:,}".replace(",", "."))
    c2.metric("Drifts ADWIN", f"{riv['adwin_drifts_detected']}x")
    c3.metric("MAE Pós-Choque (Online)", f"{riv['post_shock_mae_online']:.2f}", f"vs Estático {riv['post_shock_mae_static']:.2f}")
    c4.metric("Ganho de Adaptação", f"{riv['post_shock_gain_pct']:+.1f}%")
    st.image(str(FIGURES_DIR / "river_online_drift.png"), use_container_width=True)
    if riv.get("drift_events"):
        with st.expander("Eventos de Drift detectados pelo ADWIN"):
            st.dataframe(pd.DataFrame(riv["drift_events"]), use_container_width=True, hide_index=True)

with t2:
    st.caption(f"Backend: `{'Darts' if ts_rep.get('darts_installed') else 'Statsmodels (Holt-Winters ETS + Theta) + Rende+ Bottom-Up'}` *(pronto para `u8darts` via `pip install u8darts`)*")
    for key, title in [("real_olist_total", "Olist Real — Demanda Total Semanal"), ("pilot_paint_total", "Piloto Loja de Tintas — Demanda Total Semanal")]:
        st.subheader(title)
        st.image(str(FIGURES_DIR / f"timeseries_{key}.png"), use_container_width=True)
        st.dataframe(pd.DataFrame(ts_rep["series"][key]["models"]), use_container_width=True, hide_index=True)

with t3:
    sel_d = st.radio("Dataset monitorado:", ["Base Real Olist", "Piloto Loja de Tintas"], horizontal=True)
    dtag = "real" if "Real" in sel_d else "pilot"
    dr = drift_rep[dtag]
    d1, d2, d3 = st.columns(3)
    d1.metric("Estáveis (PSI < 0,10)", dr["stable_count"])
    d2.metric("Atenção (0,10 ≤ PSI < 0,25)", dr["warning_count"])
    d3.metric("Drift Severo (PSI ≥ 0,25)", dr["severe_drift_count"])
    st.dataframe(pd.read_csv(METRICS_DIR / f"drift_report_{dtag}.csv"), use_container_width=True, hide_index=True)

with t4:
    st.caption("Inspirado no **True Inventory** da RELEX: `Isolation Forest` sinaliza semanas anômalas (pico de obra grande ou possível divergência de estoque físico).")
    a1, a2, a3 = st.columns(3)
    a1.metric("Linhas avaliadas", f"{anom.get('rows_evaluated', 0):,}".replace(",", "."))
    a2.metric("Alertas sinalizados", anom.get("anomalies_flagged", 0), f"{anom.get('contamination_pct', 0)}%")
    a3.metric("Recall em picos de obra", f"{(anom.get('obra_spike_recall') or 0)*100:.1f}%")
    df_anom = pd.read_csv(METRICS_DIR / "anomalies_true_inventory.csv")
    df_anom_disp = df_anom.drop(columns=["series_id"], errors="ignore").rename(
        columns={
            "week_start": "Semana",
            "descricao_produto": "Produto",
            "category": "Categoria",
            "units_sold": "Vendas (un)",
            "units_ma_4": "Média 4 sem",
            "anomaly_score": "Score Anomalia",
            "ratio_vs_ma4": "Razão vs Média",
            "tipo_alerta": "Tipo de Alerta",
        }
    )
    st.dataframe(df_anom_disp.drop(columns=["anomaly_flag"], errors="ignore"), use_container_width=True, hide_index=True)
