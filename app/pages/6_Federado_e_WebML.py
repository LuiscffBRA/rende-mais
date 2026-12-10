"""Pagina 6 — Machine Learning Federado (Flower/FedAvg) & WebML Offline no Browser."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from app.style import apply_brand_css, check_artifacts_ready, load_json, render_sidebar_brand
from src.config import FIGURES_DIR, WEBML_DIR

st.set_page_config(page_title="Federado & WebML | Rende+", page_icon="🛡️", layout="wide")
apply_brand_css()
render_sidebar_brand()

st.title("🛡️ ML Federado (`Flower`/`FedAvg`) & WebML Offline")
st.caption("Privacidade competitiva (LGPD) entre lojas concorrentes + inferência local em JavaScript no navegador com custo zero de servidor.")

if not check_artifacts_ready():
    st.stop()

fed = load_json("federated_report.json")
wml = load_json("webml_report.json")

st.subheader("🤝 ML Federado — 3 Lojas de Tintas Colaborando Sem Expor Notas Fiscais")
f1, f2, f3, f4 = st.columns(4)
f1.metric("Linhas Cruas Compartilhadas", "0", "100% LGPD / sigilo")
f2.metric("Tráfego por Loja / Rodada", f"{fed['bytes_per_store_per_round']} bytes", "Apenas pesos w, b")
f3.metric("RMSE Médio Isolado → FedAvg", f"{fed['federated_final_rmse']:.2f}", f"vs {fed['local_only_mean_rmse']:.2f} ({fed['gain_vs_local_mean_pct']:+.1f}%)")
f4.metric("Oráculo Centralizado", f"{fed['centralized_oracle_rmse']:.2f}", f"Gap = {fed['gap_to_centralized_rmse']:.3f}")

st.image(str(FIGURES_DIR / "federated_learning_stores.png"), use_container_width=True)
st.dataframe(
    pd.DataFrame([{"Loja": k, "RMSE Isolada (sem federação)": v} for k, v in fed["local_only_rmse"].items()]),
    use_container_width=True,
    hide_index=True,
)

st.divider()
st.subheader("🌐 WebML — Calculadora Rodando 100% Offline no Seu Navegador")
st.caption(
    f"Os pesos do regressor foram exportados para JSON (**{wml.get('size_bytes', 0)} bytes**, "
    f"Hold-Out R² = `{wml.get('holdout_r2', 0):.3f}`). Altere qualquer número abaixo — **nenhuma requisição vai ao servidor Python!**"
)
html_path = WEBML_DIR / "webml_calculator.html"
if html_path.exists():
    components.html(html_path.read_text(encoding="utf-8"), height=415, scrolling=True)
