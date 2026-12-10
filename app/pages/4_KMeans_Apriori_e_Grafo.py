"""Pagina 4 — Agrupamento (K-Means + PCA), Regras Apriori & Grafo de Kits (Neo4j)."""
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

st.set_page_config(page_title="K-Means, Apriori & Grafo | Rende+", page_icon="🧩", layout="wide")
apply_brand_css()
render_sidebar_brand()

st.title("🧩 Segmentação (`K-Means`), Kits (`Apriori`) & Grafo (`Neo4j`)")
st.caption("Módulos complementares de aprendizado não supervisionado e mineração de dados conectados diretamente ao cálculo de risco de ruptura.")

if not check_artifacts_ready():
    st.stop()

uns = load_json("unsupervised_report.json")
grp = load_json("graph_kits_report.json")

t1, t2, t3 = st.tabs(["📊 K-Means + PCA + Kruskal-Wallis", "🧺 Regras Apriori (Venda Casada)", "🕸️ Grafo de Kits (Neo4j / NetworkX)"])

with t1:
    sel = st.radio("Base:", ["Base Real Olist (365 séries)", "Piloto Loja de Tintas (60 SKUs)"], horizontal=True)
    tag = "real" if "Real" in sel else "pilot"
    km = uns[f"kmeans_{tag}"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clusters (k)", km["k_selected"])
    c2.metric("Silhouette Score", f"{km['silhouette_selected']:.4f}")
    c3.metric("Variância PCA 2D", f"{km['pca_total_pct']:.1f}%")
    c4.metric("Kruskal-Wallis (p)", f"{km['kruskal_units']['p_value']:.2e}", f"H = {km['kruskal_units']['H']:.1f}")
    st.image(str(FIGURES_DIR / f"kmeans_pca_{tag}.png"), use_container_width=True)
    st.subheader("Perfil Médio dos Clusters")
    st.dataframe(pd.DataFrame(km["profiles"]), use_container_width=True, hide_index=True)
    with st.expander("Pós-teste de Dunn (p-valores ajustados por Holm-Bonferroni)"):
        st.dataframe(pd.DataFrame(km["dunn_holm_pvalues"]), use_container_width=True)

with t2:
    st.subheader("🎨 Kits de Pintura — Piloto Loja de Tintas (2.500 cestas PDV)")
    st.caption("Se faltar o antecedente (ex.: Tinta 18L), a loja perde também a venda dos consequentes (Selador, Massa, Rolo, Lixa)!")
    df_apr = pd.read_csv(METRICS_DIR / "apriori_rules_paint_pilot.csv")
    df_apr_disp = df_apr[["antecedent_name", "consequent_name", "support", "confidence", "lift"]].rename(
        columns={
            "antecedent_name": "Se o cliente leva...",
            "consequent_name": "...costuma levar junto",
            "support": "Suporte",
            "confidence": "Confiança",
            "lift": "Lift (×)",
        }
    )
    st.dataframe(df_apr_disp, use_container_width=True, hide_index=True)

    olist_apr = METRICS_DIR / "apriori_rules_olist_real.csv"
    if olist_apr.exists():
        st.subheader("📦 Pedidos Multi-Categoria — Olist REAL")
        st.dataframe(pd.read_csv(olist_apr), use_container_width=True, hide_index=True)

with t3:
    g1, g2, g3 = st.columns(3)
    g1.metric("Nós (SKUs no Grafo)", grp.get("nodes", 0))
    g2.metric("Arestas (Co-compras)", grp.get("edges", 0))
    g3.metric("Neo4j Synced", "Sim" if grp.get("neo4j_pushed") else "Script Cypher pronto")
    if (FIGURES_DIR / "graph_paint_kits.png").exists():
        st.image(str(FIGURES_DIR / "graph_paint_kits.png"), use_container_width=True)
    st.subheader("Produtos Hub (Maior Risco de Ruptura Cruzada)")
    hubs_df = pd.DataFrame(grp.get("top_hubs", []))
    if not hubs_df.empty:
        hubs_df = hubs_df.drop(columns=["sku"], errors="ignore").rename(
            columns={"name": "Produto", "category": "Categoria", "degree": "Conexões", "centrality": "Centralidade"}
        )
    st.dataframe(hubs_df, use_container_width=True, hide_index=True)
    cypher_p = METRICS_DIR / "neo4j_kits_import.cypher"
    if cypher_p.exists():
        with st.expander("Ver script Cypher para carga no Neo4j (`docker compose --profile extras up -d`)"):
            st.code(cypher_p.read_text(encoding="utf-8")[:2500], language="cypher")
