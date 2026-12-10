"""Pagina 8 — Canvas do Projeto de Machine Learning, Arquitetura Medalhao, SchemaSpy & Governanca."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.style import apply_brand_css, load_json, render_sidebar_brand
from src.config import DATA_DIR, FIGURES_DIR, GOVERNANCE_DIR, SCHEMASPY_DIR

st.set_page_config(page_title="Canvas & Arquitetura | Rende+", page_icon="📋", layout="wide")
apply_brand_css()
render_sidebar_brand()

st.title("📋 Canvas do Projeto de Machine Learning & Arquitetura Medalhão")
st.caption("Visão completa exigida no seminário: Canvas, indicadores qualitativos, camadas `MinIO`, `dbt`/`dlt`, `SchemaSpy`, `InfluxDB` e governança `OpenMetadata`.")

# Canvas Grid 3x3
r1 = st.columns(3)
r1[0].markdown(
    "<div class='canvas-box'><h4>1. Proposta de Valor</h4>"
    "Democratizar a inteligência de reposição da Leroy Merlin (<b>RELEX + Trigger Level</b>) para lojas PME de tintas e construção: "
    "comprar só o necessário, na hora certa, respeitando <b>MOQ</b> e validade.</div>",
    unsafe_allow_html=True,
)
r1[1].markdown(
    "<div class='canvas-box'><h4>2. Problema & Dor</h4>"
    "Lojistas compram no 'feeling' ou planilha: prendem capital em cores paradas (que vencem) enquanto falta <b>Branco 18L</b>. "
    "Referência: Leroy economizou <b>R$ 121M em 3m</b> com infra de ~<b>R$ 300/mês</b>.</div>",
    unsafe_allow_html=True,
)
r1[2].markdown(
    "<div class='canvas-box'><h4>3. Caracterização do Problema</h4>"
    "<b>Núcleo:</b> Regressão Contínua Pura (<code>y = unidades/sem</code>).<br/>"
    "<b>Apoio:</b> Séries Temporais, <code>K-Means</code>, <code>Apriori</code>, Recomendação Vetorial (NPI) e Anomalias (<code>Isolation Forest</code>).</div>",
    unsafe_allow_html=True,
)
st.write("")
r2 = st.columns(3)
r2[0].markdown(
    "<div class='canvas-box'><h4>4. Fontes de Dados</h4>"
    "• <b>Olist Brasil</b> (98k pedidos reais)<br/>"
    "• <b>Open-Meteo</b> (clima real 13 UFs + Natal/RN)<br/>"
    "• <b>BCB SGS</b> (<code>INCC-DI</code>, <code>IPCA</code>, <code>Selic</code>)<br/>"
    "• <b>Piloto Tintas</b> (60 SKUs simulados + upload CSV ERP).</div>",
    unsafe_allow_html=True,
)
r2[1].markdown(
    "<div class='canvas-box'><h4>5. Solução & Pipeline</h4>"
    "<code>dlt</code> → <b>MinIO Medalhão</b> (Bronze/Silver/Gold) → <code>dbt</code> (8/8 testes) → "
    "Ablação (22 Leroy vs +37 Secretas) → 10 Regressores + <code>MLflow</code> + <code>River</code> → Motor <b>Trigger Level + MOQ</b> → <b>Streamlit</b>.</div>",
    unsafe_allow_html=True,
)
r2[2].markdown(
    "<div class='canvas-box'><h4>6. Métricas Quantitativas</h4>"
    "<b>ML:</b> <code>RMSE</code>, <code>MAE</code>, <code>WMAPE</code>, <code>R²</code>, <code>Bias</code>, <code>Pinball Loss</code>.<br/>"
    "<b>Negócio:</b> <code>OSA</code>, <code>Fill Rate</code>, Economia em Compras (<code>R$</code>/%), Estoque Médio e IC <i>Bootstrap</i> 95%.</div>",
    unsafe_allow_html=True,
)
st.write("")
r3 = st.columns(3)
r3[0].markdown(
    "<div class='canvas-box'><h4>7. Indicadores Qualitativos</h4>"
    "• Tranquilidade e autonomia do lojista<br/>"
    "• Confiança do cliente (produto sempre na prateleira)<br/>"
    "• Transparência auditável (<code>SHAP</code>)<br/>"
    "• Menos descarte químico (latas vencidas)<br/>"
    "• Sigilo comercial (LGPD / ML Federado).</div>",
    unsafe_allow_html=True,
)
r3[1].markdown(
    "<div class='canvas-box'><h4>8. Riscos & Limitações</h4>"
    "• Demanda censurada em rupturas passadas<br/>"
    "• E-commerce (Olist) ≠ balcão físico (piloto mitiga)<br/>"
    "• <i>Cold-start</i> de cores novas (<code>Qdrant</code> mitiga)<br/>"
    "• Estoque fantasma (<code>Isolation Forest</code> mitiga).</div>",
    unsafe_allow_html=True,
)
r3[2].markdown(
    "<div class='canvas-box'><h4>9. Modelo de Negócio (SaaS)</h4>"
    "• Piloto 60–90 dias em loja de tintas parceira<br/>"
    "• <b>Starter:</b> R$ 247/mês · <b>Pro:</b> R$ 497/mês · <b>Rede:</b> R$ 997/mês<br/>"
    "• 1 caixa errada evitada (~R$ 1.800) paga 6 meses do app!</div>",
    unsafe_allow_html=True,
)

st.divider()
t1, t2, t3 = st.tabs(["🗺️ Diagrama ER (SchemaSpy)", "🏅 Manifesto Medalhão (MinIO)", "📜 Governança & Linhagem (OpenMetadata)"])

with t1:
    er = SCHEMASPY_DIR / "er_diagram_pt.png"
    if not er.exists():
        er = SCHEMASPY_DIR / "er_diagram.png"
    if er.exists():
        st.image(str(er), use_container_width=True)
    ddl = SCHEMASPY_DIR / "schema.sql"
    if ddl.exists():
        with st.expander("DDL SQL Relacional (Chaves Primárias e Estrangeiras)"):
            st.code(ddl.read_text(encoding="utf-8"), language="sql")

with t2:
    mp = DATA_DIR / "medallion_manifest.json"
    if mp.exists():
        man = json.loads(mp.read_text(encoding="utf-8"))
        st.caption(f"Backend ativo: **`{man.get('active_backend')}`** | Endpoint MinIO configurado: `{man.get('endpoint')}`")
        st.dataframe(pd.DataFrame(man.get("objects", [])), use_container_width=True, hide_index=True)

with t3:
    om = GOVERNANCE_DIR / "openmetadata_catalog.json"
    if om.exists():
        cat_m = json.loads(om.read_text(encoding="utf-8"))
        st.markdown(f"**Domínio:** {cat_m['domain']} · **Política:** `{cat_m['classification_policy']}`")
        st.subheader("Linhagem de Dados (End-to-End)")
        st.dataframe(pd.DataFrame(cat_m["lineage"]), use_container_width=True, hide_index=True)
        st.subheader("Regras de Qualidade Verificadas")
        for r in cat_m["quality_rules"]:
            st.markdown(f"- ✅ {r}")
    inf = load_json("influx_export.json")
    dsk = load_json("distributed_job_report.json")
    if inf or dsk:
        st.info(
            f"**InfluxDB:** {inf.get('points_generated', 0)} pontos Line Protocol gerados | "
            f"**Dask multi-core:** {dsk.get('categories_processed', 0)} categorias agregadas em {dsk.get('elapsed_seconds', 0)}s | "
            f"**Airflow DAG:** `airflow/dags/weekly_trigger_retrain.py`"
        )
