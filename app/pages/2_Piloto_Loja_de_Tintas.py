"""Pagina 2 — Modo Piloto Loja de Tintas (Lista de Compras, Upload ERP CSV, Busca Fuzzy & Cold-Start NPI)."""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from app.style import apply_brand_css, check_artifacts_ready, fmt_brl, fmt_pt, render_sidebar_brand
from src.config import PILOT_DIR, POWERBI_DIR
from src.optimization.trigger_level import TriggerInput, compute_trigger_decision
from src.specialized.search_elastic import fuzzy_search_catalog
from src.specialized.vector_npi import PaintVectorNPI

st.set_page_config(page_title="Piloto Loja de Tintas | Rende+", page_icon="🎨", layout="wide")
apply_brand_css()
render_sidebar_brand()

st.title("Painel da Loja de Tintas — Natal/RN")
st.caption(
    "Catálogo demonstrativo de 60 itens calibrado com clima real de Natal/RN (Open-Meteo) e séries do Banco Central (INCC-DI e Selic). "
    "Pronto para importar a planilha real do ERP da loja na aba abaixo."
)

if not check_artifacts_ready():
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "🛒 Lista de Compras Semanal",
    "📤 Importar CSV Real da Loja (ERP)",
    "🔎 Busca Fuzzy (Elasticsearch)",
    "✨ Cold-Start Tinta Nova (Qdrant Vetorial)",
])

with tab1:
    df_ord = pd.read_csv(POWERBI_DIR / "lista_compras_semanal_tintas.csv")
    c_f1, c_f2, c_f3 = st.columns(3)
    acao_sel = c_f1.multiselect("Filtrar Ação:", ["COMPRAR", "ALERTA_VALIDADE", "ADIAR"], default=["COMPRAR", "ALERTA_VALIDADE", "ADIAR"])
    cat_sel = c_f2.multiselect("Categoria:", sorted(df_ord["categoria"].unique()), default=sorted(df_ord["categoria"].unique()))
    forn_sel = c_f3.multiselect("Fornecedor:", sorted(df_ord["fornecedor"].unique()), default=sorted(df_ord["fornecedor"].unique()))

    view = df_ord[df_ord["acao"].isin(acao_sel) & df_ord["categoria"].isin(cat_sel) & df_ord["fornecedor"].isin(forn_sel)]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("SKUs exibidos", len(view))
    k2.metric("Total Pedido Rende+", fmt_brl(view["custo_pedido_rendemais_brl"].sum()))
    k3.metric("Caixa Salvo vs. Manual", fmt_brl(view["caixa_economizado_vs_manual_brl"].sum()))
    k4.metric("Itens para Comprar", int((view["qtd_recomendada_rendemais"] > 0).sum()))

    view_disp = pd.DataFrame({
        "Produto": view["descricao_produto"],
        "Categoria": view["categoria"],
        "Fornecedor": view["fornecedor"],
        "Estoque": view["estoque_atual"].astype(int),
        "Demanda/sem": view["demanda_prevista_sem"].map(lambda v: fmt_pt(v, 1)),
        "Gatilho (TL)": view["trigger_level"].map(lambda v: fmt_pt(v, 1)),
        "MOQ": view["lote_minimo_moq"].astype(int),
        "Ação": view["acao"],
        "Comprar (un)": view["qtd_recomendada_rendemais"].astype(int),
        "Regra Fixa (un)": view["qtd_regra_fixa_manual"].astype(int),
        "Valor Pedido": view["custo_pedido_rendemais_brl"].map(fmt_brl),
        "Caixa Salvo": view["caixa_economizado_vs_manual_brl"].map(fmt_brl),
        "Risco adiar": view["prob_ruptura_se_adiar_pct"].map(lambda v: f"{fmt_pt(v, 1)}%"),
        "Validade (dias)": view["dias_ate_vencimento"].astype(int),
    })
    st.dataframe(view_disp, use_container_width=True, hide_index=True, height=420)

    b1, b2 = st.columns(2)
    b1.download_button(
        "⬇️ Baixar Lista de Compras (CSV)",
        data=view.to_csv(index=False).encode("utf-8-sig"),
        file_name="rendemais_lista_compras_semanal.csv",
        mime="text/csv",
    )
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        view.to_excel(writer, index=False, sheet_name="Lista_RendeMais")
    b2.download_button(
        "⬇️ Baixar Lista de Compras (Excel .xlsx)",
        data=buf.getvalue(),
        file_name="rendemais_lista_compras_semanal.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

with tab2:
    st.subheader("Importador Universal de ERP (Bling, Tiny, Omie, Linx ou Excel)")
    st.caption("Suba o histórico da loja de tintas (sem CPF/nome de cliente — 100% LGPD). O Rende+ calcula automaticamente a demanda esperada e o Trigger Level + MOQ.")
    tpl_path = PILOT_DIR / "TEMPLATE_EXPORTACAO_ERP_LOJA.csv"
    st.download_button(
        "📄 Baixar Template Oficial CSV para o Lojista",
        data=tpl_path.read_bytes(),
        file_name="TEMPLATE_EXPORTACAO_ERP_LOJA.csv",
        mime="text/csv",
    )
    up = st.file_uploader("Envie o CSV ou XLSX da loja:", type=["csv", "xlsx"])
    if up is not None:
        df_up = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
        required = {"data_venda", "codigo_sku", "quantidade_vendida", "preco_venda_unit", "custo_compra_unit", "estoque_atual"}
        missing = required - set(df_up.columns)
        if missing:
            st.error(f"Colunas obrigatórias ausentes: {sorted(missing)}. Use o template acima!")
        else:
            df_up["data_venda"] = pd.to_datetime(df_up["data_venda"], errors="coerce")
            df_up = df_up.dropna(subset=["data_venda"])
            df_up["semana"] = df_up["data_venda"].dt.to_period("W").apply(lambda r: r.start_time)
            wk = df_up.groupby(["codigo_sku", "semana"], as_index=False)["quantidade_vendida"].sum()
            recs = []
            for sku_u, grp in df_up.groupby("codigo_sku"):
                w_ser = wk[wk["codigo_sku"] == sku_u]["quantidade_vendida"]
                mu_w = max(float(w_ser.tail(8).mean()), 0.2)
                sd_w = max(float(w_ser.tail(8).std(ddof=0)) if len(w_ser) > 1 else mu_w * 0.25, 0.25)
                last = grp.sort_values("data_venda").iloc[-1]
                moq_u = int(last.get("lote_minimo_compra", 4) or 4)
                lt_u = float(last.get("lead_time_medio_dias", 7) or 7)
                exp_u = float(last.get("dias_ate_vencimento", 365) or 365)
                d = compute_trigger_decision(
                    TriggerInput(
                        sku=str(sku_u),
                        forecast_weekly=mu_w,
                        forecast_std_weekly=sd_w,
                        current_stock=float(last["estoque_atual"]),
                        lead_time_days=lt_u,
                        moq_units=moq_u,
                        box_multiple=max(1, moq_u // 2),
                        unit_cost_brl=float(last["custo_compra_unit"]),
                        unit_price_brl=float(last["preco_venda_unit"]),
                        days_to_expire=exp_u,
                    )
                )
                recs.append({
                    "SKU": sku_u,
                    "Descrição": last.get("descricao_produto", sku_u),
                    "Estoque": last["estoque_atual"],
                    "Demanda Sem. (ŷ)": round(mu_w, 2),
                    "Trigger Level": d.trigger_level,
                    "MOQ": moq_u,
                    "Ação": d.action,
                    "Comprar (un)": d.recommended_order_qty,
                    "Pedido (R$)": round(d.recommended_order_qty * float(last["custo_compra_unit"]), 2),
                    "Caixa Salvo (R$)": d.cash_saved_vs_naive_brl,
                })
            df_res = pd.DataFrame(recs)
            st.success(f"Processado com sucesso! {len(df_res)} SKUs analisados.")
            st.dataframe(df_res, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("🔎 Busca Textual Fuzzy no Catálogo (Elasticsearch / RapidFuzz)")
    q = st.text_input("Digite mesmo com erro de digitação:", value="brnco neve fosco 18")
    res_df, backend = fuzzy_search_catalog(q, limit=10)
    st.caption(f"Engine ativa: **`{backend}`** *(ative `ELASTIC_ENABLED=true` com `docker compose --profile extras up -d` para consultar Elasticsearch 8)*")
    st.dataframe(
        res_df[["descricao_produto", "marca", "categoria", "preco_venda_unit", "estoque_atual", "lote_minimo_compra", "score_busca"]].rename(
            columns={
                "descricao_produto": "Produto",
                "marca": "Marca",
                "categoria": "Categoria",
                "preco_venda_unit": "Preço (R$)",
                "estoque_atual": "Estoque",
                "lote_minimo_compra": "MOQ",
                "score_busca": "Relevância",
            }
        )
        if "score_busca" in res_df.columns else res_df,
        use_container_width=True,
        hide_index=True,
    )

with tab4:
    st.subheader("✨ Cold-Start de Produto Novo — NPI (Banco Vetorial Qdrant / Embeddings)")
    st.caption("Inspirado no *Product Attribute AI* da RELEX: chegou uma tinta/cor nova **sem histórico de venda**? O vetor estima a demanda inicial pelos vizinhos mais próximos!")
    new_desc = st.text_input("Descreva o produto novo:", value="Suvinil Acrilica Fosco Off-White Algodao Egipcio 18L")
    top_k = st.slider("Nº de vizinhos similares (k):", 2, 8, 4)
    engine = PaintVectorNPI()
    out_npi = engine.recommend_for_new_product(new_desc, top_k=top_k)
    c1, c2, c3 = st.columns(3)
    c1.metric("Demanda Inicial Estimada", f"{out_npi['estimated_weekly_demand']:.1f} un/sem")
    c2.metric("Preço Sugerido", fmt_brl(out_npi["suggested_price_brl"]))
    c3.metric("Backend Vetorial", out_npi["backend"])
    df_nb = pd.DataFrame(out_npi["neighbors"])
    if not df_nb.empty:
        df_nb = df_nb.drop(columns=["codigo_sku"], errors="ignore").rename(
            columns={
                "descricao_produto": "Produto Similar",
                "categoria": "Categoria",
                "marca": "Marca",
                "preco_venda_unit": "Preço (R$)",
                "demanda_media_sem": "Demanda Média (un/sem)",
                "similaridade": "Similaridade",
            }
        )
    st.dataframe(df_nb, use_container_width=True, hide_index=True)
