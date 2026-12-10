"""Pagina 1 — Simulador Interativo de Recompra (Trigger Level + MOQ + SHAP Local)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from app.style import (
    apply_brand_css,
    check_artifacts_ready,
    feat_label,
    fmt_brl,
    fmt_pt,
    plotly_light_theme,
    render_sidebar_brand,
)
from src.config import BRAND, FEATURES_FULL, FEATURES_SECRET_RENDE, GOLD_DIR, MODELS_DIR, PILOT_DIR
from src.optimization.trigger_level import TriggerInput, compute_trigger_decision

st.set_page_config(page_title="Simulador de Recompra | Rende+", page_icon="🎯", layout="wide")
apply_brand_css()
render_sidebar_brand()

st.title("Simulador de Recompra — Trigger Level & Lote Mínimo")
st.caption(
    "Ajuste estoque, lote mínimo, prazo do fornecedor, previsão de chuva e taxa Selic para simular "
    "a previsão de demanda, a recomendação de compra e a explicação de cada variável (SHAP)."
)

if not check_artifacts_ready():
    st.stop()


@st.cache_resource(show_spinner=False)
def _load_models():
    prod = joblib.load(MODELS_DIR / "production_pilot.joblib")
    bundle = joblib.load(MODELS_DIR / "lgb_shap_quantiles_pilot.joblib")
    explainer = shap.TreeExplainer(bundle["lgb_tree"])
    return prod, bundle, explainer


@st.cache_data(show_spinner=False)
def _load_pilot():
    cat = pd.read_csv(PILOT_DIR / "catalogo_loja_tintas_simulado.csv")
    panel = pd.read_parquet(GOLD_DIR / "gold_pilot_paint_panel.parquet").sort_values("week_start")
    latest = panel.groupby("series_id").tail(1).set_index("series_id")
    return cat, latest


prod, bundle, explainer = _load_models()
cat, latest = _load_pilot()

# Exibicao limpa com nome comercial do produto (sem prefixo robotico)
cat["label"] = cat["descricao_produto"] + "  ·  " + cat["categoria"]
choice = st.selectbox("Produto da loja:", cat["label"].tolist(), index=0)
row_cat = cat[cat["label"] == choice].iloc[0]
sku = row_cat["codigo_sku"]
prod_name = str(row_cat["descricao_produto"])
base_feat = latest.loc[sku, FEATURES_FULL].astype(float).copy()

col_in, col_out = st.columns([1.0, 1.38])

with col_in:
    st.subheader("Parâmetros da Simulação")
    cur_stock = st.number_input("Estoque atual na loja (un)", 0, 500, int(row_cat["estoque_atual"]), step=1)
    in_transit = st.number_input("Pedido já em trânsito (un)", 0, 300, int(row_cat["em_transito"]), step=1)
    c_a, c_b = st.columns(2)
    moq = c_a.number_input("Lote mínimo (MOQ)", 1, 200, int(row_cat["lote_minimo_compra"]), step=1)
    mult = c_b.number_input("Múltiplo de caixa", 1, 60, int(row_cat["multiplo_caixa"]), step=1)
    c_c, c_d = st.columns(2)
    lt_days = c_c.slider("Prazo médio entrega (dias)", 1.0, 30.0, float(row_cat["lead_time_medio_dias"]), 0.5)
    lt_std = c_d.slider("Variação / atraso σ (dias)", 0.0, 10.0, float(row_cat["lead_time_std_dias"]), 0.2)

    st.markdown("**Clima & Cenário Econômico**")
    rain_now = st.slider("Chuva prevista esta semana (mm)", 0.0, 180.0, float(round(base_feat["precip_sum_mm"], 1)), 2.0)
    rain_lag1 = st.slider("Chuva semana passada (mm — pós-chuva)", 0.0, 180.0, float(round(base_feat["precip_lag_1w"], 1)), 2.0)
    hum = st.slider("Umidade relativa média (% — secagem)", 35.0, 98.0, float(round(base_feat["humidity_mean_pct"], 1)), 1.0)
    selic = st.slider("Taxa Selic (% a.a. — custo de caixa)", 6.0, 18.0, 11.25, 0.25)
    is_yearend = st.checkbox("Alta temporada de fim de ano (Nov/Dez)", value=bool(base_feat["is_year_end"]))
    payday = st.checkbox("Semana de pagamento (5º dia útil)", value=bool(base_feat["payday_pulse"] >= 0.8))
    exp_days = st.slider("Dias até vencimento do lote", 30, 1200, int(row_cat["dias_ate_vencimento"]), 15)
    kit_risk = st.slider("Margem extra de venda casada se faltar (R$)", 0.0, 200.0, round(float(row_cat["margem_unit_brl"]) * 0.2, 1), 5.0)

# Atualiza vetor de features
x_mod = base_feat.copy()
x_mod["precip_sum_mm"] = rain_now
x_mod["precip_lag_1w"] = rain_lag1
x_mod["precip_roll_2w"] = rain_now + rain_lag1
x_mod["post_rain_x_waterproof"] = x_mod["is_waterproofing"] * (rain_lag1 + 0.7 * x_mod["precip_lag_2w"])
is_p_ext = 1.0 if any(k in str(row_cat["categoria"]).lower() for k in ("tinta", "massa", "piso", "verniz")) else 0.0
x_mod["rain_x_paint_ext"] = is_p_ext * rain_now
x_mod["humidity_mean_pct"] = hum
x_mod["drying_index"] = (
    (x_mod["temp_mean_c"] / 30.0)
    * (1.0 - np.clip(hum, 10, 100) / 115.0)
    / (1.0 + np.log1p(rain_now) * 0.35)
)
x_mod["selic_annual_pct"] = selic
x_mod["weekly_holding_cost_rate"] = (1.0 + selic / 100.0) ** (1.0 / 52.0) - 1.0
x_mod["lead_time_mean"] = lt_days
x_mod["lead_time_std"] = lt_std
x_mod["lead_time_p90"] = lt_days + 1.28 * lt_std
x_mod["moq_units"] = float(moq)
x_mod["box_multiple"] = float(mult)
x_mod["is_year_end"] = 1.0 if is_yearend else 0.0
x_mod["has_13th_salary_effect"] = 1.0 if is_yearend else 0.0
x_mod["payday_pulse"] = 1.0 if payday else 0.0
x_mod["shelf_life_pressure"] = np.clip(moq / max(x_mod["units_ma_8"] * (exp_days / 7.0), 0.5), 0, 5)

X_df = pd.DataFrame([x_mod.to_dict()], columns=FEATURES_FULL)
yhat = float(np.clip(prod["model"].predict(X_df)[0], 0.05, None))

X_imp = pd.DataFrame(bundle["imputer"].transform(X_df), columns=FEATURES_FULL)
p10 = float(max(np.expm1(bundle["quantiles"]["p10"].predict(X_imp)[0]), 0.0))
p50 = float(max(np.expm1(bundle["quantiles"]["p50"].predict(X_imp)[0]), 0.0))
p90 = float(max(np.expm1(bundle["quantiles"]["p90"].predict(X_imp)[0]), yhat))
sig_cond = max((p90 - p50) / 1.2815, yhat * 0.18, 0.35)

dec = compute_trigger_decision(
    TriggerInput(
        sku=sku,
        forecast_weekly=yhat,
        forecast_std_weekly=sig_cond,
        current_stock=float(cur_stock),
        in_transit_stock=float(in_transit),
        lead_time_days=lt_days,
        lead_time_std_days=lt_std,
        moq_units=int(moq),
        box_multiple=int(mult),
        unit_cost_brl=float(row_cat["custo_compra_unit"]),
        unit_price_brl=float(row_cat["preco_venda_unit"]),
        selic_annual_pct=selic,
        cross_sell_margin_loss_brl=kit_risk,
        days_to_expire=float(exp_days),
    )
)

with col_out:
    st.subheader(prod_name)
    st.caption(
        f"Fornecedor: **{row_cat['fornecedor']}** · Linha: **{row_cat['linha']}** · "
        f"Custo: **{fmt_brl(row_cat['custo_compra_unit'])}** · Venda: **{fmt_brl(row_cat['preco_venda_unit'])}**"
    )

    if dec.action == "COMPRAR":
        st.markdown(
            f"<div class='rende-card rende-card-accent' style='background:#FFF7ED !important;border-color:#FDBA74 !important;'>"
            f"<div style='font-size:1.18rem;font-weight:800;color:#C2410C !important;'>COMPRAR {dec.recommended_order_qty} unidades ({fmt_brl(dec.recommended_order_qty * row_cat['custo_compra_unit'])})</div>"
            f"<div style='font-size:0.9rem;margin-top:4px;color:#334155 !important;'>{dec.reason}</div></div>",
            unsafe_allow_html=True,
        )
    elif dec.action == "ALERTA_VALIDADE":
        st.markdown(
            f"<div class='rende-card' style='background:#FEF2F2 !important;border-left:4px solid #DC2626 !important;border-color:#FCA5A5 !important;'>"
            f"<div style='font-size:1.15rem;font-weight:800;color:#991B1B !important;'>ALERTA DE VALIDADE — Sugestão cautelosa: {dec.recommended_order_qty} un</div>"
            f"<div style='font-size:0.9rem;margin-top:4px;color:#334155 !important;'>O lote mínimo ({moq} un) pode exceder a venda até o vencimento ({exp_days} dias). Negocie fracionamento com {row_cat['fornecedor']}.</div></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='rende-card rende-card-success' style='background:#ECFDF5 !important;border-color:#6EE7B7 !important;'>"
            f"<div style='font-size:1.18rem;font-weight:800;color:#047857 !important;'>ADIAR COMPRA (0 unidades esta semana)</div>"
            f"<div style='font-size:0.9rem;margin-top:4px;color:#334155 !important;'>{dec.reason}</div></div>",
            unsafe_allow_html=True,
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Demanda (un/sem)", fmt_pt(yhat, 1), f"IC80%: {fmt_pt(p10, 0)} a {fmt_pt(p90, 0)}")
    m2.metric("Trigger Level (un)", fmt_pt(dec.trigger_level, 1), f"Segurança: {fmt_pt(dec.safety_stock, 1)}")
    m3.metric("Regra Fixa (un)", f"{dec.naive_order_qty}", f"Salvo: {fmt_brl(dec.cash_saved_vs_naive_brl)}")
    m4.metric("Risco se adiar", f"{fmt_pt(dec.stockout_prob_if_defer, 1)}%", f"Alvo α*: {fmt_pt(dec.service_level_alpha * 100, 1)}%")

    # Grafico de barras com alto contraste garantido em tema claro e escuro
    max_bar = max(dec.inventory_position + dec.naive_order_qty, dec.inventory_position + dec.recommended_order_qty, dec.trigger_level) * 1.18
    fig_lvl = go.Figure()
    fig_lvl.add_trace(go.Bar(
        name="Estoque + Trânsito Atual",
        x=["Atual", "Com Rende+", "Com Regra Fixa"],
        y=[dec.inventory_position, dec.inventory_position + dec.recommended_order_qty, dec.inventory_position + dec.naive_order_qty],
        marker_color=[BRAND["primary"], BRAND["accent"], "#64748B"],
        text=[
            f"{dec.inventory_position:.0f} un",
            f"{dec.inventory_position + dec.recommended_order_qty:.0f} un",
            f"{dec.inventory_position + dec.naive_order_qty:.0f} un",
        ],
        textposition="outside",
        textfont=dict(color="#0F172A", size=12),
        showlegend=False,
    ))
    fig_lvl.add_hline(
        y=dec.trigger_level,
        line_dash="dash",
        line_color=BRAND["danger"],
        line_width=2,
        annotation_text=f" Trigger Level = {fmt_pt(dec.trigger_level, 1)} un ",
        annotation_position="top left",
        annotation_font=dict(color="#991B1B", size=11),
        annotation_bgcolor="rgba(254,242,242,0.92)",
        annotation_bordercolor="#FCA5A5",
    )
    fig_lvl.add_hline(
        y=dec.safety_stock,
        line_dash="dot",
        line_color="#B45309",
        line_width=2,
        annotation_text=f" Estoque Segurança = {fmt_pt(dec.safety_stock, 1)} un ",
        annotation_position="bottom right",
        annotation_font=dict(color="#92400E", size=11),
        annotation_bgcolor="rgba(255,251,235,0.92)",
        annotation_bordercolor="#FCD34D",
    )
    fig_lvl.update_layout(
        margin=dict(t=28, b=16, l=12, r=12),
        yaxis_title="Unidades",
        yaxis_range=[0, max(max_bar, 10)],
    )
    plotly_light_theme(fig_lvl, height=290)
    st.plotly_chart(fig_lvl, use_container_width=True)

    st.markdown(
        f"<div class='rende-card' style='padding:0.65rem 0.95rem;font-size:0.88rem;'>"
        f"<b>Custo esperado (Newsvendor):</b> Adiar 1 semana = <b>{fmt_brl(dec.expected_cost_defer_brl)}</b> · "
        f"Comprar lote hoje = <b>{fmt_brl(dec.expected_cost_buy_now_brl)}</b> · "
        f"Cobertura: <b>{dec.days_of_supply_before:.0f} dias → {dec.days_of_supply_after:.0f} dias</b>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # SHAP Local com nomes humanos em portugues!
    st.subheader("Por que o modelo previu essa demanda? (SHAP)")
    sv = explainer.shap_values(X_imp)[0]
    df_sv = pd.DataFrame(
        {
            "feature_raw": FEATURES_FULL,
            "feature_pt": [feat_label(f) for f in FEATURES_FULL],
            "shap": sv,
            "valor": X_imp.iloc[0].values,
            "origem": ["Rende+" if f in FEATURES_SECRET_RENDE else "Leroy/RELEX" for f in FEATURES_FULL],
        }
    )
    df_sv["abs_s"] = df_sv["shap"].abs()
    top_sv = df_sv.sort_values("abs_s", ascending=False).head(10).iloc[::-1]
    fig_sh = go.Figure(
        go.Bar(
            x=top_sv["shap"],
            y=[f"{fp} ({fmt_pt(v, 1)})" for fp, v in zip(top_sv["feature_pt"], top_sv["valor"])],
            orientation="h",
            marker_color=[BRAND["accent"] if s > 0 else BRAND["primary"] for s in top_sv["shap"]],
            text=[f"{orig} ({s:+.2f})" for orig, s in zip(top_sv["origem"], top_sv["shap"])],
            textposition="outside",
            textfont=dict(color="#0F172A", size=10.5),
            cliponaxis=False,
        )
    )
    max_abs = max(float(top_sv["abs_s"].max()), 0.1)
    fig_sh.update_layout(
        margin=dict(t=12, b=28, l=10, r=90),
        xaxis_title="Impacto na previsão log1p(demanda)   [← reduz | aumenta →]",
        xaxis_range=[-max_abs * 1.45, max_abs * 1.45],
    )
    plotly_light_theme(fig_sh, height=350)
    st.plotly_chart(fig_sh, use_container_width=True)
