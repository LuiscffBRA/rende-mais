"""Pagina 3 — Experimento de Regressao, Ablacao (Leroy vs Secretas) & Testes Estatisticos."""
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

st.set_page_config(page_title="Regressão & Estatística | Rende+", page_icon="🔬", layout="wide")
apply_brand_css()
render_sidebar_brand()

st.title("🔬 Regressão, Estudo de Ablação & Testes Estatísticos")
st.caption("10 algoritmos avaliados em validação cruzada temporal expandida (10 folds, **zero data leakage**) + `GroupKFold` (5 folds) + `MLflow`.")

if not check_artifacts_ready():
    st.stop()

ds_label = st.radio(
    "Selecione o dataset do experimento:",
    ["Base Principal REAL — Olist Brasil + Clima + BCB", "Piloto SIMULADO — Loja de Tintas Natal/RN"],
    horizontal=True,
)
tag = "real" if "REAL" in ds_label else "pilot"

reg = load_json("regression_summary.json")[tag]
stat = load_json("statistical_tests_report.json")[tag]
shap_s = load_json("shap_summary.json")[tag]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Modelo Campeão (Set B)", reg["champion_set_b"], f"R² CV = {reg['champion_set_b_metrics']['cv_r2_mean']:.4f}")
m2.metric("CV RMSE (Set B)", f"{reg['champion_set_b_metrics']['cv_rmse_mean']:.3f}", f"± {reg['champion_set_b_metrics']['cv_rmse_std']:.3f}")
m3.metric("Teste de Friedman (χ²)", f"{stat['friedman_set_b']['chi2']:.2f}", f"p = {stat['friedman_set_b']['p_value']:.2e}")
m4.metric("Cobertura IC [P10–P90]", f"{reg['quantile_p10_p90']['empirical_coverage_pct']:.1f}%", "Alvo nominal: 80,0%")

t1, t2, t3, t4, t5 = st.tabs([
    "🏆 Placar dos 10 Modelos",
    "⚔️ Ablação (Leroy vs. Secretas)",
    "📐 Friedman / Nemenyi / Wilcoxon",
    "📉 Resíduos & Normalidade",
    "🔍 SHAP (Públicas vs. Secretas)",
])

with t1:
    df_sum = pd.read_csv(METRICS_DIR / f"model_summary_{tag}.csv")
    fs_filter = st.selectbox("Conjunto de Features:", ["Set_B_Full_RendeMais", "Set_A_Leroy_Public", "Ambos"])
    if fs_filter != "Ambos":
        df_sum = df_sum[df_sum["feature_set"] == fs_filter]
    st.dataframe(df_sum.sort_values("cv_rmse_mean"), use_container_width=True, hide_index=True)
    st.image(str(FIGURES_DIR / f"boxplot_models_{tag}.png"), use_container_width=True)
    gk = reg["groupkfold5_unseen_series"]
    st.info(f"**Robustez em séries não vistas (`5-Fold GroupKFold`):** RMSE = `{gk['rmse_mean']:.3f} ± {gk['rmse_std']:.3f}` | R² = `{gk['r2_mean']:.4f} ± {gk['r2_std']:.4f}`")

with t2:
    st.markdown(
        "Comparamos **exatamente os mesmos algoritmos** usando **Set A (22 features públicas Leroy/RELEX)** "
        "vs. **Set B (66 features: Set A + nossas 12 dimensões 'secretas')**, testando significância via **Wilcoxon pareado** nas semanas de validação."
    )
    df_abl = pd.read_csv(METRICS_DIR / f"ablation_test_{tag}.csv")
    st.dataframe(df_abl, use_container_width=True, hide_index=True)
    st.image(str(FIGURES_DIR / f"ablation_wmape_{tag}.png"), use_container_width=True)

with t3:
    st.image(str(FIGURES_DIR / f"cd_diagram_{tag}.png"), use_container_width=True)
    c_l, c_r = st.columns(2)
    with c_l:
        st.subheader("Wilcoxon Pareado vs. Campeão (Holm-Bonferroni)")
        st.dataframe(pd.read_csv(METRICS_DIR / f"wilcoxon_vs_champ_{tag}.csv"), use_container_width=True, hide_index=True)
    with c_r:
        st.subheader("Matriz Pós-Teste de Nemenyi (p-valores)")
        st.dataframe(pd.read_csv(METRICS_DIR / f"nemenyi_matrix_{tag}.csv", index_col=0).round(4), use_container_width=True)

with t4:
    st.subheader("Normalidade do Alvo (`Shapiro-Wilk` + `D'Agostino-Pearson`) & Estacionariedade (`ADF`)")
    nrm = stat["normality"]
    adf = stat["stationarity_adf"]
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Assimetria y bruto", f"{nrm['raw_skew']:.2f}", f"Shapiro W={nrm['raw_shapiro_W']}")
    a2.metric("Assimetria log1p(y)", f"{nrm['log1p_skew']:.2f}", f"Shapiro W={nrm['log1p_shapiro_W']}")
    a3.metric("ADF Série Bruta (p)", f"{adf['raw_p_value']:.4f}", "Estacionária" if adf["raw_stationary_0_05"] else "Não estacionária")
    a4.metric("ADF 1ª Diferença (p)", f"{adf['diff1_p_value']:.4f}", "Estacionária" if adf["diff1_stationary_0_05"] else "Não estacionária")
    st.image(str(FIGURES_DIR / f"target_distribution_{tag}.png"), use_container_width=True)

    st.subheader("Diagnóstico de Resíduos no Hold-Out (`Breusch-Pagan` & `Durbin-Watson`)")
    rh = stat["residuals_holdout"]
    st.warning(f"**Interpretação prática:** {rh['practical_implication']} *(BP LM = {rh['breusch_pagan_lm']:.2f}, p = {rh['breusch_pagan_p']:.2e} | DW = {rh['durbin_watson']:.3f})*")
    st.image(str(FIGURES_DIR / f"residual_diagnostics_{tag}.png"), use_container_width=True)

    cv1, cv2 = st.columns(2)
    with cv1:
        st.markdown("**Top Correlações (Spearman & Pearson)**")
        st.dataframe(pd.read_csv(METRICS_DIR / f"correlations_{tag}.csv").head(15), use_container_width=True, hide_index=True)
    with cv2:
        st.markdown("**Multicolinearidade (VIF)**")
        st.dataframe(pd.read_csv(METRICS_DIR / f"vif_{tag}.csv"), use_container_width=True, hide_index=True)

with t5:
    s1, s2 = st.columns(2)
    s1.metric("Peso Features Públicas (Leroy/RELEX)", f"{shap_s['share_public_leroy_pct']:.1f}%")
    s2.metric("Peso Nossas 12 Dimensões 'Secretas'", f"{shap_s['share_secret_rendemais_pct']:.1f}%")
    sh_img = FIGURES_DIR / ("shap_importance_pilot_pt.png" if tag == "pilot" and (FIGURES_DIR / "shap_importance_pilot_pt.png").exists() else f"shap_importance_{tag}.png")
    st.image(str(sh_img), use_container_width=True)
    st.dataframe(pd.read_csv(METRICS_DIR / f"shap_importance_{tag}.csv").head(25), use_container_width=True, hide_index=True)
