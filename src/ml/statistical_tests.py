"""Bateria completa de Testes Estatisticos (Aprendizado de Maquina + Ciencia de Dados).

Inclui:
  1. Normalidade: Shapiro-Wilk + D'Agostino-Pearson (raw y vs log1p(y))
  2. Estacionariedade: Augmented Dickey-Fuller (ADF)
  3. Associacao & Multicolinearidade: Spearman + Pearson (p-valor) + VIF
  4. Comparacao entre modelos: Friedman + Nemenyi (Critical Difference Diagram) + Wilcoxon (Holm)
  5. Estudo de Ablacao: Wilcoxon pareado + t-test pareado + Cohen's d (Set A Leroy vs Set B Full)
  6. Diagnostico de Residuos: Breusch-Pagan + Durbin-Watson + Q-Q Plot + Shapiro-Wilk
"""
from __future__ import annotations

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import adfuller

from src.config import (
    BRAND,
    FEATURES_FULL,
    FIGURES_DIR,
    GOLD_DIR,
    METRICS_DIR,
    RANDOM_SEED,
    TARGET_COL,
)


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def _plot_cd_diagram(avg_ranks: pd.Series, cd: float, title: str, out_path) -> None:
    """Diagrama de Diferenca Critica (Demsar 2006) limpo em alta resolucao."""
    ranks = avg_ranks.sort_values(ascending=True)
    k = len(ranks)
    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    y_pos = np.arange(k)[::-1]
    colors = [BRAND["accent"] if i == 0 else (BRAND["success"] if i <= 2 else BRAND["primary"]) for i in range(k)]
    bars = ax.barh(y_pos, ranks.values, height=0.62, color=colors, edgecolor="white")

    best_rank = float(ranks.iloc[0])
    ax.axvspan(best_rank, best_rank + cd, color="#FEF3C7", alpha=0.75, zorder=0,
               label=f"Zona sem diferenca significativa do campeao (CD = {cd:.2f})")
    ax.axvline(best_rank + cd, color="#D97706", ls="--", lw=1.6)

    for y, (name, rv) in zip(y_pos, ranks.items()):
        sig = " ★ Campeao" if rv == best_rank else (" (≈ empate est.)" if rv <= best_rank + cd else " (p < 0,05 pior)")
        ax.text(rv + 0.12, y, f"{rv:.2f}{sig}", va="center", fontsize=8.3,
                color="#0F172A", fontweight="bold" if rv == best_rank else "normal")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ranks.index, fontsize=9)
    ax.set_xlabel("Posto Medio no Teste de Friedman (menor = melhor RMSE nos folds)", fontsize=9.5)
    ax.set_xlim(0, k + 2.6)
    ax.set_title(title, fontsize=11, fontweight="bold", color=BRAND["primary"])
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def analyze_dataset_stats(tag: str) -> dict:
    panel = pd.read_parquet(
        GOLD_DIR / ("gold_olist_demand_panel.parquet" if tag == "real" else "gold_pilot_paint_panel.parquet")
    )
    folds = pd.read_csv(METRICS_DIR / f"cv_folds_{tag}.csv")
    weeks = pd.read_csv(METRICS_DIR / f"cv_weeks_{tag}.csv")
    ho = pd.read_parquet(METRICS_DIR / f"holdout_preds_{tag}.parquet")

    y = panel[TARGET_COL].to_numpy(dtype=float)
    y_log = np.log1p(y)
    rng = np.random.default_rng(RANDOM_SEED)
    idx_s = rng.choice(len(y), size=min(4000, len(y)), replace=False)

    # 1. Normalidade (Shapiro-Wilk + D'Agostino)
    sw_raw = stats.shapiro(y[idx_s])
    sw_log = stats.shapiro(y_log[idx_s])
    da_raw = stats.normaltest(y)
    da_log = stats.normaltest(y_log)

    # Grafico EDA normalidade (raw vs log1p)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=180)
    axes[0].hist(np.clip(y, 0, np.percentile(y, 99)), bins=40, color=BRAND["primary"], alpha=0.85, edgecolor="white")
    axes[0].set_title(
        f"Alvo Bruto (y = unidades/semana)\nAssimetria = {stats.skew(y):.2f} | Shapiro W = {sw_raw.statistic:.4f} (p={sw_raw.pvalue:.1e})",
        fontsize=9.5, fontweight="bold", color=BRAND["primary"],
    )
    axes[0].set_xlabel("Unidades vendidas / semana (clip P99)")
    axes[0].set_ylabel("Frequencia")
    axes[0].grid(alpha=0.2)

    axes[1].hist(y_log, bins=35, color=BRAND["success"], alpha=0.85, edgecolor="white")
    axes[1].set_title(
        f"Alvo Transformado log1p(y)\nAssimetria = {stats.skew(y_log):.2f} | Shapiro W = {sw_log.statistic:.4f} (cauda suavizada)",
        fontsize=9.5, fontweight="bold", color=BRAND["primary"],
    )
    axes[1].set_xlabel("log(1 + unidades/semana)")
    axes[1].set_ylabel("Frequencia")
    axes[1].grid(alpha=0.2)
    fig.suptitle(
        f"Normalidade da Variavel Alvo — {'Base Real Olist' if tag == 'real' else 'Piloto Loja de Tintas'}",
        fontsize=11.5, fontweight="bold", color=BRAND["dark"],
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"target_distribution_{tag}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Estacionariedade (ADF) na demanda semanal total agregada
    ts_tot = panel.groupby("week_start")[TARGET_COL].sum().sort_index()
    adf_raw = adfuller(ts_tot.to_numpy(dtype=float))
    adf_diff = adfuller(np.diff(ts_tot.to_numpy(dtype=float)))

    # 3. Spearman & Pearson + VIF
    corr_rows = []
    for c in FEATURES_FULL:
        s = panel[c].astype(float)
        valid = s.notna() & panel[TARGET_COL].notna()
        if s[valid].nunique() < 2:
            continue
        rho, sp_p = stats.spearmanr(s[valid], panel.loc[valid, TARGET_COL])
        pr, pr_p = stats.pearsonr(s[valid], panel.loc[valid, TARGET_COL])
        corr_rows.append(
            {
                "feature": c,
                "spearman_r": round(float(rho), 4),
                "spearman_p": float(sp_p),
                "pearson_r": round(float(pr), 4),
                "pearson_p": float(pr_p),
                "abs_spearman": abs(float(rho)),
            }
        )
    df_corr = pd.DataFrame(corr_rows).sort_values("abs_spearman", ascending=False).drop(columns=["abs_spearman"])
    df_corr.to_csv(METRICS_DIR / f"correlations_{tag}.csv", index=False)

    vif_cols = [
        "units_lag_1", "units_ma_4", "units_ma_8", "avg_price", "lead_time_mean",
        "lead_time_std", "temp_mean_c", "precip_sum_mm", "precip_roll_4w",
        "humidity_mean_pct", "drying_index", "incc_lag1_pct", "selic_annual_pct",
        "adi_weeks", "cv2_demand", "payday_pulse", "cross_sell_momentum", "moq_to_demand_ratio",
    ]
    vif_cols = [c for c in vif_cols if c in panel.columns and panel[c].nunique() > 1]
    X_vif = panel[vif_cols].fillna(panel[vif_cols].median()).astype(float)
    X_vif_c = sm.add_constant(X_vif)
    vif_list = []
    for i, c in enumerate(vif_cols, start=1):
        try:
            v = float(variance_inflation_factor(X_vif_c.to_numpy(), i))
        except Exception:
            v = float("inf")
        vif_list.append({"feature": c, "vif": round(v, 2) if np.isfinite(v) else 9999.0})
    df_vif = pd.DataFrame(vif_list).sort_values("vif", ascending=False)
    df_vif.to_csv(METRICS_DIR / f"vif_{tag}.csv", index=False)

    # 4. Friedman + Nemenyi + Wilcoxon (Holm) no Set B Full
    fb = folds[folds["feature_set"] == "Set_B_Full_RendeMais"].copy()
    piv = fb.pivot(index="fold", columns="model", values="rmse")
    model_cols = list(piv.columns)
    fried_stat, fried_p = stats.friedmanchisquare(*[piv[c].to_numpy() for c in model_cols])
    nemenyi_mat = sp.posthoc_nemenyi_friedman(piv.to_numpy())
    nemenyi_mat.index = model_cols
    nemenyi_mat.columns = model_cols
    nemenyi_mat.to_csv(METRICS_DIR / f"nemenyi_matrix_{tag}.csv")

    avg_ranks = piv.rank(axis=1, ascending=True).mean(axis=0).sort_values()
    k = len(model_cols)
    n_f = len(piv)
    # q_alpha (Nemenyi, alpha=0.05) tabela padrao Demsar (2006)
    q_table = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}
    q_alpha = q_table.get(k, 3.164)
    cd = float(q_alpha * np.sqrt(k * (k + 1) / (6.0 * n_f)))

    _plot_cd_diagram(
        avg_ranks,
        cd,
        title=(
            f"Diagrama de Diferenca Critica (Friedman + Nemenyi, α=0,05) — {'Base Real Olist' if tag == 'real' else 'Piloto Tintas'}\n"
            f"χ² = {fried_stat:.2f}, p = {fried_p:.2e} | {n_f} folds temporais expandidos"
        ),
        out_path=FIGURES_DIR / f"cd_diagram_{tag}.png",
    )

    # Wilcoxon pareado (Holm) contra o campeao de menor RMSE medio
    champ = str(piv.mean(axis=0).sort_values().index[0])
    wilc_rows = []
    raw_ps = []
    for m in model_cols:
        if m == champ:
            continue
        diff = piv[m].to_numpy() - piv[champ].to_numpy()
        if np.allclose(diff, 0):
            stat_w, pv = 0.0, 1.0
        else:
            stat_w, pv = stats.wilcoxon(piv[champ].to_numpy(), piv[m].to_numpy(), alternative="less")
        raw_ps.append(float(pv))
        wilc_rows.append(
            {
                "champion": champ,
                "compared_to": m,
                "champ_rmse_mean": round(float(piv[champ].mean()), 4),
                "other_rmse_mean": round(float(piv[m].mean()), 4),
                "delta_rmse": round(float(piv[m].mean() - piv[champ].mean()), 4),
                "wilcoxon_stat": round(float(stat_w), 4),
                "p_raw": float(pv),
            }
        )
    adj_ps = _holm_adjust(raw_ps)
    for row, ap in zip(wilc_rows, adj_ps):
        row["p_holm"] = round(ap, 6)
        row["significant_0_05"] = ap < 0.05
    pd.DataFrame(wilc_rows).sort_values("other_rmse_mean").to_csv(METRICS_DIR / f"wilcoxon_vs_champ_{tag}.csv", index=False)

    # Boxplot RMSE nos folds (todos os modelos Set B)
    order_m = piv.mean(axis=0).sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(11.2, 4.8), dpi=180)
    bp = ax.boxplot([piv[m].to_numpy() for m in order_m], tick_labels=order_m, patch_artist=True, orientation="vertical")
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(BRAND["accent"] if i == 0 else (BRAND["success"] if i <= 2 else BRAND["secondary"]))
        patch.set_alpha(0.82)
    ax.set_ylabel("RMSE nos Folds Temporais (unidades/semana)")
    ax.set_title(
        f"Comparacao de Regressores (10 Folds Temporais — Zero Leakage) — {'Base Real Olist' if tag == 'real' else 'Piloto Tintas'}",
        fontsize=10.8, fontweight="bold", color=BRAND["primary"],
    )
    plt.xticks(rotation=25, ha="right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"boxplot_models_{tag}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 5. Estudo de Ablacao: Set A (Leroy Publico) vs Set B (Full + 12 Secretas)
    ablation_rows = []
    for m in model_cols:
        if m.startswith("Dummy"):
            continue
        wa = weeks[(weeks["feature_set"] == "Set_A_Leroy_Public") & (weeks["model"] == m)].set_index("week_start")["rmse"]
        wb = weeks[(weeks["feature_set"] == "Set_B_Full_RendeMais") & (weeks["model"] == m)].set_index("week_start")["rmse"]
        common = wa.index.intersection(wb.index)
        a_v = wa.loc[common].to_numpy()
        b_v = wb.loc[common].to_numpy()
        diff = a_v - b_v  # positivo = Set B reduziu erro!
        pct_gain = float((a_v.mean() - b_v.mean()) / a_v.mean() * 100.0) if a_v.mean() > 0 else 0.0
        w_st, w_p = stats.wilcoxon(a_v, b_v, alternative="two-sided") if not np.allclose(diff, 0) else (0.0, 1.0)
        t_st, t_p = stats.ttest_rel(a_v, b_v) if np.std(diff, ddof=1) > 0 else (0.0, 1.0)
        cohen_d = float(diff.mean() / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 0 else 0.0

        # Tambem por fold (n=10)
        fa_m = folds[(folds["feature_set"] == "Set_A_Leroy_Public") & (folds["model"] == m)].sort_values("fold")["wmape"].to_numpy()
        fb_m = folds[(folds["feature_set"] == "Set_B_Full_RendeMais") & (folds["model"] == m)].sort_values("fold")["wmape"].to_numpy()
        wmape_gain = float(fa_m.mean() - fb_m.mean())

        ablation_rows.append(
            {
                "model": m,
                "n_weeks_paired": int(len(common)),
                "rmse_set_a_leroy": round(float(a_v.mean()), 4),
                "rmse_set_b_full": round(float(b_v.mean()), 4),
                "rmse_reduction_pct": round(pct_gain, 2),
                "wmape_set_a_pct": round(float(fa_m.mean()), 2),
                "wmape_set_b_pct": round(float(fb_m.mean()), 2),
                "wmape_gain_pp": round(wmape_gain, 2),
                "wilcoxon_p_weeks": float(w_p),
                "ttest_p_weeks": float(t_p),
                "cohens_d": round(cohen_d, 3),
                "improved": bool(b_v.mean() < a_v.mean()),
                "significant_0_05": bool(w_p < 0.05),
            }
        )
    df_abl = pd.DataFrame(ablation_rows).sort_values("rmse_set_b_full")
    df_abl.to_csv(METRICS_DIR / f"ablation_test_{tag}.csv", index=False)

    # Grafico Ablacao (barras agrupadas Set A vs Set B)
    top_abl = df_abl.head(6)
    x = np.arange(len(top_abl))
    w_bar = 0.36
    fig, ax = plt.subplots(figsize=(10.6, 4.6), dpi=180)
    b1 = ax.bar(x - w_bar / 2, top_abl["wmape_set_a_pct"], width=w_bar, color="#64748B", label="Set A — Features Publicas (Leroy/RELEX)")
    b2 = ax.bar(x + w_bar / 2, top_abl["wmape_set_b_full" if False else "wmape_set_b_pct"], width=w_bar, color=BRAND["accent"], label="Set B — Rende+ (+12 Dimensoes Secretas)")
    for r1, r2, g in zip(b1, b2, top_abl["wmape_gain_pp"]):
        ax.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 0.3, f"{r1.get_height():.1f}%", ha="center", fontsize=7.6)
        lbl = f"{r2.get_height():.1f}%"
        ax.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 0.3, lbl, ha="center", fontsize=7.6, fontweight="bold", color=BRAND["accent"])
    ax.set_xticks(x)
    ax.set_xticklabels(top_abl["model"], rotation=15, ha="right", fontsize=8.8)
    ax.set_ylabel("WMAPE Medio em CV (%) — menor = melhor")
    ax.set_title(
        f"Estudo de Ablacao: Baseline Leroy vs. Rende+ (+12 Features Secretas) — {'Base Real Olist' if tag == 'real' else 'Piloto Tintas'}",
        fontsize=10.5, fontweight="bold", color=BRAND["primary"],
    )
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"ablation_wmape_{tag}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 6. Diagnostico de Residuos no Hold-Out (Campeao Set B)
    y_true_h = ho[TARGET_COL].to_numpy(dtype=float)
    y_pred_h = ho["pred_champion_rende"].to_numpy(dtype=float)
    resid = y_true_h - y_pred_h
    exog_bp = sm.add_constant(y_pred_h)
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(resid, exog_bp)
    dw = float(durbin_watson(resid))
    idx_r = rng.choice(len(resid), size=min(4000, len(resid)), replace=False)
    sw_res = stats.shapiro(resid[idx_r])

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=180)
    lim = float(np.percentile(np.concatenate([y_true_h, y_pred_h]), 99))
    axes[0, 0].scatter(y_true_h, y_pred_h, s=14, alpha=0.45, color=BRAND["primary"])
    axes[0, 0].plot([0, lim], [0, lim], color=BRAND["accent"], ls="--", lw=1.8, label="Ideal (y = ŷ)")
    axes[0, 0].set_xlim(0, lim * 1.05)
    axes[0, 0].set_ylim(0, lim * 1.05)
    axes[0, 0].set_title(f"Real vs. Predito — Hold-Out ({champ})", fontweight="bold", color=BRAND["primary"])
    axes[0, 0].set_xlabel("Real (unidades/sem)")
    axes[0, 0].set_ylabel("Predito (unidades/sem)")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.2)

    axes[0, 1].scatter(y_pred_h, resid, s=14, alpha=0.45, color=BRAND["secondary"])
    axes[0, 1].axhline(0, color=BRAND["accent"], ls="--", lw=1.5)
    axes[0, 1].set_title(
        f"Residuos vs. Predito\nBreusch-Pagan LM={bp_lm:.1f} (p={bp_lm_p:.2e}) | DW={dw:.2f}",
        fontweight="bold", color=BRAND["primary"],
    )
    axes[0, 1].set_xlabel("Predito (ŷ)")
    axes[0, 1].set_ylabel("Residuo (y - ŷ)")
    axes[0, 1].grid(alpha=0.2)

    clip_lo, clip_hi = np.percentile(resid, [1, 99])
    axes[1, 0].hist(np.clip(resid, clip_lo, clip_hi), bins=40, color=BRAND["success"], alpha=0.82, edgecolor="white")
    axes[1, 0].axvline(0, color=BRAND["danger"], ls="--", lw=1.5)
    axes[1, 0].set_title(
        f"Distribuicao dos Residuos (media={resid.mean():.3f}, std={resid.std():.3f})",
        fontweight="bold", color=BRAND["primary"],
    )
    axes[1, 0].set_xlabel("Residuo (y - ŷ)")
    axes[1, 0].grid(alpha=0.2)

    stats.probplot(resid[idx_r], dist="norm", plot=axes[1, 1])
    axes[1, 1].get_lines()[0].set_color(BRAND["primary"])
    axes[1, 1].get_lines()[0].set_markersize(3.0)
    axes[1, 1].get_lines()[1].set_color(BRAND["accent"])
    axes[1, 1].set_title(f"Q-Q Plot Normal (Shapiro W={sw_res.statistic:.4f})", fontweight="bold", color=BRAND["primary"])
    axes[1, 1].grid(alpha=0.2)

    fig.suptitle(
        f"Diagnostico Estatistico de Residuos — {'Base Real Olist' if tag == 'real' else 'Piloto Loja de Tintas'}",
        fontsize=12, fontweight="bold", color=BRAND["dark"],
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"residual_diagnostics_{tag}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    champ_abl = df_abl[df_abl["model"] == champ].iloc[0].to_dict() if champ in df_abl["model"].values else {}

    return {
        "dataset": tag,
        "normality": {
            "raw_skew": round(float(stats.skew(y)), 3),
            "raw_kurtosis": round(float(stats.kurtosis(y)), 3),
            "raw_shapiro_W": round(float(sw_raw.statistic), 4),
            "raw_shapiro_p": float(sw_raw.pvalue),
            "raw_dagostino_stat": round(float(da_raw.statistic), 2),
            "raw_dagostino_p": float(da_raw.pvalue),
            "log1p_skew": round(float(stats.skew(y_log)), 3),
            "log1p_shapiro_W": round(float(sw_log.statistic), 4),
            "log1p_shapiro_p": float(sw_log.pvalue),
            "log1p_dagostino_stat": round(float(da_log.statistic), 2),
        },
        "stationarity_adf": {
            "raw_adf_stat": round(float(adf_raw[0]), 4),
            "raw_p_value": round(float(adf_raw[1]), 6),
            "raw_stationary_0_05": bool(adf_raw[1] < 0.05),
            "diff1_adf_stat": round(float(adf_diff[0]), 4),
            "diff1_p_value": round(float(adf_diff[1]), 6),
            "diff1_stationary_0_05": bool(adf_diff[1] < 0.05),
        },
        "top_spearman_features": df_corr.head(10).to_dict(orient="records"),
        "max_vif": df_vif.head(8).to_dict(orient="records"),
        "friedman_set_b": {
            "chi2": round(float(fried_stat), 4),
            "p_value": float(fried_p),
            "k_models": k,
            "n_folds": n_f,
            "nemenyi_cd_0_05": round(cd, 4),
            "champion_by_rmse": champ,
            "average_ranks": {m: round(float(r), 3) for m, r in avg_ranks.items()},
        },
        "ablation_champion": champ_abl,
        "ablation_all": df_abl.to_dict(orient="records"),
        "residuals_holdout": {
            "mean": round(float(resid.mean()), 4),
            "std": round(float(resid.std(ddof=1)), 4),
            "breusch_pagan_lm": round(float(bp_lm), 4),
            "breusch_pagan_p": float(bp_lm_p),
            "heteroscedastic_0_05": bool(bp_lm_p < 0.05),
            "durbin_watson": round(dw, 4),
            "shapiro_W": round(float(sw_res.statistic), 4),
            "shapiro_p": float(sw_res.pvalue),
            "practical_implication": (
                "Heterocedasticidade detectada (p < 0,05): confirma que a variancia do erro cresce com o giro do SKU — "
                "justificando erro condicional (quantis P10/P90 e sigma por SKU) no calculo do Trigger Level!"
                if bp_lm_p < 0.05
                else "Residuos aproximadamente homocedasticos."
            ),
        },
    }


def run_all_statistical_tests() -> dict:
    print("=== [Rende+] Fase 3b: Bateria Completa de Testes Estatisticos ===")
    sr = analyze_dataset_stats("real")
    sp_p = analyze_dataset_stats("pilot")
    out = {"real": sr, "pilot": sp_p}
    (METRICS_DIR / "statistical_tests_report.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  [REAL]  Friedman χ²={sr['friedman_set_b']['chi2']:.2f} (p={sr['friedman_set_b']['p_value']:.2e}) | CD={sr['friedman_set_b']['nemenyi_cd_0_05']:.2f} | Ablacao champ: ΔRMSE={sr['ablation_champion'].get('rmse_reduction_pct')}% (p={sr['ablation_champion'].get('wilcoxon_p_weeks'):.3e})")
    print(f"  [PILOT] Friedman χ²={sp_p['friedman_set_b']['chi2']:.2f} (p={sp_p['friedman_set_b']['p_value']:.2e}) | CD={sp_p['friedman_set_b']['nemenyi_cd_0_05']:.2f} | Ablacao champ: ΔRMSE={sp_p['ablation_champion'].get('rmse_reduction_pct')}% (p={sp_p['ablation_champion'].get('wilcoxon_p_weeks'):.3e})")
    return out


if __name__ == "__main__":
    run_all_statistical_tests()
