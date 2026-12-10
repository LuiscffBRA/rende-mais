"""Machine Learning Incremental / Online com River + deteccao de Concept Drift (ADWIN)."""
from __future__ import annotations

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from river import compose, drift, forest, linear_model, metrics as rmetrics, preprocessing

from src.config import BRAND, FIGURES_DIR, GOLD_DIR, METRICS_DIR, RANDOM_SEED, TARGET_COL


def run_river_online_stream() -> dict:
    """Simula fluxo cronologico de vendas com River (prequential) + choque de demanda para testar ADWIN."""
    print("=== [Rende+] Fase 3d: ML Incremental / Online (River + ADWIN Concept Drift) ===")
    df = pd.read_parquet(GOLD_DIR / "gold_pilot_paint_panel.parquet").sort_values(["week_start", "series_id"]).reset_index(drop=True)
    # Seleciona os 12 SKUs de maior giro para stream nitido e rapido (~1.800 eventos semanais)
    top_skus = df.groupby("series_id")[TARGET_COL].sum().sort_values(ascending=False).head(12).index.tolist()
    stream_df = df[df["series_id"].isin(top_skus)].sort_values(["week_start", "series_id"]).reset_index(drop=True)

    feat_cols = [
        "units_lag_1", "units_lag_2", "units_lag_4", "units_ma_4", "units_ma_8",
        "avg_price", "temp_mean_c", "precip_sum_mm", "precip_lag_1w", "humidity_mean_pct",
        "drying_index", "payday_pulse", "incc_lag1_pct", "is_year_end", "cross_sell_momentum",
    ]

    model_arf = compose.Pipeline(
        preprocessing.StandardScaler(),
        forest.ARFRegressor(n_models=12, seed=RANDOM_SEED),
    )
    model_lin = compose.Pipeline(
        preprocessing.StandardScaler(),
        linear_model.LinearRegression(l2=0.05),
    )
    adwin = drift.ADWIN(delta=0.002)

    mae_arf = rmetrics.MAE()
    rmse_arf = rmetrics.RMSE()
    mae_lin = rmetrics.MAE()

    # Injeta choque realista no terco final (ex.: boom de obra/chuva extrema +45%) para demonstrar adaptacao online!
    shock_idx = int(len(stream_df) * 0.68)
    trace = []
    drift_points = []
    win_err_arf, win_err_static = [], []

    # Modelo "estatico" (para de aprender no meio do stream para comparar contra River online!)
    freeze_idx = int(len(stream_df) * 0.50)
    static_preds_store = []
    model_static = compose.Pipeline(
        preprocessing.StandardScaler(),
        forest.ARFRegressor(n_models=10, seed=RANDOM_SEED),
    )

    for i, row in enumerate(stream_df.itertuples(index=False)):
        x = {c: float(getattr(row, c) if pd.notna(getattr(row, c)) else 0.0) for c in feat_cols}
        y_raw = float(getattr(row, TARGET_COL))
        # Aplica choque de regime no terco final para testar ADWIN
        y = y_raw * 1.48 if i >= shock_idx else y_raw

        y_log = float(np.log1p(max(y, 0.0)))
        p_arf = max(float(np.expm1(np.clip(model_arf.predict_one(x) or 0.0, -2, 10))), 0.0)
        p_lin = max(float(np.expm1(np.clip(model_lin.predict_one(x) or 0.0, -2, 10))), 0.0)
        p_sta = max(float(np.expm1(np.clip(model_static.predict_one(x) or 0.0, -2, 10))), 0.0)

        err_arf = abs(y - p_arf)
        err_sta = abs(y - p_sta)
        win_err_arf.append(err_arf)
        win_err_static.append(err_sta)

        if i >= 24:
            mae_arf.update(y, p_arf)
            rmse_arf.update(y, p_arf)
            mae_lin.update(y, p_lin)

        # Detector ADWIN monitora erro absoluto do modelo
        adwin.update(err_arf)
        drifted = bool(adwin.drift_detected)
        if drifted:
            drift_points.append({"step": i, "week": str(pd.Timestamp(row.week_start).date()), "sku": row.series_id})

        # Aprendizado incremental online (test-then-train!)
        model_arf.learn_one(x, y_log)
        model_lin.learn_one(x, y_log)
        if i < freeze_idx:
            model_static.learn_one(x, y_log)

        if i % 10 == 0 or drifted:
            trace.append(
                {
                    "step": i,
                    "week": str(pd.Timestamp(row.week_start).date()),
                    "rolling_mae_online": round(float(np.mean(win_err_arf[-120:])), 3),
                    "rolling_mae_static": round(float(np.mean(win_err_static[-120:])), 3),
                    "drift_detected": drifted,
                    "post_shock": i >= shock_idx,
                }
            )

    df_trace = pd.DataFrame(trace)
    df_trace.to_csv(METRICS_DIR / "river_online_trace.csv", index=False)

    post_online = float(np.mean(win_err_arf[shock_idx + 120 :]))
    post_static = float(np.mean(win_err_static[shock_idx + 120 :]))
    adaptation_gain_pct = round((post_static - post_online) / max(post_static, 1e-6) * 100.0, 2)

    # Grafico HD
    fig, ax = plt.subplots(figsize=(11.0, 4.4), dpi=180)
    ax.plot(df_trace["step"], df_trace["rolling_mae_static"], color="#64748B", lw=2.0, ls="--", label="Modelo Estatico (congelado sem retreinamento)")
    ax.plot(df_trace["step"], df_trace["rolling_mae_online"], color=BRAND["accent"], lw=2.3, label="River ARFRegressor (ML Online Incremental)")
    ax.axvline(freeze_idx, color="#94A3B8", ls=":", lw=1.3, label="Congelamento modelo estatico")
    ax.axvline(shock_idx, color=BRAND["danger"], ls="-.", lw=1.6, label="Choque de demanda (+48% regime)")
    for dp in drift_points[:8]:
        ax.axvline(dp["step"], color=BRAND["gold"], alpha=0.45, lw=1.1)
    if drift_points:
        ax.scatter(
            [dp["step"] for dp in drift_points],
            [df_trace.loc[df_trace["step"] == dp["step"], "rolling_mae_online"].iloc[0] for dp in drift_points if (df_trace["step"] == dp["step"]).any()],
            color=BRAND["gold"], edgecolors="#92400E", s=55, zorder=5, label=f"Drift ADWIN detectado ({len(drift_points)}x)",
        )
    ax.set_title(
        f"Observabilidade & ML Online (River + ADWIN) — Ganho Pos-Choque: {adaptation_gain_pct:+.1f}% no MAE",
        fontsize=10.8, fontweight="bold", color=BRAND["primary"],
    )
    ax.set_xlabel("Eventos semanais processados em streaming (test-then-train)")
    ax.set_ylabel("MAE Movel (janela 120 eventos, unidades)")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "river_online_drift.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    report = {
        "events_streamed": len(stream_df),
        "top_skus_tracked": len(top_skus),
        "shock_step": shock_idx,
        "arf_online_mae_global": round(float(mae_arf.get()), 4),
        "arf_online_rmse_global": round(float(rmse_arf.get()), 4),
        "linear_online_mae_global": round(float(mae_lin.get()), 4),
        "post_shock_mae_online": round(post_online, 3),
        "post_shock_mae_static": round(post_static, 3),
        "post_shock_gain_pct": adaptation_gain_pct,
        "adwin_drifts_detected": len(drift_points),
        "drift_events": drift_points[:15],
    }
    (METRICS_DIR / "river_online_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [River] {len(stream_df)} eventos | Drifts ADWIN={len(drift_points)} | Ganho pos-choque={adaptation_gain_pct:+.1f}%")
    return report


if __name__ == "__main__":
    run_river_online_stream()
