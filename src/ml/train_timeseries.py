"""Previsao probabilistica de series temporais (Darts se instalado, fallback statsmodels)."""
from __future__ import annotations

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.forecasting.theta import ThetaModel

from src.config import BRAND, FIGURES_DIR, GOLD_DIR, METRICS_DIR, TARGET_COL

warnings.filterwarnings("ignore")


def run_timeseries_forecast() -> dict:
    """Executa previsao multi-horizonte (12 semanas) na serie agregada da Loja de Tintas e Olist Real."""
    print("=== [Rende+] Fase 3c: Series Temporais (Darts / Holt-Winters / Theta) ===")
    darts_available = False
    try:
        import darts  # noqa: F401
        darts_available = True
    except Exception:
        darts_available = False

    results = {"darts_installed": darts_available, "series": {}}

    for tag, fname, horizon in [
        ("real_olist_total", "gold_olist_demand_panel.parquet", 10),
        ("pilot_paint_total", "gold_pilot_paint_panel.parquet", 12),
    ]:
        df = pd.read_parquet(GOLD_DIR / fname)
        df["week_start"] = pd.to_datetime(df["week_start"])
        ts = df.groupby("week_start")[TARGET_COL].sum().sort_index().asfreq("W-MON").ffill()
        train, test = ts.iloc[:-horizon], ts.iloc[-horizon:]

        preds_dict = {}
        # 1. Naive Sazonal / Ultimo valor
        naive_p = np.repeat(train.iloc[-4:].mean(), horizon)
        preds_dict["Media Movel 4s (Baseline)"] = naive_p

        # 2. Darts ExponentialSmoothing se instalado, senao statsmodels direto
        if darts_available:
            from darts import TimeSeries
            from darts.models import ExponentialSmoothing as DartsETS, Theta as DartsTheta

            dts = TimeSeries.from_series(train)
            m_ets = DartsETS(seasonal_periods=13 if len(train) < 104 else 52)
            m_ets.fit(dts)
            preds_dict["Darts ExponentialSmoothing"] = np.maximum(m_ets.predict(horizon).values().ravel(), 0)
            m_th = DartsTheta(seasonality_period=13)
            m_th.fit(dts)
            preds_dict["Darts Theta"] = np.maximum(m_th.predict(horizon).values().ravel(), 0)
        else:
            sp_len = 52 if len(train) >= 110 else None
            ets = ExponentialSmoothing(
                train,
                trend="add",
                damped_trend=True,
                seasonal="add" if sp_len else None,
                seasonal_periods=sp_len,
            ).fit(optimized=True)
            preds_dict["Holt-Winters ETS (Damped)"] = np.maximum(ets.forecast(horizon).to_numpy(), 0)

            tm = ThetaModel(train, period=52 if len(train) >= 104 else 13).fit()
            preds_dict["Theta Model (Sazonal)"] = np.maximum(tm.forecast(horizon).to_numpy(), 0)

        # 3. Previsao agregada do campeao de regressao (bottom-up dos SKUs/categorias!)
        ho_tag = "real" if "real" in tag else "pilot"
        ho = pd.read_parquet(METRICS_DIR / f"holdout_preds_{ho_tag}.parquet")
        ho["week_start"] = pd.to_datetime(ho["week_start"])
        bu = ho.groupby("week_start")["pred_champion_rende"].sum().reindex(test.index).ffill().to_numpy()
        preds_dict["Rende+ Bottom-Up (Regressao)"] = bu

        rows = []
        for mname, yp in preds_dict.items():
            yt = test.to_numpy(dtype=float)
            wm = float(np.sum(np.abs(yt - yp)) / np.sum(np.abs(yt)) * 100.0)
            rows.append(
                {
                    "model": mname,
                    "rmse": round(float(root_mean_squared_error(yt, yp)), 2),
                    "mae": round(float(mean_absolute_error(yt, yp)), 2),
                    "wmape_pct": round(wm, 2),
                }
            )
        rows = sorted(rows, key=lambda r: r["wmape_pct"])

        # Salva serie de previsao para o Streamlit
        out_ts = pd.DataFrame({"week_start": test.index.strftime("%Y-%m-%d"), "actual": test.values})
        for mname, yp in preds_dict.items():
            out_ts[mname] = np.round(yp, 2)
        out_ts.to_csv(METRICS_DIR / f"timeseries_forecast_{tag}.csv", index=False)

        # Grafico HD
        fig, ax = plt.subplots(figsize=(11.0, 4.4), dpi=180)
        hist_plot = train.iloc[-36:]
        ax.plot(hist_plot.index, hist_plot.values, color=BRAND["primary"], lw=2.0, label="Historico (Treino)")
        ax.plot(test.index, test.values, color="#0F172A", lw=2.3, marker="o", ms=4.5, label="Real (Hold-Out)")
        best_ts_name = [r["model"] for r in rows if "Bottom-Up" not in r["model"]][0]
        ax.plot(test.index, preds_dict[best_ts_name], color=BRAND["secondary"], lw=1.9, ls="--", label=best_ts_name)
        ax.plot(test.index, bu, color=BRAND["accent"], lw=2.2, marker="s", ms=4, label="Rende+ Bottom-Up (Regressao)")
        # Banda ±1.645 * std do erro residual do bottom-up (90% IC)
        err_s = float(np.std(test.values - bu, ddof=1))
        ax.fill_between(test.index, np.maximum(bu - 1.645 * err_s, 0), bu + 1.645 * err_s,
                        color=BRAND["accent"], alpha=0.14, label="Banda IC 90%")
        ax.axvline(test.index[0], color="#94A3B8", ls=":", lw=1.4)
        ax.set_title(
            f"Previsao Temporal Multi-Horizonte ({horizon} sem) — {'Olist Real' if 'real' in tag else 'Piloto Loja de Tintas'}",
            fontsize=10.8, fontweight="bold", color=BRAND["primary"],
        )
        ax.set_ylabel("Unidades totais / semana")
        ax.legend(fontsize=8.2, frameon=True)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"timeseries_{tag}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        results["series"][tag] = {"horizon_weeks": horizon, "models": rows}
        print(f"  [{tag}] Melhor serie: {rows[0]['model']} (WMAPE={rows[0]['wmape_pct']}%)")

    (METRICS_DIR / "timeseries_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_timeseries_forecast()
