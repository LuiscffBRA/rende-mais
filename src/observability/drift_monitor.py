"""Observabilidade em ML: Data Drift (PSI + KS-Test) entre Treino e Hold-Out/Producao."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy import stats

from src.config import FEATURES_FULL, GOLD_DIR, METRICS_DIR, TARGET_COL


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI): <0.10 estavel | 0.10-0.25 moderado | >0.25 drift severo."""
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 20 or len(actual) < 20 or np.std(expected) == 0:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_pct = np.histogram(expected, bins=edges)[0] / len(expected)
    a_pct = np.histogram(actual, bins=edges)[0] / len(actual)
    e_pct = np.clip(e_pct, 1e-4, 1.0)
    a_pct = np.clip(a_pct, 1e-4, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def run_drift_observability() -> dict:
    print("=== [Rende+] Fase 4b: Observabilidade em ML (Data/Target Drift — PSI + KS) ===")
    report = {}
    for tag, fname, ho_w in [
        ("real", "gold_olist_demand_panel.parquet", 10),
        ("pilot", "gold_pilot_paint_panel.parquet", 12),
    ]:
        df = pd.read_parquet(GOLD_DIR / fname)
        df["week_start"] = pd.to_datetime(df["week_start"])
        weeks = np.sort(df["week_start"].unique())
        ref = df[df["week_start"] < weeks[-ho_w]]
        cur = df[df["week_start"] >= weeks[-ho_w]]

        rows = []
        monitor_cols = [
            TARGET_COL, "units_lag_1", "units_ma_4", "avg_price", "lead_time_mean",
            "temp_mean_c", "precip_sum_mm", "humidity_mean_pct", "drying_index",
            "incc_lag1_pct", "selic_annual_pct", "adi_weeks", "cv2_demand", "cross_sell_momentum",
        ]
        for c in monitor_cols:
            if c not in df.columns:
                continue
            r_v = ref[c].dropna().to_numpy(dtype=float)
            c_v = cur[c].dropna().to_numpy(dtype=float)
            psi_v = _psi(r_v, c_v)
            ks_stat, ks_p = stats.ks_2samp(r_v, c_v)
            status = "DRIFT_SEVERO" if psi_v >= 0.25 else ("ATENCAO" if psi_v >= 0.10 else "ESTAVEL")
            rows.append(
                {
                    "feature": c,
                    "ref_mean": round(float(r_v.mean()), 3),
                    "cur_mean": round(float(c_v.mean()), 3),
                    "psi": round(psi_v, 4),
                    "ks_stat": round(float(ks_stat), 4),
                    "ks_p_value": float(ks_p),
                    "status": status,
                }
            )
        df_d = pd.DataFrame(rows).sort_values("psi", ascending=False)
        df_d.to_csv(METRICS_DIR / f"drift_report_{tag}.csv", index=False)
        report[tag] = {
            "ref_rows": len(ref),
            "cur_rows": len(cur),
            "features_monitored": len(df_d),
            "severe_drift_count": int((df_d["status"] == "DRIFT_SEVERO").sum()),
            "warning_count": int((df_d["status"] == "ATENCAO").sum()),
            "stable_count": int((df_d["status"] == "ESTAVEL").sum()),
            "top_drifted": df_d.head(5).to_dict(orient="records"),
        }
        print(f"  [Drift {tag.upper()}] Estavel={report[tag]['stable_count']} | Atencao={report[tag]['warning_count']} | Severo={report[tag]['severe_drift_count']}")

    (METRICS_DIR / "drift_observability.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    run_drift_observability()
