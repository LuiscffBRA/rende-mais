"""Explicabilidade SHAP (global e % de peso das Features Publicas Leroy vs Secretas Rende+)."""
from __future__ import annotations

import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import (
    BRAND,
    FEATURES_FULL,
    FEATURES_PUBLIC_LEROY,
    FEATURES_SECRET_RENDE,
    FIGURES_DIR,
    GOLD_DIR,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
)


def compute_shap_for_dataset(tag: str) -> dict:
    bundle = joblib.load(MODELS_DIR / f"lgb_shap_quantiles_{tag}.joblib")
    imp = bundle["imputer"]
    tree = bundle["lgb_tree"]
    panel = pd.read_parquet(
        GOLD_DIR / ("gold_olist_demand_panel.parquet" if tag == "real" else "gold_pilot_paint_panel.parquet")
    )
    sample = panel.sample(n=min(1200, len(panel)), random_state=RANDOM_SEED)
    X_s = pd.DataFrame(imp.transform(sample[FEATURES_FULL].astype(float)), columns=FEATURES_FULL)

    explainer = shap.TreeExplainer(tree)
    shap_vals = explainer.shap_values(X_s)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    total_imp = float(np.sum(mean_abs))

    rows = []
    for f, v in zip(FEATURES_FULL, mean_abs):
        origin = "Secreta (Rende+)" if f in FEATURES_SECRET_RENDE else "Publica (Leroy/RELEX)"
        rows.append(
            {
                "feature": f,
                "origin": origin,
                "mean_abs_shap": round(float(v), 5),
                "share_pct": round(float(v / total_imp * 100.0), 2) if total_imp > 0 else 0.0,
            }
        )
    df_imp = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df_imp.to_csv(METRICS_DIR / f"shap_importance_{tag}.csv", index=False)

    share_public = round(float(df_imp[df_imp["origin"].str.startswith("Publica")]["share_pct"].sum()), 2)
    share_secret = round(float(df_imp[df_imp["origin"].str.startswith("Secreta")]["share_pct"].sum()), 2)

    # Grafico HD Top 18 features coloridas por origem (Publica vs Secreta!)
    top = df_imp.head(18).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.8, 6.2), dpi=180)
    cols = [BRAND["accent"] if o.startswith("Secreta") else BRAND["primary"] for o in top["origin"]]
    ax.barh(top["feature"], top["share_pct"], color=cols, edgecolor="white")
    for y_i, (sp_v, orig) in enumerate(zip(top["share_pct"], top["origin"])):
        ax.text(sp_v + 0.25, y_i, f"{sp_v:.1f}%", va="center", fontsize=8)
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=BRAND["primary"], label=f"Features Publicas Leroy/RELEX ({share_public:.1f}% do total)"),
        Patch(facecolor=BRAND["accent"], label=f"Nossas 12 Dimensoes 'Secretas' Rende+ ({share_secret:.1f}% do total)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8.5, frameon=True)
    ax.set_xlabel("Participacao na Explicacao SHAP (%)")
    ax.set_title(
        f"Explicabilidade SHAP (Top 18 Features) — {'Base Real Olist' if tag == 'real' else 'Piloto Loja de Tintas'}",
        fontsize=11, fontweight="bold", color=BRAND["primary"],
    )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"shap_importance_{tag}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "dataset": tag,
        "share_public_leroy_pct": share_public,
        "share_secret_rendemais_pct": share_secret,
        "top10": df_imp.head(10).to_dict(orient="records"),
    }


def run_all_shap() -> dict:
    print("=== [Rende+] Fase 3f: Explicabilidade SHAP (Publicas vs Secretas) ===")
    r = compute_shap_for_dataset("real")
    p = compute_shap_for_dataset("pilot")
    out = {"real": r, "pilot": p}
    (METRICS_DIR / "shap_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [SHAP REAL]  Publicas={r['share_public_leroy_pct']}% | Secretas={r['share_secret_rendemais_pct']}%")
    print(f"  [SHAP PILOT] Publicas={p['share_public_leroy_pct']}% | Secretas={p['share_secret_rendemais_pct']}%")
    return out


if __name__ == "__main__":
    run_all_shap()
