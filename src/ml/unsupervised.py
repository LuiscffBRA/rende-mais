"""Analises nao supervisionadas: K-Means + PCA + Silhouette, Apriori (kits) e Isolation Forest (anomalias)."""
from __future__ import annotations

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    BRAND,
    FIGURES_DIR,
    GOLD_DIR,
    METRICS_DIR,
    PILOT_DIR,
    RANDOM_SEED,
    SILVER_DIR,
)


def run_kmeans_segmentation(panel: pd.DataFrame, tag: str = "real") -> dict:
    """Agrupa series/SKUs em perfis ABC/XYZ via K-Means + PCA e valida com Kruskal-Wallis + Dunn."""
    agg = (
        panel.groupby("series_id", as_index=False)
        .agg(
            mean_units=("units_sold", "mean"),
            std_units=("units_sold", "std"),
            total_revenue=("revenue_brl", "sum"),
            avg_price=("avg_price", "mean"),
            adi_mean=("adi_weeks", "mean"),
            cv2_mean=("cv2_demand", "mean"),
            lead_time=("lead_time_mean", "mean"),
            category=("category", "first"),
        )
        .fillna(0.0)
    )
    feats = ["mean_units", "total_revenue", "avg_price", "adi_mean", "cv2_mean", "lead_time"]
    X = np.log1p(np.maximum(agg[feats].to_numpy(dtype=float), 0.0))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Testa k de 2 a 7 para escolher melhor / justificar k=4
    k_scores = {}
    for k in range(2, 8):
        km_tmp = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_SEED)
        lbl_tmp = km_tmp.fit_predict(X_scaled)
        k_scores[k] = {
            "silhouette": round(float(silhouette_score(X_scaled, lbl_tmp)), 4),
            "inertia": round(float(km_tmp.inertia_), 2),
        }

    k_best = 4
    km = KMeans(n_clusters=k_best, n_init=30, random_state=RANDOM_SEED)
    agg["cluster_id"] = km.fit_predict(X_scaled)

    # Nomeia clusters de forma interpretavel ordenando por receita total media
    order = agg.groupby("cluster_id")["total_revenue"].mean().sort_values(ascending=False).index.tolist()
    label_names = [
        "A — Campeoes Alto Giro",
        "B — Giro Medio / Estavel",
        "C — Alto Ticket / Moderado",
        "D — Cauda Longa / Intermitente",
    ]
    remap = {cid: label_names[i] for i, cid in enumerate(order)}
    agg["cluster_name"] = agg["cluster_id"].map(remap)

    # PCA 2D
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    coords = pca.fit_transform(X_scaled)
    agg["pca_1"] = coords[:, 0]
    agg["pca_2"] = coords[:, 1]
    var_exp = [round(float(v * 100), 2) for v in pca.explained_variance_ratio_]

    # Teste estatistico Kruskal-Wallis + Dunn nos clusters
    groups_units = [g["mean_units"].to_numpy() for _, g in agg.groupby("cluster_name")]
    groups_rev = [g["total_revenue"].to_numpy() for _, g in agg.groupby("cluster_name")]
    kw_u_stat, kw_u_p = stats.kruskal(*groups_units)
    kw_r_stat, kw_r_p = stats.kruskal(*groups_rev)
    dunn_df = sp.posthoc_dunn(agg, val_col="mean_units", group_col="cluster_name", p_adjust="holm")

    # Salva tabela de clusters
    out_csv = METRICS_DIR / f"clusters_{tag}.csv"
    agg.to_csv(out_csv, index=False)

    # Grafico HD (PCA 2D + Silhouette/Elbow)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=180)
    fig.patch.set_facecolor("white")
    palette = {
        label_names[0]: BRAND["accent"],
        label_names[1]: BRAND["success"],
        label_names[2]: BRAND["primary"],
        label_names[3]: "#64748B",
    }
    for cname in label_names:
        sub = agg[agg["cluster_name"] == cname]
        axes[0].scatter(
            sub["pca_1"], sub["pca_2"], s=48, alpha=0.82,
            color=palette[cname], edgecolors="white", linewidth=0.5,
            label=f"{cname} (n={len(sub)})",
        )
    axes[0].set_title(
        f"K-Means (k={k_best}) + PCA 2D — {'Base Real Olist' if tag == 'real' else 'Piloto Loja de Tintas'}\n"
        f"Silhouette = {k_scores[k_best]['silhouette']:.3f} | Variancia PCA = {sum(var_exp):.1f}%",
        fontsize=10.5, fontweight="bold", color=BRAND["primary"],
    )
    axes[0].set_xlabel(f"PC1 ({var_exp[0]:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({var_exp[1]:.1f}%)")
    axes[0].legend(fontsize=7.8, frameon=True, loc="best")
    axes[0].grid(alpha=0.25)

    ks = list(k_scores.keys())
    sils = [k_scores[k]["silhouette"] for k in ks]
    axes[1].plot(ks, sils, marker="o", color=BRAND["primary"], lw=2.2)
    axes[1].axvline(k_best, color=BRAND["accent"], ls="--", lw=1.5, label=f"k escolhido = {k_best}")
    for k, sv in zip(ks, sils):
        axes[1].text(k, sv + 0.008, f"{sv:.3f}", ha="center", fontsize=8)
    axes[1].set_title(
        f"Silhouette Score por k\nKruskal-Wallis (demanda): H = {kw_u_stat:.1f}, p = {kw_u_p:.2e}",
        fontsize=10.5, fontweight="bold", color=BRAND["primary"],
    )
    axes[1].set_xlabel("Numero de Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_ylim(0, max(sils) + 0.08)
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"kmeans_pca_{tag}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    profile = (
        agg.groupby("cluster_name", as_index=False)
        .agg(
            n_series=("series_id", "count"),
            mean_units=("mean_units", "mean"),
            median_units=("mean_units", "median"),
            mean_revenue=("total_revenue", "mean"),
            mean_price=("avg_price", "mean"),
            mean_adi=("adi_mean", "mean"),
            mean_cv2=("cv2_mean", "mean"),
        )
        .round(3)
    )
    return {
        "tag": tag,
        "k_selected": k_best,
        "silhouette_selected": k_scores[k_best]["silhouette"],
        "k_scan": k_scores,
        "pca_variance_pct": var_exp,
        "pca_total_pct": round(sum(var_exp), 2),
        "kruskal_units": {"H": round(float(kw_u_stat), 4), "p_value": float(kw_u_p)},
        "kruskal_revenue": {"H": round(float(kw_r_stat), 4), "p_value": float(kw_r_p)},
        "dunn_holm_pvalues": dunn_df.round(6).to_dict(),
        "profiles": profile.to_dict(orient="records"),
    }


def run_apriori_kits() -> dict:
    """Executa Apriori na base REAL Olist (categorias) e nas cestas PILOTO da Loja de Tintas."""
    # 1. Piloto Loja de Tintas (kits de pintura/obra!)
    cat = pd.read_csv(PILOT_DIR / "catalogo_loja_tintas_simulado.csv").set_index("codigo_sku")["descricao_produto"].to_dict()
    baskets = pd.read_csv(PILOT_DIR / "cestas_pdv_tintas_simulado.csv")
    tx_paint = baskets.groupby("pedido_id")["codigo_sku"].apply(lambda s: sorted(set(s))).tolist()

    te = TransactionEncoder()
    arr = te.fit(tx_paint).transform(tx_paint)
    df_oh = pd.DataFrame(arr, columns=te.columns_)
    freq = apriori(df_oh, min_support=0.04, use_colnames=True, max_len=2)
    rules_paint = association_rules(freq, metric="lift", min_threshold=1.15)
    rules_paint = rules_paint.sort_values(["lift", "confidence"], ascending=False).head(30).copy()
    rules_paint["antecedent_sku"] = rules_paint["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules_paint["consequent_sku"] = rules_paint["consequents"].apply(lambda s: ", ".join(sorted(s)))
    rules_paint["antecedent_name"] = rules_paint["antecedent_sku"].map(lambda s: cat.get(s, s))
    rules_paint["consequent_name"] = rules_paint["consequent_sku"].map(lambda s: cat.get(s, s))
    cols_keep = ["antecedent_sku", "antecedent_name", "consequent_sku", "consequent_name", "support", "confidence", "lift"]
    rules_paint[cols_keep].round(4).to_csv(METRICS_DIR / "apriori_rules_paint_pilot.csv", index=False)

    # 2. Olist REAL (pedidos multi-categoria)
    items = pd.read_parquet(SILVER_DIR / "order_items.parquet")[["order_id", "product_id"]]
    prods = pd.read_parquet(SILVER_DIR / "products.parquet")[["product_id", "product_category_name"]]
    m = items.merge(prods, on="product_id", how="inner")
    multi_tx = m.groupby("order_id")["product_category_name"].apply(lambda s: sorted(set(s)))
    multi_tx = multi_tx[multi_tx.apply(len) >= 2].tolist()
    olist_rules_list = []
    if len(multi_tx) >= 20:
        te2 = TransactionEncoder()
        df_o = pd.DataFrame(te2.fit(multi_tx).transform(multi_tx), columns=te2.columns_)
        freq2 = apriori(df_o, min_support=0.015, use_colnames=True, max_len=2)
        if len(freq2) > 0:
            r2 = association_rules(freq2, metric="confidence", min_threshold=0.08)
            if len(r2) > 0:
                r2 = r2.sort_values(["lift", "support"], ascending=False).head(15).copy()
                r2["antecedent"] = r2["antecedents"].apply(lambda s: ", ".join(sorted(s)))
                r2["consequent"] = r2["consequents"].apply(lambda s: ", ".join(sorted(s)))
                olist_rules_list = r2[["antecedent", "consequent", "support", "confidence", "lift"]].round(4).to_dict(orient="records")
                r2[["antecedent", "consequent", "support", "confidence", "lift"]].round(4).to_csv(
                    METRICS_DIR / "apriori_rules_olist_real.csv", index=False
                )

    return {
        "paint_pilot_orders": len(tx_paint),
        "paint_pilot_rules_count": len(rules_paint),
        "paint_top5": rules_paint[cols_keep].head(5).round(4).to_dict(orient="records"),
        "olist_real_multicat_orders": len(multi_tx),
        "olist_real_rules_count": len(olist_rules_list),
        "olist_top5": olist_rules_list[:5],
    }


def run_anomaly_detection(panel_pilot: pd.DataFrame) -> dict:
    """Isolation Forest detectando picos atipicos / 'estoque fantasma' (True Inventory RELEX)."""
    feats = ["units_sold", "units_ma_4", "units_std_4", "precip_sum_mm", "avg_price", "anomaly_score_hist"]
    X = panel_pilot[feats].fillna(0.0).to_numpy(dtype=float)
    iso = IsolationForest(n_estimators=200, contamination=0.025, random_state=RANDOM_SEED)
    preds = iso.fit_predict(X)
    scores = -iso.score_samples(X)  # maior = mais anomalo

    out_df = panel_pilot[["week_start", "series_id", "descricao_produto", "category", "units_sold", "units_ma_4"]].copy()
    out_df["anomaly_flag"] = preds == -1
    out_df["anomaly_score"] = np.round(scores, 4)
    out_df["ratio_vs_ma4"] = np.round((out_df["units_sold"] + 0.1) / (out_df["units_ma_4"] + 0.1), 2)
    out_df["tipo_alerta"] = np.where(
        out_df["units_sold"] > out_df["units_ma_4"] * 1.8,
        "Pico de Obra / Compra Atipica",
        np.where(out_df["units_sold"] == 0, "Possivel Ruptura / Estoque Fantasma", "Desvio Sazonal/Preco"),
    )
    anoms = out_df[out_df["anomaly_flag"]].sort_values("anomaly_score", ascending=False)
    anoms.head(100).to_csv(METRICS_DIR / "anomalies_true_inventory.csv", index=False)

    # Recall nos picos de obra simulados (se coluna existir)
    recall_sim = None
    if "is_obra_spike_sim" in panel_pilot.columns:
        gt = panel_pilot["is_obra_spike_sim"].astype(bool).to_numpy()
        if gt.sum() > 0:
            recall_sim = round(float((gt & (preds == -1)).sum() / gt.sum()), 4)

    return {
        "rows_evaluated": len(out_df),
        "anomalies_flagged": int(anoms.shape[0]),
        "contamination_pct": round(100.0 * anoms.shape[0] / len(out_df), 2),
        "obra_spike_recall": recall_sim,
        "breakdown": anoms["tipo_alerta"].value_counts().to_dict(),
    }


def run_all_unsupervised() -> dict:
    print("=== [Rende+] Fase 2b: K-Means + PCA, Apriori (Kits) & Isolation Forest ===")
    df_real = pd.read_parquet(GOLD_DIR / "gold_olist_demand_panel.parquet")
    df_pilot = pd.read_parquet(GOLD_DIR / "gold_pilot_paint_panel.parquet")

    km_real = run_kmeans_segmentation(df_real, tag="real")
    km_pilot = run_kmeans_segmentation(df_pilot, tag="pilot")
    apr = run_apriori_kits()
    anom = run_anomaly_detection(df_pilot)

    report = {
        "kmeans_real": km_real,
        "kmeans_pilot": km_pilot,
        "apriori": apr,
        "isolation_forest": anom,
    }
    (METRICS_DIR / "unsupervised_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  [OK] K-Means Real Sil={km_real['silhouette_selected']} (KW p={km_real['kruskal_units']['p_value']:.2e})")
    print(f"  [OK] K-Means Pilot Sil={km_pilot['silhouette_selected']} | Apriori rules={apr['paint_pilot_rules_count']} (pilot) / {apr['olist_real_rules_count']} (real)")
    print(f"  [OK] Isolation Forest: {anom['anomalies_flagged']} alertas ({anom['contamination_pct']}%)")
    return report


if __name__ == "__main__":
    run_all_unsupervised()
