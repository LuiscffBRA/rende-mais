"""Simulacao de Machine Learning Federado (FedAvg — arquitetura compativel com Flower / flwr).

Caso comercial real do Rende+:
3 lojas independentes de tintas (Natal Centro, Macaiba, Parnamirim) colaboram para
treinar um regressor global de demanda SEM NUNCA compartilhar notas fiscais, precos
ou dados privados de estoque entre si (LGPD + sigilo comercial!).
"""
from __future__ import annotations

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from src.config import BRAND, FIGURES_DIR, GOLD_DIR, METRICS_DIR, RANDOM_SEED, TARGET_COL


def _sgd_local_update(
    X: np.ndarray,
    y: np.ndarray,
    w_init: np.ndarray,
    b_init: float,
    lr: float = 0.03,
    l2: float = 0.015,
    epochs: int = 12,
) -> tuple[np.ndarray, float]:
    """Atualizacao local de pesos de regressao Ridge via gradiente descendente (dado fica na loja!)."""
    w = w_init.copy()
    b = float(b_init)
    n = max(len(X), 1)
    for _ in range(epochs):
        pred = X @ w + b
        err = pred - y
        grad_w = (X.T @ err) / n + l2 * w
        grad_b = float(np.mean(err))
        w -= lr * np.clip(grad_w, -10.0, 10.0)
        b -= lr * float(np.clip(grad_b, -10.0, 10.0))
    return w, b


def run_federated_simulation() -> dict:
    """Executa 18 rodadas FedAvg entre 3 lojas de tintas heterogeneas (non-IID)."""
    print("=== [Rende+] Fase 3e: Machine Learning Federado (FedAvg / Flower — 3 Lojas) ===")
    df = pd.read_parquet(GOLD_DIR / "gold_pilot_paint_panel.parquet").sort_values("week_start").reset_index(drop=True)
    feat_cols = [
        "units_lag_1", "units_lag_2", "units_lag_4", "units_ma_4", "units_ma_8",
        "avg_price", "temp_mean_c", "precip_sum_mm", "precip_lag_1w", "humidity_mean_pct",
        "drying_index", "payday_pulse", "incc_lag1_pct", "is_year_end", "adi_weeks",
        "cv2_demand", "cross_sell_momentum", "ewm_accel_ratio",
    ]

    # Particiona em 3 lojas com mix realista (non-IID por categoria/porte!)
    store_names = {
        0: "Loja 1 — Natal Centro (Foco Decoracao/Premium)",
        1: "Loja 2 — Macaiba (Piloto Familia · Obra Geral)",
        2: "Loja 3 — Parnamirim (Foco Fachada/Impermeab.)",
    }
    rng = np.random.default_rng(RANDOM_SEED)
    # Cada loja tem subconjunto de semanas/SKUs (como se cada uma tivesse menos historico isolada!)
    weeks = np.sort(df["week_start"].unique())
    ho_cut = weeks[-14]
    dev = df[df["week_start"] < ho_cut].copy()
    ho = df[df["week_start"] >= ho_cut].copy()

    cat_to_store = {
        "Tinta Acrilica 3,6L": 0, "Base Tintometrica": 0, "Spray e Reparo": 0,
        "Tinta Acrilica 18L": 1, "Massa e Selador": 1, "Acessorio": 1,
        "Impermeabilizante": 2, "Esmalte e Verniz": 2, "Solvente": 2, "Tinta Piso": 2,
    }
    # 75% afinidade ao nicho + 25% mix geral (realismo non-IID)
    assign = []
    for c in dev["category"]:
        pref = cat_to_store.get(c, 1)
        if rng.random() < 0.72:
            assign.append(pref)
        else:
            assign.append(int(rng.integers(0, 3)))
    dev["store_id"] = assign

    # Escalador federado (medias/variancias agregadas sem compartilhar linhas!)
    X_dev_all = np.sign(dev[feat_cols].fillna(0.0).to_numpy(dtype=float)) * np.log1p(np.abs(dev[feat_cols].fillna(0.0).to_numpy(dtype=float)))
    y_dev_all = np.log1p(dev[TARGET_COL].to_numpy(dtype=float))
    X_ho_all = np.sign(ho[feat_cols].fillna(0.0).to_numpy(dtype=float)) * np.log1p(np.abs(ho[feat_cols].fillna(0.0).to_numpy(dtype=float)))
    y_ho_raw = ho[TARGET_COL].to_numpy(dtype=float)

    scaler = StandardScaler().fit(X_dev_all)
    X_ho_s = scaler.transform(X_ho_all)

    # 1. Modelos isolados (cada loja treina sozinha com seus dados privados)
    local_rmses = {}
    client_data = {}
    for sid in (0, 1, 2):
        sub = dev[dev["store_id"] == sid]
        raw_s = sub[feat_cols].fillna(0.0).to_numpy(dtype=float)
        Xs = scaler.transform(np.sign(raw_s) * np.log1p(np.abs(raw_s)))
        ys = np.log1p(sub[TARGET_COL].to_numpy(dtype=float))
        client_data[sid] = (Xs, ys)
        wl, bl = _sgd_local_update(Xs, ys, np.zeros(Xs.shape[1]), float(ys.mean()), lr=0.04, epochs=120)
        pl = np.maximum(np.expm1(np.clip(X_ho_s @ wl + bl, -2, 10)), 0.0)
        local_rmses[store_names[sid]] = round(float(root_mean_squared_error(y_ho_raw, pl)), 4)

    # 2. Oraculo centralizado (se todas juntassem os dados crus — viola sigilo!)
    X_all_s = scaler.transform(X_dev_all)
    wc, bc = _sgd_local_update(X_all_s, y_dev_all, np.zeros(X_all_s.shape[1]), float(y_dev_all.mean()), lr=0.04, epochs=180)
    pc = np.maximum(np.expm1(np.clip(X_ho_s @ wc + bc, -2, 10)), 0.0)
    central_rmse = round(float(root_mean_squared_error(y_ho_raw, pc)), 4)

    # 3. FedAvg (18 rodadas: clientes enviam APENAS pesos w, b + n_samples!)
    rounds = 18
    w_glob = np.zeros(X_all_s.shape[1], dtype=float)
    b_glob = 1.5
    total_n = sum(len(client_data[s][0]) for s in (0, 1, 2))
    history = []
    for r in range(1, rounds + 1):
        w_acc = np.zeros_like(w_glob)
        b_acc = 0.0
        for sid in (0, 1, 2):
            Xs, ys = client_data[sid]
            wl, bl = _sgd_local_update(Xs, ys, w_glob, b_glob, lr=0.045, l2=0.015, epochs=12)
            weight = len(Xs) / total_n
            w_acc += weight * wl
            b_acc += weight * bl
        w_glob, b_glob = w_acc, b_acc
        pf = np.maximum(np.expm1(np.clip(X_ho_s @ w_glob + b_glob, -2, 10)), 0.0)
        rmse_r = float(root_mean_squared_error(y_ho_raw, pf))
        history.append({"round": r, "federated_rmse": round(rmse_r, 4), "bytes_shared_per_store": int((len(w_glob) + 1) * 8)})

    fed_final = history[-1]["federated_rmse"]
    mean_local = float(np.mean(list(local_rmses.values())))
    gain_vs_local_pct = round((mean_local - fed_final) / mean_local * 100.0, 2)

    df_hist = pd.DataFrame(history)
    df_hist.to_csv(METRICS_DIR / "federated_rounds.csv", index=False)

    # Grafico HD
    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=180)
    ax.plot(df_hist["round"], df_hist["federated_rmse"], marker="o", color=BRAND["accent"], lw=2.4, label=f"FedAvg Global — 3 Lojas (final RMSE={fed_final:.2f})")
    ax.axhline(mean_local, color="#64748B", ls="--", lw=1.8, label=f"Media Lojas Isoladas (RMSE={mean_local:.2f})")
    ax.axhline(central_rmse, color=BRAND["success"], ls=":", lw=2.0, label=f"Oraculo Centralizado (RMSE={central_rmse:.2f} — sem privacidade)")
    ax.set_title(
        f"ML Federado (FedAvg / Flower) — 3 Lojas de Tintas sem Compartilhar Notas Fiscais\n"
        f"Ganho vs. media isolada: {gain_vs_local_pct:+.1f}% | Trafego: apenas {(len(w_glob)+1)*8} bytes/loja/rodada",
        fontsize=10.3, fontweight="bold", color=BRAND["primary"],
    )
    ax.set_xlabel("Rodada Federada (FedAvg)")
    ax.set_ylabel("RMSE no Hold-Out Global (unidades/sem)")
    ax.set_xticks(range(1, rounds + 1))
    ax.legend(fontsize=8.3, frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "federated_learning_stores.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    report = {
        "protocol": "FedAvg (compativel com Flower / flwr NumPyClient)",
        "n_stores": 3,
        "rounds": rounds,
        "raw_rows_shared": 0,
        "bytes_per_store_per_round": int((len(w_glob) + 1) * 8),
        "local_only_rmse": local_rmses,
        "local_only_mean_rmse": round(mean_local, 4),
        "federated_final_rmse": fed_final,
        "centralized_oracle_rmse": central_rmse,
        "gain_vs_local_mean_pct": gain_vs_local_pct,
        "gap_to_centralized_rmse": round(abs(fed_final - central_rmse), 4),
        "history": history,
    }
    (METRICS_DIR / "federated_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [Federado] Isoladas={mean_local:.2f} -> FedAvg={fed_final:.2f} (Oraculo={central_rmse:.2f}, ganho={gain_vs_local_pct:+.1f}%, 0 linhas compartilhadas!)")
    return report


if __name__ == "__main__":
    run_federated_simulation()
