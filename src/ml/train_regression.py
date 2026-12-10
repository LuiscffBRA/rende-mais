"""Treinamento de Regressao com Validacao Cruzada Temporal (Zero Data Leakage), Ablacao e MLflow.

Avalia TODOS os algoritmos citados pelo professor + ensembles modernos:
  Dummy, Regressao Linear, Ridge, Lasso, KNN, SVR (SVM), MLP, Random Forest, XGBoost, LightGBM
em dois conjuntos de features (Estudo de Ablacao):
  - Set A: Features Publicas (Caso Leroy Merlin / RELEX)
  - Set B (Full): Set A + 12 Dimensoes de Features "Secretas" Rende+
"""
from __future__ import annotations

import json
import time
import warnings
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.svm import SVR

from src.config import (
    FEATURES_FULL,
    FEATURES_PUBLIC_LEROY,
    GOLD_DIR,
    METRICS_DIR,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    RANDOM_SEED,
    TARGET_COL,
)

from src.ml.transforms import clip_expm1, signed_log1p

warnings.filterwarnings("ignore", category=UserWarning)


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) * 100.0 if denom > 0 else 0.0


def forecast_bias_pct(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    return float(np.sum(y_pred - y_true) / denom) * 100.0 if denom > 0 else 0.0


def build_regressors(fast_svr_cap: bool = False) -> dict[str, Pipeline]:
    """Constroi pipelines 100% encapsulados (zero leakage dentro de cada fold)."""

    def _wrap(est, scale: bool = True, log_target: bool = True):
        steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("slog", FunctionTransformer(signed_log1p, validate=False)))
            steps.append(("scaler", RobustScaler()))
        steps.append(("reg", est))
        pipe = Pipeline(steps)
        if log_target:
            return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=clip_expm1)
        return pipe

    return {
        "Dummy (Mediana)": _wrap(DummyRegressor(strategy="median"), scale=False, log_target=False),
        "Regressao Linear": _wrap(LinearRegression(), scale=True, log_target=True),
        "Ridge (L2)": _wrap(Ridge(alpha=5.0), scale=True, log_target=True),
        "Lasso (L1)": _wrap(Lasso(alpha=0.005, max_iter=4000, random_state=RANDOM_SEED), scale=True, log_target=True),
        "KNN Regressor": _wrap(KNeighborsRegressor(n_neighbors=11, weights="distance", n_jobs=-1), scale=True, log_target=True),
        "SVR (SVM-RBF)": _wrap(SVR(C=2.0, epsilon=0.1, kernel="rbf", cache_size=500, max_iter=3500 if fast_svr_cap else 6000), scale=True, log_target=True),
        "MLP (Rede Neural)": _wrap(
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=0.01,
                learning_rate_init=0.002,
                max_iter=200,
                early_stopping=True,
                validation_fraction=0.12,
                n_iter_no_change=12,
                random_state=RANDOM_SEED,
            ),
            scale=True,
            log_target=True,
        ),
        "Random Forest": _wrap(
            RandomForestRegressor(
                n_estimators=160,
                max_depth=14,
                min_samples_leaf=4,
                max_features=0.75,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            scale=False,
            log_target=True,
        ),
        "XGBoost": _wrap(
            xgb.XGBRegressor(
                n_estimators=260,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.82,
                colsample_bytree=0.82,
                reg_alpha=0.5,
                reg_lambda=2.0,
                n_jobs=-1,
                random_state=RANDOM_SEED,
                verbosity=0,
            ),
            scale=False,
            log_target=True,
        ),
        "LightGBM": _wrap(
            lgb.LGBMRegressor(
                n_estimators=320,
                learning_rate=0.032,
                num_leaves=24,
                min_child_samples=35,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=1.2,
                reg_lambda=5.0,
                n_jobs=-1,
                random_state=RANDOM_SEED,
                verbose=-1,
            ),
            scale=False,
            log_target=True,
        ),
    }


def make_expanding_week_folds(
    df: pd.DataFrame, n_splits: int = 10, holdout_weeks: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[np.ndarray, np.ndarray, str]]]:
    """Separa hold-out temporal final e gera `n_splits` folds expandidos por semana (zero leakage)."""
    weeks = np.sort(df["week_start"].unique())
    ho_cut = weeks[-holdout_weeks]
    dev_df = df[df["week_start"] < ho_cut].sort_values(["week_start", "series_id"]).reset_index(drop=True)
    ho_df = df[df["week_start"] >= ho_cut].sort_values(["week_start", "series_id"]).reset_index(drop=True)

    dev_weeks = np.sort(dev_df["week_start"].unique())
    n_w = len(dev_weeks)
    # Primeiros ~38% das semanas como treino minimo; restante fatiado em n_splits blocos futuros
    min_train_w = max(12, int(n_w * 0.38))
    rem_w = n_w - min_train_w
    val_blocks = np.array_split(dev_weeks[min_train_w:], n_splits)

    folds = []
    for i, vb in enumerate(val_blocks):
        if len(vb) == 0:
            continue
        w_start_val = vb[0]
        w_end_val = vb[-1]
        tr_idx = np.where(dev_df["week_start"].to_numpy() < w_start_val)[0]
        va_idx = np.where(
            (dev_df["week_start"].to_numpy() >= w_start_val)
            & (dev_df["week_start"].to_numpy() <= w_end_val)
        )[0]
        lbl = f"F{i + 1:02d} ({str(pd.Timestamp(w_start_val).date())})"
        folds.append((tr_idx, va_idx, lbl))
    return dev_df, ho_df, folds


def evaluate_dataset(
    panel: pd.DataFrame,
    dataset_tag: str,
    holdout_weeks: int = 10,
    n_splits: int = 10,
) -> dict[str, Any]:
    """Executa CV temporal + Ablacao (Set A Leroy vs Set B Full) + GroupKFold + Quantis + MLflow."""
    print(f"\n--- Avaliando dataset: {dataset_tag.upper()} ({len(panel):,} linhas) ---")
    panel = panel.copy()
    panel["week_start"] = pd.to_datetime(panel["week_start"])
    dev_df, ho_df, folds = make_expanding_week_folds(panel, n_splits=n_splits, holdout_weeks=holdout_weeks)
    y_dev = dev_df[TARGET_COL].to_numpy(dtype=float)
    y_ho = ho_df[TARGET_COL].to_numpy(dtype=float)
    dev_weeks = dev_df["week_start"].to_numpy()

    feature_sets = {
        "Set_A_Leroy_Public": FEATURES_PUBLIC_LEROY,
        "Set_B_Full_RendeMais": FEATURES_FULL,
    }

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(f"RendeMais-{dataset_tag}")

    fold_records = []
    week_records = []
    summary_records = []
    fast_svr = len(dev_df) > 10000

    for fs_name, cols in feature_sets.items():
        X_dev = dev_df[cols].astype(float).copy()
        X_ho = ho_df[cols].astype(float).copy()
        models = build_regressors(fast_svr_cap=fast_svr)

        for m_name, model_proto in models.items():
            # No Set A, roda todos os modelos para ablacão justa!
            t0 = time.perf_counter()
            oof_pred = np.full(len(dev_df), np.nan, dtype=float)
            f_rmse, f_mae, f_wmape, f_r2, f_bias = [], [], [], [], []

            for f_idx, (tr_idx, va_idx, f_lbl) in enumerate(folds, start=1):
                from sklearn.base import clone

                est = clone(model_proto)
                # Para SVR em bases muito grandes (>8000 linhas), amostra estratificada deterministica no treino do fold
                if m_name.startswith("SVR") and len(tr_idx) > 6000:
                    rng = np.random.default_rng(RANDOM_SEED + f_idx)
                    sub = rng.choice(tr_idx, size=6000, replace=False)
                    est.fit(X_dev.iloc[sub], y_dev[sub])
                else:
                    est.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])

                preds = np.clip(est.predict(X_dev.iloc[va_idx]), 0.0, None)
                oof_pred[va_idx] = preds
                yt = y_dev[va_idx]
                r_rmse = float(root_mean_squared_error(yt, preds))
                r_mae = float(mean_absolute_error(yt, preds))
                r_wm = wmape(yt, preds)
                r_r2 = float(r2_score(yt, preds))
                r_b = forecast_bias_pct(yt, preds)
                f_rmse.append(r_rmse)
                f_mae.append(r_mae)
                f_wmape.append(r_wm)
                f_r2.append(r_r2)
                f_bias.append(r_b)

                fold_records.append(
                    {
                        "dataset": dataset_tag,
                        "feature_set": fs_name,
                        "model": m_name,
                        "fold": f_idx,
                        "fold_label": f_lbl,
                        "n_train": int(len(tr_idx)),
                        "n_val": int(len(va_idx)),
                        "rmse": r_rmse,
                        "mae": r_mae,
                        "wmape": r_wm,
                        "r2": r_r2,
                        "bias_pct": r_b,
                    }
                )

                # Erros pareados por semana (alta potencia para Wilcoxon da ablacao!)
                va_w = dev_weeks[va_idx]
                for uw in np.unique(va_w):
                    mask = va_w == uw
                    week_records.append(
                        {
                            "dataset": dataset_tag,
                            "feature_set": fs_name,
                            "model": m_name,
                            "week_start": str(pd.Timestamp(uw).date()),
                            "rmse": float(root_mean_squared_error(yt[mask], preds[mask])),
                            "mae": float(mean_absolute_error(yt[mask], preds[mask])),
                            "wmape": wmape(yt[mask], preds[mask]),
                        }
                    )

            # Treina em todo dev_df e avalia no hold-out temporal final (intocado!)
            from sklearn.base import clone

            final_est = clone(model_proto)
            if m_name.startswith("SVR") and len(X_dev) > 7000:
                rng = np.random.default_rng(RANDOM_SEED)
                sub = rng.choice(len(X_dev), size=7000, replace=False)
                final_est.fit(X_dev.iloc[sub], y_dev[sub])
            else:
                final_est.fit(X_dev, y_dev)
            ho_pred = np.clip(final_est.predict(X_ho), 0.0, None)
            elapsed = time.perf_counter() - t0

            rec = {
                "dataset": dataset_tag,
                "feature_set": fs_name,
                "n_features": len(cols),
                "model": m_name,
                "cv_rmse_mean": round(float(np.mean(f_rmse)), 4),
                "cv_rmse_std": round(float(np.std(f_rmse, ddof=1)), 4),
                "cv_mae_mean": round(float(np.mean(f_mae)), 4),
                "cv_mae_std": round(float(np.std(f_mae, ddof=1)), 4),
                "cv_wmape_mean": round(float(np.mean(f_wmape)), 3),
                "cv_wmape_std": round(float(np.std(f_wmape, ddof=1)), 3),
                "cv_r2_mean": round(float(np.mean(f_r2)), 4),
                "cv_r2_std": round(float(np.std(f_r2, ddof=1)), 4),
                "cv_bias_pct": round(float(np.mean(f_bias)), 3),
                "holdout_rmse": round(float(root_mean_squared_error(y_ho, ho_pred)), 4),
                "holdout_mae": round(float(mean_absolute_error(y_ho, ho_pred)), 4),
                "holdout_wmape": round(wmape(y_ho, ho_pred), 3),
                "holdout_r2": round(float(r2_score(y_ho, ho_pred)), 4),
                "holdout_bias_pct": round(forecast_bias_pct(y_ho, ho_pred), 3),
                "elapsed_s": round(elapsed, 2),
            }
            summary_records.append(rec)

            # Log no MLflow
            with mlflow.start_run(run_name=f"{fs_name}__{m_name}"):
                mlflow.log_params(
                    {
                        "dataset": dataset_tag,
                        "feature_set": fs_name,
                        "n_features": len(cols),
                        "model": m_name,
                        "cv_strategy": f"ExpandingWeekCV_{len(folds)}folds",
                        "holdout_weeks": holdout_weeks,
                        "log_target": not m_name.startswith("Dummy"),
                    }
                )
                mlflow.log_metrics(
                    {
                        "cv_rmse_mean": rec["cv_rmse_mean"],
                        "cv_mae_mean": rec["cv_mae_mean"],
                        "cv_wmape_mean": rec["cv_wmape_mean"],
                        "cv_r2_mean": rec["cv_r2_mean"],
                        "holdout_rmse": rec["holdout_rmse"],
                        "holdout_wmape": rec["holdout_wmape"],
                        "holdout_r2": rec["holdout_r2"],
                        "elapsed_s": rec["elapsed_s"],
                    }
                )

            print(
                f"  [{fs_name[:5]}] {m_name:<19} | CV RMSE={rec['cv_rmse_mean']:.3f}±{rec['cv_rmse_std']:.3f} "
                f"| WMAPE={rec['cv_wmape_mean']:.2f}% | R²={rec['cv_r2_mean']:.4f} "
                f"| HO RMSE={rec['holdout_rmse']:.3f} ({elapsed:.1f}s)"
            )

    df_folds = pd.DataFrame(fold_records)
    df_weeks = pd.DataFrame(week_records)
    df_sum = pd.DataFrame(summary_records)

    df_folds.to_csv(METRICS_DIR / f"cv_folds_{dataset_tag}.csv", index=False)
    df_weeks.to_csv(METRICS_DIR / f"cv_weeks_{dataset_tag}.csv", index=False)
    df_sum.to_csv(METRICS_DIR / f"model_summary_{dataset_tag}.csv", index=False)

    # Seleciona campeao no Set B (menor cv_rmse_mean)
    sub_b = df_sum[df_sum["feature_set"] == "Set_B_Full_RendeMais"].sort_values("cv_rmse_mean")
    champ_name = str(sub_b.iloc[0]["model"])
    sub_a = df_sum[df_sum["feature_set"] == "Set_A_Leroy_Public"].sort_values("cv_rmse_mean")
    best_a_name = str(sub_a.iloc[0]["model"])

    # Re-treina campeao Full (Set B) e Baseline (Set A) em dev_df para hold-out + modelos de producao
    X_dev_b = dev_df[FEATURES_FULL].astype(float)
    X_ho_b = ho_df[FEATURES_FULL].astype(float)
    X_dev_a = dev_df[FEATURES_PUBLIC_LEROY].astype(float)
    X_ho_a = ho_df[FEATURES_PUBLIC_LEROY].astype(float)

    champ_model = build_regressors(fast_svr_cap=fast_svr)[champ_name]
    champ_model.fit(X_dev_b, y_dev)
    ho_pred_b = np.clip(champ_model.predict(X_ho_b), 0.0, None)

    base_model = build_regressors(fast_svr_cap=fast_svr)[champ_name]
    base_model.fit(X_dev_a, y_dev)
    ho_pred_a = np.clip(base_model.predict(X_ho_a), 0.0, None)

    # Tambem treina LightGBM sempre para SHAP + Quantis P10/P50/P90 (Pinball Loss!)
    lgb_tree = lgb.LGBMRegressor(
        n_estimators=280, learning_rate=0.045, num_leaves=31, min_child_samples=20,
        subsample=0.82, colsample_bytree=0.82, reg_alpha=0.5, reg_lambda=2.0,
        n_jobs=-1, random_state=RANDOM_SEED, verbose=-1,
    )
    imp_b = SimpleImputer(strategy="median")
    X_dev_b_imp = pd.DataFrame(imp_b.fit_transform(X_dev_b), columns=FEATURES_FULL)
    X_ho_b_imp = pd.DataFrame(imp_b.transform(X_ho_b), columns=FEATURES_FULL)
    lgb_tree.fit(X_dev_b_imp, np.log1p(y_dev))

    q_models = {}
    q_preds = {}
    for q in (0.10, 0.50, 0.90):
        qm = lgb.LGBMRegressor(
            objective="quantile", alpha=q, n_estimators=240, learning_rate=0.045,
            num_leaves=31, min_child_samples=20, n_jobs=-1, random_state=RANDOM_SEED, verbose=-1,
        )
        qm.fit(X_dev_b_imp, np.log1p(y_dev))
        q_models[f"p{int(q * 100)}"] = qm
        q_preds[f"p{int(q * 100)}"] = clip_expm1(qm.predict(X_ho_b_imp))

    # Garante monotonicidade P10 <= P50 <= P90
    p10 = np.minimum(q_preds["p10"], q_preds["p50"])
    p90 = np.maximum(q_preds["p90"], np.maximum(q_preds["p50"], ho_pred_b))
    coverage_80 = float(np.mean((y_ho >= p10) & (y_ho <= p90))) * 100.0
    pinball_90 = float(mean_pinball_loss(y_ho, p90, alpha=0.90))

    # Robustez secundaria: 5-Fold GroupKFold por series_id (generalizacao para SKUs/rotas nao vistos!)
    gkf = GroupKFold(n_splits=5)
    g_rmses, g_r2s = [], []
    groups = panel["series_id"].to_numpy()
    X_all_b = panel[FEATURES_FULL].astype(float)
    y_all = panel[TARGET_COL].to_numpy(dtype=float)
    for tr_i, va_i in gkf.split(X_all_b, y_all, groups=groups):
        ge = build_regressors(fast_svr_cap=fast_svr)[champ_name]
        ge.fit(X_all_b.iloc[tr_i], y_all[tr_i])
        gp = np.clip(ge.predict(X_all_b.iloc[va_i]), 0.0, None)
        g_rmses.append(float(root_mean_squared_error(y_all[va_i], gp)))
        g_r2s.append(float(r2_score(y_all[va_i], gp)))

    # Salva artefatos de producao
    joblib.dump(
        {
            "model": champ_model,
            "model_name": champ_name,
            "features": FEATURES_FULL,
            "dataset": dataset_tag,
            "residual_std": float(np.std(y_ho - ho_pred_b, ddof=1)),
        },
        MODELS_DIR / f"champion_{dataset_tag}.joblib",
    )
    joblib.dump(
        {"model": base_model, "model_name": champ_name, "features": FEATURES_PUBLIC_LEROY},
        MODELS_DIR / f"baseline_leroy_{dataset_tag}.joblib",
    )
    joblib.dump(
        {"imputer": imp_b, "lgb_tree": lgb_tree, "quantiles": q_models, "features": FEATURES_FULL},
        MODELS_DIR / f"lgb_shap_quantiles_{dataset_tag}.joblib",
    )

    ho_export = ho_df[
        [
            c
            for c in [
                "week_start",
                "series_id",
                "descricao_produto",
                "category",
                "uf_region",
                "is_construction",
                "avg_price",
                "custo_compra_unit",
                "moq_units",
                "box_multiple",
                "lead_time_mean",
                "lead_time_std",
                "selic_annual_pct",
                "shelf_life_weeks",
                "units_ma_4",
                "units_lag_1",
                "precip_sum_mm",
                TARGET_COL,
            ]
            if c in ho_df.columns
        ]
    ].copy()
    ho_export["pred_baseline_leroy"] = np.round(ho_pred_a, 4)
    ho_export["pred_champion_rende"] = np.round(ho_pred_b, 4)
    ho_export["pred_p10"] = np.round(p10, 4)
    ho_export["pred_p50"] = np.round(q_preds["p50"], 4)
    ho_export["pred_p90"] = np.round(p90, 4)
    ho_export["residual"] = ho_export[TARGET_COL] - ho_export["pred_champion_rende"]
    ho_export.to_parquet(METRICS_DIR / f"holdout_preds_{dataset_tag}.parquet", index=False)

    # Salva tambem modelo de producao treinado em 100% dos dados para o app Streamlit
    prod_model = build_regressors(fast_svr_cap=fast_svr)[champ_name]
    prod_model.fit(X_all_b, y_all)
    joblib.dump(
        {"model": prod_model, "model_name": champ_name, "features": FEATURES_FULL, "dataset": dataset_tag},
        MODELS_DIR / f"production_{dataset_tag}.joblib",
    )

    # Log do campeao no MLflow
    with mlflow.start_run(run_name=f"CHAMPION__{dataset_tag}__{champ_name}"):
        mlflow.set_tag("stage", "champion")
        mlflow.log_params({"champion_model": champ_name, "best_baseline_leroy": best_a_name})
        mlflow.log_metrics(
            {
                "groupkfold5_rmse_mean": float(np.mean(g_rmses)),
                "groupkfold5_r2_mean": float(np.mean(g_r2s)),
                "interval_p10_p90_coverage_pct": coverage_80,
                "pinball_loss_p90": pinball_90,
            }
        )
        mlflow.log_artifact(str(METRICS_DIR / f"model_summary_{dataset_tag}.csv"))

    return {
        "dataset": dataset_tag,
        "rows_total": len(panel),
        "rows_dev": len(dev_df),
        "rows_holdout": len(ho_df),
        "n_folds_temporal": len(folds),
        "holdout_weeks": holdout_weeks,
        "champion_set_b": champ_name,
        "champion_set_b_metrics": sub_b.iloc[0].to_dict(),
        "best_set_a_leroy": best_a_name,
        "best_set_a_metrics": sub_a.iloc[0].to_dict(),
        "same_model_set_a_metrics": df_sum[
            (df_sum["feature_set"] == "Set_A_Leroy_Public") & (df_sum["model"] == champ_name)
        ].iloc[0].to_dict(),
        "groupkfold5_unseen_series": {
            "rmse_mean": round(float(np.mean(g_rmses)), 4),
            "rmse_std": round(float(np.std(g_rmses, ddof=1)), 4),
            "r2_mean": round(float(np.mean(g_r2s)), 4),
            "r2_std": round(float(np.std(g_r2s, ddof=1)), 4),
        },
        "quantile_p10_p90": {
            "empirical_coverage_pct": round(coverage_80, 2),
            "nominal_target_pct": 80.0,
            "pinball_loss_p90": round(pinball_90, 4),
        },
    }


def run_all_regression() -> dict:
    print("=== [Rende+] Fase 3: Treinamento de Regressao + Ablacao + MLflow ===")
    df_real = pd.read_parquet(GOLD_DIR / "gold_olist_demand_panel.parquet")
    df_pilot = pd.read_parquet(GOLD_DIR / "gold_pilot_paint_panel.parquet")

    res_real = evaluate_dataset(df_real, "real", holdout_weeks=10, n_splits=10)
    res_pilot = evaluate_dataset(df_pilot, "pilot", holdout_weeks=12, n_splits=10)

    out = {"real": res_real, "pilot": res_pilot, "mlflow_uri": MLFLOW_TRACKING_URI}
    (METRICS_DIR / "regression_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n  [OK] Campeao REAL:  {res_real['champion_set_b']} (CV RMSE={res_real['champion_set_b_metrics']['cv_rmse_mean']})")
    print(f"  [OK] Campeao PILOT: {res_pilot['champion_set_b']} (CV RMSE={res_pilot['champion_set_b_metrics']['cv_rmse_mean']})")
    return out


if __name__ == "__main__":
    run_all_regression()
