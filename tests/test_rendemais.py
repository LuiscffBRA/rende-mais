"""Suite de testes automatizados (pytest) do projeto Rende+."""
from __future__ import annotations

import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import pytest

from src.config import (
    ARTIFACTS_DIR,
    DUCKDB_PATH,
    FEATURES_FULL,
    FEATURES_PUBLIC_LEROY,
    GOLD_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PILOT_DIR,
    POWERBI_DIR,
    SCHEMASPY_DIR,
    SQLITE_PATH,
    TARGET_COL,
    WEBML_DIR,
)
from src.optimization.trigger_level import TriggerInput, compute_trigger_decision
from src.specialized.search_elastic import fuzzy_search_catalog
from src.specialized.vector_npi import PaintVectorNPI


def test_medallion_gold_files_exist():
    assert (GOLD_DIR / "gold_olist_demand_panel.parquet").exists()
    assert (GOLD_DIR / "gold_pilot_paint_panel.parquet").exists()
    assert DUCKDB_PATH.exists()
    assert SQLITE_PATH.exists()


def test_dbt_mart_exists_and_clean():
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    cnt = con.execute("SELECT COUNT(*) FROM main_dbt_gold.mart_category_week_demand").fetchone()[0]
    nulls = con.execute(
        "SELECT COUNT(*) FROM main_dbt_gold.mart_category_week_demand WHERE cat_week_pk IS NULL OR units_sold IS NULL"
    ).fetchone()[0]
    con.close()
    assert cnt > 1000
    assert nulls == 0


def test_zero_temporal_leakage_in_lags():
    """Garante que units_lag_1(t) == units_sold(t-1) estritamente dentro de cada serie."""
    df = pd.read_parquet(GOLD_DIR / "gold_olist_demand_panel.parquet")
    sample_series = df["series_id"].unique()[:20]
    for sid in sample_series:
        sub = df[df["series_id"] == sid].sort_values("week_start").reset_index(drop=True)
        if len(sub) < 5:
            continue
        expected_lag1 = sub["units_sold"].shift(1).iloc[1:].to_numpy()
        actual_lag1 = sub["units_lag_1"].iloc[1:].to_numpy()
        np.testing.assert_allclose(actual_lag1, expected_lag1, rtol=1e-6, atol=1e-6)


def test_feature_sets_no_target_leakage():
    forbidden = {TARGET_COL, "target_revenue", "units_sold", "revenue_brl", "avg_price_obs", "lead_time_obs"}
    assert set(FEATURES_PUBLIC_LEROY).isdisjoint(forbidden)
    assert set(FEATURES_FULL).isdisjoint(forbidden)
    assert set(FEATURES_PUBLIC_LEROY).issubset(set(FEATURES_FULL))


def test_trigger_level_moq_and_non_negative_invariants():
    """Valida em 200 cenarios aleatorios que qtd >= 0 e respeita MOQ e multiplo de caixa."""
    rng = np.random.default_rng(123)
    for _ in range(200):
        moq = int(rng.choice([4, 6, 8, 12, 24]))
        mult = int(rng.choice([1, 2, 4, 6]))
        dec = compute_trigger_decision(
            TriggerInput(
                sku="TEST-SKU",
                forecast_weekly=float(rng.uniform(0.3, 60.0)),
                forecast_std_weekly=float(rng.uniform(0.2, 20.0)),
                current_stock=float(rng.uniform(0.0, 120.0)),
                in_transit_stock=float(rng.choice([0, moq])),
                lead_time_days=float(rng.uniform(2.0, 21.0)),
                lead_time_std_days=float(rng.uniform(0.0, 6.0)),
                moq_units=moq,
                box_multiple=mult,
                unit_cost_brl=float(rng.uniform(10.0, 400.0)),
                unit_price_brl=float(rng.uniform(20.0, 650.0)),
                selic_annual_pct=float(rng.uniform(7.0, 17.0)),
                days_to_expire=float(rng.uniform(30.0, 900.0)),
            )
        )
        q = dec.recommended_order_qty
        assert q >= 0
        if q > 0:
            assert q >= moq
            assert (q - moq) % mult == 0
        assert 0.75 <= dec.service_level_alpha <= 0.99
        assert dec.trigger_level >= dec.mu_lead_time


def test_trigger_level_defers_when_high_stock():
    dec = compute_trigger_decision(
        TriggerInput(sku="HIGH", forecast_weekly=5.0, forecast_std_weekly=1.0, current_stock=100.0, moq_units=6, box_multiple=2)
    )
    assert dec.action == "ADIAR"
    assert dec.recommended_order_qty == 0


def test_trigger_level_buys_when_zero_stock():
    dec = compute_trigger_decision(
        TriggerInput(sku="ZERO", forecast_weekly=20.0, forecast_std_weekly=4.0, current_stock=0.0, moq_units=6, box_multiple=2)
    )
    assert dec.action in {"COMPRAR", "ALERTA_VALIDADE"}
    assert dec.recommended_order_qty >= 6


def test_pilot_template_csv_schema():
    tpl = pd.read_csv(PILOT_DIR / "TEMPLATE_EXPORTACAO_ERP_LOJA.csv")
    req = {"data_venda", "codigo_sku", "quantidade_vendida", "preco_venda_unit", "custo_compra_unit", "estoque_atual"}
    assert req.issubset(set(tpl.columns))
    assert len(tpl) >= 2


def test_regression_and_stats_artifacts():
    reg = json.loads((METRICS_DIR / "regression_summary.json").read_text(encoding="utf-8"))
    st_r = json.loads((METRICS_DIR / "statistical_tests_report.json").read_text(encoding="utf-8"))
    roi = json.loads((METRICS_DIR / "roi_backtest_report.json").read_text(encoding="utf-8"))
    for tag in ("real", "pilot"):
        assert reg[tag]["champion_set_b_metrics"]["cv_r2_mean"] > 0.5
        assert st_r[tag]["friedman_set_b"]["p_value"] < 0.05
        assert (MODELS_DIR / f"champion_{tag}.joblib").exists()
        assert (MODELS_DIR / f"production_{tag}.joblib").exists()
    assert roi["monte_carlo_2500"]["n_scenarios"] >= 2500
    assert roi["monte_carlo_2500"]["invariant_violations"] == 0


def test_specialized_vector_and_fuzzy_search():
    eng = PaintVectorNPI()
    out = eng.recommend_for_new_product("Suvinil Acrilica Fosco Branco 18L", top_k=3)
    assert len(out["neighbors"]) == 3
    assert out["estimated_weekly_demand"] > 0

    df_f, _ = fuzzy_search_catalog("brnco neve 18", limit=5)
    assert len(df_f) == 5


def test_webml_and_schemaspy_and_bi_exports():
    assert (WEBML_DIR / "rendemais_webml_weights.json").exists()
    assert (WEBML_DIR / "webml_calculator.html").exists()
    assert (SCHEMASPY_DIR / "er_diagram.png").exists()
    assert (POWERBI_DIR / "lista_compras_semanal_tintas.csv").exists()
    assert (POWERBI_DIR / "lista_compras_semanal_tintas.xlsx").exists()


def test_joblib_models_unpickle_and_predict_cleanly():
    import joblib

    for tag, fname in [("real", "gold_olist_demand_panel.parquet"), ("pilot", "gold_pilot_paint_panel.parquet")]:
        df = pd.read_parquet(GOLD_DIR / fname).head(5)
        for prefix in ("champion", "production"):
            bundle = joblib.load(MODELS_DIR / f"{prefix}_{tag}.joblib")
            preds = bundle["model"].predict(df[bundle["features"]].astype(float))
            assert len(preds) == 5
            assert np.all(np.isfinite(preds))
            assert np.all(preds >= 0)
