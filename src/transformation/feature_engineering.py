"""Feature Engineering Rende+ (Zero Data Leakage): Set A (Leroy/RELEX) vs Set B (+12 Features Secretas).

REGRA INVIOLAVEL:
Para prever a semana t (target_units / target_revenue), TODAS as variaveis de demanda,
preco, lead time, intermitencia, momentum e anomalia usam EXCLUSIVAMENTE historico <= t-1.
"""
from __future__ import annotations

import json
import holidays
import numpy as np
import pandas as pd

from src.config import (
    BRONZE_DIR,
    CONSTRUCTION_CATEGORIES,
    FEATURES_FULL,
    FEATURES_PUBLIC_LEROY,
    FEATURES_SECRET_RENDE,
    GOLD_DIR,
    METRICS_DIR,
    PILOT_DIR,
    SILVER_DIR,
    TARGET_COL,
    TARGET_REV_COL,
    UF_COORDS,
)
from src.ingestion.minio_client import MedallionStore


def _compute_past_trend_slope(values: np.ndarray, window: int = 4) -> np.ndarray:
    """Inclinacao OLS nas ultimas `window` semanas estritamente anteriores (t-window .. t-1)."""
    n = len(values)
    out = np.zeros(n, dtype=float)
    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    denom = float(np.sum((x - x_mean) ** 2))
    for i in range(window, n):
        y_win = values[i - window : i]
        out[i] = float(np.sum((x - x_mean) * (y_win - y_win.mean())) / denom)
    return out


def _compute_past_zero_streak(values: np.ndarray) -> np.ndarray:
    """Numero consecutivo de semanas com venda == 0 imediatamente ANTES de t."""
    n = len(values)
    out = np.zeros(n, dtype=float)
    streak = 0
    for i in range(n):
        out[i] = float(streak)
        streak = streak + 1 if values[i] <= 0 else 0
    return out


def _compute_past_adi_cv2(values: np.ndarray, window: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Syntetos-Boylan (ADI e CV^2) calculados em janela estritamente passada (<= t-1)."""
    n = len(values)
    adi = np.ones(n, dtype=float)
    cv2 = np.zeros(n, dtype=float)
    for i in range(1, n):
        hist = values[max(0, i - window) : i]
        nz = hist[hist > 0]
        if len(nz) == 0:
            adi[i] = float(len(hist) + 1)
            cv2[i] = 1.0
        else:
            adi[i] = float(len(hist)) / float(len(nz))
            m = float(nz.mean())
            s = float(nz.std(ddof=0))
            cv2[i] = (s / m) ** 2 if m > 0 else 0.0
    return adi, cv2


def _add_calendar_features(df: pd.DataFrame, date_col: str, years: list[int]) -> pd.DataFrame:
    br_hol = holidays.Brazil(years=years)
    ws = pd.to_datetime(df[date_col])
    df["month"] = ws.dt.month.astype(int)
    df["week_of_year"] = ws.dt.isocalendar().week.astype(int)
    df["quarter"] = ws.dt.quarter.astype(int)
    df["is_year_end"] = df["month"].isin([11, 12]).astype(int)
    df["has_13th_salary_effect"] = ((df["month"] == 11) & (ws.dt.day >= 20) | (df["month"] == 12)).astype(int)

    # Encoding ciclico (seno/cosseno)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
    df["week_sin"] = np.sin(2.0 * np.pi * df["week_of_year"] / 52.0)
    df["week_cos"] = np.cos(2.0 * np.pi * df["week_of_year"] / 52.0)

    unique_weeks = ws.drop_duplicates()
    hol_map = {}
    payday_map = {}
    for w in unique_weeks:
        days = [w + pd.Timedelta(days=d) for d in range(7)]
        hol_map[w] = sum(1 for d in days if d.date() in br_hol)
        doms = {d.day for d in days}
        # Pulso de pagamento BR: 5o dia util (~dias 5-7) = 1.0; vale (dia 20) = 0.6; fim de mes = 0.3
        if doms & {5, 6, 7}:
            payday_map[w] = 1.0
        elif doms & {19, 20, 21}:
            payday_map[w] = 0.6
        elif doms & {28, 29, 30, 31, 1}:
            payday_map[w] = 0.3
        else:
            payday_map[w] = 0.0
    df["holiday_count"] = ws.map(hol_map).astype(float)
    df["payday_pulse"] = ws.map(payday_map).astype(float)
    return df


def _enrich_panel_features(df: pd.DataFrame, group_col: str, date_col: str = "week_start") -> pd.DataFrame:
    """Adiciona Set A (Leroy/RELEX) + Set B (12 Features Secretas Rende+) com ZERO leakage."""
    df = df.sort_values([group_col, date_col]).reset_index(drop=True)
    g_units = df.groupby(group_col)["units_sold"]
    g_rev = df.groupby(group_col)["revenue_brl"]
    g_price = df.groupby(group_col)["avg_price_obs"]
    g_lt = df.groupby(group_col)["lead_time_obs"]

    # Lags estritamente passados
    df["units_lag_1"] = g_units.shift(1)
    df["units_lag_2"] = g_units.shift(2)
    df["units_lag_4"] = g_units.shift(4)
    df["rev_lag_1"] = g_rev.shift(1)
    df["rev_lag_2"] = g_rev.shift(2)
    df["rev_lag_4"] = g_rev.shift(4)

    # Medias e desvios moveis em cima de shift(1) (estritamente <= t-1)
    df["units_ma_4"] = df.groupby(group_col)["units_lag_1"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    df["units_ma_8"] = df.groupby(group_col)["units_lag_1"].transform(lambda s: s.rolling(8, min_periods=1).mean())
    df["units_std_4"] = df.groupby(group_col)["units_lag_1"].transform(lambda s: s.rolling(4, min_periods=1).std(ddof=0)).fillna(0.0)
    df["rev_ma_4"] = df.groupby(group_col)["rev_lag_1"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    df["rev_ma_8"] = df.groupby(group_col)["rev_lag_1"].transform(lambda s: s.rolling(8, min_periods=1).mean())
    df["rev_std_4"] = df.groupby(group_col)["rev_lag_1"].transform(lambda s: s.rolling(4, min_periods=1).std(ddof=0)).fillna(0.0)

    # EWM, mediana e media expandida estritamente <= t-1 (S11)
    ewm_fast = df.groupby(group_col)["units_lag_1"].transform(lambda s: s.ewm(span=3, min_periods=1).mean())
    ewm_slow = df.groupby(group_col)["units_lag_1"].transform(lambda s: s.ewm(span=12, min_periods=1).mean())
    df["units_ewm_3"] = ewm_fast.fillna(0.0)
    df["units_ewm_12"] = ewm_slow.fillna(0.0)
    df["units_expanding_mean"] = df.groupby(group_col)["units_lag_1"].transform(lambda s: s.expanding(min_periods=1).mean()).fillna(0.0)
    df["units_median_8"] = df.groupby(group_col)["units_lag_1"].transform(lambda s: s.rolling(8, min_periods=1).median()).fillna(0.0)
    df["ewm_accel_ratio"] = (ewm_fast + 0.25) / (ewm_slow + 0.25)

    # Interacoes fisicas clima x tipo de produto (S2: infiltracao pos-chuva vs pintura!)
    cat_low = df["category"].astype(str).str.lower()
    df["is_waterproofing"] = cat_low.str.contains("impermeab|climat|seguranca|construcao_ferramentas_jardim").astype(float)
    is_paint_ext = cat_low.str.contains("tinta|massa|piso|verniz|construcao_ferramentas_construcao|casa_construcao").astype(float)
    df["post_rain_x_waterproof"] = df["is_waterproofing"] * (df["precip_lag_1w"] + 0.7 * df["precip_lag_2w"])
    df["rain_x_paint_ext"] = is_paint_ext * df["precip_sum_mm"]

    # Preco conhecido antes de t (ffill de shift(1) para nao vazar preco da venda futura)
    df["avg_price"] = g_price.shift(1)
    df["avg_price"] = df.groupby(group_col)["avg_price"].ffill()
    df["avg_price"] = df["avg_price"].fillna(df["price_ref_fallback"])
    price_ma8 = df.groupby(group_col)["avg_price"].transform(lambda s: s.rolling(8, min_periods=1).mean())
    df["price_ratio_ma8"] = (df["avg_price"] / price_ma8.replace(0, np.nan)).fillna(1.0)
    macro_cat_price = df.groupby(["category", date_col])["avg_price"].transform("mean")
    df["price_ratio_macro"] = (df["avg_price"] / macro_cat_price.replace(0, np.nan)).fillna(1.0)

    # Lead time conhecido ate t-1 (S7: confiabilidade real do fornecedor)
    lt_past = g_lt.shift(1)
    df["lead_time_mean"] = (
        lt_past.groupby(df[group_col])
        .transform(lambda s: s.rolling(12, min_periods=1).mean())
        .groupby(df[group_col])
        .ffill()
        .fillna(df["lead_time_fallback"])
    )
    df["lead_time_std"] = (
        lt_past.groupby(df[group_col])
        .transform(lambda s: s.rolling(12, min_periods=2).std(ddof=0))
        .groupby(df[group_col])
        .ffill()
        .fillna(df["lead_time_std_fallback"])
    )
    df["lead_time_p90"] = (
        lt_past.groupby(df[group_col])
        .transform(lambda s: s.rolling(12, min_periods=2).quantile(0.90))
        .groupby(df[group_col])
        .ffill()
        .fillna(df["lead_time_mean"] + 1.28 * df["lead_time_std"])
    )
    late_past = df.groupby(group_col)["late_rate_obs"].shift(1)
    df["late_delivery_rate"] = (
        late_past.groupby(df[group_col])
        .transform(lambda s: s.rolling(12, min_periods=1).mean())
        .groupby(df[group_col])
        .ffill()
        .fillna(0.05)
    )

    # S1 (ADI & CV^2), S11 (trend slope), S12 (zero streak & anomaly score historico)
    adi_arr = np.zeros(len(df), dtype=float)
    cv2_arr = np.zeros(len(df), dtype=float)
    slope_arr = np.zeros(len(df), dtype=float)
    streak_arr = np.zeros(len(df), dtype=float)
    anom_arr = np.zeros(len(df), dtype=float)

    for _, idx in df.groupby(group_col, sort=False).groups.items():
        pos = np.asarray(idx, dtype=int)
        vals = df["units_sold"].to_numpy(dtype=float)[pos]
        a, c = _compute_past_adi_cv2(vals, window=12)
        adi_arr[pos] = a
        cv2_arr[pos] = c
        slope_arr[pos] = _compute_past_trend_slope(vals, window=4)
        streak_arr[pos] = _compute_past_zero_streak(vals)
        # Z-score robusto de t-1 contra historico de t-9..t-2 (anomalia/pico anterior)
        zs = np.zeros(len(vals), dtype=float)
        for i in range(3, len(vals)):
            prev_hist = vals[max(0, i - 9) : i - 1]
            med = float(np.median(prev_hist))
            mad = float(np.median(np.abs(prev_hist - med))) * 1.4826 + 0.5
            zs[i] = float(np.clip((vals[i - 1] - med) / mad, -5.0, 5.0))
        anom_arr[pos] = zs

    df["adi_weeks"] = adi_arr
    df["cv2_demand"] = cv2_arr
    df["trend_slope_4w"] = slope_arr
    df["zero_streak_weeks"] = streak_arr
    df["anomaly_score_hist"] = anom_arr

    # S3: Indice de secagem de tinta (alto = clima seco, quente e ideal p/ pintar!)
    df["drying_index"] = (
        (df["temp_mean_c"] / 30.0) * (1.0 - np.clip(df["humidity_mean_pct"], 10.0, 100.0) / 115.0)
        / (1.0 + np.log1p(np.maximum(df["precip_sum_mm"], 0.0)) * 0.35)
    )

    # S6: Custo financeiro semanal de carregar estoque (Selic anual -> taxa semanal composta)
    df["weekly_holding_cost_rate"] = (1.0 + df["selic_annual_pct"] / 100.0) ** (1.0 / 52.0) - 1.0

    # S10: Pressao de MOQ vs giro & risco de validade
    expected_w = np.maximum(df["units_ma_8"].fillna(0.5), 0.25)
    df["moq_to_demand_ratio"] = np.clip(df["moq_units"] / expected_w, 0.1, 40.0)
    weeks_to_expire = np.maximum(df["shelf_life_weeks"], 4.0)
    df["shelf_life_pressure"] = np.clip(df["moq_units"] / (expected_w * weeks_to_expire), 0.0, 5.0)

    # Alvos continuos puros de regressao
    df[TARGET_COL] = df["units_sold"].astype(float)
    df[TARGET_REV_COL] = df["revenue_brl"].astype(float)

    # Descarta primeiras 4 semanas de burn-in de cada serie (onde lag_4 e NaN)
    df = df[df["units_lag_4"].notna()].reset_index(drop=True)
    return df


def build_olist_gold_panel(store: MedallionStore) -> pd.DataFrame:
    """Constroi o painel semanal Gold 100% REAL (Olist + Open-Meteo + BCB SGS)."""
    orders = pd.read_parquet(SILVER_DIR / "orders.parquet")
    items = pd.read_parquet(SILVER_DIR / "order_items.parquet")
    products = pd.read_parquet(SILVER_DIR / "products.parquet")
    customers = pd.read_parquet(SILVER_DIR / "customers.parquet")
    weather = pd.read_parquet(SILVER_DIR / "weather_daily.parquet")
    macro = pd.read_parquet(SILVER_DIR / "macro_monthly.parquet")

    df_raw = (
        items.merge(
            orders[["order_id", "customer_id", "order_purchase_timestamp", "lead_time_days", "is_late"]],
            on="order_id",
            how="inner",
        )
        .merge(
            products[["product_id", "product_category_name", "weight_kg", "volume_liters"]],
            on="product_id",
            how="inner",
        )
        .merge(customers[["customer_id", "customer_state"]], on="customer_id", how="inner")
    )
    df_raw["purchase_ts"] = pd.to_datetime(df_raw["order_purchase_timestamp"])
    # Recorte denso e estavel do Olist (Jan/2017 - Ago/2018)
    df_raw = df_raw[
        (df_raw["purchase_ts"] >= "2017-01-02") & (df_raw["purchase_ts"] <= "2018-08-26")
    ].copy()
    df_raw["week_start"] = df_raw["purchase_ts"].dt.normalize() - pd.to_timedelta(
        df_raw["purchase_ts"].dt.day_of_week, unit="D"
    )
    df_raw["uf_region"] = np.where(df_raw["customer_state"].isin(UF_COORDS.keys()), df_raw["customer_state"], "SP")
    df_raw["category"] = df_raw["product_category_name"].astype(str)

    # Seleciona pares (categoria, uf_region) com volume suficiente (>= 30 unidades totais) para series consistentes
    pair_totals = df_raw.groupby(["category", "uf_region"]).size().reset_index(name="total_units")
    valid_pairs = pair_totals[pair_totals["total_units"] >= 30][["category", "uf_region"]].copy()
    # Garante tambem todas as categorias DIY/construcao com >= 15 unidades agregadas
    diy_pairs = pair_totals[
        pair_totals["category"].isin(CONSTRUCTION_CATEGORIES) & (pair_totals["total_units"] >= 15)
    ][["category", "uf_region"]]
    valid_pairs = pd.concat([valid_pairs, diy_pairs]).drop_duplicates().reset_index(drop=True)
    valid_pairs["series_id"] = valid_pairs["category"] + "__" + valid_pairs["uf_region"]

    df_f = df_raw.merge(valid_pairs, on=["category", "uf_region"], how="inner")

    # Matriz de co-compra entre categorias (estritamente para S9 cross_sell_momentum!)
    order_cats = df_raw.groupby("order_id")["category"].unique()
    co_counts: dict[tuple[str, str], int] = {}
    for cats in order_cats:
        if len(cats) >= 2:
            cl = list(set(cats))
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    a, b = sorted((cl[i], cl[j]))
                    co_counts[(a, b)] = co_counts.get((a, b), 0) + 1
    top_partner: dict[str, str] = {}
    for (a, b), cnt in sorted(co_counts.items(), key=lambda kv: -kv[1]):
        if a not in top_partner:
            top_partner[a] = b
        if b not in top_partner:
            top_partner[b] = a

    # Agregacao semanal observada
    obs = (
        df_f.groupby(["series_id", "category", "uf_region", "week_start"], as_index=False)
        .agg(
            units_sold=("order_item_id", "count"),
            revenue_brl=("price", "sum"),
            avg_price_obs=("price", "mean"),
            avg_freight_obs=("freight_value", "mean"),
            lead_time_obs=("lead_time_days", "mean"),
            late_rate_obs=("is_late", "mean"),
            weight_kg_obs=("weight_kg", "mean"),
            volume_liters_obs=("volume_liters", "mean"),
        )
    )

    # Grade completa (series_id x week_start) a partir da 1a venda de cada serie
    all_weeks = pd.date_range(obs["week_start"].min(), obs["week_start"].max(), freq="W-MON")
    first_week = obs.groupby("series_id")["week_start"].min().to_dict()
    grid_rows = []
    for r in valid_pairs.itertuples(index=False):
        fw = first_week.get(r.series_id)
        if fw is None:
            continue
        for w in all_weeks:
            if w >= fw:
                grid_rows.append((r.series_id, r.category, r.uf_region, w))
    grid = pd.DataFrame(grid_rows, columns=["series_id", "category", "uf_region", "week_start"])
    panel = grid.merge(obs, on=["series_id", "category", "uf_region", "week_start"], how="left")
    panel["units_sold"] = panel["units_sold"].fillna(0.0)
    panel["revenue_brl"] = panel["revenue_brl"].fillna(0.0)

    # Referencias estaticas fisicas por categoria (mediana de peso/volume/preco inicial)
    cat_meta = (
        df_f.groupby("category", as_index=False)
        .agg(
            price_ref_fallback=("price", "median"),
            weight_kg_mean=("weight_kg", "median"),
            volume_liters_mean=("volume_liters", "median"),
            lead_time_fallback=("lead_time_days", "median"),
            lead_time_std_fallback=("lead_time_days", "std"),
            freight_median=("freight_value", "median"),
        )
        .fillna({"weight_kg_mean": 1.2, "volume_liters_mean": 3.0, "lead_time_fallback": 11.0, "lead_time_std_fallback": 4.0})
    )
    panel = panel.merge(cat_meta, on="category", how="left")

    # Freight share usando historico passado
    fr_past = panel.groupby("series_id")["avg_freight_obs"].shift(1).groupby(panel["series_id"]).ffill().fillna(panel["freight_median"])
    pr_past = panel.groupby("series_id")["avg_price_obs"].shift(1).groupby(panel["series_id"]).ffill().fillna(panel["price_ref_fallback"])
    panel["freight_share"] = np.clip(fr_past / np.maximum(pr_past, 1.0), 0.0, 2.0)

    # Regras logisticas de lote minimo (MOQ) e multiplo de caixa proporcionais ao peso/porte fisico
    panel["is_construction"] = panel["category"].isin(CONSTRUCTION_CATEGORIES).astype(int)
    panel["box_multiple"] = np.where(panel["weight_kg_mean"] >= 10, 2, np.where(panel["weight_kg_mean"] >= 3, 4, 6)).astype(float)
    panel["moq_units"] = (panel["box_multiple"] * np.where(panel["price_ref_fallback"] >= 250, 1, 2)).astype(float)
    panel["shelf_life_weeks"] = np.where(panel["is_construction"] == 1, 104.0, 156.0)

    # S9: Cross-sell momentum (crescimento em t-1 da categoria parceira mais co-comprada)
    cat_week = (
        panel.groupby(["category", "week_start"], as_index=False)["units_sold"].sum().sort_values(["category", "week_start"])
    )
    cat_week["lag1"] = cat_week.groupby("category")["units_sold"].shift(1)
    cat_week["ma4"] = cat_week.groupby("category")["lag1"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    cat_week["cat_mom"] = ((cat_week["lag1"] + 1.0) / (cat_week["ma4"] + 1.0)).fillna(1.0)
    mom_lookup = cat_week[["category", "week_start", "cat_mom"]].rename(
        columns={"category": "partner_category", "cat_mom": "cross_sell_momentum"}
    )
    panel["partner_category"] = panel["category"].map(lambda c: top_partner.get(c, c))
    panel = panel.merge(mom_lookup, on=["partner_category", "week_start"], how="left")
    panel["cross_sell_momentum"] = panel["cross_sell_momentum"].fillna(1.0)

    # Clima REAL semanal por UF (Open-Meteo)
    weather["date"] = pd.to_datetime(weather["date"])
    weather["week_start"] = weather["date"] - pd.to_timedelta(weather["date"].dt.day_of_week, unit="D")
    w_wk = (
        weather.groupby(["uf", "week_start"], as_index=False)
        .agg(
            temp_mean_c=("temp_mean_c", "mean"),
            temp_amplitude_c=("temp_amplitude_c", "mean"),
            precip_sum_mm=("precip_mm", "sum"),
            humidity_mean_pct=("humidity_pct", "mean"),
            dry_days_week=("precip_mm", lambda s: float((s < 1.0).sum())),
        )
        .sort_values(["uf", "week_start"])
    )
    w_wk["precip_lag_1w"] = w_wk.groupby("uf")["precip_sum_mm"].shift(1).fillna(0.0)
    w_wk["precip_lag_2w"] = w_wk.groupby("uf")["precip_sum_mm"].shift(2).fillna(0.0)
    w_wk["precip_roll_2w"] = w_wk.groupby("uf")["precip_sum_mm"].transform(lambda s: s.rolling(2, min_periods=1).sum())
    w_wk["precip_roll_4w"] = w_wk.groupby("uf")["precip_sum_mm"].transform(lambda s: s.rolling(4, min_periods=1).sum())
    panel = panel.merge(w_wk.rename(columns={"uf": "uf_region"}), on=["uf_region", "week_start"], how="left")
    for c in ("temp_mean_c", "temp_amplitude_c", "precip_sum_mm", "humidity_mean_pct", "dry_days_week",
              "precip_lag_1w", "precip_lag_2w", "precip_roll_2w", "precip_roll_4w"):
        panel[c] = panel[c].fillna(panel[c].median())

    # Macro REAL BCB SGS (defasado 1 mes -> zero leakage!)
    macro = macro.sort_values("year_month").copy()
    macro["year_month"] = pd.to_datetime(macro["year_month"])
    macro["incc_lag1_pct"] = macro["incc_di"].shift(1).bfill()
    macro["ipca_lag1_pct"] = macro["ipca"].shift(1).bfill()
    macro["selic_annual_pct"] = macro["selic"].shift(1).bfill()
    panel["year_month"] = panel["week_start"].dt.to_period("M").dt.to_timestamp()
    panel = panel.merge(macro[["year_month", "incc_lag1_pct", "ipca_lag1_pct", "selic_annual_pct"]], on="year_month", how="left")
    panel[["incc_lag1_pct", "ipca_lag1_pct", "selic_annual_pct"]] = (
        panel[["incc_lag1_pct", "ipca_lag1_pct", "selic_annual_pct"]].ffill().bfill()
    )

    panel = _add_calendar_features(panel, "week_start", years=[2016, 2017, 2018])
    panel = _enrich_panel_features(panel, group_col="series_id", date_col="week_start")
    panel["is_simulated"] = False

    out_path = GOLD_DIR / "gold_olist_demand_panel.parquet"
    panel.to_parquet(out_path, index=False)
    store.register_artifact(
        layer="gold",
        local_path=out_path,
        rows=len(panel),
        source="Silver Olist + Open-Meteo + BCB SGS",
        description=f"Feature Store Gold REAL (Set A={len(FEATURES_PUBLIC_LEROY)}, Set B={len(FEATURES_SECRET_RENDE)}, Total={len(FEATURES_FULL)})",
    )
    print(f"  [Gold/REAL] {len(panel):,} linhas | {panel['series_id'].nunique()} series (cat x UF) | {panel['is_construction'].sum():,} linhas DIY/Construcao")
    return panel


def build_pilot_paint_gold_panel(store: MedallionStore) -> pd.DataFrame:
    """Constroi o painel semanal Gold da Loja de Tintas PILOTO (SIMULADO + clima/BCB REAIS)."""
    cat = pd.read_csv(PILOT_DIR / "catalogo_loja_tintas_simulado.csv")
    sales = pd.read_csv(PILOT_DIR / "vendas_semanais_tintas_simulado.csv", parse_dates=["data_semana"])
    weather = pd.read_csv(BRONZE_DIR / "open_meteo_natal_rn_2024_2026.csv")
    macro = pd.read_csv(BRONZE_DIR / "bcb_macro_series.csv", parse_dates=["year_month"]).sort_values("year_month")

    panel = sales.rename(
        columns={
            "data_semana": "week_start",
            "codigo_sku": "series_id",
            "categoria": "category",
            "quantidade_vendida": "units_sold",
            "receita_brl": "revenue_brl",
            "preco_venda_unit": "avg_price_obs",
        }
    ).merge(
        cat[
            [
                "codigo_sku",
                "marca",
                "linha",
                "volume_litros",
                "peso_kg",
                "lote_minimo_compra",
                "multiplo_caixa",
                "lead_time_medio_dias",
                "lead_time_std_dias",
                "validade_meses",
                "dias_ate_vencimento",
                "kit_group",
            ]
        ].rename(columns={"codigo_sku": "series_id"}),
        on="series_id",
        how="left",
    )

    panel["uf_region"] = "RN"
    panel["is_construction"] = 1
    panel["price_ref_fallback"] = panel["avg_price_obs"]
    panel["weight_kg_mean"] = panel["peso_kg"]
    panel["volume_liters_mean"] = panel["volume_litros"]
    panel["moq_units"] = panel["lote_minimo_compra"].astype(float)
    panel["box_multiple"] = panel["multiplo_caixa"].astype(float)
    panel["lead_time_obs"] = panel["lead_time_medio_dias"].astype(float)
    panel["lead_time_fallback"] = panel["lead_time_medio_dias"].astype(float)
    panel["lead_time_std_fallback"] = panel["lead_time_std_dias"].astype(float)
    panel["late_rate_obs"] = np.clip(panel["lead_time_std_dias"] / 15.0, 0.02, 0.35)
    panel["freight_share"] = np.clip(0.03 + 0.002 * panel["peso_kg"], 0.02, 0.14)
    panel["shelf_life_weeks"] = np.maximum(panel["dias_ate_vencimento"] / 7.0, 6.0)

    # Momentum do kit de pintura (S9)
    kit_wk = panel.groupby(["kit_group", "week_start"], as_index=False)["units_sold"].sum().sort_values(["kit_group", "week_start"])
    kit_wk["lag1"] = kit_wk.groupby("kit_group")["units_sold"].shift(1)
    kit_wk["ma4"] = kit_wk.groupby("kit_group")["lag1"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    kit_wk["cross_sell_momentum"] = ((kit_wk["lag1"] + 1.0) / (kit_wk["ma4"] + 1.0)).fillna(1.0)
    panel = panel.merge(kit_wk[["kit_group", "week_start", "cross_sell_momentum"]], on=["kit_group", "week_start"], how="left")

    # Clima REAL Natal/RN enriquecido
    weather["date"] = pd.to_datetime(weather["time"])
    weather["week_start"] = weather["date"] - pd.to_timedelta(weather["date"].dt.day_of_week, unit="D")
    w_wk = (
        weather.groupby("week_start", as_index=False)
        .agg(
            temp_max_c=("temperature_2m_max", "max"),
            temp_min_c=("temperature_2m_min", "min"),
            precip_sum_mm_w=("precipitation_sum", "sum"),
            dry_days_week=("precipitation_sum", lambda s: float((s < 1.0).sum())),
        )
        .sort_values("week_start")
    )
    w_wk["temp_amplitude_c"] = w_wk["temp_max_c"] - w_wk["temp_min_c"]
    w_wk["precip_lag_1w"] = w_wk["precip_sum_mm_w"].shift(1).fillna(0.0)
    w_wk["precip_lag_2w"] = w_wk["precip_sum_mm_w"].shift(2).fillna(0.0)
    w_wk["precip_roll_2w"] = w_wk["precip_sum_mm_w"].rolling(2, min_periods=1).sum()
    w_wk["precip_roll_4w"] = w_wk["precip_sum_mm_w"].rolling(4, min_periods=1).sum()
    panel = panel.merge(
        w_wk[["week_start", "temp_amplitude_c", "dry_days_week", "precip_lag_1w", "precip_lag_2w", "precip_roll_2w", "precip_roll_4w"]],
        on="week_start",
        how="left",
    )

    macro["incc_lag1_pct"] = macro["incc_di"].shift(1).bfill()
    macro["ipca_lag1_pct"] = macro["ipca"].shift(1).bfill()
    macro["selic_annual_pct"] = macro["selic"].shift(1).bfill()
    panel["year_month"] = panel["week_start"].dt.to_period("M").dt.to_timestamp()
    panel = panel.merge(macro[["year_month", "incc_lag1_pct", "ipca_lag1_pct", "selic_annual_pct"]], on="year_month", how="left")
    panel[["incc_lag1_pct", "ipca_lag1_pct", "selic_annual_pct"]] = (
        panel[["incc_lag1_pct", "ipca_lag1_pct", "selic_annual_pct"]].ffill().bfill()
    )

    panel = _add_calendar_features(panel, "week_start", years=[2024, 2025, 2026])
    panel = _enrich_panel_features(panel, group_col="series_id", date_col="week_start")
    panel["is_simulated"] = True

    out_path = GOLD_DIR / "gold_pilot_paint_panel.parquet"
    panel.to_parquet(out_path, index=False)
    store.register_artifact(
        layer="gold",
        local_path=out_path,
        rows=len(panel),
        source="Piloto Simulado Loja de Tintas + Open-Meteo REAL + BCB REAL",
        description="Feature Store Gold PILOTO SIMULADO (60 SKUs de tintas, Natal/RN)",
    )
    print(f"  [Gold/PILOTO-SIM] {len(panel):,} linhas | {panel['series_id'].nunique()} SKUs de tintas")
    return panel


def run_feature_engineering() -> dict:
    print("=== [Rende+] Fase 2: Feature Engineering (Set A Leroy vs Set B +12 Secretas) ===")
    store = MedallionStore()
    df_real = build_olist_gold_panel(store)
    df_pilot = build_pilot_paint_gold_panel(store)

    summary = {
        "n_features_public_leroy": len(FEATURES_PUBLIC_LEROY),
        "n_features_secret_rende": len(FEATURES_SECRET_RENDE),
        "n_features_total": len(FEATURES_FULL),
        "features_public_leroy": FEATURES_PUBLIC_LEROY,
        "features_secret_rende": FEATURES_SECRET_RENDE,
        "real_panel": {
            "rows": len(df_real),
            "series": int(df_real["series_id"].nunique()),
            "categories": int(df_real["category"].nunique()),
            "ufs": int(df_real["uf_region"].nunique()),
            "weeks": int(df_real["week_start"].nunique()),
            "date_min": str(df_real["week_start"].min().date()),
            "date_max": str(df_real["week_start"].max().date()),
            "construction_rows": int(df_real["is_construction"].sum()),
            "target_units_mean": round(float(df_real[TARGET_COL].mean()), 3),
            "target_units_median": round(float(df_real[TARGET_COL].median()), 3),
            "target_units_max": float(df_real[TARGET_COL].max()),
            "target_revenue_mean_brl": round(float(df_real[TARGET_REV_COL].mean()), 2),
        },
        "pilot_paint_panel": {
            "is_simulated": True,
            "rows": len(df_pilot),
            "skus": int(df_pilot["series_id"].nunique()),
            "weeks": int(df_pilot["week_start"].nunique()),
            "date_min": str(df_pilot["week_start"].min().date()),
            "date_max": str(df_pilot["week_start"].max().date()),
            "target_units_mean": round(float(df_pilot[TARGET_COL].mean()), 3),
        },
    }
    (METRICS_DIR / "feature_engineering_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("  [OK] Relatorio salvo em artifacts/metrics/feature_engineering_report.json")
    return summary


if __name__ == "__main__":
    run_feature_engineering()
