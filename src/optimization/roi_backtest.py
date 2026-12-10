"""Backtest financeiro 12 semanas (estilo Leroy Merlin) + 2.500 simulacoes Monte Carlo de estresse."""
from __future__ import annotations

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import BRAND, FIGURES_DIR, METRICS_DIR, PILOT_DIR, RANDOM_SEED, TARGET_COL
from src.optimization.trigger_level import TriggerInput, compute_trigger_decision


def _simulate_policy(
    ho_df: pd.DataFrame,
    policy: str,
    unit_cost_map: dict[str, float],
    unit_price_map: dict[str, float],
    moq_map: dict[str, int],
    mult_map: dict[str, int],
    lt_map: dict[str, float],
    lt_std_map: dict[str, float],
    exp_days_map: dict[str, float],
    sku_sigma_map: dict[str, float],
    selic_pct: float = 11.25,
) -> dict:
    """Simula operacao semanal semana a semana no hold-out para comparar politicas de compra."""
    weeks = sorted(ho_df["week_start"].unique())
    skus = sorted(ho_df["series_id"].unique())
    weekly_hold_rate = (1.0 + (selic_pct + 6.0) / 100.0) ** (1.0 / 52.0) - 1.0

    # Estado inicial identico para TODAS as politicas (2.0 semanas de cobertura media)
    stock = {}
    pipeline_orders: dict[str, list[tuple[int, int]]] = {s: [] for s in skus}
    for s in skus:
        sub0 = ho_df[ho_df["series_id"] == s].iloc[0]
        base_m = max(float(sub0.get("units_ma_4", 4.0)), 1.0)
        stock[s] = round(base_m * 2.0)

    total_purchased_brl = 0.0
    total_holding_brl = 0.0
    total_lost_sales_brl = 0.0
    total_demand_units = 0.0
    total_fulfilled_units = 0.0
    sku_week_total = 0
    sku_week_in_stock = 0
    orders_placed = 0
    sku_purchase_brl: dict[str, float] = {s: 0.0 for s in skus}
    avg_inv_brl_weeks = []

    for w_idx, w in enumerate(weeks):
        wk_rows = ho_df[ho_df["week_start"] == w]
        inv_brl_w = 0.0
        for r in wk_rows.itertuples(index=False):
            s = r.series_id
            # Recebe pedidos que chegaram nesta semana
            arriving = [q for arr_w, q in pipeline_orders[s] if arr_w <= w_idx]
            pipeline_orders[s] = [(arr_w, q) for arr_w, q in pipeline_orders[s] if arr_w > w_idx]
            stock[s] += sum(arriving)

            cost = unit_cost_map[s]
            price = unit_price_map[s]
            margin = max(price - cost, cost * 0.15)
            demand = float(getattr(r, TARGET_COL))
            sold = min(stock[s], demand)
            lost = max(0.0, demand - stock[s])
            stock[s] -= sold

            total_demand_units += demand
            total_fulfilled_units += sold
            total_lost_sales_brl += lost * margin
            sku_week_total += 1
            if lost <= 0.0:
                sku_week_in_stock += 1

            inv_brl_w += stock[s] * cost
            total_holding_brl += stock[s] * cost * weekly_hold_rate

            in_transit = sum(q for _, q in pipeline_orders[s])
            lt_d = lt_map[s]
            lt_w_int = max(1, int(round(lt_d / 7.0)))
            moq = moq_map[s]
            mult = mult_map[s]

            qty_order = 0
            if policy == "regra_fixa_manual":
                # Lojista tradicional: media movel 4s + buffer estatico 30% + compra MOQ fixa
                ma = max(float(getattr(r, "units_ma_4", 2.0)), 0.5)
                rop = ma * (lt_d / 7.0 + 1.8) * 1.25
                if (stock[s] + in_transit) <= rop:
                    need = max(rop + ma * 1.4 - (stock[s] + in_transit), float(moq))
                    qty_order = int(moq + max(0, int(np.ceil((need - moq) / mult))) * mult)
            elif policy == "baseline_leroy_set_a":
                yhat = max(float(r.pred_baseline_leroy), 0.1)
                dec = compute_trigger_decision(
                    TriggerInput(
                        sku=s,
                        forecast_weekly=yhat,
                        forecast_std_weekly=sku_sigma_map[s] * 1.08,
                        current_stock=stock[s],
                        in_transit_stock=in_transit,
                        lead_time_days=lt_d,
                        lead_time_std_days=lt_std_map[s],
                        moq_units=moq,
                        box_multiple=mult,
                        unit_cost_brl=cost,
                        unit_price_brl=price,
                        selic_annual_pct=selic_pct,
                        days_to_expire=exp_days_map[s],
                    )
                )
                qty_order = dec.recommended_order_qty
            elif policy == "rendemais_full_set_b":
                yhat = max(float(r.pred_champion_rende), 0.1)
                # Usa incerteza condicional dos quantis P90 - P50 (justificado pelo teste Breusch-Pagan!)
                p90 = float(getattr(r, "pred_p90", yhat * 1.25))
                p50 = float(getattr(r, "pred_p50", yhat))
                sig_cond = max((p90 - p50) / 1.2815, sku_sigma_map[s] * 0.75, 0.25)
                dec = compute_trigger_decision(
                    TriggerInput(
                        sku=s,
                        forecast_weekly=yhat,
                        forecast_std_weekly=sig_cond,
                        current_stock=stock[s],
                        in_transit_stock=in_transit,
                        lead_time_days=lt_d,
                        lead_time_std_days=lt_std_map[s],
                        moq_units=moq,
                        box_multiple=mult,
                        unit_cost_brl=cost,
                        unit_price_brl=price,
                        selic_annual_pct=selic_pct,
                        days_to_expire=exp_days_map[s],
                    )
                )
                qty_order = dec.recommended_order_qty

            if qty_order > 0:
                orders_placed += 1
                pipeline_orders[s].append((w_idx + lt_w_int, qty_order))
                spend = qty_order * cost
                total_purchased_brl += spend
                sku_purchase_brl[s] += spend

        avg_inv_brl_weeks.append(inv_brl_w)

    ending_inv_brl = sum(stock[s] * unit_cost_map[s] for s in skus)
    osa_pct = 100.0 * sku_week_in_stock / max(sku_week_total, 1)
    fill_rate_pct = 100.0 * total_fulfilled_units / max(total_demand_units, 1.0)
    return {
        "policy": policy,
        "weeks": len(weeks),
        "total_purchased_brl": round(total_purchased_brl, 2),
        "avg_inventory_brl": round(float(np.mean(avg_inv_brl_weeks)), 2),
        "ending_inventory_brl": round(ending_inv_brl, 2),
        "holding_cost_brl": round(total_holding_brl, 2),
        "lost_margin_stockout_brl": round(total_lost_sales_brl, 2),
        "total_economic_cost_brl": round(total_holding_brl + total_lost_sales_brl, 2),
        "osa_pct": round(osa_pct, 2),
        "fill_rate_pct": round(fill_rate_pct, 2),
        "stockout_rate_pct": round(100.0 - osa_pct, 2),
        "orders_placed": orders_placed,
        "sku_purchase_brl": sku_purchase_brl,
    }


def _bootstrap_savings_ci(manual_map: dict[str, float], ai_map: dict[str, float], n_boot: int = 1000) -> dict:
    skus = sorted(manual_map.keys())
    m_arr = np.array([manual_map[s] for s in skus], dtype=float)
    a_arr = np.array([ai_map[s] for s in skus], dtype=float)
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(skus)
    pct_samples = []
    brl_samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ms = m_arr[idx].sum()
        as_ = a_arr[idx].sum()
        brl_samples.append(ms - as_)
        pct_samples.append((ms - as_) / ms * 100.0 if ms > 0 else 0.0)
    return {
        "n_bootstrap": n_boot,
        "savings_brl_point": round(float(m_arr.sum() - a_arr.sum()), 2),
        "savings_brl_ci95_low": round(float(np.percentile(brl_samples, 2.5)), 2),
        "savings_brl_ci95_high": round(float(np.percentile(brl_samples, 97.5)), 2),
        "savings_pct_point": round(float((m_arr.sum() - a_arr.sum()) / max(m_arr.sum(), 1.0) * 100.0), 2),
        "savings_pct_ci95_low": round(float(np.percentile(pct_samples, 2.5)), 2),
        "savings_pct_ci95_high": round(float(np.percentile(pct_samples, 97.5)), 2),
    }


def run_monte_carlo_stress_tests(n_scenarios: int = 2500) -> dict:
    """Executa 2.500 cenarios de estresse Monte Carlo (demanda, chuva, atraso fornecedor, MOQ, Selic)."""
    print(f"  [Monte Carlo] Rodando {n_scenarios:,} testes de estresse do motor Trigger Level...")
    cat = pd.read_csv(PILOT_DIR / "catalogo_loja_tintas_simulado.csv")
    rng = np.random.default_rng(RANDOM_SEED + 99)

    savings_list = []
    defer_count = 0
    buy_count = 0
    validity_alerts = 0
    invalid_qty = 0
    rows_sample = []

    for i in range(n_scenarios):
        r = cat.iloc[int(rng.integers(0, len(cat)))]
        demand_mult = float(rng.lognormal(mean=0.0, sigma=0.38))  # choques de clima/obra!
        lt_shock = float(rng.uniform(0.7, 1.85))                  # atrasos extremos do fornecedor!
        selic = float(rng.uniform(7.5, 16.5))                     # estresse macro de juros!
        base_d = max(1.0, float(r["estoque_atual"]) / rng.uniform(1.0, 4.0))
        yhat = max(0.3, base_d * demand_mult)
        stock_cur = max(0.0, round(yhat * rng.uniform(0.1, 4.2)))
        moq = int(r["lote_minimo_compra"])
        mult = int(r["multiplo_caixa"])
        exp_days = float(rng.uniform(35, r["validade_meses"] * 30))

        dec = compute_trigger_decision(
            TriggerInput(
                sku=str(r["codigo_sku"]),
                forecast_weekly=yhat,
                forecast_std_weekly=yhat * float(rng.uniform(0.15, 0.55)),
                current_stock=stock_cur,
                in_transit_stock=float(moq if rng.random() < 0.15 else 0),
                lead_time_days=float(r["lead_time_medio_dias"]) * lt_shock,
                lead_time_std_days=float(r["lead_time_std_dias"]) * lt_shock,
                moq_units=moq,
                box_multiple=mult,
                unit_cost_brl=float(r["custo_compra_unit"]),
                unit_price_brl=float(r["preco_venda_unit"]),
                selic_annual_pct=selic,
                cross_sell_margin_loss_brl=float(r["margem_unit_brl"]) * 0.20,
                days_to_expire=exp_days,
            )
        )
        # Invariante de integridade (jamais negativo ou fora de MOQ/multiplo!)
        q = dec.recommended_order_qty
        if q < 0 or (q > 0 and (q < moq or (q - moq) % mult != 0)):
            invalid_qty += 1
        if dec.action == "ADIAR":
            defer_count += 1
        elif dec.action == "ALERTA_VALIDADE":
            validity_alerts += 1
            buy_count += 1
        else:
            buy_count += 1
        savings_list.append(dec.cash_saved_vs_naive_brl)

        if i < 200:
            rows_sample.append(
                {
                    "scenario_id": i + 1,
                    "sku": dec.sku,
                    "selic_pct": round(selic, 2),
                    "lt_shock_x": round(lt_shock, 2),
                    "forecast_weekly": round(yhat, 2),
                    "stock_cur": stock_cur,
                    "trigger_level": dec.trigger_level,
                    "naive_qty": dec.naive_order_qty,
                    "rende_qty": dec.recommended_order_qty,
                    "action": dec.action,
                    "cash_saved_brl": dec.cash_saved_vs_naive_brl,
                    "stockout_prob_defer_pct": dec.stockout_prob_if_defer,
                }
            )

    pd.DataFrame(rows_sample).to_csv(METRICS_DIR / "monte_carlo_sample.csv", index=False)
    arr_s = np.array(savings_list, dtype=float)
    return {
        "n_scenarios": n_scenarios,
        "invariant_violations": invalid_qty,
        "pct_buy": round(100.0 * buy_count / n_scenarios, 2),
        "pct_defer": round(100.0 * defer_count / n_scenarios, 2),
        "validity_alerts_triggered": validity_alerts,
        "mean_cash_saved_per_decision_brl": round(float(arr_s.mean()), 2),
        "p50_cash_saved_brl": round(float(np.median(arr_s)), 2),
        "p90_cash_saved_brl": round(float(np.percentile(arr_s, 90)), 2),
        "p95_cash_saved_brl": round(float(np.percentile(arr_s, 95)), 2),
        "total_simulated_cash_saved_brl": round(float(arr_s.sum()), 2),
    }


def run_all_roi_and_stress() -> dict:
    print("=== [Rende+] Fase 4: Backtest Financeiro (12 sem) + Bootstrap + 2.500 Stress-Tests ===")
    results = {}

    for tag in ("real", "pilot"):
        ho = pd.read_parquet(METRICS_DIR / f"holdout_preds_{tag}.parquet")
        ho["week_start"] = pd.to_datetime(ho["week_start"])
        skus = sorted(ho["series_id"].unique())

        if tag == "pilot":
            cat = pd.read_csv(PILOT_DIR / "catalogo_loja_tintas_simulado.csv").set_index("codigo_sku")
            cost_m = {s: float(cat.loc[s, "custo_compra_unit"]) for s in skus}
            price_m = {s: float(cat.loc[s, "preco_venda_unit"]) for s in skus}
            moq_m = {s: int(cat.loc[s, "lote_minimo_compra"]) for s in skus}
            mult_m = {s: int(cat.loc[s, "multiplo_caixa"]) for s in skus}
            lt_m = {s: float(cat.loc[s, "lead_time_medio_dias"]) for s in skus}
            lt_s_m = {s: float(cat.loc[s, "lead_time_std_dias"]) for s in skus}
            exp_m = {s: float(cat.loc[s, "dias_ate_vencimento"]) for s in skus}
        else:
            meta = ho.groupby("series_id").agg(
                price=("avg_price", "median"),
                moq=("moq_units", "first"),
                mult=("box_multiple", "first"),
                lt=("lead_time_mean", "median"),
                lts=("lead_time_std", "median"),
                exp_w=("shelf_life_weeks", "first"),
            )
            price_m = {s: max(float(meta.loc[s, "price"]), 10.0) for s in skus}
            cost_m = {s: round(price_m[s] * 0.65, 2) for s in skus}  # margem bruta padrao varejo ~35%
            moq_m = {s: max(1, int(round(meta.loc[s, "moq"]))) for s in skus}
            mult_m = {s: max(1, int(round(meta.loc[s, "mult"]))) for s in skus}
            lt_m = {s: max(2.0, float(meta.loc[s, "lt"])) for s in skus}
            lt_s_m = {s: max(0.5, float(meta.loc[s, "lts"])) for s in skus}
            exp_m = {s: max(90.0, float(meta.loc[s, "exp_w"]) * 7.0) for s in skus}

        sig_m = {}
        for s in skus:
            sub = ho[ho["series_id"] == s]
            sig_m[s] = max(float(sub["residual"].std(ddof=0)), float(sub[TARGET_COL].mean()) * 0.18, 0.4)

        p_manual = _simulate_policy(ho, "regra_fixa_manual", cost_m, price_m, moq_m, mult_m, lt_m, lt_s_m, exp_m, sig_m)
        p_leroy = _simulate_policy(ho, "baseline_leroy_set_a", cost_m, price_m, moq_m, mult_m, lt_m, lt_s_m, exp_m, sig_m)
        p_rende = _simulate_policy(ho, "rendemais_full_set_b", cost_m, price_m, moq_m, mult_m, lt_m, lt_s_m, exp_m, sig_m)

        boot = _bootstrap_savings_ci(p_manual["sku_purchase_brl"], p_rende["sku_purchase_brl"], n_boot=1000)

        # Remove mapas detalhados do JSON final para manter leve
        for d in (p_manual, p_leroy, p_rende):
            d.pop("sku_purchase_brl", None)

        results[tag] = {
            "policies": [p_manual, p_leroy, p_rende],
            "bootstrap_savings_vs_manual": boot,
        }
        print(
            f"  [Backtest {tag.upper()}] Compras Manual=R$ {p_manual['total_purchased_brl']:,.0f} "
            f"| Rende+=R$ {p_rende['total_purchased_brl']:,.0f} "
            f"| Economia={boot['savings_pct_point']:.1f}% (IC95%: [{boot['savings_pct_ci95_low']:.1f}%, {boot['savings_pct_ci95_high']:.1f}%]) "
            f"| OSA Rende+={p_rende['osa_pct']:.1f}% (Fill Rate={p_rende['fill_rate_pct']:.1f}%)"
        )

    # Grafico HD do Backtest Financeiro (Piloto Loja de Tintas + Benchmark Real)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), dpi=180)
    for ax, tag, ttl in [
        (axes[0], "real", "Base Real Olist (10 sem Hold-Out)"),
        (axes[1], "pilot", "Piloto Loja de Tintas — Natal/RN (12 sem = 3 meses)"),
    ]:
        pols = results[tag]["policies"]
        names = ["Regra Fixa\n(Manual)", "Baseline Leroy\n(Set A)", "Rende+ Full\n(Set B + Trigger)"]
        vals = [p["total_purchased_brl"] / 1000.0 for p in pols]
        osas = [p["fill_rate_pct"] for p in pols]
        cols = ["#64748B", BRAND["primary"], BRAND["accent"]]
        bars = ax.bar(names, vals, color=cols, width=0.55, edgecolor="white")
        for b, v, o in zip(bars, vals, osas):
            ax.text(
                b.get_x() + b.get_width() / 2, v + max(vals) * 0.02,
                f"R$ {v:,.1f}k\n(Fill {o:.1f}%)", ha="center", fontsize=8.2, fontweight="bold",
            )
        boot = results[tag]["bootstrap_savings_vs_manual"]
        ax.set_title(
            f"{ttl}\nEconomia: {boot['savings_pct_point']:.1f}% (IC95%: {boot['savings_pct_ci95_low']:.1f}%–{boot['savings_pct_ci95_high']:.1f}%)",
            fontsize=9.8, fontweight="bold", color=BRAND["primary"],
        )
        ax.set_ylabel("Total Comprado em Estoque (R$ mil)")
        ax.set_ylim(0, max(vals) * 1.24)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Simulacao Financeira de Recompra (Trigger Level + MOQ) — Inspirada no Caso Leroy Merlin",
        fontsize=11.5, fontweight="bold", color=BRAND["dark"],
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roi_backtest_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    mc = run_monte_carlo_stress_tests(n_scenarios=2500)
    results["monte_carlo_2500"] = mc
    (METRICS_DIR / "roi_backtest_report.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  [OK] Monte Carlo: {mc['n_scenarios']:,} cenarios | Violacoes MOQ={mc['invariant_violations']} | Adiar={mc['pct_defer']}% | Comprar={mc['pct_buy']}%")
    return results


if __name__ == "__main__":
    run_all_roi_and_stress()
