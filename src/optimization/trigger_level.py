"""Motor matematico Trigger Level + Lote Minimo (MOQ) + Newsvendor (inspirado no caso Leroy Merlin).

Decide para cada SKU:
  1. Estoque de seguranca dinamico (demanda + incerteza do fornecedor sigma_LT)
  2. Parametro de gatilho (Trigger Level)
  3. Se o pedido deve ser DISPARADO agora ou ADIADO (evitando comprar lote minimo desnecessario!)
  4. Quantidade exata respeitando MOQ, multiplo de caixa e risco de validade (shelf-life)!
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import numpy as np
from scipy.stats import norm


@dataclass
class TriggerInput:
    sku: str
    forecast_weekly: float          # y_hat (unidades/semana)
    forecast_std_weekly: float      # sigma_y (incerteza condicional do regressor)
    current_stock: float            # estoque disponivel hoje
    in_transit_stock: float = 0.0   # pedidos ja feitos a caminho
    lead_time_days: float = 7.0     # prazo medio do fornecedor (dias)
    lead_time_std_days: float = 1.5 # volatilidade REAL de atraso (sigma_LT)
    moq_units: int = 6              # lote minimo exigido pelo fornecedor
    box_multiple: int = 2           # multiplo de caixa fechada
    unit_cost_brl: float = 100.0
    unit_price_brl: float = 155.0
    selic_annual_pct: float = 11.25
    storage_annual_pct: float = 6.0
    cross_sell_margin_loss_brl: float = 0.0  # margem extra de kit perdida se faltar (ex.: tinta falta -> perde rolo/selador!)
    days_to_expire: float = 540.0
    review_period_days: float = 7.0          # ciclo semanal (igual a rotina da Leroy Merlin!)


@dataclass
class TriggerDecision:
    sku: str
    inventory_position: float
    mu_lead_time: float
    sigma_lead_time: float
    service_level_alpha: float
    safety_stock: float
    trigger_level: float
    naive_order_qty: int            # o que uma regra fixa / RELEX padrao compraria
    recommended_order_qty: int      # o que o Rende+ (Trigger Level + MOQ + custo assimetrico) recomenda
    action: str                     # "COMPRAR" | "ADIAR" | "ALERTA_VALIDADE"
    days_of_supply_before: float
    days_of_supply_after: float
    expected_cost_buy_now_brl: float
    expected_cost_defer_brl: float
    cash_saved_vs_naive_brl: float
    stockout_prob_if_defer: float
    shelf_life_risk_flag: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _round_to_moq_and_multiple(qty: float, moq: int, mult: int) -> int:
    if qty <= 0:
        return 0
    moq = max(1, int(moq))
    mult = max(1, int(mult))
    target = max(qty, float(moq))
    if target <= moq:
        return moq
    extra = math.ceil((target - moq) / mult) * mult
    return int(moq + extra)


def compute_trigger_decision(inp: TriggerInput) -> TriggerDecision:
    """Calcula Trigger Level otimo de Newsvendor e decide entre comprar MOQ hoje ou adiar."""
    y_hat = max(float(inp.forecast_weekly), 0.05)
    sigma_y = max(float(inp.forecast_std_weekly), y_hat * 0.12, 0.25)
    lt_w = max(float(inp.lead_time_days), 1.0) / 7.0
    lt_std_w = max(float(inp.lead_time_std_days), 0.0) / 7.0
    rev_w = max(float(inp.review_period_days), 1.0) / 7.0

    inv_pos = max(0.0, float(inp.current_stock)) + max(0.0, float(inp.in_transit_stock))
    dos_before = inv_pos / (y_hat / 7.0)

    # Custo assimetrico semanal por unidade: ruptura (cu) vs carregamento (co)
    unit_margin = max(float(inp.unit_price_brl) - float(inp.unit_cost_brl), float(inp.unit_cost_brl) * 0.12)
    cu = unit_margin + max(0.0, float(inp.cross_sell_margin_loss_brl))

    annual_hold_rate = (float(inp.selic_annual_pct) + float(inp.storage_annual_pct)) / 100.0
    weekly_hold_cost = float(inp.unit_cost_brl) * ((1.0 + annual_hold_rate) ** (1.0 / 52.0) - 1.0)
    # Adiciona premio de obsolescencia / validade quando shelf-life esta apertado
    weeks_exp = max(float(inp.days_to_expire) / 7.0, 2.0)
    shelf_penalty = 0.0
    if weeks_exp < 26.0:
        shelf_penalty = float(inp.unit_cost_brl) * (1.0 / weeks_exp) * 0.35
    co_cycle = max(weekly_hold_cost * max(4.0, lt_w + rev_w) + shelf_penalty, 0.05)

    # Razao critica de Newsvendor (limitada a faixa segura operacional [0.78, 0.985])
    alpha = float(np.clip(cu / (cu + co_cycle), 0.78, 0.985))
    z_alpha = float(norm.ppf(alpha))

    # Demanda & volatilidade combinada no lead time
    mu_lt = y_hat * lt_w
    sigma_lt = math.sqrt(max(lt_w * (sigma_y ** 2) + (y_hat ** 2) * (lt_std_w ** 2), 1e-6))
    safety_stock = z_alpha * sigma_lt
    trigger_level = mu_lt + safety_stock

    # Regra ingenua tradicional: dispara MOQ assim que estoque <= 2.2 semanas de cobertura (+buffer estatico)
    naive_rop = y_hat * (lt_w + 1.35 * rev_w) + 1.65 * sigma_y * math.sqrt(lt_w + rev_w)
    naive_qty = 0
    if inv_pos <= naive_rop:
        naive_qty = _round_to_moq_and_multiple(naive_rop + y_hat * rev_w - inv_pos, inp.moq_units, inp.box_multiple)

    # Analise economica Leroy Merlin: Comprar MOQ agora vs Adiar 1 ciclo de revisao (review_period)
    horizon_defer_w = lt_w + rev_w
    mu_defer = y_hat * horizon_defer_w
    sigma_defer = math.sqrt(max(horizon_defer_w * (sigma_y ** 2) + (y_hat ** 2) * (lt_std_w ** 2), 1e-6))

    # Unidades esperadas em falta (Normal loss function: sigma * (phi(z) - z*(1-Phi(z))))
    def _expected_shortage(stock_level: float, mu: float, sig: float) -> tuple[float, float]:
        z = (stock_level - mu) / max(sig, 1e-6)
        prob_so = float(1.0 - norm.cdf(z))
        loss_std = float(norm.pdf(z) - z * (1.0 - norm.cdf(z)))
        return max(0.0, sig * loss_std), prob_so

    short_defer, prob_so_defer = _expected_shortage(inv_pos, mu_defer, sigma_defer)
    cost_defer = short_defer * cu

    # Quantidade candidata se comprar hoje
    deficit_today = max(trigger_level + 0.5 * y_hat * rev_w - inv_pos, 0.0)
    cand_qty = _round_to_moq_and_multiple(max(deficit_today, 1.0), inp.moq_units, inp.box_multiple)
    short_buy, _ = _expected_shortage(inv_pos + cand_qty, mu_defer, sigma_defer)
    # Custo de carregar o lote extra por meia vida de giro do lote
    weeks_to_sell_lot = cand_qty / max(y_hat, 0.1)
    # Penalizacao por validade se o lote excede o que gira antes de vencer
    exp_waste_units = max(0.0, (inv_pos + cand_qty) - y_hat * weeks_exp)
    cost_buy_now = (
        short_buy * cu
        + 0.5 * cand_qty * weekly_hold_cost * min(weeks_to_sell_lot, 26.0)
        + exp_waste_units * float(inp.unit_cost_brl) * 0.65
    )

    shelf_risk = bool(exp_waste_units > 0.5 and (inv_pos + cand_qty) > y_hat * weeks_exp * 0.95)

    # Decisao final
    if inv_pos <= mu_lt + 0.35 * safety_stock:
        # Zona critica de ruptura iminente
        rec_qty = cand_qty
        action = "ALERTA_VALIDADE" if shelf_risk else "COMPRAR"
        reason = "Estoque em zona critica de ruptura no lead time — recompra obrigatoria."
    elif inv_pos <= trigger_level and cost_defer > cost_buy_now:
        rec_qty = cand_qty
        action = "ALERTA_VALIDADE" if shelf_risk else "COMPRAR"
        reason = f"Custo esperado de adiar (R$ {cost_defer:,.2f}) supera custo do lote MOQ (R$ {cost_buy_now:,.2f})."
    elif inv_pos <= trigger_level and cost_defer <= cost_buy_now:
        rec_qty = 0
        action = "ADIAR"
        reason = (
            f"Economia estilo Leroy: MOQ ({inp.moq_units} un) encarece carregamento "
            f"(R$ {cost_buy_now:,.2f} vs risco R$ {cost_defer:,.2f}) — seguro adiar 1 semana."
        )
    else:
        rec_qty = 0
        action = "ADIAR"
        reason = f"Estoque ({inv_pos:.0f} un) acima do Trigger Level ({trigger_level:.1f} un) — sem compra."

    dos_after = (inv_pos + rec_qty) / (y_hat / 7.0)
    cash_saved = max(0.0, (naive_qty - rec_qty) * float(inp.unit_cost_brl))

    return TriggerDecision(
        sku=inp.sku,
        inventory_position=round(inv_pos, 2),
        mu_lead_time=round(mu_lt, 2),
        sigma_lead_time=round(sigma_lt, 2),
        service_level_alpha=round(alpha, 4),
        safety_stock=round(safety_stock, 2),
        trigger_level=round(trigger_level, 2),
        naive_order_qty=int(naive_qty),
        recommended_order_qty=int(rec_qty),
        action=action,
        days_of_supply_before=round(dos_before, 1),
        days_of_supply_after=round(dos_after, 1),
        expected_cost_buy_now_brl=round(cost_buy_now, 2),
        expected_cost_defer_brl=round(cost_defer, 2),
        cash_saved_vs_naive_brl=round(cash_saved, 2),
        stockout_prob_if_defer=round(prob_so_defer * 100.0, 2),
        shelf_life_risk_flag=shelf_risk,
        reason=reason,
    )
