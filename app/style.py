"""Estilo visual, formatadores PT-BR e helpers compartilhados do app Streamlit Rende+."""
from __future__ import annotations

import json
import streamlit as st

from src.config import BRAND, METRICS_DIR, POWERBI_DIR

FEATURE_LABELS_PT: dict[str, str] = {
    "units_lag_1": "Vendas na semana anterior",
    "units_lag_2": "Vendas há 2 semanas",
    "units_lag_4": "Vendas há 4 semanas",
    "rev_lag_1": "Receita semana anterior (R$)",
    "rev_lag_2": "Receita há 2 semanas (R$)",
    "rev_lag_4": "Receita há 4 semanas (R$)",
    "units_ma_4": "Média móvel 4 semanas",
    "units_ma_8": "Média móvel 8 semanas",
    "rev_ma_4": "Receita média 4 semanas",
    "rev_ma_8": "Receita média 8 semanas",
    "avg_price": "Preço médio unitário (R$)",
    "lead_time_mean": "Prazo médio fornecedor (dias)",
    "moq_units": "Lote mínimo de compra (MOQ)",
    "box_multiple": "Múltiplo de caixa",
    "month": "Mês do ano",
    "week_of_year": "Semana do ano",
    "quarter": "Trimestre",
    "is_year_end": "Fim de ano (Nov/Dez)",
    "holiday_count": "Feriados na semana",
    "temp_mean_c": "Temperatura média (°C)",
    "precip_sum_mm": "Chuva prevista na semana (mm)",
    "is_construction": "Categoria de construção",
    "adi_weeks": "Intervalo entre vendas (ADI)",
    "cv2_demand": "Variabilidade da demanda (CV²)",
    "precip_roll_2w": "Chuva acumulada 2 semanas (mm)",
    "precip_roll_4w": "Chuva acumulada 4 semanas (mm)",
    "precip_lag_1w": "Chuva na semana passada (mm)",
    "precip_lag_2w": "Chuva há 2 semanas (mm)",
    "dry_days_week": "Dias secos na semana",
    "is_waterproofing": "Linha impermeabilizante",
    "post_rain_x_waterproof": "Efeito pós-chuva × impermeabilizante",
    "rain_x_paint_ext": "Efeito chuva × pintura externa",
    "humidity_mean_pct": "Umidade relativa média (%)",
    "temp_amplitude_c": "Amplitude térmica (°C)",
    "drying_index": "Índice de secagem da tinta",
    "payday_pulse": "Pulso de pagamento (5º dia útil/vale)",
    "has_13th_salary_effect": "Efeito 13º salário",
    "incc_lag1_pct": "INCC-DI construção (mês ant.)",
    "ipca_lag1_pct": "IPCA inflação (mês ant.)",
    "selic_annual_pct": "Taxa Selic (% a.a.)",
    "weekly_holding_cost_rate": "Custo semanal de capital parado",
    "lead_time_std": "Atraso típico do fornecedor (σ)",
    "lead_time_p90": "Prazo fornecedor P90 (dias)",
    "late_delivery_rate": "Taxa histórica de atraso",
    "price_ratio_ma8": "Preço vs. média 8 semanas",
    "price_ratio_macro": "Preço vs. média da categoria",
    "freight_share": "Peso do frete sobre o preço",
    "weight_kg_mean": "Peso unitário (kg)",
    "volume_liters_mean": "Volume unitário (L)",
    "cross_sell_momentum": "Aceleração do kit de obra",
    "moq_to_demand_ratio": "Lote mínimo vs. giro semanal",
    "shelf_life_pressure": "Pressão de validade do lote",
    "units_ewm_3": "Tendência exponencial 3 sem",
    "units_ewm_12": "Tendência exponencial 12 sem",
    "units_expanding_mean": "Média histórica acumulada",
    "units_median_8": "Mediana móvel 8 semanas",
    "ewm_accel_ratio": "Aceleração recente (EWM 3/12)",
    "units_std_4": "Oscilação nas últimas 4 sem",
    "rev_std_4": "Oscilação da receita (4 sem)",
    "trend_slope_4w": "Inclinação de tendência (4 sem)",
    "month_sin": "Ciclo mensal (seno)",
    "month_cos": "Ciclo mensal (cosseno)",
    "week_sin": "Ciclo semanal (seno)",
    "week_cos": "Ciclo semanal (cosseno)",
    "zero_streak_weeks": "Semanas seguidas sem venda",
    "anomaly_score_hist": "Desvio atípico recente (z-score)",
}


def feat_label(col: str) -> str:
    return FEATURE_LABELS_PT.get(col, col)


def apply_brand_css() -> None:
    st.markdown(
        f"""
        <style>
          .block-container {{ padding-top: 1.35rem; padding-bottom: 2.2rem; max-width: 1320px; }}
          .rende-hero {{
            background: linear-gradient(125deg, {BRAND['dark']} 0%, {BRAND['primary']} 58%, {BRAND['secondary']} 100%);
            color: #ffffff !important;
            padding: 1.45rem 1.8rem;
            border-radius: 16px;
            margin-bottom: 1.2rem;
            border-left: 6px solid {BRAND['accent']};
            box-shadow: 0 6px 22px rgba(11, 31, 46, 0.16);
          }}
          .rende-hero h1 {{ margin: 0 0 0.25rem 0; font-size: 1.95rem; font-weight: 800; letter-spacing: -0.5px; color: #ffffff !important; }}
          .rende-hero p {{ margin: 0; font-size: 0.96rem; color: #DCEEF5 !important; }}
          .rende-badge {{
            display: inline-block;
            background: {BRAND['accent']};
            color: #ffffff !important;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 999px;
            letter-spacing: 0.4px;
            margin-bottom: 0.45rem;
          }}
          .rende-badge-ok {{
            display: inline-block;
            background: #E6F6F4;
            color: #0F766E !important;
            border: 1px solid #99F6E4;
            font-size: 0.73rem;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
          }}
          .rende-badge-sim {{
            display: inline-block;
            background: #FEF3C7;
            color: #92400E !important;
            border: 1px solid #FCD34D;
            font-size: 0.73rem;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
          }}
          .rende-card {{
            background: #ffffff !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 61, 94, 0.06);
            margin-bottom: 0.75rem;
            line-height: 1.5;
          }}
          .rende-card p, .rende-card li, .rende-card span, .rende-card div {{ color: #0F172A !important; }}
          .rende-card b, .rende-card strong {{ color: {BRAND['primary']} !important; }}
          .rende-card code {{
            background: #EEF2F6 !important;
            color: #0F3D5E !important;
            padding: 1px 5px;
            border-radius: 4px;
            font-size: 0.86em;
          }}
          .rende-card-accent {{ border-left: 4px solid {BRAND['accent']}; }}
          .rende-card-success {{ border-left: 4px solid {BRAND['success']}; }}

          /* Cards st.metric — contraste garantido em tema claro E escuro */
          div[data-testid="stMetric"] {{
            background: #ffffff !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
            border-top: 3px solid {BRAND['primary']} !important;
            border-radius: 12px !important;
            padding: 0.7rem 0.85rem !important;
            box-shadow: 0 2px 6px rgba(15, 61, 94, 0.06);
          }}
          div[data-testid="stMetric"] label,
          div[data-testid="stMetric"] [data-testid="stMetricLabel"],
          div[data-testid="stMetric"] [data-testid="stMetricLabel"] p,
          div[data-testid="stMetric"] [data-testid="stMetricLabel"] div,
          div[data-testid="stMetric"] [data-testid="stMetricLabel"] span {{
            color: #334155 !important;
            font-weight: 600 !important;
            font-size: 0.80rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
          }}
          div[data-testid="stMetric"] [data-testid="stMetricValue"],
          div[data-testid="stMetric"] [data-testid="stMetricValue"] div,
          div[data-testid="stMetric"] [data-testid="stMetricValue"] span {{
            color: {BRAND['primary']} !important;
            font-weight: 800 !important;
            font-size: 1.45rem !important;
            line-height: 1.2 !important;
          }}
          div[data-testid="stMetric"] [data-testid="stMetricDelta"],
          div[data-testid="stMetric"] [data-testid="stMetricDelta"] div {{
            font-size: 0.76rem !important;
            font-weight: 600 !important;
          }}

          /* Canvas de Ciencia de Dados */
          .canvas-box {{
            background: #F8FAFC !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1;
            border-top: 4px solid {BRAND['primary']};
            border-radius: 10px;
            padding: 0.85rem;
            height: 100%;
            font-size: 0.87rem;
            line-height: 1.45;
          }}
          .canvas-box b, .canvas-box strong {{ color: #0F3D5E !important; }}
          .canvas-box code {{
            background: #E2E8F0 !important;
            color: #0F3D5E !important;
            padding: 1px 4px;
            border-radius: 4px;
          }}
          .canvas-box h4 {{ margin: 0 0 0.4rem 0; color: {BRAND['primary']} !important; font-size: 0.96rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def plotly_light_theme(fig, height: int | None = None):
    """Forca alto contraste (texto escuro em fundo branco) nos graficos Plotly mesmo em tema escuro."""
    upd = dict(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", family="Segoe UI, Arial, sans-serif", size=12),
        title_font=dict(color=BRAND["primary"], size=14),
        legend=dict(font=dict(color="#0F172A", size=11), bgcolor="rgba(255,255,255,0.9)"),
        hoverlabel=dict(bgcolor="#0F3D5E", font_color="#FFFFFF"),
    )
    if height is not None:
        upd["height"] = height
    fig.update_layout(**upd)
    fig.update_xaxes(
        tickfont=dict(color="#0F172A", size=11),
        title_font=dict(color="#0F172A", size=12),
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
    )
    fig.update_yaxes(
        tickfont=dict(color="#0F172A", size=11),
        title_font=dict(color="#0F172A", size=12),
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
    )
    return fig


def render_sidebar_brand() -> None:
    with st.sidebar:
        st.markdown(
            f"""
            <div style="background:{BRAND['primary']};color:white;padding:12px 14px;border-radius:12px;border-left:5px solid {BRAND['accent']};margin-bottom:12px;">
              <div style="font-size:1.45rem;font-weight:900;letter-spacing:-0.5px;color:#fff;">Rende<span style="color:{BRAND['accent']};">+</span></div>
              <div style="font-size:0.78rem;color:#DCEEF5;">Gestão Preditiva de Estoque · Tintas & Construção</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("**Autor:** Luis Carlos · EAJ / UFRN")
        st.caption("**Disciplina:** Machine Learning (Regressão)")
        st.caption("**Modelo:** Regressão Contínua + `Trigger Level`")
        st.divider()
        st.markdown(
            "<span class='rende-badge-ok'>BASE REAL</span> Olist + Open-Meteo + BCB<br/>"
            "<span class='rende-badge-sim'>AMBIENTE PILOTO</span> Catálogo Loja de Tintas (60 itens · clima real RN)",
            unsafe_allow_html=True,
        )


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict:
    p = METRICS_DIR / name
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def fmt_brl(val: float) -> str:
    return f"R$ {val:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_pt(val: float, dec: int = 1) -> str:
    return f"{val:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def check_artifacts_ready() -> bool:
    needed = [
        METRICS_DIR / "regression_summary.json",
        METRICS_DIR / "statistical_tests_report.json",
        METRICS_DIR / "roi_backtest_report.json",
        POWERBI_DIR / "lista_compras_semanal_tintas.csv",
    ]
    missing = [str(p.name) for p in needed if not p.exists()]
    if missing:
        st.error(
            f"Artefatos ainda não gerados: {', '.join(missing)}. "
            "Execute `.\\run_all.ps1` na raiz do projeto."
        )
        return False
    return True
