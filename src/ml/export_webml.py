"""Exporta modelo leve de regressao para WebML (execucao 100% offline no navegador via JS / TF.js)."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from src.config import GOLD_DIR, METRICS_DIR, TARGET_COL, WEBML_DIR

WEBML_FEATURES = [
    "units_lag_1",
    "units_ma_4",
    "units_ma_8",
    "avg_price",
    "precip_sum_mm",
    "precip_lag_1w",
    "humidity_mean_pct",
    "temp_mean_c",
    "payday_pulse",
    "is_year_end",
    "cross_sell_momentum",
    "incc_lag1_pct",
]


def export_webml_model() -> dict:
    """Treina regressor compacto log-linear Ridge e exporta pesos JSON + widget HTML/JS offline."""
    print("=== [Rende+] Fase 3g: Exportacao WebML (Inferencia Offline no Browser) ===")
    df = pd.read_parquet(GOLD_DIR / "gold_pilot_paint_panel.parquet").sort_values("week_start")
    X_raw = df[WEBML_FEATURES].fillna(df[WEBML_FEATURES].median()).to_numpy(dtype=float)
    X = np.sign(X_raw) * np.log1p(np.abs(X_raw))
    y = df[TARGET_COL].to_numpy(dtype=float)
    y_log = np.log1p(y)

    split = int(len(df) * 0.85)
    scaler = StandardScaler().fit(X[:split])
    reg = Ridge(alpha=5.0).fit(scaler.transform(X[:split]), y_log[:split])

    pred_ho = np.maximum(np.expm1(np.clip(reg.predict(scaler.transform(X[split:])), -2, 8.5)), 0.0)
    ho_rmse = float(root_mean_squared_error(y[split:], pred_ho))
    ho_r2 = float(r2_score(y[split:], pred_ho))

    payload = {
        "model_name": "Rende+ WebML Edge Regressor (Ridge log1p -> JS/TF.js)",
        "features": WEBML_FEATURES,
        "mean": [round(float(v), 6) for v in scaler.mean_],
        "scale": [round(float(v), 6) for v in scaler.scale_],
        "coef": [round(float(v), 6) for v in reg.coef_],
        "intercept": round(float(reg.intercept_), 6),
        "holdout_rmse": round(ho_rmse, 4),
        "holdout_r2": round(ho_r2, 4),
        "size_bytes": 0,
    }
    json_path = WEBML_DIR / "rendemais_webml_weights.json"
    txt = json.dumps(payload, indent=2)
    json_path.write_text(txt, encoding="utf-8")
    payload["size_bytes"] = json_path.stat().st_size
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Tenta exportar tambem ONNX caso skl2onnx esteja instalado
    onnx_exported = False
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
        from sklearn.pipeline import Pipeline

        pipe = Pipeline([("scaler", scaler), ("reg", reg)])
        onnx_m = convert_sklearn(pipe, initial_types=[("float_input", FloatTensorType([None, len(WEBML_FEATURES)]))])
        (WEBML_DIR / "rendemais_regressor.onnx").write_bytes(onnx_m.SerializeToString())
        onnx_exported = True
    except Exception:
        onnx_exported = False

    # Gera widget HTML/JS 100% autocontido (funciona offline em qualquer celular/navegador!)
    weights_js = json.dumps(payload)
    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }}
  body {{ margin: 0; padding: 12px; background: #f8fafc; color: #0f172a; }}
  .card {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 14px; padding: 18px; box-shadow: 0 2px 10px rgba(15,61,94,0.06); }}
  .hdr {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; border-bottom: 1px solid #e2e8f0; padding-bottom: 10px; margin-bottom: 14px; }}
  .badge {{ background: #e6f6f4; color: #0f766e; font-size: 11px; font-weight: 700; padding: 4px 10px; border-radius: 999px; border: 1px solid #99f6e4; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; }}
  label {{ display: flex; flex-direction: column; font-size: 12px; color: #334155; font-weight: 600; gap: 4px; }}
  input {{ padding: 6px 8px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13px; }}
  .out {{ margin-top: 16px; display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; }}
  .kpi {{ background: #0F3D5E; color: #fff; border-radius: 10px; padding: 12px; }}
  .kpi.accent {{ background: #F26419; }}
  .kpi.ok {{ background: #1B998B; }}
  .kpi small {{ display: block; font-size: 11px; opacity: 0.85; }}
  .kpi strong {{ font-size: 21px; }}
  .meta {{ margin-top: 10px; font-size: 11.5px; color: #475569; }}
</style>
</head>
<body>
<div class="card">
  <div class="hdr">
    <div><strong style="color:#0F3D5E;font-size:15px;">Rende+ WebML — Calculadora Edge de Recompra</strong></div>
    <span class="badge">100% OFFLINE NO BROWSER · ZERO SERVIDOR · {payload['size_bytes']} bytes</span>
  </div>
  <div class="grid">
    <label>Venda semana passada (un)<input id="f0" type="number" value="24" min="0" step="1"/></label>
    <label>Media 4 semanas (un)<input id="f1" type="number" value="22" min="0" step="0.5"/></label>
    <label>Media 8 semanas (un)<input id="f2" type="number" value="20" min="0" step="0.5"/></label>
    <label>Preco unitario (R$)<input id="f3" type="number" value="449.9" min="1" step="5"/></label>
    <label>Chuva prevista (mm/sem)<input id="f4" type="number" value="8" min="0" step="2"/></label>
    <label>Chuva sem. anterior (mm)<input id="f5" type="number" value="25" min="0" step="2"/></label>
    <label>Umidade media (%)<input id="f6" type="number" value="72" min="20" max="100" step="1"/></label>
    <label>Estoque atual (un)<input id="stk" type="number" value="18" min="0" step="1"/></label>
    <label>Lote minimo MOQ (un)<input id="moq" type="number" value="6" min="1" step="1"/></label>
    <label>Lead time fornecedor (dias)<input id="lt" type="number" value="7" min="1" step="1"/></label>
  </div>
  <div class="out">
    <div class="kpi"><small>Demanda Prevista (ŷ)</small><strong id="o_yhat">—</strong></div>
    <div class="kpi"><small>Trigger Level (Gatilho)</small><strong id="o_tl">—</strong></div>
    <div class="kpi accent" id="box_dec"><small>Decisao Rende+ (MOQ)</small><strong id="o_dec">—</strong></div>
    <div class="kpi ok"><small>Latencia WebML Local</small><strong id="o_ms">—</strong></div>
  </div>
  <div class="meta">Pesos treinados em Python (Hold-Out R² = {ho_r2:.3f} | RMSE = {ho_rmse:.2f}) e executados nativamente via JavaScript/Tensor dot-product no dispositivo do lojista.</div>
</div>
<script>
const MODEL = {weights_js};
function runInference() {{
  const t0 = performance.now();
  const x = [
    +document.getElementById('f0').value || 0,
    +document.getElementById('f1').value || 0,
    +document.getElementById('f2').value || 0,
    +document.getElementById('f3').value || 100,
    +document.getElementById('f4').value || 0,
    +document.getElementById('f5').value || 0,
    +document.getElementById('f6').value || 70,
    27.5,  // temp_mean_c media Natal/RN
    0.6,   // payday_pulse
    0,     // is_year_end
    1.04,  // cross_sell_momentum
    0.45   // incc_lag1_pct
  ];
  let z = MODEL.intercept;
  for (let i = 0; i < x.length; i++) {{
    const lx = Math.sign(x[i]) * Math.log1p(Math.abs(x[i]));
    z += MODEL.coef[i] * ((lx - MODEL.mean[i]) / (MODEL.scale[i] || 1));
  }}
  const yhat = Math.max(0, Math.expm1(Math.min(Math.max(z, -2), 8.5)));
  const ltWeeks = Math.max(1, +document.getElementById('lt').value || 7) / 7.0;
  const stk = Math.max(0, +document.getElementById('stk').value || 0);
  const moq = Math.max(1, +document.getElementById('moq').value || 1);
  const sigma = Math.max(1.2, yhat * 0.24);
  const ss = 1.45 * sigma * Math.sqrt(ltWeeks);
  const tl = yhat * ltWeeks + ss;
  const deficit = tl - stk;
  let qty = 0;
  if (deficit > 0.25 * moq) {{
    qty = Math.ceil(deficit / moq) * moq;
  }}
  const dt = performance.now() - t0;
  document.getElementById('o_yhat').textContent = yhat.toFixed(1) + ' un/sem';
  document.getElementById('o_tl').textContent = tl.toFixed(1) + ' un';
  const box = document.getElementById('box_dec');
  if (qty > 0) {{
    box.style.background = '#F26419';
    document.getElementById('o_dec').textContent = 'COMPRAR ' + qty + ' un';
  }} else {{
    box.style.background = '#1B998B';
    document.getElementById('o_dec').textContent = 'ADIAR COMPRA';
  }}
  document.getElementById('o_ms').textContent = dt.toFixed(3) + ' ms';
}}
document.querySelectorAll('input').forEach(el => el.addEventListener('input', runInference));
runInference();
</script>
</body>
</html>"""
    (WEBML_DIR / "webml_calculator.html").write_text(html, encoding="utf-8")

    out = {
        "weights_json": str(json_path),
        "size_bytes": payload["size_bytes"],
        "holdout_rmse": payload["holdout_rmse"],
        "holdout_r2": payload["holdout_r2"],
        "onnx_exported": onnx_exported,
        "html_widget": str(WEBML_DIR / "webml_calculator.html"),
    }
    (METRICS_DIR / "webml_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  [WebML] Pesos exportados ({payload['size_bytes']} bytes, R²={ho_r2:.3f}, ONNX={onnx_exported}).")
    return out


if __name__ == "__main__":
    export_webml_model()
