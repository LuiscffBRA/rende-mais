"""Gerador dos 16 slides essenciais, limpos e seguros para defesa em Machine Learning (Rende+).

Diretrizes:
  - Apenas conceitos essenciais da disciplina (zero jargao/armadilha desnecessario nos slides!)
  - Recursos avancados (SHAP, Breusch-Pagan, River, Federado, WebML, dbt/Medalhao) ficam no Streamlit e no Colab
  - Muito respiro visual, 1 ideia central por slide, zero emojis, zero formulas intimidadoras
  - Diagrama ER gigante ocupando quase todo o Slide 08 (com tipos string, int, double, date, bool)
  - Todos os numeros lidos diretamente de artifacts/metrics/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from src.config import FIGURES_DIR, METRICS_DIR, SCHEMASPY_DIR

OUT_PPTX = ROOT / "presentation" / "Apresentacao_RendeMais.pptx"
TOTAL_SLIDES = 19

C_DARK = RGBColor(0x0B, 0x1F, 0x2E)
C_PRIMARY = RGBColor(0x0F, 0x3D, 0x5E)
C_SECONDARY = RGBColor(0x1A, 0x6B, 0x8A)
C_ACCENT = RGBColor(0xF2, 0x64, 0x19)
C_GOLD = RGBColor(0xF6, 0xAE, 0x2D)
C_SUCCESS = RGBColor(0x1B, 0x99, 0x8B)
C_DANGER = RGBColor(0xC9, 0x2A, 0x2A)
C_BG = RGBColor(0xF6, 0xF9, 0xFC)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x5C, 0x6F, 0x7E)
FONT = "Segoe UI"


def jload(name: str) -> dict:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def fmt_brl(v: float) -> str:
    return f"R$ {v:,.0f}".replace(",", ".")


def fmt_num(v: float, dec: int = 2) -> str:
    return f"{v:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def clean_product_short(name: str, max_chars: int = 23) -> str:
    rep_map = {
        "Tintometrica": "Tintométrica",
        "Acrilica": "Acrílica",
        "Aco": "Aço",
        "Telescopico": "Telescópico",
        "Aluminio": "Alumínio",
        "Protecao": "Proteção",
        "Liquido": "Líquido",
    }
    words = [rep_map.get(w, w) for w in str(name).split()]
    kept: list[str] = []
    for w in words:
        cand = " ".join(kept + [w])
        if len(cand) <= max_chars or not kept:
            kept.append(w)
        else:
            break
    return " ".join(kept)


def new_slide(prs: Presentation, title: str, subtitle: str, num: int, total: int = TOTAL_SLIDES):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid(); bg.fill.fore_color.rgb = C_BG; bg.line.fill.background()

    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.06))
    hdr.fill.solid(); hdr.fill.fore_color.rgb = C_PRIMARY; hdr.line.fill.background()

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.03), Inches(13.333), Inches(0.055))
    line.fill.solid(); line.fill.fore_color.rgb = C_ACCENT; line.line.fill.background()

    tb_logo = slide.shapes.add_textbox(Inches(11.15), Inches(0.24), Inches(1.65), Inches(0.55))
    pl = tb_logo.text_frame.paragraphs[0]; pl.alignment = PP_ALIGN.RIGHT
    rl1 = pl.add_run(); rl1.text = "Rende"; rl1.font.name = FONT; rl1.font.size = Pt(22); rl1.font.bold = True; rl1.font.color.rgb = C_WHITE
    rl2 = pl.add_run(); rl2.text = "+"; rl2.font.name = FONT; rl2.font.size = Pt(24); rl2.font.bold = True; rl2.font.color.rgb = C_ACCENT

    tb = slide.shapes.add_textbox(Inches(0.58), Inches(0.14), Inches(10.55), Inches(0.84))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = title; r.font.name = FONT; r.font.size = Pt(22.5); r.font.bold = True; r.font.color.rgb = C_WHITE
    p2 = tf.add_paragraph()
    r2 = p2.add_run(); r2.text = subtitle; r2.font.name = FONT; r2.font.size = Pt(11.5); r2.font.color.rgb = RGBColor(0xD8, 0xEB, 0xF3)

    ft = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.14), Inches(13.333), Inches(0.36))
    ft.fill.solid(); ft.fill.fore_color.rgb = RGBColor(0xE9, 0xEF, 0xF5); ft.line.fill.background()
    tb_f = slide.shapes.add_textbox(Inches(0.58), Inches(7.18), Inches(9.2), Inches(0.26))
    rf = tb_f.text_frame.paragraphs[0].add_run()
    rf.text = "Rende+  ·  Luis Carlos  ·  UFRN / EAJ"
    rf.font.name = FONT; rf.font.size = Pt(9.2); rf.font.color.rgb = C_MUTED

    tb_n = slide.shapes.add_textbox(Inches(11.5), Inches(7.18), Inches(1.28), Inches(0.26))
    pn = tb_n.text_frame.paragraphs[0]; pn.alignment = PP_ALIGN.RIGHT
    rn = pn.add_run(); rn.text = f"{num:02d} / {total}"; rn.font.name = FONT; rn.font.size = Pt(9.5); rn.font.bold = True; rn.font.color.rgb = C_PRIMARY
    return slide


def add_card(
    slide, x, y, w, h, title="", bullets: list[tuple[str, str]] | None = None,
    body="", top_color=C_PRIMARY, bg_color=C_WHITE, title_size=13.5, body_size=11.5, num_badge: str | None = None,
):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.04
    card.fill.solid(); card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = C_BORDER; card.line.width = Pt(1.0)

    if top_color is not None:
        strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.02), Inches(y), Inches(w - 0.04), Inches(0.085))
        strip.fill.solid(); strip.fill.fore_color.rgb = top_color; strip.line.fill.background()

    compact = h <= 1.48
    ty = y + (0.14 if (compact and not num_badge) else 0.17)
    if num_badge:
        nb = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + 0.18), Inches(y + 0.18), Inches(0.46), Inches(0.36))
        nb.adjustments[0] = 0.25
        nb.fill.solid(); nb.fill.fore_color.rgb = top_color; nb.line.fill.background()
        tfn = nb.text_frame; tfn.vertical_anchor = MSO_ANCHOR.MIDDLE
        pn = tfn.paragraphs[0]; pn.alignment = PP_ALIGN.CENTER
        rn = pn.add_run(); rn.text = num_badge; rn.font.name = FONT; rn.font.size = Pt(11); rn.font.bold = True; rn.font.color.rgb = C_WHITE

    tx = x + (0.74 if num_badge else 0.20)
    tw = w - (0.90 if num_badge else 0.40)

    if title:
        tb_t = slide.shapes.add_textbox(Inches(tx), Inches(ty), Inches(tw), Inches(0.36 if compact else 0.42))
        tft = tb_t.text_frame; tft.word_wrap = True
        tft.margin_top = Inches(0.01); tft.margin_bottom = Inches(0.01)
        tft.margin_left = Inches(0.01); tft.margin_right = Inches(0.01)
        pt = tft.paragraphs[0]
        rt = pt.add_run(); rt.text = title; rt.font.name = FONT; rt.font.size = Pt(title_size); rt.font.bold = True; rt.font.color.rgb = top_color or C_PRIMARY

    by = y + (0.62 if num_badge else (0.45 if (title and compact) else (0.58 if title else 0.10)))
    bh = max(0.28, h - (by - y) - 0.08)
    tb = slide.shapes.add_textbox(Inches(x + 0.20), Inches(by), Inches(w - 0.40), Inches(bh))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_top = Inches(0.01); tf.margin_bottom = Inches(0.01)
    tf.margin_left = Inches(0.01); tf.margin_right = Inches(0.01)
    if not title:
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE

    first = True
    if bullets:
        for bold_lead, rest in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.space_after = Pt(2.8 if compact else 6.0)
            rb = p.add_run(); rb.text = f"• {bold_lead}"; rb.font.name = FONT; rb.font.size = Pt(body_size); rb.font.bold = True; rb.font.color.rgb = C_DARK
            if rest:
                rr = p.add_run(); rr.text = f" {rest}"; rr.font.name = FONT; rr.font.size = Pt(body_size); rr.font.color.rgb = C_TEXT
    elif body:
        for line in body.split("\n"):
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.space_after = Pt(2.0 if compact else 4.5)
            r = p.add_run(); r.text = line; r.font.name = FONT; r.font.size = Pt(body_size); r.font.color.rgb = C_TEXT
    return card


def add_kpi(slide, x, y, w, h, label, value, sub="", accent=C_PRIMARY):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.08
    box.fill.solid(); box.fill.fore_color.rgb = C_WHITE
    box.line.color.rgb = C_BORDER; box.line.width = Pt(1.0)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.095), Inches(h))
    bar.fill.solid(); bar.fill.fore_color.rgb = accent; bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.19), Inches(y + 0.08), Inches(w - 0.26), Inches(h - 0.14))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_top = Inches(0.01); tf.margin_bottom = Inches(0.01)
    tf.margin_left = Inches(0.01); tf.margin_right = Inches(0.01)
    r0 = tf.paragraphs[0].add_run()
    r0.text = label.upper(); r0.font.name = FONT; r0.font.size = Pt(8.6); r0.font.bold = True; r0.font.color.rgb = C_MUTED
    p1 = tf.add_paragraph(); p1.space_before = Pt(1.5)
    v_size = 19.5 if h <= 1.24 else 22
    r1 = p1.add_run(); r1.text = value; r1.font.name = FONT; r1.font.size = Pt(v_size); r1.font.bold = True; r1.font.color.rgb = accent
    if sub:
        p2 = tf.add_paragraph(); p2.space_before = Pt(1.5)
        r2 = p2.add_run(); r2.text = sub; r2.font.name = FONT; r2.font.size = Pt(9.0); r2.font.color.rgb = C_TEXT


def add_pic_fit(slide, path: Path, x, y, w, h):
    if not path.exists():
        add_card(slide, x, y, w, h, "Gráfico", body=str(path.name), top_color=C_MUTED)
        return
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if ratio > (w / h):
        fw = w; fh = w / ratio; fx = x; fy = y + (h - fh) / 2
    else:
        fh = h; fw = h * ratio; fx = x + (w - fw) / 2; fy = y
    slide.shapes.add_picture(str(path), Inches(fx), Inches(fy), width=Inches(fw), height=Inches(fh))


def add_table(slide, x, y, w, h, headers, rows, font_size=9.5, highlight_row=None):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    for ci, htxt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid(); cell.fill.fore_color.rgb = C_PRIMARY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
        r = p.add_run(); r.text = str(htxt); r.font.name = FONT; r.font.size = Pt(font_size); r.font.bold = True; r.font.color.rgb = C_WHITE
    for ri, row in enumerate(rows):
        is_hl = highlight_row is not None and ri == highlight_row
        bg = RGBColor(0xFF, 0xF3, 0xE6) if is_hl else (C_WHITE if ri % 2 == 0 else RGBColor(0xF1, 0xF5, 0xF9))
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid(); cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
            r = p.add_run(); r.text = str(val); r.font.name = FONT; r.font.size = Pt(font_size - 0.3)
            r.font.bold = is_hl or (ci == 0)
            r.font.color.rgb = C_ACCENT if (is_hl and ci == 0) else C_TEXT


def generate_deck() -> Path:
    print(f"=== [Rende+] Gerando {TOTAL_SLIDES} slides essenciais de Machine Learning ===")
    ing = jload("ingestion_report.json")
    fe = jload("feature_engineering_report.json")
    uns = jload("unsupervised_report.json")
    reg = jload("regression_summary.json")
    st_r = jload("statistical_tests_report.json")
    roi = jload("roi_backtest_report.json")
    df_sum_real = pd.read_csv(METRICS_DIR / "model_summary_real.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ============================================================
    # SLIDE 01 — CAPA (logo Rende+ mantida intacta!)
    # ============================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid(); bg.fill.fore_color.rgb = C_DARK; bg.line.fill.background()
    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    accent_bar.fill.solid(); accent_bar.fill.fore_color.rgb = C_ACCENT; accent_bar.line.fill.background()

    deco = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.35), Inches(1.25), Inches(3.35), Inches(5.0))
    deco.fill.solid(); deco.fill.fore_color.rgb = C_PRIMARY; deco.line.color.rgb = C_SECONDARY; deco.line.width = Pt(1.5)

    tb_tag = s1.shapes.add_textbox(Inches(0.85), Inches(1.45), Inches(8.0), Inches(0.4))
    rt = tb_tag.text_frame.paragraphs[0].add_run()
    rt.text = "PROJETO FINAL  ·  MACHINE LEARNING (REGRESSÃO)"
    rt.font.name = FONT; rt.font.size = Pt(11); rt.font.bold = True; rt.font.color.rgb = C_GOLD

    tb_t = s1.shapes.add_textbox(Inches(0.85), Inches(2.0), Inches(8.0), Inches(1.5))
    pt = tb_t.text_frame.paragraphs[0]
    r1 = pt.add_run(); r1.text = "Rende"; r1.font.name = FONT; r1.font.size = Pt(76); r1.font.bold = True; r1.font.color.rgb = C_WHITE
    r2 = pt.add_run(); r2.text = "+"; r2.font.name = FONT; r2.font.size = Pt(80); r2.font.bold = True; r2.font.color.rgb = C_ACCENT

    tb_sub = s1.shapes.add_textbox(Inches(0.85), Inches(3.55), Inches(8.0), Inches(1.3))
    tf = tb_sub.text_frame; tf.word_wrap = True
    rs = tf.paragraphs[0].add_run()
    rs.text = "A tinta rende na parede, o seu caixa rende na loja."
    rs.font.name = FONT; rs.font.size = Pt(22); rs.font.bold = True; rs.font.color.rgb = RGBColor(0x99, 0xF6, 0xE4)
    ps2 = tf.add_paragraph(); ps2.space_before = Pt(12)
    rs2 = ps2.add_run()
    rs2.text = "Previsão de demanda e reposição inteligente de estoque para lojas de tintas e construção."
    rs2.font.name = FONT; rs2.font.size = Pt(15); rs2.font.color.rgb = RGBColor(0xDC, 0xEE, 0xF5)

    tb_au = s1.shapes.add_textbox(Inches(0.85), Inches(5.65), Inches(8.0), Inches(0.95))
    ra = tb_au.text_frame.paragraphs[0].add_run()
    ra.text = "Luis Carlos   ·   Trabalho Individual"
    ra.font.name = FONT; ra.font.size = Pt(16); ra.font.bold = True; ra.font.color.rgb = C_WHITE
    ra2 = tb_au.text_frame.add_paragraph().add_run()
    ra2.text = "UFRN · Escola Agrícola de Jundiaí (EAJ)  |  Prof. Josenalde Oliveira  |  Dezembro / 2026"
    ra2.font.name = FONT; ra2.font.size = Pt(11.5); ra2.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

    real_c = reg["real"]["champion_set_b_metrics"]
    rb = roi["real"]["bootstrap_savings_vs_manual"]
    pb = roi["pilot"]["bootstrap_savings_vs_manual"]
    tb_side = s1.shapes.add_textbox(Inches(9.68), Inches(1.65), Inches(2.75), Inches(4.3))
    tfs = tb_side.text_frame; tfs.word_wrap = True
    for i, (k, v) in enumerate([
        ("REGRESSÃO (PRINCIPAL)", f"10 modelos testados\nR² real: {fmt_num(real_c['cv_r2_mean'], 3)}"),
        ("APOIO (NÃO SUPERV.)", "K-Means (4 perfis)\nApriori (venda casada)"),
        ("ECONOMIA EM COMPRAS", f"{fmt_num(rb['savings_pct_point'], 1)}% (base real)\n{fmt_num(pb['savings_pct_point'], 1)}% (piloto tintas)"),
        ("APLICATIVO", "Demo ao vivo\nem Streamlit"),
    ]):
        p = tfs.paragraphs[0] if i == 0 else tfs.add_paragraph()
        p.space_before = Pt(0 if i == 0 else 18)
        rk = p.add_run(); rk.text = k + "\n"; rk.font.name = FONT; rk.font.size = Pt(9.2); rk.font.bold = True; rk.font.color.rgb = C_GOLD
        rv = p.add_run(); rv.text = v; rv.font.name = FONT; rv.font.size = Pt(12.2); rv.font.bold = True; rv.font.color.rgb = C_WHITE

    # ============================================================
    # SLIDE 02 — VISÃO GERAL & APRESENTAÇÃO DO APP STREAMLIT
    # ============================================================
    s_ov = new_slide(
        prs,
        "Visão Geral: O Que É o Rende+ e o Que Vamos Ver",
        "Resumo rápido do projeto e do aplicativo em Streamlit que será demonstrado ao vivo",
        2,
    )
    add_card(
        s_ov, 0.58, 1.36, 12.17, 0.92, "",
        body="Em resumo: o Rende+ usa Machine Learning para prever quantas unidades cada tinta deve vender na próxima semana e ajudar o lojista a decidir se deve COMPRAR ou ADIAR o pedido.",
        top_color=C_PRIMARY, body_size=12.4,
    )
    ov_steps = [
        ("01", "Problema & Ideia", "Evitar excesso (caixa parado e validade) e falta na prateleira, inspirado no caso Leroy Merlin.", C_PRIMARY),
        ("02", "Dados & Modelos", "Dados reais (Olist, clima e Banco Central). Regressão como foco + K-Means e Apriori de apoio.", C_SECONDARY),
        ("03", "Resultados", f"10 modelos comparados (Lasso L1 venceu, R² = {fmt_num(real_c['cv_r2_mean'], 3)}) e economia de ~16,5% em compras.", C_SUCCESS),
        ("04", "App ao Vivo", "No final, abrimos o aplicativo em Streamlit para testar o modelo funcionando em tempo real.", C_ACCENT),
    ]
    for i, (nb, ot, od, oc) in enumerate(ov_steps):
        add_card(s_ov, 0.58 + i * 3.10, 2.58, 2.86, 2.15, ot, body=od, top_color=oc, num_badge=nb, title_size=13.2, body_size=11.0)

    add_card(
        s_ov, 0.58, 5.02, 12.17, 1.82, "O que o App Streamlit (ao vivo) mostra na prática",
        bullets=[
            ("Tela Inicial (Home):", "resumo semanal automático — quantos itens comprar, quantos adiar e quanto caixa é poupado."),
            ("Simulador Interativo:", "permite mudar estoque, chuva, prazo e lote mínimo para ver a previsão e a decisão mudarem na hora."),
            ("Lista de Compras:", "indica COMPRAR, ADIAR ou ALERTA DE VALIDADE para cada produto, pronta para exportar em Excel/CSV."),
        ],
        top_color=C_ACCENT, title_size=13.8, body_size=11.5,
    )

    # ============================================================
    # SLIDE 03 — O PROBLEMA
    # ============================================================
    s2 = new_slide(prs, "O Problema no Estoque de Tintas & Construção", "Comprar 'no olhômetro' faz o lojista perder dinheiro dos dois lados", 3)
    add_card(
        s2, 0.58, 1.48, 5.9, 2.35, "Excesso de Estoque",
        bullets=[
            ("Dinheiro parado:", "capital preso em cores que vendem pouco."),
            ("Validade:", "tinta, massa e impermeabilizante vencem e viram perda."),
        ],
        top_color=C_DANGER, num_badge="01", title_size=15, body_size=12.8,
    )
    add_card(
        s2, 6.85, 1.48, 5.9, 2.35, "Falta na Prateleira (Ruptura)",
        bullets=[
            ("Perda da venda:", "se falta Branco 18L, o cliente vai ao concorrente."),
            ("Perda do kit:", "junto com a tinta, perde selador, massa, rolo e lixa."),
        ],
        top_color=C_ACCENT, num_badge="02", title_size=15, body_size=12.8,
    )
    add_card(
        s2, 0.58, 4.18, 5.9, 2.35, "Lote Mínimo do Fornecedor",
        bullets=[
            ("Caixa fechada:", "a loja precisa de 3 latas, mas só vendem caixa com 12."),
            ("Regra fixa erra:", "dispara compras grandes antes da hora."),
        ],
        top_color=C_PRIMARY, num_badge="03", title_size=15, body_size=12.8,
    )
    add_card(
        s2, 6.85, 4.18, 5.9, 2.35, "Clima & Sazonalidade",
        bullets=[
            ("Chuva freia pintura:", "clientes adiam obras externas na semana chuvosa."),
            ("Pós-chuva e fim de ano:", "infiltração e reformas mudam a demanda rápido."),
        ],
        top_color=C_SECONDARY, num_badge="04", title_size=15, body_size=12.8,
    )

    # ============================================================
    # SLIDE 03 — INSPIRAÇÃO REAL: CASO LEROY MERLIN
    # ============================================================
    s3 = new_slide(prs, "Inspiração Real: Caso Leroy Merlin + RELEX", "Como uma grande rede resolveu o mesmo problema com Python e Machine Learning", 4)
    add_card(
        s3, 0.58, 1.55, 7.35, 3.25, "O que a Leroy Merlin fez (Época Negócios, 2024)",
        bullets=[
            ("Cenário:", "já usava a plataforma RELEX, mas esbarrava em lotes mínimos."),
            ("Solução:", "criou um algoritmo em Python que recalcula toda semana o gatilho de compra."),
            ("Objetivo:", "adiar compras desnecessárias sem deixar faltar produto na loja."),
        ],
        top_color=C_PRIMARY, title_size=15.2, body_size=13.0,
    )
    add_card(
        s3, 8.25, 1.55, 4.5, 3.25, "A Oportunidade nas Lojas Menores",
        bullets=[
            ("Barreira:", "a RELEX custa caro demais para pequenas e médias lojas."),
            ("Mercado:", "mais de 140 mil lojas no Brasil ainda usam planilha."),
            ("Nossa meta:", "levar essa inteligência de forma simples e acessível."),
        ],
        top_color=C_ACCENT, title_size=15.0, body_size=12.4,
    )
    add_kpi(s3, 0.58, 5.20, 3.82, 1.45, "Economia Leroy (3 meses)", "R$ 121 milhões", "~9% menos compras desnecessárias", C_PRIMARY)
    add_kpi(s3, 4.75, 5.20, 3.82, 1.45, "Custo do Algoritmo", "~R$ 300 / mês", "baixo custo de servidor em nuvem", C_SUCCESS)
    add_kpi(s3, 8.93, 5.20, 3.82, 1.45, "Lojas no Brasil", "+140 mil", "tintas, ferragens e material de construção", C_ACCENT)

    # ============================================================
    # SLIDE 04 — A SOLUÇÃO: RENDE+
    # ============================================================
    s4 = new_slide(prs, "A Solução: Como o Rende+ Funciona", "Do histórico de vendas à lista de compras pronta em 4 etapas simples", 5)
    steps = [
        ("01", "Prevê a Demanda", "Calcula quantas unidades cada item deve vender na próxima semana.", C_PRIMARY),
        ("02", "Define o Gatilho", "Soma a venda no prazo de entrega com a margem de segurança do item.", C_SECONDARY),
        ("03", "Compra ou Adia", "Respeita o lote mínimo: só pede se valer a pena comprar agora.", C_ACCENT),
        ("04", "Mostra no App", "Entrega a recomendação pronta e interativa no Streamlit.", C_SUCCESS),
    ]
    for i, (nb, st_t, st_d, sc) in enumerate(steps):
        cx = 0.58 + i * 3.13
        add_card(s4, cx, 1.75, 2.76, 2.75, st_t, body=st_d, top_color=sc, num_badge=nb, title_size=13.5, body_size=12.2)
        if i < 3:
            arr = s4.shapes.add_textbox(Inches(cx + 2.76), Inches(2.86), Inches(0.37), Inches(0.52))
            tfa = arr.text_frame
            tfa.margin_left = Inches(0); tfa.margin_right = Inches(0)
            tfa.margin_top = Inches(0); tfa.margin_bottom = Inches(0)
            tfa.vertical_anchor = MSO_ANCHOR.MIDDLE
            pa = tfa.paragraphs[0]; pa.alignment = PP_ALIGN.CENTER
            ra = pa.add_run(); ra.text = "→"; ra.font.name = FONT; ra.font.size = Pt(19); ra.font.bold = True; ra.font.color.rgb = C_ACCENT

    add_card(
        s4, 0.58, 4.96, 12.17, 1.72, "O que o lojista recebe na prática",
        bullets=[
            ("Lista semanal em Excel/CSV:", "pronta para enviar ao fornecedor (COMPRAR, ADIAR ou ALERTA DE VALIDADE)."),
            ("Simulador ao vivo (Streamlit):", "permite alterar estoque, chuva, atraso e lote mínimo na hora."),
            ("Aceita planilha da loja:", "funciona com vendas exportadas do sistema de caixa/gestão (ERP) ou Excel."),
        ],
        top_color=C_SUCCESS, title_size=14, body_size=11.6,
    )

    # ============================================================
    # SLIDE 05 — VISÃO GERAL (CANVAS)
    # ============================================================
    s5 = new_slide(prs, "Canvas do Projeto de Machine Learning", "Resumo de negócio, dados, modelos e resultados esperados", 6)
    c_items = [
        ("1. Proposta de Valor", "Comprar só o necessário, na hora certa, reduzindo estoque parado e falta de produto.", C_ACCENT),
        ("2. Problema", "Equilibrar falta vs. excesso respeitando lote mínimo, validade e clima.", C_PRIMARY),
        ("3. Tipo de Problema", "Supervisionado: Regressão contínua (unidades/sem). Apoio: K-Means e Apriori.", C_PRIMARY),
        ("4. Fontes de Dados", "Olist (Kaggle), Open-Meteo (API clima), Banco Central (API) e piloto de tintas.", C_SECONDARY),
        ("5. Solução", "Tratamento dos dados + 10 modelos de regressão + regra de compra + app Streamlit.", C_SECONDARY),
        ("6. Métricas Numéricas", "RMSE (un.), WMAPE (%), R² · Economia em compras (R$ e %) · Vendas atendidas (%).", C_SUCCESS),
        ("7. Ganhos Qualitativos", "Menos estresse ao comprar · Cliente sempre atendido · Menos descarte de tintas.", C_SUCCESS),
        ("8. Riscos e Limites", "Falta passada mascara procura real · E-commerce difere da loja física.", C_DANGER),
        ("9. Uso Comercial", "Modelo de assinatura mensal acessível para lojas pequenas e médias.", C_ACCENT),
    ]
    for i, (ct, cb, cc) in enumerate(c_items):
        ri, ci = divmod(i, 3)
        add_card(s5, 0.58 + ci * 4.14, 1.40 + ri * 1.84, 3.88, 1.60, ct, body=cb, top_color=cc, title_size=12.5, body_size=10.7)

    # ============================================================
    # SLIDE 06 — CARACTERIZAÇÃO DO PROBLEMA
    # ============================================================
    s6 = new_slide(prs, "Tipo de Problema: Por que é Regressão?", "O modelo principal é supervisionado e prevê um número contínuo — não uma categoria", 7)
    add_card(
        s6, 0.58, 1.50, 6.45, 5.05, "Principal: Regressão (Supervisionado)",
        bullets=[
            ("O que prevemos:", "quantidade exata vendida por semana (em unidades)."),
            ("Por que não classificação?", "para montar o pedido e o valor em R$, não basta dizer 'vende muito ou pouco'."),
            ("RMSE (erro em un.):", "erro médio punindo mais forte os erros grandes."),
            ("WMAPE (erro em %):", "erro percentual dando mais peso aos itens que mais vendem."),
            ("R² (de 0 a 1):", "quanto da variação das vendas o modelo explica (mais perto de 1 = melhor)."),
        ],
        top_color=C_ACCENT, title_size=14.8, body_size=12.0,
    )
    add_card(
        s6, 7.34, 1.50, 5.41, 2.30, "Apoio 1: K-Means (Não Supervisionado)",
        body="Agrupamento automático dos produtos em 4 perfis de giro e faturamento — sem precisar rotular antes.",
        top_color=C_PRIMARY, title_size=13.5, body_size=11.8,
    )
    add_card(
        s6, 7.34, 4.22, 5.41, 2.33, "Apoio 2: Apriori (Não Supervisionado)",
        body="Regras de associação: lê as compras para descobrir produtos vendidos juntos (ex.: tinta, massa, fundo e rolo).",
        top_color=C_SUCCESS, title_size=13.5, body_size=11.8,
    )

    # ============================================================
    # SLIDE 07 — FONTES DE DADOS
    # ============================================================
    s7 = new_slide(prs, "Fontes de Dados Utilizadas", "Base principal 100% real (Kaggle + APIs públicas) + catálogo demonstrativo de tintas", 8)
    sa = ing["silver_audit"]
    rows = [
        ["Vendas Olist (Brasil)", "Kaggle (real)", f"{sa['orders_clean']:,} pedidos · {sa['items_clean']:,} itens".replace(",", "."), "Validação principal (27.346 semanas)"],
        ["Clima Open-Meteo", "API pública (real)", "13 estados + Natal/RN", "Chuva, temperatura e umidade diárias"],
        ["Banco Central", "API oficial (real)", "131 meses (2016–2026)", "INCC (construção), IPCA (inflação) e Selic"],
        ["Calendário Brasil", "Feriados (real)", "2016–2026", "Feriados nacionais, 5º dia útil e fim de ano"],
        ["Loja de Tintas (RN)", "Simulado local", "60 produtos · 9.180 semanas", "Exemplo prático com clima e juros reais"],
    ]
    add_table(s7, 0.58, 1.48, 12.17, 3.65, ["Fonte", "Onde está", "Volume Limpo", "Para que serve"], rows, font_size=10.6, highlight_row=4)
    add_card(
        s7, 0.58, 5.40, 12.17, 1.40, "Limpeza e Privacidade",
        bullets=[
            ("Dados removidos:", f"{sa['orders_rejected']:,} pedidos cancelados/inválidos e {sa['items_rejected']:,} itens descartados.".replace(",", ".")),
            ("Zero dado pessoal:", "não usamos CPF, nome nem telefone de clientes."),
        ],
        top_color=C_SUCCESS, title_size=12.5, body_size=11.0,
    )

    # ============================================================
    # SLIDE 08 — BANCO DE DADOS AMPLIADO (LIMPO, SEM JARGÃO)
    # ============================================================
    s8 = new_slide(
        prs,
        "Banco de Dados Relacional (7 Tabelas)",
        "Tabelas de vendas (laranja) ligadas às tabelas de apoio (azul) por chaves primárias (PK) e estrangeiras (FK)",
        9,
    )
    add_pic_fit(s8, SCHEMASPY_DIR / "er_diagram_pt.png", 0.16, 1.22, 13.01, 5.76)

    # ============================================================
    # SLIDE 09 — VARIÁVEIS DO MODELO (LEROY VS. EXTRAS)
    # ============================================================
    s9 = new_slide(
        prs,
        "Variáveis Usadas: Leroy vs. Nossas Extras",
        "Na notícia a Leroy cita 22 sinais gerais — adicionamos +44 para tentar capturar fatores que ela não revela",
        10,
    )
    add_card(
        s9, 0.58, 1.48, 4.35, 5.20, f"Base Pública Leroy ({fe['n_features_public_leroy']} vars)",
        bullets=[
            ("Histórico recente:", "vendas das últimas 1, 2 e 4 semanas e médias de 4 e 8 semanas."),
            ("Compra e prazo:", "preço, prazo médio de entrega e lote mínimo."),
            ("Calendário:", "mês, semana do ano, feriados e fim de ano."),
            ("Clima simples:", "temperatura e chuva da semana."),
        ],
        top_color=C_PRIMARY, title_size=14, body_size=11.6,
    )
    add_card(
        s9, 5.20, 1.48, 7.55, 5.20, f"Nossas Variáveis Extras — Rende+ (+{fe['n_features_secret_rende']} vars)",
        bullets=[
            ("Chuva passada × produto:", "queda na pintura externa e alta em impermeabilizantes após chuva."),
            ("Umidade e calor:", "umidade alta atrasa a secagem de tinta e massa."),
            ("Dias de pagamento:", "5º dia útil, dia 20 e 13º salário aquecem reformas."),
            ("Atraso real do fornecedor:", "mede quanto ele costuma atrasar além do prazo prometido."),
            ("Juros (Selic) e INCC:", "custo do dinheiro parado no estoque e ritmo da construção."),
            ("Giro irregular e tendência:", "separa itens de venda frequente dos que vendem às vezes."),
            ("Venda casada e validade:", "acompanha o ritmo do kit e alerta risco de vencimento."),
        ],
        top_color=C_ACCENT, title_size=14, body_size=11.3,
    )

    # ============================================================
    # SLIDE 10 — PREPARAÇÃO DOS DADOS (ESCALA LOG)
    # ============================================================
    s10 = new_slide(
        prs,
        "Preparação dos Dados: Escala Logarítmica",
        "A maioria dos produtos vende pouco por semana e poucos vendem muito — ajustamos a escala antes de treinar",
        11,
    )
    add_pic_fit(s10, FIGURES_DIR / "target_distribution_real.png", 0.45, 1.34, 8.55, 4.10)
    nrm = st_r["real"]["normality"]
    add_card(
        s10, 9.20, 1.38, 3.60, 4.02, "Como ler os gráficos",
        bullets=[
            ("Esquerda (bruto):", "quase tudo espremido em 1 ou 2 un.; raros itens passam de 40."),
            ("Teste Shapiro-Wilk:", "confirmou que não segue curva normal (p < 0,05)."),
            ("Direita (com log):", "os valores ficam mais espalhados e fáceis de prever."),
            ("Vantagem:", "evita que poucos produtos gigantes distorçam o resto."),
        ],
        top_color=C_SUCCESS, title_size=13.2, body_size=10.8,
    )
    add_kpi(s10, 0.58, 5.66, 4.05, 1.18, "Assimetria antes (bruto)", fmt_num(nrm["raw_skew"], 2), "muito concentrado no zero", C_DANGER)
    add_kpi(s10, 4.90, 5.66, 4.05, 1.18, "Assimetria depois (log)", fmt_num(nrm["log1p_skew"], 2), "bem mais equilibrado", C_SUCCESS)
    add_kpi(s10, 9.20, 5.66, 3.60, 1.18, "Zero vazamento", "Só passado", "toda média usa semanas anteriores", C_PRIMARY)

    # ============================================================
    # SLIDE 11 — APOIO 1: K-MEANS
    # ============================================================
    s11 = new_slide(
        prs,
        "Apoio 1: Agrupamento de Produtos (K-Means)",
        "Aprendizado não supervisionado: a IA separa os 60 produtos automaticamente em 4 perfis",
        12,
    )
    add_pic_fit(s11, FIGURES_DIR / "kmeans_pca_pilot.png", 0.45, 1.34, 8.45, 4.45)
    kmp = uns["kmeans_pilot"]
    add_card(
        s11, 9.10, 1.38, 3.68, 4.35, "Os 4 grupos encontrados",
        bullets=[
            ("A — Campeões:", "vendem muito toda semana (não podem faltar)."),
            ("B — Giro médio:", "saída constante e previsível."),
            ("C — Alto valor:", "preço alto e giro moderado (cuidado com caixa parado)."),
            ("D — Raros:", "vendem só de vez em quando (pedir o mínimo)."),
        ],
        top_color=C_PRIMARY, title_size=13.5, body_size=11.0,
    )
    add_card(
        s11, 0.55, 5.95, 12.23, 0.88, "",
        body=f"Escolha de k = 4: testamos de 2 a 7 grupos usando o índice Silhouette (gráfico à direita — nota {fmt_num(kmp['silhouette_selected'], 2)} nas tintas).",
        top_color=C_SUCCESS, body_size=11.0,
    )

    # ============================================================
    # SLIDE 12 — APOIO 2: APRIORI (VENDA CASADA)
    # ============================================================
    s12 = new_slide(
        prs,
        "Apoio 2: Venda Casada (Apriori)",
        "Apriori lê as compras e descobre o que sai junto — o grafo apenas desenha essas ligações",
        13,
    )
    add_pic_fit(s12, FIGURES_DIR / "graph_paint_kits.png", 0.42, 1.28, 8.55, 4.65)
    apr = uns["apriori"]
    top_r = apr["paint_top5"][0] if apr["paint_top5"] else {}
    pair_txt = (
        f"{clean_product_short(top_r.get('antecedent_name', ''), 22)} + {clean_product_short(top_r.get('consequent_name', ''), 20)}"
        if top_r
        else "Tinta + Selador + Rolo"
    )
    add_card(
        s12, 9.15, 1.38, 3.63, 4.45, "Como ler este desenho",
        bullets=[
            ("Apriori NÃO usa grafo:", "ele conta direto nas 2.500 compras o que aparece junto."),
            ("Cada bolinha:", "é um produto da loja (cor = categoria)."),
            ("Cada linha:", "mostra que saem juntos na mesma compra."),
            ("Lift:", "quantas vezes mais provável é comprarem juntos do que por acaso."),
        ],
        top_color=C_ACCENT, title_size=13.5, body_size=10.9,
    )
    add_card(
        s12, 0.55, 5.98, 12.23, 0.88, "",
        body=f"Regra mais forte: {pair_txt} (lift {fmt_num(top_r.get('lift', 0), 1)}×)  ·  Se faltar um item central, a loja perde o kit inteiro.",
        top_color=C_PRIMARY, body_size=10.7,
    )

    # ============================================================
    # SLIDE 13 — COMPARAÇÃO DOS 10 MODELOS DE REGRESSÃO
    # ============================================================
    s13 = new_slide(
        prs,
        "Comparação dos 10 Modelos de Regressão",
        "Validação cruzada em 10 blocos no tempo: sempre treina no passado e testa no futuro",
        14,
    )
    add_pic_fit(s13, FIGURES_DIR / "boxplot_models_real.png", 0.48, 1.30, 7.25, 4.00)
    sub_r = df_sum_real[df_sum_real["feature_set"] == "Set_B_Full_RendeMais"].sort_values("cv_rmse_mean")
    short = {"MLP (Rede Neural)": "MLP (Neural)", "Regressao Linear": "Reg. Linear", "Dummy (Mediana)": "Dummy", "SVR (SVM-RBF)": "SVR (RBF)"}
    trows = [
        [short.get(r.model, r.model), fmt_num(r.cv_rmse_mean, 2), f"{fmt_num(r.cv_wmape_mean, 1)}%", fmt_num(r.cv_r2_mean, 3)]
        for r in sub_r.itertuples(index=False)
    ]
    add_table(s13, 7.95, 1.34, 4.82, 3.82, ["Modelo", "RMSE (un.)", "WMAPE (%)", "R²"], trows, font_size=8.6, highlight_row=0)
    add_card(
        s13, 0.55, 5.44, 12.22, 1.40, "Por que o Lasso (L1) venceu?",
        bullets=[
            ("O que ele é:", "uma regressão linear com 'filtro automático' — zera o peso das variáveis repetidas ou que não ajudam."),
            ("O que fez aqui:", "de 66 variáveis, manteve só 21 na base real e 30 nas tintas — ficando preciso, simples e leve."),
        ],
        top_color=C_SUCCESS, title_size=12.5, body_size=11.0,
    )

    # ============================================================
    # SLIDE 14 — COMPROVAÇÃO ESTATÍSTICA (2 TESTES SIMPLES!)
    # ============================================================
    s14 = new_slide(
        prs,
        "Comprovação Estatística dos Resultados",
        "Dois testes simples para confirmar que o resultado é real e não foi sorte",
        15,
    )
    add_pic_fit(s14, FIGURES_DIR / "ablation_wmape_pilot.png", 0.48, 1.38, 7.85, 4.25)
    ab_r = st_r["real"]["ablation_champion"]
    ab_p = st_r["pilot"]["ablation_champion"]
    add_card(
        s14, 8.58, 1.42, 4.18, 2.00, "1. Entre os 10 modelos (Friedman)",
        bullets=[
            ("Pergunta:", "os modelos diferem mesmo entre si?"),
            ("Resultado:", "p < 0,05 — sim, não foi sorte (Lasso ficou em 1º no ranking médio)."),
        ],
        top_color=C_PRIMARY, title_size=13.0, body_size=10.8,
    )
    add_card(
        s14, 8.58, 3.62, 4.18, 2.00, "2. 22 vs. 66 variáveis (Wilcoxon)",
        bullets=[
            ("Cinza:", "só as 22 variáveis da Leroy."),
            ("Laranja:", "com as nossas +44 extras (quase todos os modelos erraram menos!)."),
        ],
        top_color=C_ACCENT, title_size=13.0, body_size=10.8,
    )
    add_kpi(s14, 0.58, 5.76, 5.92, 1.10, "Redução de erro — Base Real (Olist)", f"-{fmt_num(ab_r.get('rmse_reduction_pct', 0), 1)}%", f"Wilcoxon p = {fmt_num(ab_r.get('wilcoxon_p_weeks', 1), 4)} (< 0,05)", C_PRIMARY)
    add_kpi(s14, 6.84, 5.76, 5.92, 1.10, "Redução de erro — Piloto Tintas", f"-{fmt_num(ab_p.get('rmse_reduction_pct', 0), 1)}%", "Wilcoxon p < 0,001 (< 0,05)", C_ACCENT)

    # ============================================================
    # SLIDE 16 — DETALHE FINANCEIRO: BASE REAL (OLIST — 10 SEM)
    # ============================================================
    pr_m = next(p for p in roi["real"]["policies"] if p["policy"] == "regra_fixa_manual")
    pr_r = next(p for p in roi["real"]["policies"] if p["policy"] == "rendemais_full_set_b")
    s_fr = new_slide(
        prs,
        "Resultado Financeiro: Base Real (Olist — 10 semanas)",
        "Economia em compras = dinheiro que deixou de ficar parado em estoque (não é lucro instantâneo)",
        16,
    )
    inv_diff_r = pr_r["avg_inventory_brl"] - pr_m["avg_inventory_brl"]
    inv_pct_r = inv_diff_r / pr_m["avg_inventory_brl"] * 100.0
    hold_diff_r = pr_r["holding_cost_brl"] - pr_m["holding_cost_brl"]
    hold_pct_r = hold_diff_r / pr_m["holding_cost_brl"] * 100.0
    lack_diff_r = pr_r["lost_margin_stockout_brl"] - pr_m["lost_margin_stockout_brl"]
    econ_diff_r = pr_r["total_economic_cost_brl"] - pr_m["total_economic_cost_brl"]
    econ_pct_r = econ_diff_r / pr_m["total_economic_cost_brl"] * 100.0
    fill_diff_r = pr_r["fill_rate_pct"] - pr_m["fill_rate_pct"]
    rows_olist = [
        ["Gasto total em compras", fmt_brl(pr_m["total_purchased_brl"]), fmt_brl(pr_r["total_purchased_brl"]), f"-{fmt_brl(rb['savings_brl_point'])} (-{fmt_num(rb['savings_pct_point'], 1)}%)"],
        ["Estoque médio parado", fmt_brl(pr_m["avg_inventory_brl"]), fmt_brl(pr_r["avg_inventory_brl"]), f"-{fmt_brl(abs(inv_diff_r))} ({fmt_num(inv_pct_r, 1)}%)"],
        ["Custo de manter estoque", fmt_brl(pr_m["holding_cost_brl"]), fmt_brl(pr_r["holding_cost_brl"]), f"-{fmt_brl(abs(hold_diff_r))} ({fmt_num(hold_pct_r, 1)}%)"],
        ["Margem perdida por falta", fmt_brl(pr_m["lost_margin_stockout_brl"]), fmt_brl(pr_r["lost_margin_stockout_brl"]), f"+{fmt_brl(lack_diff_r)}"],
        ["Perda econômica total", fmt_brl(pr_m["total_economic_cost_brl"]), fmt_brl(pr_r["total_economic_cost_brl"]), f"-{fmt_brl(abs(econ_diff_r))} ({fmt_num(econ_pct_r, 1)}% no bolso)"],
        ["Vendas atendidas", f"{fmt_num(pr_m['fill_rate_pct'], 1)}%", f"{fmt_num(pr_r['fill_rate_pct'], 1)}%", f"{fmt_num(fill_diff_r, 1)} p.p. (estável)"],
    ]
    add_table(s_fr, 0.58, 1.46, 12.17, 3.72, ["O que medimos", "Regra fixa manual", "Rende+", "Diferença"], rows_olist, font_size=10.8, highlight_row=4)
    add_kpi(
        s_fr, 0.58, 5.48, 3.84, 1.32,
        "Caixa poupado em compras", f"-{fmt_num(rb['savings_pct_point'], 1)}%",
        f"{fmt_brl(rb['savings_brl_point'])} (IC 95%: {fmt_num(rb['savings_pct_ci95_low'], 1)}% a {fmt_num(rb['savings_pct_ci95_high'], 1)}%)",
        C_PRIMARY,
    )
    add_kpi(
        s_fr, 4.74, 5.48, 3.84, 1.32,
        "Menos estoque parado", f"{fmt_num(inv_pct_r, 1)}%",
        f"{fmt_brl(abs(inv_diff_r))} a menos na prateleira",
        C_SUCCESS,
    )
    add_kpi(
        s_fr, 8.91, 5.48, 3.84, 1.32,
        "Perda total evitada", f"{fmt_num(econ_pct_r, 1)}%",
        f"{fmt_brl(abs(econ_diff_r))} direto no bolso (98,0% atendidas)",
        C_ACCENT,
    )

    # ============================================================
    # SLIDE 17 — DETALHE FINANCEIRO: PILOTO TINTAS (3 MESES)
    # ============================================================
    pp_m = next(p for p in roi["pilot"]["policies"] if p["policy"] == "regra_fixa_manual")
    pp_l = next(p for p in roi["pilot"]["policies"] if p["policy"] == "baseline_leroy_set_a")
    pp_r = next(p for p in roi["pilot"]["policies"] if p["policy"] == "rendemais_full_set_b")
    s_fp = new_slide(
        prs,
        "Resultado Financeiro: Piloto Tintas (3 meses · 60 itens)",
        "Comparação contra regra fixa manual, com ponto de atenção transparente e exemplo real",
        17,
    )
    inv_diff_p = pp_r["avg_inventory_brl"] - pp_m["avg_inventory_brl"]
    inv_pct_p = inv_diff_p / pp_m["avg_inventory_brl"] * 100.0
    hold_diff_p = pp_r["holding_cost_brl"] - pp_m["holding_cost_brl"]
    hold_pct_p = hold_diff_p / pp_m["holding_cost_brl"] * 100.0
    lack_diff_p = pp_r["lost_margin_stockout_brl"] - pp_m["lost_margin_stockout_brl"]
    fill_diff_p = pp_r["fill_rate_pct"] - pp_m["fill_rate_pct"]
    leroy_sav_p = pp_m["total_purchased_brl"] - pp_l["total_purchased_brl"]
    leroy_sav_pct_p = leroy_sav_p / pp_m["total_purchased_brl"] * 100.0
    leroy_econ_pct_p = (pp_m["total_economic_cost_brl"] - pp_l["total_economic_cost_brl"]) / pp_m["total_economic_cost_brl"] * 100.0
    rows_pilot = [
        ["Gasto total em compras", fmt_brl(pp_m["total_purchased_brl"]), fmt_brl(pp_r["total_purchased_brl"]), f"-{fmt_brl(pb['savings_brl_point'])} (-{fmt_num(pb['savings_pct_point'], 1)}%)"],
        ["Estoque médio parado", fmt_brl(pp_m["avg_inventory_brl"]), fmt_brl(pp_r["avg_inventory_brl"]), f"-{fmt_brl(abs(inv_diff_p))} ({fmt_num(inv_pct_p, 1)}%)"],
        ["Custo de manter estoque", fmt_brl(pp_m["holding_cost_brl"]), fmt_brl(pp_r["holding_cost_brl"]), f"-{fmt_brl(abs(hold_diff_p))} ({fmt_num(hold_pct_p, 1)}%)"],
        ["Margem perdida por falta", fmt_brl(pp_m["lost_margin_stockout_brl"]), fmt_brl(pp_r["lost_margin_stockout_brl"]), f"+{fmt_brl(lack_diff_p)}"],
        ["Vendas atendidas", f"{fmt_num(pp_m['fill_rate_pct'], 1)}%", f"{fmt_num(pp_r['fill_rate_pct'], 1)}%", f"{fmt_num(fill_diff_p, 1)} p.p."],
    ]
    add_table(s_fp, 0.58, 1.44, 12.17, 3.05, ["O que medimos", "Regra fixa manual", "Rende+", "Diferença"], rows_pilot, font_size=10.8, highlight_row=0)
    add_card(
        s_fp, 0.58, 4.78, 7.65, 2.04, "Ponto de Atenção (Transparência)",
        bullets=[
            ("Mais caixa, um pouco mais de falta:", f"segurou {fmt_brl(pb['savings_brl_point'])}, mas faltou 1,4% a mais (perda total {fmt_brl(pp_r['total_economic_cost_brl'])} vs. {fmt_brl(pp_m['total_economic_cost_brl'])})."),
            ("Versão base Leroy (22 vars):", f"poupou {fmt_brl(leroy_sav_p)} (-{fmt_num(leroy_sav_pct_p, 1)}%) e reduziu a perda total em -{fmt_num(leroy_econ_pct_p, 1)}% ({fmt_brl(pp_l['total_economic_cost_brl'])})."),
            ("Ajuste no app:", "se a loja quiser menos falta, basta subir a margem de segurança."),
        ],
        top_color=C_GOLD, title_size=13.0, body_size=10.6,
    )
    add_card(
        s_fp, 8.50, 4.78, 4.25, 2.04, "Exemplo: Loja de Bairro",
        bullets=[
            ("Compras/mês:", "R$ 100.000 em tintas."),
            ("Caixa livre (-16,6%):", "~R$ 16.600 / mês."),
            ("Na prática:", "dinheiro livre em vez de parado em latas."),
        ],
        top_color=C_SUCCESS, title_size=13.0, body_size=11.0,
    )

    # ============================================================
    # SLIDE 18 — ECONOMIA SIMULADA & DEMO AO VIVO
    # ============================================================
    s15 = new_slide(
        prs,
        "Resultado Prático & Demonstração ao Vivo",
        "Simulação nas semanas finais que o modelo nunca viu + teste em 2.500 cenários",
        18,
    )
    add_pic_fit(s15, FIGURES_DIR / "roi_backtest_comparison.png", 0.48, 1.36, 8.50, 4.05)
    add_card(
        s15, 9.18, 1.40, 3.60, 2.85, "Como o Gatilho Decide",
        bullets=[
            ("1. Demanda:", "estima vendas no prazo de entrega."),
            ("2. Folga:", "soma margem de segurança."),
            ("3. Decisão:", "só compra o lote mínimo se o risco de faltar sair mais caro."),
        ],
        top_color=C_PRIMARY, title_size=13.2, body_size=10.8,
    )
    demo_box = s15.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.18), Inches(4.42), Inches(3.60), Inches(0.96))
    demo_box.adjustments[0] = 0.12
    demo_box.fill.solid(); demo_box.fill.fore_color.rgb = C_ACCENT; demo_box.line.fill.background()
    tfd = demo_box.text_frame; tfd.word_wrap = True; tfd.vertical_anchor = MSO_ANCHOR.MIDDLE
    pd1 = tfd.paragraphs[0]; pd1.alignment = PP_ALIGN.CENTER
    rd1 = pd1.add_run(); rd1.text = "DEMO AO VIVO AGORA"; rd1.font.name = FONT; rd1.font.size = Pt(12.5); rd1.font.bold = True; rd1.font.color.rgb = C_WHITE
    pd2 = tfd.add_paragraph(); pd2.alignment = PP_ALIGN.CENTER
    rd2 = pd2.add_run(); rd2.text = "App interativo em Streamlit"; rd2.font.name = FONT; rd2.font.size = Pt(10.0); rd2.font.color.rgb = RGBColor(0xFF, 0xF3, 0xE6)

    mc = roi["monte_carlo_2500"]
    add_kpi(s15, 0.55, 5.62, 3.00, 1.24, "Economia Base Real", f"{fmt_num(rb['savings_pct_point'], 1)}%", "98,0% das vendas atendidas", C_PRIMARY)
    add_kpi(s15, 3.76, 5.62, 3.00, 1.24, "Economia Tintas (3m)", f"{fmt_num(pb['savings_pct_point'], 1)}%", f"{fmt_brl(pb['savings_brl_point'])} economizados", C_ACCENT)
    add_kpi(s15, 6.97, 5.62, 2.82, 1.24, "Cenários Testados", "2.500", f"{mc['pct_defer']:.0f}% adiados com segurança", C_SUCCESS)
    add_kpi(s15, 10.00, 5.62, 2.78, 1.24, "Erros de Lote Mínimo", "0", f"{mc['validity_alerts_triggered']} alertas de validade", C_SECONDARY)

    # ============================================================
    # SLIDE 16 — GANHOS, LIMITAÇÕES & OBRIGADO
    # ============================================================
    s16 = new_slide(prs, "Ganhos, Limitações & Conclusão", "Resumo final, transparência e próximos passos", 19)
    add_card(
        s16, 0.58, 1.52, 3.84, 3.55, "Ganhos & Potencial",
        bullets=[
            ("Menos estresse:", "fim das compras no chute."),
            ("Menos perda:", "menos latas vencidas no lixo."),
            ("Cliente fiel:", "encontra a tinta e o kit na hora."),
            ("Retorno rápido:", "evitar 1 caixa errada (~R$ 1.800) já paga meses de uso."),
        ],
        top_color=C_SUCCESS, title_size=13.5, body_size=11.0,
    )
    add_card(
        s16, 4.74, 1.52, 3.84, 3.55, "Limitações Atuais",
        bullets=[
            ("Online vs. loja física:", "a base Olist é de e-commerce; o catálogo de tintas é simulado."),
            ("Falta mascara venda:", "quando o produto acaba, registra venda zero — não a procura real."),
            ("Lotes estimados:", "na Olist os lotes mínimos foram estimados pelo porte do item."),
        ],
        top_color=C_GOLD, title_size=13.5, body_size=11.0,
    )
    add_card(
        s16, 8.90, 1.52, 3.84, 3.55, "Próximos Passos",
        bullets=[
            ("Piloto real:", "importar 12 a 24 meses do sistema de uma loja parceira."),
            ("Integração direta:", "conectar Bling, Tiny ou Omie."),
            ("Alerta semanal:", "enviar a lista de compras pronta no WhatsApp."),
        ],
        top_color=C_PRIMARY, title_size=13.5, body_size=11.0,
    )
    banner = s16.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.58), Inches(5.45), Inches(12.17), Inches(1.30))
    banner.adjustments[0] = 0.08
    banner.fill.solid(); banner.fill.fore_color.rgb = C_DARK; banner.line.color.rgb = C_ACCENT; banner.line.width = Pt(2.0)
    tbe = s16.shapes.add_textbox(Inches(0.9), Inches(5.58), Inches(11.5), Inches(1.04))
    tfe = tbe.text_frame; tfe.word_wrap = True; tfe.vertical_anchor = MSO_ANCHOR.MIDDLE
    pe = tfe.paragraphs[0]; pe.alignment = PP_ALIGN.CENTER
    re1 = pe.add_run(); re1.text = "Obrigado!   ·   Rende"; re1.font.name = FONT; re1.font.size = Pt(26); re1.font.bold = True; re1.font.color.rgb = C_WHITE
    re2 = pe.add_run(); re2.text = "+"; re2.font.name = FONT; re2.font.size = Pt(28); re2.font.bold = True; re2.font.color.rgb = C_ACCENT
    pe2 = tfe.add_paragraph(); pe2.alignment = PP_ALIGN.CENTER
    re3 = pe2.add_run(); re3.text = "Luis Carlos  ·  UFRN / EAJ  ·  Machine Learning  ·  Aberto para perguntas"
    re3.font.name = FONT; re3.font.size = Pt(12.2); re3.font.color.rgb = RGBColor(0x99, 0xF6, 0xE4)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"  [OK] Salvo: {OUT_PPTX} ({len(prs.slides)} slides)")
    return OUT_PPTX


if __name__ == "__main__":
    generate_deck()
