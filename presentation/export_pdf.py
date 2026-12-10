"""Converte presentation/Apresentacao_RendeMais.pptx diretamente em PDF 16:9 (18 paginas) com alta fidelidade.

Prioridade:
  1. LibreOffice (`soffice --headless --convert-to pdf`) se instalado
  2. Leitura direta de cada slide/shape/tabela/imagem do .pptx -> HTML 16:9 exato -> Edge/Chrome headless --print-to-pdf
"""
from __future__ import annotations

import base64
import html
import shutil
import subprocess
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parent.parent
PPTX_PATH = ROOT / "presentation" / "Apresentacao_RendeMais.pptx"
PDF_PATH = ROOT / "presentation" / "Apresentacao_RendeMais.pdf"


def _rgb_css(color_obj, default: str = "transparent") -> str:
    try:
        if color_obj is None:
            return default
        rgb = color_obj.rgb
        if rgb is None:
            return default
        return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    except Exception:
        return default


def _align_css(al) -> str:
    return {
        PP_ALIGN.CENTER: "center",
        PP_ALIGN.RIGHT: "right",
        PP_ALIGN.JUSTIFY: "justify",
    }.get(al, "left")


def _valign_css(va) -> str:
    return {
        MSO_ANCHOR.MIDDLE: "center",
        MSO_ANCHOR.BOTTOM: "flex-end",
    }.get(va, "flex-start")


def _render_text_frame(tf) -> str:
    parts = []
    for p in tf.paragraphs:
        al = _align_css(p.alignment)
        sb = p.space_before.pt if p.space_before is not None else 0
        sa = p.space_after.pt if p.space_after is not None else 0
        runs_html = []
        if p.runs:
            for r in p.runs:
                txt = html.escape(r.text).replace("\n", "<br/>")
                sz = f"{r.font.size.pt:.1f}pt" if r.font.size is not None else "10pt"
                fw = "700" if r.font.bold else "400"
                fs = "italic" if r.font.italic else "normal"
                col = _rgb_css(r.font.color, "#1e293b")
                ff = html.escape(r.font.name or "Segoe UI")
                runs_html.append(
                    f"<span style='font-family:\"{ff}\",Segoe UI,Arial,sans-serif;"
                    f"font-size:{sz};font-weight:{fw};font-style:{fs};color:{col};'>{txt}</span>"
                )
        else:
            txt = html.escape(p.text).replace("\n", "<br/>")
            if txt:
                runs_html.append(f"<span>{txt}</span>")
        inner = "".join(runs_html) if runs_html else "&nbsp;"
        parts.append(
            f"<div style='text-align:{al};margin-top:{sb:.1f}pt;margin-bottom:{sa:.1f}pt;line-height:1.22;'>{inner}</div>"
        )
    return "".join(parts)


def pptx_to_html(pptx_path: Path) -> str:
    prs = Presentation(str(pptx_path))
    sw = prs.slide_width.inches
    sh = prs.slide_height.inches
    slides_html = []

    for s in prs.slides:
        elems = []
        for sh_obj in s.shapes:
            x = sh_obj.left.inches
            y = sh_obj.top.inches
            w = sh_obj.width.inches
            h = sh_obj.height.inches
            pos = f"position:absolute;left:{x:.4f}in;top:{y:.4f}in;width:{w:.4f}in;height:{h:.4f}in;box-sizing:border-box;"

            if sh_obj.shape_type == MSO_SHAPE_TYPE.PICTURE:
                img = sh_obj.image
                b64 = base64.b64encode(img.blob).decode("ascii")
                mime = img.content_type or "image/png"
                elems.append(f"<img src='data:{mime};base64,{b64}' style='{pos}object-fit:fill;display:block;'/>")
                continue

            if sh_obj.has_table:
                tbl = sh_obj.table
                nrows = len(tbl.rows)
                row_h = h / max(nrows, 1)
                trs = []
                for ri, row in enumerate(tbl.rows):
                    tds = []
                    for ci, cell in enumerate(row.cells):
                        bg = "transparent"
                        try:
                            if cell.fill.type is not None:
                                bg = _rgb_css(cell.fill.fore_color, "transparent")
                        except Exception:
                            pass
                        va = "middle" if cell.vertical_anchor == MSO_ANCHOR.MIDDLE else "top"
                        content = _render_text_frame(cell.text_frame)
                        tds.append(
                            f"<td style='background:{bg};vertical-align:{va};padding:2.5pt 5pt;"
                            f"border:0.5pt solid #cbd5e1;overflow:hidden;'>{content}</td>"
                        )
                    trs.append(f"<tr style='height:{row_h:.4f}in;'>{''.join(tds)}</tr>")
                elems.append(
                    f"<table style='{pos}border-collapse:collapse;table-layout:fixed;'>{''.join(trs)}</table>"
                )
                continue

            # AutoShape / TextBox
            bg = "transparent"
            try:
                if sh_obj.fill.type is not None and (str(sh_obj.fill.type).endswith("SOLID (1)") or getattr(sh_obj.fill, "type", None) == 1):
                    bg = _rgb_css(sh_obj.fill.fore_color, "transparent")
            except Exception:
                pass

            border = "none"
            try:
                if sh_obj.line is not None and sh_obj.line.fill.type == 1:
                    lcol = _rgb_css(sh_obj.line.color, "#cbd5e1")
                    lw = sh_obj.line.width.pt if sh_obj.line.width is not None else 0.75
                    border = f"{lw:.2f}pt solid {lcol}"
            except Exception:
                pass

            radius = "0px"
            try:
                if "ROUNDED" in str(sh_obj.auto_shape_type):
                    adj = float(sh_obj.adjustments[0]) if len(sh_obj.adjustments) > 0 else 0.08
                    r_in = min(w, h) * min(max(adj, 0.02), 0.35)
                    radius = f"{r_in:.4f}in"
            except Exception:
                pass

            inner = ""
            flex_style = ""
            if sh_obj.has_text_frame and (sh_obj.text_frame.text.strip() != ""):
                tf = sh_obj.text_frame
                ml = tf.margin_left.inches if tf.margin_left is not None else 0.05
                mr = tf.margin_right.inches if tf.margin_right is not None else 0.05
                mt = tf.margin_top.inches if tf.margin_top is not None else 0.03
                mb = tf.margin_bottom.inches if tf.margin_bottom is not None else 0.03
                jc = _valign_css(tf.vertical_anchor)
                flex_style = f"display:flex;flex-direction:column;justify-content:{jc};padding:{mt:.3f}in {mr:.3f}in {mb:.3f}in {ml:.3f}in;"
                inner = _render_text_frame(tf)

            elems.append(
                f"<div style='{pos}background:{bg};border:{border};border-radius:{radius};{flex_style}overflow:hidden;'>{inner}</div>"
            )

        slides_html.append(
            f"<section class='slide' style='width:{sw:.4f}in;height:{sh:.4f}in;'>{''.join(elems)}</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8"/>
<title>Apresentacao Rende+</title>
<style>
  @page {{ size: {sw:.4f}in {sh:.4f}in; margin: 0; }}
  * {{ -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }}
  html, body {{ margin: 0; padding: 0; background: #fff; }}
  .slide {{ position: relative; overflow: hidden; page-break-after: always; break-after: page; }}
  .slide:last-child {{ page-break-after: auto; break-after: auto; }}
</style>
</head>
<body>
{''.join(slides_html)}
</body>
</html>"""


def export_pdf() -> Path:
    soffice = shutil.which("soffice")
    for cand in (
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    ):
        if not soffice and Path(cand).exists():
            soffice = cand

    if soffice:
        subprocess.check_call([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(PDF_PATH.parent), str(PPTX_PATH)])
        print(f"[PDF] Convertido via LibreOffice: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")
        return PDF_PATH

    browser_bin = None
    for cand in (
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ):
        if Path(cand).exists():
            browser_bin = cand
            break

    if not browser_bin:
        raise RuntimeError("Nenhum conversor encontrado (LibreOffice, Edge ou Chrome).")

    html_content = pptx_to_html(PPTX_PATH)
    with tempfile.TemporaryDirectory() as td:
        tmp_html = Path(td) / "slides.html"
        tmp_html.write_text(html_content, encoding="utf-8")
        cmd = [
            browser_bin,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--run-all-compositor-stages-before-draw",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            tmp_html.resolve().as_uri(),
        ]
        subprocess.check_call(cmd)
    print(f"[PDF] Convertido via {Path(browser_bin).name}: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")
    return PDF_PATH


if __name__ == "__main__":
    export_pdf()
