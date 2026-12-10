"""Gera documentacao relacional estilo SchemaSpy (SQL DDL + Diagrama ER HD + HTML)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches

from src.config import BRAND, FIGURES_DIR, SCHEMASPY_DIR, SQLITE_PATH


def generate_schemaspy_docs() -> Path:
    """Inspeciona o SQLite relacional (FKs reais) e gera DDL, diagrama ER PNG e index.html."""
    con = sqlite3.connect(str(SQLITE_PATH))
    tables = [
        r[0]
        for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
        ).fetchall()
    ]

    ddl_parts = ["-- Rende+ — Schema Relacional (Silver / Star Schema)\n"]
    table_meta: dict[str, dict] = {}
    fks: list[tuple[str, str, str, str]] = []

    for t in tables:
        sql = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?;", (t,)).fetchone()[0]
        ddl_parts.append(sql + ";\n")
        cols = con.execute(f"PRAGMA table_info('{t}');").fetchall()
        cnt = con.execute(f"SELECT COUNT(*) FROM '{t}';").fetchone()[0]
        fk_rows = con.execute(f"PRAGMA foreign_key_list('{t}');").fetchall()
        fk_cols = {r[3] for r in fk_rows}
        for r in fk_rows:
            fks.append((t, r[3], r[2], r[4]))
        table_meta[t] = {
            "count": cnt,
            "cols": [(c[1], c[2], bool(c[5]), c[1] in fk_cols) for c in cols],
        }
    con.close()

    (SCHEMASPY_DIR / "schema.sql").write_text("\n".join(ddl_parts), encoding="utf-8")

    # Diagrama ER em alta resolucao (matplotlib)
    fig, ax = plt.subplots(figsize=(14, 8.2), dpi=180)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    ax.text(
        0.3, 7.72,
        "Rende+ — Modelagem Relacional (Star Schema · Compativel com SchemaSpy)",
        fontsize=15, fontweight="bold", color=BRAND["primary"],
    )
    ax.text(
        0.3, 7.38,
        "7 tabelas com chaves primarias e estrangeiras ativas | SQLite / PostgreSQL (docker compose --profile schemaspy up)",
        fontsize=9.5, color=BRAND["muted"],
    )

    positions = {
        "dim_customers": (0.4, 4.4, 3.0, 2.3),
        "fact_orders": (4.6, 4.2, 3.3, 2.5),
        "fact_order_items": (9.2, 4.2, 3.3, 2.5),
        "dim_products": (9.2, 0.9, 3.3, 2.2),
        "dim_sellers": (4.6, 0.9, 3.3, 2.0),
        "dim_weather_daily": (0.4, 0.7, 3.3, 2.8),
        "dim_macro_monthly": (12.8, 0.9, 0.0, 0.0),  # reposicionado abaixo
    }
    positions = {
        "dim_customers": (0.35, 4.55, 3.1, 2.35),
        "fact_orders": (4.45, 4.45, 3.4, 2.45),
        "fact_order_items": (8.95, 4.45, 3.4, 2.45),
        "dim_weather_daily": (0.35, 0.65, 3.1, 3.15),
        "dim_macro_monthly": (4.15, 1.35, 2.75, 2.05),
        "dim_sellers": (7.55, 1.35, 2.75, 2.05),
        "dim_products": (10.85, 1.15, 2.8, 2.3),
    }

    centers = {}
    for t, (x, y, w, h) in positions.items():
        if t not in table_meta:
            continue
        is_fact = t.startswith("fact_")
        hdr_color = BRAND["accent"] if is_fact else BRAND["primary"]
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1",
            facecolor="white", edgecolor=hdr_color, linewidth=1.8,
        )
        ax.add_patch(box)
        hdr = patches.FancyBboxPatch(
            (x, y + h - 0.48), w, 0.48, boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=hdr_color, edgecolor=hdr_color, linewidth=1,
        )
        ax.add_patch(hdr)
        ax.text(x + 0.12, y + h - 0.27, f"{t}", color="white", fontsize=9.5, fontweight="bold", va="center")
        ax.text(
            x + w - 0.1, y + h - 0.27,
            f"{table_meta[t]['count']:,}", color="#FDEBD0" if is_fact else "#DCEEF5",
            fontsize=8, ha="right", va="center",
        )
        cur_y = y + h - 0.72
        for cname, ctype, is_pk, is_fk in table_meta[t]["cols"]:
            badge = "PK " if is_pk else ("FK " if is_fk else "   ")
            bcol = "#B45309" if is_pk else ("#0F766E" if is_fk else "#334155")
            ax.text(x + 0.10, cur_y, badge, fontsize=7.5, fontweight="bold", color=bcol, family="monospace")
            ax.text(x + 0.45, cur_y, cname[:24], fontsize=7.6, color="#1E293B")
            ax.text(x + w - 0.10, cur_y, ctype[:7], fontsize=6.8, color="#64748B", ha="right", family="monospace")
            cur_y -= 0.27
        centers[t] = (x + w / 2, y + h / 2, x, y, w, h)

    # Setas de chaves estrangeiras
    arrows = [
        ("fact_orders", "dim_customers", "customer_id"),
        ("fact_order_items", "fact_orders", "order_id"),
        ("fact_order_items", "dim_sellers", "seller_id"),
        ("fact_order_items", "dim_products", "product_id"),
    ]
    for src_t, dst_t, label in arrows:
        if src_t not in centers or dst_t not in centers:
            continue
        sx, sy, s_x, s_y, s_w, s_h = centers[src_t]
        dx, dy, d_x, d_y, d_w, d_h = centers[dst_t]
        if abs(sy - dy) < 0.5:
            p1 = (s_x, sy) if sx > dx else (s_x + s_w, sy)
            p2 = (d_x + d_w, dy) if sx > dx else (d_x, dy)
        else:
            p1 = (sx, s_y)
            p2 = (dx, d_y + d_h)
        ax.annotate(
            "", xy=p2, xytext=p1,
            arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color="#0F766E", lw=1.6),
        )
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        ax.text(mx, my + 0.08, label, fontsize=7, color="#0F766E", ha="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="#F0FDFA", ec="#99F6E4", lw=0.6))

    # Relacoes logicas temporais/geograficas (tracejadas)
    for src_t, dst_t, label in [
        ("dim_customers", "dim_weather_daily", "state + date"),
        ("fact_orders", "dim_macro_monthly", "year_month"),
    ]:
        sx, sy, s_x, s_y, s_w, s_h = centers[src_t]
        dx, dy, d_x, d_y, d_w, d_h = centers[dst_t]
        ax.annotate(
            "", xy=(dx, d_y + d_h), xytext=(sx, s_y),
            arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.2, ls="--"),
        )
        ax.text((sx + dx) / 2, (s_y + d_y + d_h) / 2, label, fontsize=6.8, color="#475569", ha="center",
                bbox=dict(boxstyle="round,pad=0.1", fc="#F1F5F9", ec="#CBD5E1", lw=0.5))

    er_path = SCHEMASPY_DIR / "er_diagram.png"
    fig.tight_layout()
    fig.savefig(er_path, dpi=180, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "er_diagram_schemaspy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # HTML compacto estilo SchemaSpy
    rows_html = ""
    for t, meta in table_meta.items():
        cols_str = ", ".join(f"<code>{c[0]}</code> ({c[1]})" for c in meta["cols"])
        rows_html += f"<tr><td><b>{t}</b></td><td style='text-align:right'>{meta['count']:,}</td><td>{len(meta['cols'])}</td><td>{cols_str}</td></tr>\n"
    html = f"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8"><title>Rende+ — SchemaSpy Docs</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:2rem;background:#f8fafc;color:#0f172a}}
table{{border-collapse:collapse;width:100%;background:#fff}}th,td{{border:1px solid #cbd5e1;padding:8px;font-size:13px}}
th{{background:#0F3D5E;color:#fff}}img{{max-width:100%;border:1px solid #cbd5e1;border-radius:8px}}</style></head>
<body><h1>Rende+ — Documentação de Esquema Relacional (SchemaSpy)</h1>
<p>Diagrama ER e dicionário gerados diretamente das chaves primárias e estrangeiras do banco relacional.</p>
<img src="er_diagram.png" alt="Diagrama ER Rende+"/>
<h2>Tabelas ({len(table_meta)})</h2>
<table><tr><th>Tabela</th><th>Registros</th><th>Colunas</th><th>Campos</th></tr>{rows_html}</table>
<p><i>Para gerar o portal Java completo no PostgreSQL: <code>docker compose --profile core --profile schemaspy up</code></i></p>
</body></html>"""
    (SCHEMASPY_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"  [SchemaSpy] Diagrama ER e docs salvos em {SCHEMASPY_DIR}")
    return er_path


if __name__ == "__main__":
    generate_schemaspy_docs()
