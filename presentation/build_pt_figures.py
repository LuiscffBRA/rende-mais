"""Gera graficos limpos, grandes e legiveis para os slides e app do Rende+."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd

from app.style import feat_label
from src.config import BRAND, FIGURES_DIR, METRICS_DIR, SCHEMASPY_DIR, SQLITE_PATH


def build_er_diagram_pt() -> Path:
    """Diagrama ER ampliado (Star Schema — 7 tabelas) com tipos em ingles (string, int, double, etc.)."""
    con = sqlite3.connect(str(SQLITE_PATH))
    counts = {}
    for t in (
        "dim_customers", "fact_orders", "fact_order_items",
        "dim_weather_daily", "dim_macro_monthly", "dim_sellers", "dim_products",
    ):
        counts[t] = con.execute(f"SELECT COUNT(*) FROM '{t}';").fetchone()[0]
    con.close()

    # Canvas widescreen (14.8 x 6.20) para ocupar quase 100% do Slide 08 com letras grandes!
    tables = {
        "dim_customers": {
            "title": "dim_customers  ·  Clientes",
            "kind": "dim",
            "pos": (0.18, 3.60, 4.18, 2.38),
            "cols": [
                ("PK", "customer_id", "string"),
                ("  ", "customer_unique_id", "string"),
                ("  ", "customer_zip_code", "int"),
                ("  ", "customer_city", "string"),
                ("  ", "customer_state", "string"),
            ],
        },
        "fact_orders": {
            "title": "fact_orders  ·  Pedidos",
            "kind": "fact",
            "pos": (5.26, 3.36, 4.30, 2.66),
            "cols": [
                ("PK", "order_id", "string"),
                ("FK", "customer_id", "string"),
                ("  ", "order_status", "string"),
                ("  ", "purchase_timestamp", "datetime"),
                ("  ", "lead_time_days", "double"),
                ("  ", "is_late", "bool"),
            ],
        },
        "fact_order_items": {
            "title": "fact_order_items  ·  Itens",
            "kind": "fact",
            "pos": (10.42, 3.36, 4.20, 2.66),
            "cols": [
                ("PK", "order_id", "string"),
                ("PK", "order_item_id", "int"),
                ("FK", "product_id", "string"),
                ("FK", "seller_id", "string"),
                ("  ", "price", "double"),
                ("  ", "freight_value", "double"),
            ],
        },
        "dim_weather_daily": {
            "title": "dim_weather_daily  ·  Clima",
            "kind": "dim",
            "pos": (0.18, 0.72, 3.62, 2.28),
            "cols": [
                ("PK", "uf", "string"),
                ("PK", "date", "date"),
                ("  ", "temp_max / min / mean", "double"),
                ("  ", "precip_mm", "double"),
                ("  ", "humidity_pct", "double"),
                ("  ", "radiation_mj", "double"),
            ],
        },
        "dim_macro_monthly": {
            "title": "dim_macro_monthly  ·  BCB",
            "kind": "dim",
            "pos": (4.14, 0.88, 3.22, 2.04),
            "cols": [
                ("PK", "year_month", "string"),
                ("  ", "incc_di", "double"),
                ("  ", "ipca", "double"),
                ("  ", "selic", "double"),
            ],
        },
        "dim_sellers": {
            "title": "dim_sellers  ·  Fornec.",
            "kind": "dim",
            "pos": (7.70, 0.88, 3.16, 2.04),
            "cols": [
                ("PK", "seller_id", "string"),
                ("  ", "seller_zip_code", "int"),
                ("  ", "seller_city", "string"),
                ("  ", "seller_state", "string"),
            ],
        },
        "dim_products": {
            "title": "dim_products  ·  Produtos",
            "kind": "dim",
            "pos": (11.20, 0.78, 3.42, 2.18),
            "cols": [
                ("PK", "product_id", "string"),
                ("  ", "category_name", "string"),
                ("  ", "weight_kg", "double"),
                ("  ", "volume_liters", "double"),
                ("  ", "photos_qty", "int"),
            ],
        },
    }

    fig, ax = plt.subplots(figsize=(14.8, 6.20), dpi=220)
    fig.patch.set_facecolor("#F6F9FC")
    ax.set_facecolor("#F6F9FC")
    ax.set_xlim(0, 14.80)
    ax.set_ylim(0, 6.20)
    ax.axis("off")

    centers = {}
    for key, info in tables.items():
        x, y, w, h = info["pos"]
        is_fact = info["kind"] == "fact"
        hdr_col = BRAND["accent"] if is_fact else BRAND["primary"]
        cnt_txt = f"{counts[key]:,}".replace(",", ".")

        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.025,rounding_size=0.09",
            facecolor="white", edgecolor=hdr_col, linewidth=2.0,
        )
        ax.add_patch(box)

        hdr_h = 0.50
        hdr = patches.FancyBboxPatch(
            (x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.015,rounding_size=0.08",
            facecolor=hdr_col, edgecolor=hdr_col, linewidth=1.0,
        )
        ax.add_patch(hdr)
        ax.text(x + 0.14, y + h - hdr_h / 2, info["title"], color="white", fontsize=10.6, fontweight="bold", va="center")
        ax.text(x + w - 0.13, y + h - hdr_h / 2, cnt_txt, color="#FFF3E6" if is_fact else "#DCEEF5", fontsize=9.0, ha="right", va="center", fontweight="bold")

        n_cols = len(info["cols"])
        avail_h = h - hdr_h - 0.18
        step = avail_h / max(n_cols, 1)
        cy = y + h - hdr_h - 0.10 - step / 2
        for badge, cname, ctype in info["cols"]:
            bcol = "#B45309" if badge == "PK" else ("#0F766E" if badge == "FK" else "#64748B")
            if badge.strip():
                pill = patches.FancyBboxPatch(
                    (x + 0.11, cy - 0.10), 0.38, 0.21, boxstyle="round,pad=0.01,rounding_size=0.04",
                    facecolor="#FEF3C7" if badge == "PK" else "#CCFBF1", edgecolor="none",
                )
                ax.add_patch(pill)
                ax.text(x + 0.30, cy + 0.005, badge, fontsize=8.2, fontweight="bold", color=bcol, ha="center", va="center", family="monospace")
            ax.text(x + 0.58, cy + 0.005, cname, fontsize=9.9, color="#0F172A", va="center", fontweight="bold" if badge.strip() else "normal")
            ax.text(x + w - 0.13, cy + 0.005, ctype, fontsize=8.8, color="#475569", ha="right", va="center", family="monospace")
            cy -= step
        centers[key] = (x + w / 2, y + h / 2, x, y, w, h)

    # Setas diretas (Foreign Keys)
    for src, dst, lbl in [
        ("fact_orders", "dim_customers", "customer_id"),
        ("fact_order_items", "fact_orders", "order_id"),
        ("fact_order_items", "dim_sellers", "seller_id"),
        ("fact_order_items", "dim_products", "product_id"),
    ]:
        sx, sy, s_x, s_y, s_w, s_h = centers[src]
        dx, dy, d_x, d_y, d_w, d_h = centers[dst]
        if abs(sy - dy) < 0.6:
            p1 = (s_x, sy) if sx > dx else (s_x + s_w, sy)
            p2 = (d_x + d_w, dy) if sx > dx else (d_x, dy)
            ly_off = 0.17
        else:
            p1 = (sx, s_y)
            p2 = (dx, d_y + d_h)
            ly_off = 0.02
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.32", color="#0F766E", lw=2.2))
        ax.text(
            (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + ly_off, lbl,
            fontsize=8.1, fontweight="bold", color="#0F766E", ha="center", va="center", family="monospace",
            bbox=dict(boxstyle="round,pad=0.14", fc="#F0FDFA", ec="#5EEAD4", lw=0.9),
        )

    # Cruzamentos logicos por data / UF (tracejados)
    for src, dst, lbl in [
        ("dim_customers", "dim_weather_daily", "join: uf + date"),
        ("fact_orders", "dim_macro_monthly", "join: year_month"),
    ]:
        sx, sy, s_x, s_y, s_w, s_h = centers[src]
        dx, dy, d_x, d_y, d_w, d_h = centers[dst]
        ax.annotate("", xy=(dx, d_y + d_h), xytext=(sx, s_y), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.7, ls="--"))
        ax.text(
            (sx + dx) / 2, (s_y + d_y + d_h) / 2, lbl,
            fontsize=7.9, color="#334155", ha="center", va="center", family="monospace",
            bbox=dict(boxstyle="round,pad=0.13", fc="#E2E8F0", ec="#94A3B8", lw=0.7),
        )

    # Legenda limpa e grande na base
    leg = patches.FancyBboxPatch((0.18, 0.08), 14.44, 0.44, boxstyle="round,pad=0.015,rounding_size=0.07",
                                 facecolor="white", edgecolor="#CBD5E1", linewidth=1.2)
    ax.add_patch(leg)
    items = [
        (0.45, BRAND["accent"], "Laranja = Fato (vendas)"),
        (3.38, BRAND["primary"], "Azul = Dimensão (apoio)"),
        (6.48, "#B45309", "PK = Primary Key"),
        (9.10, "#0F766E", "FK = Foreign Key"),
    ]
    for lx, lcol, ltxt in items:
        dot = patches.FancyBboxPatch((lx, 0.21), 0.23, 0.18, boxstyle="round,pad=0.01,rounding_size=0.04", facecolor=lcol, edgecolor="none")
        ax.add_patch(dot)
        ax.text(lx + 0.31, 0.30, ltxt, fontsize=9.4, color="#1E293B", va="center", fontweight="bold")
    ax.text(11.78, 0.30, "- - - = join por data/UF", fontsize=9.1, color="#475569", va="center", fontweight="bold")

    out = SCHEMASPY_DIR / "er_diagram_pt.png"
    plt.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIGURES_DIR / "er_diagram_pt.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[OK] Diagrama ER ampliado salvo em {out}")
    return out


def build_shap_pt() -> Path:
    """Grafico SHAP Top 12 com nomes 100% em portugues e limpos."""
    df = pd.read_csv(METRICS_DIR / "shap_importance_pilot.csv")
    sh = json.loads((METRICS_DIR / "shap_summary.json").read_text(encoding="utf-8"))["pilot"]
    top = df.head(12).iloc[::-1].copy()
    top["label_pt"] = top["feature"].map(feat_label)

    fig, ax = plt.subplots(figsize=(8.8, 5.1), dpi=220)
    fig.patch.set_facecolor("white")
    cols = [BRAND["accent"] if o.startswith("Secreta") else BRAND["primary"] for o in top["origin"]]
    ax.barh(top["label_pt"], top["share_pct"], color=cols, height=0.66, edgecolor="white")
    for i, v in enumerate(top["share_pct"]):
        ax.text(v + 0.45, i, f"{v:.1f}%".replace(".", ","), va="center", fontsize=8.8, fontweight="bold", color="#0F172A")

    from matplotlib.patches import Patch
    pub_s = f"{sh['share_public_leroy_pct']:.1f}%".replace(".", ",")
    sec_s = f"{sh['share_secret_rendemais_pct']:.1f}%".replace(".", ",")
    handles = [
        Patch(facecolor=BRAND["primary"], label=f"Variáveis básicas — Leroy/RELEX ({pub_s})"),
        Patch(facecolor=BRAND["accent"], label=f"Variáveis extras — Rende+ ({sec_s})"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.6, frameon=True)
    ax.set_xlabel("Peso na decisão do modelo (%)", fontsize=9.8)
    ax.set_xlim(0, top["share_pct"].max() * 1.18)
    ax.set_title("Principais Fatores que Explicam as Vendas (SHAP — Loja de Tintas)", fontsize=11.0, fontweight="bold", color=BRAND["primary"])
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = FIGURES_DIR / "shap_importance_pilot_pt.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Grafico SHAP em portugues salvo em {out}")
    return out


if __name__ == "__main__":
    build_er_diagram_pt()
    build_shap_pt()
