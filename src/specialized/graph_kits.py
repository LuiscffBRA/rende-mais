"""Grafo de Co-Compra (Kits de Obra) com NetworkX + exportacao Cypher para Neo4j."""
from __future__ import annotations

import json
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from src.config import BRAND, FIGURES_DIR, METRICS_DIR, NEO4J_ENABLED, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER, PILOT_DIR


def build_kit_graph() -> dict:
    """Constroi grafo de venda casada a partir das regras Apriori da Loja de Tintas + script Cypher Neo4j."""
    rules_path = METRICS_DIR / "apriori_rules_paint_pilot.csv"
    rules = pd.read_csv(rules_path)
    cat = pd.read_csv(PILOT_DIR / "catalogo_loja_tintas_simulado.csv").set_index("codigo_sku")

    G = nx.Graph()
    for r in rules.itertuples(index=False):
        a = str(r.antecedent_sku)
        b = str(r.consequent_sku)
        if "," in a or "," in b:
            continue
        for node in (a, b):
            if node not in G:
                desc = str(cat.loc[node, "descricao_produto"]) if node in cat.index else node
                ctg = str(cat.loc[node, "categoria"]) if node in cat.index else "Outros"
                G.add_node(node, label=desc[:26], full_name=desc, category=ctg)
        if G.has_edge(a, b):
            if float(r.lift) > G[a][b]["lift"]:
                G[a][b]["lift"] = float(r.lift)
                G[a][b]["confidence"] = float(r.confidence)
        else:
            G.add_edge(a, b, lift=float(r.lift), confidence=float(r.confidence), support=float(r.support))

    centrality = nx.degree_centrality(G) if len(G) > 0 else {}
    top_hubs = sorted(
        [
            {
                "sku": n,
                "name": G.nodes[n]["full_name"],
                "category": G.nodes[n]["category"],
                "degree": G.degree(n),
                "centrality": round(float(centrality[n]), 3),
            }
            for n in G.nodes
        ],
        key=lambda x: (-x["degree"], -x["centrality"]),
    )

    # Exporta script Cypher valido para carga direta no Neo4j
    cypher = ["// Rende+ — Carga de Grafo de Kits de Obra no Neo4j"]
    for n, data in G.nodes(data=True):
        safe_name = data["full_name"].replace("'", "")
        safe_cat = data["category"].replace("'", "")
        cypher.append(f"MERGE (:Produto {{sku: '{n}', nome: '{safe_name}', categoria: '{safe_cat}'}});")
    for u, v, d in G.edges(data=True):
        cypher.append(
            f"MATCH (a:Produto {{sku: '{u}'}}), (b:Produto {{sku: '{v}'}}) "
            f"MERGE (a)-[:COMPRADO_COM {{lift: {d['lift']:.3f}, confidence: {d['confidence']:.3f}, support: {d['support']:.4f}}}]->(b);"
        )
    cypher_path = METRICS_DIR / "neo4j_kits_import.cypher"
    cypher_path.write_text("\n".join(cypher), encoding="utf-8")

    neo_pushed = False
    if NEO4J_ENABLED:
        try:
            from neo4j import GraphDatabase

            with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver:
                with driver.session() as sess:
                    for stmt in cypher[1:]:
                        sess.run(stmt)
            neo_pushed = True
        except Exception:
            neo_pushed = False

    # Grafico HD do Grafo de Kits
    if len(G) > 0:
        fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
        fig.patch.set_facecolor("white")
        pos = nx.spring_layout(G, seed=42, k=1.15)
        cat_colors = {
            "Tinta Acrilica 18L": BRAND["accent"],
            "Tinta Acrilica 3,6L": "#FB8500",
            "Impermeabilizante": "#0284C7",
            "Massa e Selador": BRAND["success"],
            "Esmalte e Verniz": "#7C3AED",
            "Solvente": "#EC4899",
            "Acessorio": BRAND["primary"],
        }
        node_cols = [cat_colors.get(G.nodes[n]["category"], "#475569") for n in G.nodes]
        node_sizes = [650 + 260 * G.degree(n) for n in G.nodes]
        widths = [1.0 + (G[u][v]["lift"] - 1.0) * 1.1 for u, v in G.edges]
        nx.draw_networkx_edges(G, pos, width=widths, alpha=0.55, edge_color="#64748B", ax=ax)
        nx.draw_networkx_nodes(G, pos, node_color=node_cols, node_size=node_sizes, edgecolors="white", linewidths=1.8, ax=ax)
        def _short_node_label(name: str) -> str:
            rep_map = {
                "Tintometrica": "Tintométrica",
                "Acrilica": "Acrílica",
                "Aco": "Aço",
                "Telescopico": "Telescópico",
                "Aluminio": "Alumínio",
                "Protecao": "Proteção",
                "Liquido": "Líquido",
                "Elastomerico": "Elastomérico",
                "Latex": "Látex",
                "Agua": "Água",
                "Galao": "Galão",
                "Aguarras": "Aguarrás",
                "Sintetico": "Sintético",
                "Plastica": "Plástica",
            }
            words = [rep_map.get(w, w) for w in str(name).split()]
            l1, l2 = [], []
            for w in words:
                cand1 = " ".join(l1 + [w])
                if not l2 and len(cand1) <= 16:
                    l1.append(w)
                elif len(" ".join(l2 + [w])) <= 16:
                    l2.append(w)
                elif not l1:
                    l1.append(w[:16])
                else:
                    break
            while len(l2) > 1 and l2[-1].lower() in {"de", "da", "do", "e", "com", "para"}:
                l2.pop()
            return f"{' '.join(l1)}\n{' '.join(l2)}" if l2 else " ".join(l1)

        labels = {n: _short_node_label(G.nodes[n]["full_name"]) for n in G.nodes}
        nx.draw_networkx_labels(
            G, pos, labels=labels, font_size=6.7, font_weight="bold", font_color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.80), ax=ax,
        )
        edge_lbls = {(u, v): f"lift {d['lift']:.1f}x" for u, v, d in G.edges(data=True) if d["lift"] >= 1.5}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_lbls, font_size=6.1, font_color="#334155", ax=ax)
        ax.set_title(
            "Grafo de Co-Compra — Kits de Pintura & Obra (Apriori)\n"
            "Se faltar um produto central (ex.: Tinta 18L ou Selador), a loja perde a cesta inteira!",
            fontsize=10.5, fontweight="bold", color=BRAND["primary"],
        )
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "graph_paint_kits.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    rep = {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "neo4j_pushed": neo_pushed,
        "cypher_file": str(cypher_path),
        "top_hubs": top_hubs[:8],
    }
    (METRICS_DIR / "graph_kits_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [Grafo/Neo4j] {rep['nodes']} nos, {rep['edges']} arestas | Cypher exportado (neo4j={neo_pushed}).")
    return rep


if __name__ == "__main__":
    build_kit_graph()
