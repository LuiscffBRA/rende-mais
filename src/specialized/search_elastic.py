"""Busca textual fuzzy no catalogo de tintas (Elasticsearch com fallback RapidFuzz)."""
from __future__ import annotations

import pandas as pd
from rapidfuzz import fuzz, process

from src.config import ELASTIC_ENABLED, ELASTIC_URL, PILOT_DIR


def fuzzy_search_catalog(query: str, limit: int = 8) -> tuple[pd.DataFrame, str]:
    """Pesquisa tolerante a erros de digitacao (ex.: 'brnco neve fosco 18')."""
    cat = pd.read_csv(PILOT_DIR / "catalogo_loja_tintas_simulado.csv")
    if not query or not query.strip():
        return cat.head(limit), "catalog_preview"

    if ELASTIC_ENABLED:
        try:
            from elasticsearch import Elasticsearch

            es = Elasticsearch(ELASTIC_URL, request_timeout=2)
            idx = "rendemais_tintas"
            if not es.indices.exists(index=idx):
                for r in cat.to_dict(orient="records"):
                    es.index(index=idx, id=r["codigo_sku"], document=r)
                es.indices.refresh(index=idx)
            resp = es.search(
                index=idx,
                size=limit,
                query={
                    "multi_match": {
                        "query": query,
                        "fields": ["descricao_produto^3", "marca^2", "categoria", "codigo_sku"],
                        "fuzziness": "AUTO",
                    }
                },
            )
            hits = [h["_source"] | {"score_busca": round(float(h["_score"]), 2)} for h in resp["hits"]["hits"]]
            if hits:
                return pd.DataFrame(hits), "elasticsearch"
        except Exception:
            pass

    choices = (
        cat["codigo_sku"] + " — " + cat["descricao_produto"] + " (" + cat["marca"] + " / " + cat["categoria"] + ")"
    ).tolist()
    matched = process.extract(query, choices, scorer=fuzz.WRatio, limit=limit)
    idxs = [m[2] for m in matched]
    out = cat.iloc[idxs].copy()
    out["score_busca"] = [round(float(m[1]), 1) for m in matched]
    return out.reset_index(drop=True), "rapidfuzz_local"
