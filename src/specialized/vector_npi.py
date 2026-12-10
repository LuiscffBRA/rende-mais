"""Cold-Start de Produtos Novos (NPI) via Banco Vetorial (Qdrant ou fallback TF-IDF cosseno)."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import METRICS_DIR, PILOT_DIR, QDRANT_ENABLED, QDRANT_URL


class PaintVectorNPI:
    """Encontra SKUs mais similares a uma tinta nova sem historico (Product Attribute AI)."""

    def __init__(self) -> None:
        self.catalog = pd.read_csv(PILOT_DIR / "catalogo_loja_tintas_simulado.csv")
        sales = pd.read_csv(PILOT_DIR / "vendas_semanais_tintas_simulado.csv")
        agg = sales.groupby("codigo_sku", as_index=False)["quantidade_vendida"].agg(
            demanda_media_sem="mean", demanda_std_sem="std"
        )
        self.catalog = self.catalog.merge(agg, on="codigo_sku", how="left").fillna(0.0)
        self.docs = (
            self.catalog["descricao_produto"] + " "
            + self.catalog["marca"] + " "
            + self.catalog["linha"] + " "
            + self.catalog["categoria"] + " "
            + self.catalog["volume_litros"].astype(str) + "L"
        ).tolist()
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.matrix = self.vec.fit_transform(self.docs).toarray().astype(np.float32)
        self.backend = "tfidf_cosine_local"
        self.qdrant_synced = False

    def sync_qdrant(self) -> bool:
        if not QDRANT_ENABLED:
            return False
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, PointStruct, VectorParams

            client = QdrantClient(url=QDRANT_URL, timeout=3.0)
            col = "rendemais_paint_npi"
            client.recreate_collection(
                collection_name=col,
                vectors_config=VectorParams(size=self.matrix.shape[1], distance=Distance.COSINE),
            )
            pts = [
                PointStruct(
                    id=i,
                    vector=self.matrix[i].tolist(),
                    payload=self.catalog.iloc[i][
                        ["codigo_sku", "descricao_produto", "categoria", "preco_venda_unit", "demanda_media_sem"]
                    ].to_dict(),
                )
                for i in range(len(self.catalog))
            ]
            client.upsert(collection_name=col, points=pts)
            self.backend = "qdrant_vector_db"
            self.qdrant_synced = True
            return True
        except Exception:
            return False

    def recommend_for_new_product(self, description: str, top_k: int = 5) -> dict:
        """Retorna top_k vizinhos e estima demanda inicial ponderada pela similaridade cosseno."""
        q_vec = self.vec.transform([description]).toarray().astype(np.float32)
        sims = cosine_similarity(q_vec, self.matrix).ravel()
        top_idx = np.argsort(sims)[::-1][:top_k]
        matches = []
        w_sum = 0.0
        d_acc = 0.0
        p_acc = 0.0
        for idx in top_idx:
            s = float(max(sims[idx], 0.0))
            r = self.catalog.iloc[idx]
            matches.append(
                {
                    "codigo_sku": r["codigo_sku"],
                    "descricao_produto": r["descricao_produto"],
                    "categoria": r["categoria"],
                    "marca": r["marca"],
                    "preco_venda_unit": round(float(r["preco_venda_unit"]), 2),
                    "demanda_media_sem": round(float(r["demanda_media_sem"]), 2),
                    "similaridade": round(s, 4),
                }
            )
            w = s + 1e-4
            w_sum += w
            d_acc += w * float(r["demanda_media_sem"])
            p_acc += w * float(r["preco_venda_unit"])
        return {
            "query": description,
            "backend": self.backend,
            "estimated_weekly_demand": round(d_acc / w_sum, 2),
            "suggested_price_brl": round(p_acc / w_sum, 2),
            "neighbors": matches,
        }


def build_vector_index_report() -> dict:
    engine = PaintVectorNPI()
    synced = engine.sync_qdrant()
    sample = engine.recommend_for_new_product("Suvinil Acrilica Fosco Off-White Algodao Egipcio 18L", top_k=4)
    rep = {
        "indexed_skus": len(engine.catalog),
        "embedding_dim": int(engine.matrix.shape[1]),
        "qdrant_synced": synced,
        "backend": engine.backend,
        "sample_cold_start_query": sample,
    }
    (METRICS_DIR / "vector_npi_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [Vetorial/Qdrant] {rep['indexed_skus']} SKUs indexados (dim={rep['embedding_dim']}, backend={engine.backend}).")
    return rep


if __name__ == "__main__":
    build_vector_index_report()
