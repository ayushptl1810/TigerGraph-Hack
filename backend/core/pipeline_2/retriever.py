"""Hybrid retrieval (dense + sparse RRF fusion) + cross-encoder reranking."""
import logging
import os
from pathlib import Path
from typing import Any

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

from services.gpu import free_gpu_cache

logger = logging.getLogger(__name__)

_DEFAULT_STORAGE_PATH = str(Path(__file__).parent / "qdrant_storage")

COLLECTION = "papers"
DENSE_MODEL = "BAAI/bge-large-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"   # Upgraded from bge-reranker-base
# Set RAG_DEVICE=cpu to bypass the GPU (e.g. when Apple MPS runs out of memory); unset = auto-detect.
DEVICE = os.environ.get("RAG_DEVICE") or None


class HybridRetriever:
    def __init__(self, storage_path: str = _DEFAULT_STORAGE_PATH):
        logger.info("Initializing HybridRetriever (loading models at runtime)...")
        self.storage_path = storage_path
        
        logger.info("Loading dense model...")
        self.dense = SentenceTransformer(DENSE_MODEL, device=DEVICE)
        
        logger.info("Loading sparse model...")
        self.sparse = SparseTextEmbedding(SPARSE_MODEL, providers=["CPUExecutionProvider"])
        
        logger.info("Loading reranker...")
        self.reranker = CrossEncoder(RERANKER_MODEL, max_length=1024, device=DEVICE)
        
        self.client = QdrantClient(path=storage_path)
        logger.info("HybridRetriever ready.")

    def _dense_vec(self, text: str) -> list[float]:
        return self.dense.encode(text, normalize_embeddings=True).tolist()

    def _sparse_vec(self, text: str) -> models.SparseVector:
        result = next(self.sparse.embed([text]))
        return models.SparseVector(
            indices=result.indices.tolist(),
            values=result.values.tolist(),
        )

    def search(self, query: str, top_k: int = 50) -> list[dict[str, Any]]:
        """Hybrid dense+sparse search with RRF fusion."""
        results = self.client.query_points(
            collection_name=COLLECTION,
            prefetch=[
                models.Prefetch(query=self._dense_vec(query), using="dense", limit=top_k),
                models.Prefetch(query=self._sparse_vec(query), using="sparse", limit=top_k),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        return [{**pt.payload, "_score": pt.score} for pt in results.points]

    def dense_search_in(self, query: str, paper_ids: list[str], top_k: int = 15) -> list[dict]:
        """Dense search restricted to the given papers (short `W...` ids or full OpenAlex URLs)."""
        if not paper_ids:
            return []
        urls = [i if "/" in i else f"https://openalex.org/{i}" for i in paper_ids]
        results = self.client.query_points(
            collection_name=COLLECTION,
            query=self._dense_vec(query),
            using="dense",
            query_filter=models.Filter(
                must=[models.FieldCondition(key="paper_id", match=models.MatchAny(any=urls))]
            ),
            limit=top_k,
            with_payload=True,
        )
        return [{**pt.payload, "_score": pt.score} for pt in results.points]

    def rerank(self, query: str, candidates: list[dict], top_n: int = 10) -> list[dict]:
        """Pure semantic cross-encoder reranking over title + abstract.

        No artificial boosts — ranking is based entirely on query-document
        relevance as scored by the cross-encoder.
        """
        if not candidates:
            return []
        pairs = [
            [query, f"{c.get('title', '')}\n{c.get('abstract', '')}"]
            for c in candidates
        ]
        free_gpu_cache()
        scores = self.reranker.predict(pairs, batch_size=8)

        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        return [c for _, c in ranked[:top_n]]
