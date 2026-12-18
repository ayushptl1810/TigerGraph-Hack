import numpy as np
import pytest
from qdrant_client import QdrantClient

from core.pipeline_2 import indexer
from core.pipeline_2.retriever import HybridRetriever


@pytest.fixture
def retriever(tiny_index):
    storage, _ = tiny_index
    r = HybridRetriever.__new__(HybridRetriever)  # skip loading the real models
    r.client = QdrantClient(path=storage)

    def best_match_is_paper_2(_text):
        v = np.zeros(indexer.DENSE_DIM)
        v[2] = 1.0
        return v.tolist()

    r._dense_vec = best_match_is_paper_2
    yield r
    r.client.close()


def test_dense_search_in_restricts_ids(retriever):
    # Paper 2 is the best match overall, but it is not in the allowed set.
    out = retriever.dense_search_in("q", ["W000", "W001"], top_k=5)
    assert {p["paper_id"] for p in out} == {
        "https://openalex.org/W000", "https://openalex.org/W001"
    }


def test_dense_search_in_accepts_full_urls_and_ranks_by_similarity(retriever):
    out = retriever.dense_search_in("q", ["https://openalex.org/W002", "W003"], top_k=5)
    assert out[0]["paper_id"] == "https://openalex.org/W002"


def test_dense_search_in_unknown_ids_returns_empty(retriever):
    assert retriever.dense_search_in("q", ["W999"]) == []


def test_dense_search_in_empty_list_returns_empty(retriever):
    assert retriever.dense_search_in("q", []) == []
