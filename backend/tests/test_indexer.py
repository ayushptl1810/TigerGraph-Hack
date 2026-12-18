import pytest
from qdrant_client import QdrantClient

from core.pipeline_2 import indexer
from tests.conftest import FakeDense, FakeSparse, write_papers


def _ids(storage):
    client = QdrantClient(path=storage)
    try:
        pts, _ = client.scroll(indexer.COLLECTION, limit=100, with_payload=False)
        return sorted(p.id for p in pts)
    finally:
        client.close()


def test_index_counts_points(tiny_index):
    storage, _ = tiny_index
    assert _ids(storage) == [0, 1, 2, 3, 4]


def test_resume_skips_done_batches(tiny_index):
    storage, data_dir = tiny_index
    client = QdrantClient(path=storage)
    client.delete(indexer.COLLECTION, points_selector=[4])  # last batch (ids 4) lost
    client.close()

    dense = FakeDense()
    indexer.build_index(str(data_dir), storage, batch_size=2, dense_model=dense, sparse_model=FakeSparse())

    assert dense.calls == 1  # only the lost batch was re-encoded
    assert _ids(storage) == [0, 1, 2, 3, 4]


def test_complete_index_does_not_load_models(tiny_index, monkeypatch):
    storage, data_dir = tiny_index

    def boom(*a, **k):
        raise AssertionError("model loaded for a complete index")

    monkeypatch.setattr(indexer, "SentenceTransformer", boom)
    monkeypatch.setattr(indexer, "SparseTextEmbedding", boom)
    indexer.build_index(str(data_dir), storage, batch_size=2)


def test_unreadable_file_does_not_shift_ids(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    write_papers(data_dir, 5, corrupt={2})
    storage = str(tmp_path / "q")
    indexer.build_index(str(data_dir), storage, batch_size=2,
                        dense_model=FakeDense(), sparse_model=FakeSparse())
    assert _ids(storage) == [0, 1, 3, 4]
