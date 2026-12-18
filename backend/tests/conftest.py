"""Shared fixtures: a tiny Qdrant index built with fake encoders (no models, no network)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from core.pipeline_2 import indexer  # noqa: E402


class FakeDense:
    """Paper N ("Title: Paper N ...") encodes to the unit vector e_N; counts encode() calls."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False):
        self.calls += 1
        out = np.zeros((len(texts), indexer.DENSE_DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            out[row, int(text.split("Paper ")[1].split("\n")[0])] = 1.0
        return out


class FakeSparse:
    def embed(self, texts):
        for _ in texts:
            yield SimpleNamespace(indices=np.array([0, 1]), values=np.array([1.0, 1.0]))


def write_papers(data_dir: Path, n: int, corrupt: set[int] = frozenset()) -> None:
    """Write n synthetic OpenAlex-shaped paper files, W000.json .. W{n-1}.json (sorted order = index)."""
    for i in range(n):
        path = data_dir / f"W{i:03d}.json"
        if i in corrupt:
            path.write_text("{not json")
            continue
        path.write_text(json.dumps({
            "id": f"https://openalex.org/W{i:03d}",
            "title": f"Paper {i}",
            "abstract_inverted_index": {"abstract": [0], f"number{i}": [1]},
            "publication_year": 2020,
            "cited_by_count": i,
            "topics": [{"display_name": "T"}],
            "keywords": [{"display_name": "K"}],
            "best_oa_location": {"pdf_url": None, "landing_page_url": None},
        }))


@pytest.fixture
def tiny_index(tmp_path):
    """Index of 5 papers. Returns (storage_path, data_dir)."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    write_papers(data_dir, 5)
    storage = str(tmp_path / "qdrant")
    indexer.build_index(str(data_dir), storage, batch_size=2,
                        dense_model=FakeDense(), sparse_model=FakeSparse())
    return storage, data_dir
