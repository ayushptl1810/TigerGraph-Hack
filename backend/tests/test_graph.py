"""Neo4j layer tests — no database needed: a fake driver records the Cypher calls."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from core.pipeline_3 import setup as p3setup  # noqa: E402
from core.pipeline_3.graph import PaperGraph  # noqa: E402


class _Rec:
    def __init__(self, d):
        self._d = d

    def data(self):
        return self._d


class FakeDriver:
    def __init__(self, rows=()):
        self.rows = list(rows)
        self.calls = []

    def execute_query(self, query, params=None, **kw):
        self.calls.append((query, params, kw))
        return [_Rec(r) for r in self.rows], None, None


PAPER = {"paper_id": "W1", "title": "T", "abstract": "A", "year": 2021,
         "cited_by_count": 5, "doi": "", "pdf_url": ""}


def test_expand_neighborhood_returns_papers_and_reads_with_ids():
    drv = FakeDriver([{"paper": PAPER}])
    out = PaperGraph(driver=drv, database="neo4j").expand_neighborhood(["W1", "W2"])
    assert out == [PAPER]
    _, params, kw = drv.calls[0]
    assert params == {"ids": ["W1", "W2"], "limit": 200}
    assert kw["routing_"] == "r" and kw["database_"] == "neo4j"


def test_neighbor_ids_returns_ids_and_passes_limit():
    drv = FakeDriver([{"paper_id": "W9"}, {"paper_id": "W8"}])
    out = PaperGraph(driver=drv, database="neo4j").neighbor_ids(["W1", "W2"], limit=50)
    assert out == ["W9", "W8"]
    assert drv.calls[0][1] == {"ids": ["W1", "W2"], "limit": 50}
    assert drv.calls[0][2]["routing_"] == "r"


def test_citations_among_returns_pairs():
    drv = FakeDriver([{"src": "W1", "dst": "W2"}])
    out = PaperGraph(driver=drv, database="neo4j").citations_among(["W1", "W2", "W3"])
    assert out == [("W1", "W2")]
    assert drv.calls[0][1] == {"ids": ["W1", "W2", "W3"]}


def test_citations_among_skips_query_for_fewer_than_two_papers():
    drv = FakeDriver()
    assert PaperGraph(driver=drv, database="neo4j").citations_among(["W1"]) == []
    assert drv.calls == []


def test_citation_pairs_and_chains_shape_rows_as_paper_lists():
    pair_drv = FakeDriver([{"a": PAPER, "b": PAPER}])
    assert PaperGraph(driver=pair_drv, database="neo4j").citation_pairs(3) == [[PAPER, PAPER]]
    assert pair_drv.calls[0][1] == {"n": 3}

    chain_drv = FakeDriver([{"a": PAPER, "b": PAPER, "c": PAPER}])
    assert PaperGraph(driver=chain_drv, database="neo4j").citation_chains(2) == [[PAPER] * 3]


def test_topic_search_lowercases_keyword():
    drv = FakeDriver([{"paper": PAPER}])
    PaperGraph(driver=drv, database="neo4j").topic_search("Transformers", 5)
    assert drv.calls[0][1] == {"kw": "transformers", "top_k": 5}


def test_count_papers():
    assert PaperGraph(driver=FakeDriver([{"n": 14247}]), database="neo4j").count_papers() == 14247


def _write(dir_: Path, wid: str, refs: list[str]) -> None:
    (dir_ / f"{wid}.json").write_text(json.dumps({
        "title": f"Paper {wid}",
        "abstract_inverted_index": {"Hello": [0], "world": [1]},
        "publication_year": 2021,
        "cited_by_count": 3,
        "topics": [{"id": "https://openalex.org/T1", "display_name": "ML", "score": 0.9,
                    "field": {"display_name": "CS"}}],
        "referenced_works": [f"https://openalex.org/{r}" for r in refs],
    }))


def test_parse_paper_rebuilds_abstract_and_short_ids(tmp_path):
    _write(tmp_path, "W1", ["W2"])
    p = p3setup._parse_paper(tmp_path / "W1.json")
    assert p["abstract"] == "Hello world"
    assert p["topics"][0]["topic_id"] == "T1" and p["topics"][0]["field"] == "CS"
    assert p["referenced"] == ["W2"]


def test_ingest_loads_only_in_corpus_citations_and_dedupes_topics(tmp_path):
    _write(tmp_path, "W1", ["W2", "W999"])  # W999 is outside the corpus
    _write(tmp_path, "W2", [])
    drv = FakeDriver()
    p3setup.ingest(drv, p3setup.load_papers(tmp_path))

    rows = {q: p["rows"] for q, p, _ in drv.calls if p and "rows" in p}
    assert [r["paper_id"] for r in rows[p3setup._PAPERS]] == ["W1", "W2"]
    assert len(rows[p3setup._TOPICS]) == 1  # T1 shared by both papers
    assert len(rows[p3setup._HAS_TOPIC]) == 2
    assert rows[p3setup._CITES] == [{"src": "W1", "dst": "W2"}]


def test_load_without_data_exits_with_hint(tmp_path):
    with pytest.raises(SystemExit, match="download_aiml_data"):
        p3setup.load_papers(tmp_path)


def test_export_roundtrip_loads_identically(tmp_path):
    _write(tmp_path, "W1", ["W2", "W999"])
    _write(tmp_path, "W2", [])
    papers = p3setup.load_papers(tmp_path)
    backup = tmp_path / "backup.jsonl.gz"
    p3setup.export_papers(papers, backup)
    assert p3setup.load_export(backup) == papers
    assert papers[0]["referenced"] == ["W2"]  # out-of-corpus W999 dropped at load time
