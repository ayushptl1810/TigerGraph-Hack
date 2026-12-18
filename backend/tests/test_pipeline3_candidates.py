"""PipelineGraphRAG._candidates / _citation_context with stub retriever and graph (no models, no DB)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from core.pipeline_3.logic import PipelineGraphRAG  # noqa: E402

CITES = {"is_multi_hop": False, "sub_queries": ["q"], "use_topic": False, "use_cites": True}
NO_GRAPH = {**CITES, "use_cites": False}


def _paper(pid):
    return {"paper_id": f"https://openalex.org/{pid}", "title": f"t {pid}", "abstract": "a"}


class StubRetriever:
    def __init__(self, neighbours=()):
        self.neighbours = list(neighbours)

    def search(self, query, top_k=50):
        return [_paper(f"Q{i}") for i in range(top_k)]

    def dense_search_in(self, query, paper_ids, top_k=15):
        return [_paper(i) for i in self.neighbours if i in paper_ids][:top_k]


class StubGraph:
    def __init__(self, ids=(), edges=(), fail=False):
        self.ids, self.edges, self.fail = list(ids), list(edges), fail
        self.calls = 0

    def neighbor_ids(self, seeds, limit=500):
        self.calls += 1
        if self.fail:
            raise RuntimeError("neo4j down")
        return self.ids

    def citations_among(self, ids):
        if self.fail:
            raise RuntimeError("neo4j down")
        return self.edges


def _pipe(mode="filtered", retriever=None, graph=None):
    p = PipelineGraphRAG.__new__(PipelineGraphRAG)  # skip loading models and connections
    p.graph_mode = mode
    p.retriever = retriever or StubRetriever()
    p.graph = graph
    return p


def _short_ids(papers):
    return [p["paper_id"] for p in papers]


def test_filtered_adds_graph_paper_beyond_the_qdrant_cut():
    p = _pipe(retriever=StubRetriever(["G1"]), graph=StubGraph(["G1"]))
    out = p._candidates("q", CITES)
    assert "G1" in _short_ids(out)
    assert len(out) == 41


def test_filtered_falls_back_when_graph_down():
    p = _pipe(graph=StubGraph(fail=True))
    assert len(p._candidates("q", CITES)) == 50


def test_filtered_no_neighbours_returns_plain_hybrid():
    p = _pipe(graph=StubGraph(ids=[]))
    assert len(p._candidates("q", CITES)) == 50


def test_filtered_neighbour_missing_from_qdrant_is_ignored():
    p = _pipe(retriever=StubRetriever([]), graph=StubGraph(["GHOST"]))
    assert len(p._candidates("q", CITES)) == 50


def test_filtered_expands_graph_even_when_decomposer_says_no_cites():
    g = StubGraph(["G1"])
    p = _pipe(retriever=StubRetriever(["G1"]), graph=g)
    assert p._candidates("q", NO_GRAPH)  # decomposer's use_cites guess is ignored
    assert g.calls == 1


def test_off_mode_never_touches_graph():
    g = StubGraph(["G1"])
    p = _pipe("off", retriever=StubRetriever(["G1"]), graph=g)
    assert len(p._candidates("q", CITES)) == 50
    assert g.calls == 0
    assert p._citation_context([_paper("Q0"), _paper("Q1")]) == ""


def test_citation_context_lists_edges_between_final_papers():
    top = [{"paper_id": "A", "title": "Alpha"}, {"paper_id": "B", "title": "Beta"}]
    p = _pipe(graph=StubGraph(edges=[("B", "A")]))
    assert "PAPER 1 [Beta] cites PAPER 0 [Alpha]" in p._citation_context(top)


def test_citation_context_survives_graph_failure():
    p = _pipe(graph=StubGraph(fail=True))
    assert p._citation_context([{"paper_id": "A"}, {"paper_id": "B"}]) == ""
