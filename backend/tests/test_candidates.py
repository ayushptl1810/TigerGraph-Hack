import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from core.pipeline_3.candidates import citation_block, merge_candidates  # noqa: E402


def _p(pid, title=None):
    return {"paper_id": pid, "title": title or f"title {pid}"}


def test_graph_candidate_survives_cutoff():
    qdrant = [_p(f"Q{i}") for i in range(45)]
    out = merge_candidates(qdrant, [_p("G1")])
    assert _p("G1") in out
    assert len(out) == 41  # 40 qdrant + the one graph paper


def test_merge_dedupes_and_caps_graph_slots():
    qdrant = [_p(f"Q{i}") for i in range(5)]
    graph = [_p("Q1")] + [_p(f"G{i}") for i in range(20)]
    out = merge_candidates(qdrant, graph, n_qdrant=40, n_graph=10)
    ids = [p["paper_id"] for p in out]
    assert len(ids) == len(set(ids))
    assert len(out) == 5 + 10


def test_merge_with_no_graph_papers_returns_qdrant_head():
    qdrant = [_p(f"Q{i}") for i in range(45)]
    assert merge_candidates(qdrant, []) == qdrant[:40]


def test_citation_block_empty():
    assert citation_block([_p("A")], []) == ""


def test_citation_block_lists_edges_by_index():
    top = [_p("A", "Alpha"), _p("B", "Beta"), _p("C", "Gamma")]
    block = citation_block(top, [("C", "A"), ("X", "A")])  # X is not among the papers
    assert block.startswith("CITATIONS AMONG THESE PAPERS:")
    assert "PAPER 2 [Gamma] cites PAPER 0 [Alpha]" in block
    assert "X" not in block
