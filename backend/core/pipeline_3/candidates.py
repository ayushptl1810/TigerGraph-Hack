"""Pure helpers for Pipeline 3: build the reranker's candidate pool and the citation context."""


def merge_candidates(
    qdrant: list[dict], graph: list[dict], n_qdrant: int = 40, n_graph: int = 10
) -> list[dict]:
    """Qdrant's top n_qdrant, then up to n_graph graph papers not already present.

    Graph papers get reserved slots instead of competing in a score fusion, so a
    relevant citation neighbour cannot be cut off by Qdrant's own ranking.
    """
    out = list(qdrant[:n_qdrant])
    seen = {p.get("paper_id") for p in out}
    added = 0
    for paper in graph:
        pid = paper.get("paper_id")
        if added >= n_graph:
            break
        if pid and pid not in seen:
            out.append(paper)
            seen.add(pid)
            added += 1
    return out


def citation_block(top_papers: list[dict], edges: list[tuple[str, str]]) -> str:
    """Prompt text listing which of the final papers cite which; "" when there are none."""
    index = {p.get("paper_id"): i for i, p in enumerate(top_papers)}
    lines = [
        f"- PAPER {index[src]} [{top_papers[index[src]].get('title', '')}] cites "
        f"PAPER {index[dst]} [{top_papers[index[dst]].get('title', '')}]"
        for src, dst in edges
        if src in index and dst in index
    ]
    return "CITATIONS AMONG THESE PAPERS:\n" + "\n".join(lines) if lines else ""
