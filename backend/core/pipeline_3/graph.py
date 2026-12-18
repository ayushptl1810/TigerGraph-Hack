"""Neo4j access for Pipeline 3: citation + topic expansion over the paper graph.

Schema (built by setup.py):
    (:Paper {paper_id, title, abstract, year, cited_by_count, doi, pdf_url})
    (:Topic {topic_id, display_name, subfield, field, domain})
    (:Paper)-[:HAS_TOPIC {score}]->(:Topic)
    (:Paper)-[:CITES]->(:Paper)        # in-corpus citations only

Config (AuraDB's downloaded .env uses these names):
    NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE (default "neo4j")
"""
import logging
import os

logger = logging.getLogger(__name__)

_PAPER = "{.paper_id, .title, .abstract, .year, .cited_by_count, .doi, .pdf_url}"

# Seeds, plus their $limit most-cited 1-hop CITES neighbours (either direction). Capped and
# ordered because popular seeds have thousands of neighbours and RRF merges by rank.
_EXPAND = f"""
MATCH (s:Paper) WHERE s.paper_id IN $ids
RETURN s {_PAPER} AS paper
UNION
MATCH (s:Paper)-[:CITES]-(t:Paper) WHERE s.paper_id IN $ids
WITH DISTINCT t ORDER BY t.cited_by_count DESC LIMIT $limit
RETURN t {_PAPER} AS paper
"""

# Papers under topics whose name/subfield/field contains the keyword, best score first.
_TOPIC = f"""
MATCH (t:Topic)
WHERE toLower(t.display_name) CONTAINS $kw
   OR toLower(t.subfield) CONTAINS $kw
   OR toLower(t.field) CONTAINS $kw
MATCH (p:Paper)-[h:HAS_TOPIC]->(t)
WITH p, sum(h.score) AS score
ORDER BY score DESC
LIMIT $top_k
RETURN p {_PAPER} AS paper
"""

# Ids of papers citing or cited by the seeds (seeds excluded). Deliberately unranked: the caller
# scores them against the query with a filtered vector search, not by citation count.
_NEIGHBOR_IDS = """
MATCH (s:Paper)-[:CITES]-(t:Paper)
WHERE s.paper_id IN $ids AND NOT t.paper_id IN $ids
RETURN DISTINCT t.paper_id AS paper_id
LIMIT $limit
"""

_CITATIONS_AMONG = """
MATCH (a:Paper)-[:CITES]->(b:Paper)
WHERE a.paper_id IN $ids AND b.paper_id IN $ids
RETURN a.paper_id AS src, b.paper_id AS dst
"""

# Random A-cites->B pairs and A->B->C chains whose papers all have usable abstracts, for eval
# generation. The chain query samples the middle paper first so it never enumerates every 2-hop path.
_RICH = "size(%s.abstract) >= 300 AND %s.cited_by_count >= 10"

_PAIRS = f"""
MATCH (a:Paper)-[:CITES]->(b:Paper)
WHERE {_RICH % ('a', 'a')} AND {_RICH % ('b', 'b')}
WITH a, b, rand() AS r ORDER BY r LIMIT $n
RETURN a {_PAPER} AS a, b {_PAPER} AS b
"""

_CHAINS = f"""
MATCH (b:Paper) WHERE {_RICH % ('b', 'b')}
WITH b, rand() AS r ORDER BY r LIMIT $n * 6
MATCH (a:Paper)-[:CITES]->(b)-[:CITES]->(c:Paper)
WHERE {_RICH % ('a', 'a')} AND {_RICH % ('c', 'c')} AND a <> c
WITH a, b, c LIMIT $n
RETURN a {_PAPER} AS a, b {_PAPER} AS b, c {_PAPER} AS c
"""

_COUNT = "MATCH (p:Paper) RETURN count(p) AS n"


class PaperGraph:
    def __init__(self, driver=None, database: str | None = None):
        """Connect from env vars, or pass a ready `driver` (used by tests)."""
        if driver is None:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(
                os.environ["NEO4J_URI"],
                auth=(os.environ.get("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"]),
                connection_timeout=10,
                connection_acquisition_timeout=10,
                max_transaction_retry_time=5,
            )
            driver.verify_connectivity()
        self._driver = driver
        self._db = database or os.environ.get("NEO4J_DATABASE", "neo4j")

    def _read(self, query: str, **params) -> list[dict]:
        records, _, _ = self._driver.execute_query(
            query, params, database_=self._db, routing_="r"
        )
        return [r.data() for r in records]

    def expand_neighborhood(self, seed_ids: list[str], limit: int = 200) -> list[dict]:
        return [r["paper"] for r in self._read(_EXPAND, ids=seed_ids, limit=limit)]

    def neighbor_ids(self, seed_ids: list[str], limit: int = 500) -> list[str]:
        """1-hop CITES neighbours (either direction) of the seeds, ids only."""
        return [r["paper_id"] for r in self._read(_NEIGHBOR_IDS, ids=seed_ids, limit=limit)]

    def citations_among(self, paper_ids: list[str]) -> list[tuple[str, str]]:
        """(src, dst) pairs where src cites dst, both within paper_ids."""
        if len(paper_ids) < 2:
            return []
        return [(r["src"], r["dst"]) for r in self._read(_CITATIONS_AMONG, ids=paper_ids)]

    def citation_pairs(self, n: int) -> list[list[dict]]:
        """n random [citing, cited] paper pairs."""
        return [[r["a"], r["b"]] for r in self._read(_PAIRS, n=n)]

    def citation_chains(self, n: int) -> list[list[dict]]:
        """Up to n random [A, B, C] chains where A cites B and B cites C."""
        return [[r["a"], r["b"], r["c"]] for r in self._read(_CHAINS, n=n)]

    def topic_search(self, keyword: str, top_k: int = 20) -> list[dict]:
        return [r["paper"] for r in self._read(_TOPIC, kw=keyword.lower(), top_k=top_k)]

    def count_papers(self) -> int:
        return self._read(_COUNT)[0]["n"]

    def close(self) -> None:
        self._driver.close()
