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

    def topic_search(self, keyword: str, top_k: int = 20) -> list[dict]:
        return [r["paper"] for r in self._read(_TOPIC, kw=keyword.lower(), top_k=top_k)]

    def count_papers(self) -> int:
        return self._read(_COUNT)[0]["n"]

    def close(self) -> None:
        self._driver.close()
