"""GSQL query definitions and installation helpers for PaperGraph."""
import logging
import sys
from pathlib import Path

import requests

sys.path.append(str(Path(__file__).parents[2]))

logger = logging.getLogger(__name__)

import os

TG_HOST = os.environ.get("TG_HOST", "http://localhost")
TG_PORT = int(os.environ.get("TG_PORT", "14240"))
TG_USER = os.environ.get("TG_USER", "tigergraph")
TG_PASS = os.environ.get("TG_PASS", "tigergraph")
GRAPH   = "PaperGraph"

# Q1: Fetch Paper vertices by ID set — used for post-search attribute lookup
QUERY_GET_PAPERS_BY_IDS = """\
CREATE OR REPLACE QUERY get_papers_by_ids(
  SET<STRING> paper_ids
) FOR GRAPH PaperGraph SYNTAX V3 {
  result = SELECT p FROM Paper:p WHERE p.paper_id IN paper_ids;
  PRINT result[result.paper_id, result.title, result.abstract,
               result.year, result.cited_by_count, result.doi, result.pdf_url];
}
"""

# Q2: 1-hop expansion via CITES (undirected form required for TG CE)
QUERY_EXPAND_NEIGHBORHOOD = """\
CREATE OR REPLACE QUERY expand_paper_neighborhood(
  SET<STRING> seed_ids
) FOR GRAPH PaperGraph SYNTAX V3 {
  seeds     = SELECT p FROM Paper:p WHERE p.paper_id IN seed_ids;
  neighbors = SELECT t FROM seeds:s -[e:CITES]- Paper:t;
  result    = seeds UNION neighbors;
  PRINT result[result.paper_id, result.title, result.abstract,
               result.year, result.cited_by_count, result.doi, result.pdf_url];
}
"""

# Q3: Topic entity linking — papers connected via HAS_TOPIC edges (score-weighted)
QUERY_TOPIC_SEARCH = """\
CREATE OR REPLACE QUERY search_papers_by_topic(
  STRING pattern, INT top_k = 20
) FOR GRAPH PaperGraph SYNTAX V3 {
  MaxAccum<FLOAT> @topicScore;
  topics = SELECT t FROM Topic:t
           WHERE t.display_name LIKE pattern
              OR t.subfield LIKE pattern
              OR t.field LIKE pattern;
  papers = SELECT p FROM Paper:p -[ht:HAS_TOPIC]- topics:t
           ACCUM p.@topicScore += ht.score
           ORDER BY p.@topicScore DESC
           LIMIT top_k;
  PRINT papers[papers.paper_id, papers.title, papers.abstract,
               papers.year, papers.cited_by_count, papers.doi, papers.pdf_url];
}
"""

ALL_QUERIES = {
    "get_papers_by_ids":        QUERY_GET_PAPERS_BY_IDS,
    "expand_paper_neighborhood": QUERY_EXPAND_NEIGHBORHOOD,
    "search_papers_by_topic":   QUERY_TOPIC_SEARCH,
}


def _gsql(stmt: str) -> str:
    resp = requests.post(
        f"{TG_HOST}:{TG_PORT}/gsql/v1/statements",
        data=stmt.encode("utf-8"),
        headers={"Content-Type": "text/plain"},
        auth=(TG_USER, TG_PASS),
        timeout=120,
    )
    return resp.text


def _query_is_installed(name: str) -> bool:
    """Return True if the named query is already installed.

    Uses GSQL SHOW QUERY — authoritative and fast (~1s vs ~60s for compile).
    """
    try:
        result = _gsql(f"USE GRAPH {GRAPH}\nSHOW QUERY {name}")
        return '"error":true' not in result and "does not exist" not in result.lower()
    except Exception:
        return False


def install_queries() -> None:
    """Create and compile all GSQL queries into PaperGraph. Skips already-installed queries."""
    for name, gsql in ALL_QUERIES.items():
        if _query_is_installed(name):
            logger.debug(f"  {name}: already installed, skipping.")
            continue
        logger.info(f"Installing GSQL query: {name}")
        result = _gsql(f"USE GRAPH {GRAPH}\n{gsql}\nINSTALL QUERY {name}")
        result_lower = result.lower()
        already = "already" in result_lower
        failed = (
            not already and (
                '"error":true' in result
                or "installation failed" in result_lower
                or ("draft" in result_lower and "installed" not in result_lower)
            )
        )
        if failed:
            logger.warning(f"  {name}: {result[:300]}")
        else:
            logger.info(f"  {name}: OK")


def parse_paper_results(response: list) -> list[dict]:
    """Extract flat paper attribute dicts from runInstalledQuery response.

    pyTigerGraph wraps PRINT output as:
    [{"<var_name>": [{"v_id": "...", "v_type": "Paper", "attributes": {...}}]}]
    """
    papers = []
    for item in response:
        if not isinstance(item, dict):
            continue
        for val in item.values():
            if not isinstance(val, list):
                continue
            for v in val:
                if isinstance(v, dict) and "attributes" in v:
                    attrs = dict(v["attributes"])
                    if not attrs.get("paper_id") and isinstance(v.get("v_id"), str):
                        attrs["paper_id"] = v["v_id"]
                    papers.append(attrs)
    return papers


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    install_queries()
    logger.info("All queries installed.")
