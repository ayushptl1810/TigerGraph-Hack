"""One-time graph load for Pipeline 3 (Neo4j GraphRAG).

Run once before starting the server (needs backend/data/*.json — see
utils/download_aiml_data.py — and NEO4J_* env vars, e.g. from a free AuraDB instance):
    python core/pipeline_3/setup.py                              # load from data/
    python core/pipeline_3/setup.py --export graph.jsonl.gz      # ...and write a backup
    python core/pipeline_3/setup.py --from-export graph.jsonl.gz # rebuild without data/

Only what Pipeline 3 queries is loaded: Paper, Topic, HAS_TOPIC, CITES. Authors are
skipped (never traversed), which keeps the graph well inside AuraDB Free's limits
(200k nodes / 400k relationships).

Safe to re-run: everything is MERGEd, so an interrupted load just resumes.
"""
import argparse
import gzip
import json
import logging
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BATCH = 1000
_DATA_DIR = Path(__file__).parents[2] / "data"

_CONSTRAINTS = [
    "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.paper_id IS UNIQUE",
    "CREATE CONSTRAINT topic_id IF NOT EXISTS FOR (t:Topic) REQUIRE t.topic_id IS UNIQUE",
]

_PAPERS = """
UNWIND $rows AS r
MERGE (p:Paper {paper_id: r.paper_id})
SET p.title = r.title, p.abstract = r.abstract, p.year = r.year,
    p.cited_by_count = r.cited_by_count, p.doi = r.doi, p.pdf_url = r.pdf_url
"""

_TOPICS = """
UNWIND $rows AS r
MERGE (t:Topic {topic_id: r.topic_id})
SET t.display_name = r.display_name, t.subfield = r.subfield,
    t.field = r.field, t.domain = r.domain
"""

_HAS_TOPIC = """
UNWIND $rows AS r
MATCH (p:Paper {paper_id: r.paper_id})
MATCH (t:Topic {topic_id: r.topic_id})
MERGE (p)-[h:HAS_TOPIC]->(t)
SET h.score = r.score
"""

_CITES = """
UNWIND $rows AS r
MATCH (a:Paper {paper_id: r.src})
MATCH (b:Paper {paper_id: r.dst})
MERGE (a)-[:CITES]->(b)
"""


# ── Data parsing ───────────────────────────────────────────────────────────────
def _reconstruct_abstract(inverted: dict) -> str:
    if not inverted:
        return ""
    max_idx = max((max(v) for v in inverted.values() if v), default=0)
    words = [""] * (max_idx + 1)
    for word, positions in inverted.items():
        for i in positions:
            words[i] = word
    return " ".join(words).strip()


def _parse_paper(path: Path) -> Optional[dict]:
    try:
        d = json.loads(path.read_text())
        best_oa = d.get("best_oa_location") or {}
        topics = [
            {
                "topic_id":     t["id"].split("/")[-1],
                "display_name": t.get("display_name", "") or "",
                "subfield":     (t.get("subfield") or {}).get("display_name", "") or "",
                "field":        (t.get("field") or {}).get("display_name", "") or "",
                "domain":       (t.get("domain") or {}).get("display_name", "") or "",
                "score":        float(t.get("score", 0.0)),
            }
            for t in (d.get("topics") or [])[:3]
            if t.get("id")
        ]
        return {
            "paper_id":       path.stem,
            "title":          d.get("title", "") or "",
            "abstract":       _reconstruct_abstract(d.get("abstract_inverted_index") or {}),
            "year":           d.get("publication_year") or 0,
            "cited_by_count": d.get("cited_by_count", 0) or 0,
            "doi":            d.get("doi", "") or "",
            "pdf_url":        best_oa.get("pdf_url", "") or "",
            "topics":         topics,
            "referenced":     [r.split("/")[-1] for r in (d.get("referenced_works") or [])],
        }
    except Exception as e:
        logger.warning(f"Skipping {path.name}: {e}")
        return None


# ── Load ───────────────────────────────────────────────────────────────────────
def _run_batches(driver, query: str, rows: list[dict], label: str) -> None:
    logger.info(f"Loading {len(rows)} {label}…")
    db = os.environ.get("NEO4J_DATABASE", "neo4j")
    for i in range(0, len(rows), BATCH):
        driver.execute_query(query, {"rows": rows[i : i + BATCH]}, database_=db)
    logger.info(f"{label} ✓")


def load_papers(data_dir: Path = _DATA_DIR) -> list[dict]:
    """Parse the OpenAlex JSONs; `referenced` is trimmed to in-corpus ids."""
    files = sorted(data_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"No paper JSONs in {data_dir} — run utils/download_aiml_data.py first.")
    papers = [p for f in files if (p := _parse_paper(f))]
    corpus_ids = {p["paper_id"] for p in papers}
    for p in papers:
        p["referenced"] = [r for r in p["referenced"] if r in corpus_ids]
    logger.info(f"Parsed {len(papers)} papers.")
    return papers


def export_papers(papers: list[dict], path: Path) -> None:
    """Compact backup of everything ingest needs (gzipped JSONL, ~20 MB for 30k papers)."""
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    logger.info(f"Exported {len(papers)} papers → {path} ({path.stat().st_size / 1e6:.1f} MB)")


def load_export(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        papers = [json.loads(line) for line in f if line.strip()]
    logger.info(f"Loaded {len(papers)} papers from {path}")
    return papers


def ingest(driver, papers: list[dict]) -> None:
    db = os.environ.get("NEO4J_DATABASE", "neo4j")
    for stmt in _CONSTRAINTS:
        driver.execute_query(stmt, database_=db)

    topics = {t["topic_id"]: t for p in papers for t in p["topics"]}
    _run_batches(driver, _PAPERS, papers, "Paper nodes")
    _run_batches(driver, _TOPICS, list(topics.values()), "Topic nodes")
    _run_batches(
        driver, _HAS_TOPIC,
        [{"paper_id": p["paper_id"], "topic_id": t["topic_id"], "score": t["score"]}
         for p in papers for t in p["topics"]],
        "HAS_TOPIC edges",
    )
    _run_batches(
        driver, _CITES,
        [{"src": p["paper_id"], "dst": ref} for p in papers for ref in p["referenced"]],
        "CITES edges (in-corpus)",
    )
    logger.info("Ingestion complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from-export", type=Path, help="load from a backup made with --export instead of data/")
    ap.add_argument("--export", type=Path, help="also write a gzipped JSONL backup of what gets loaded")
    args = ap.parse_args()

    papers = load_export(args.from_export) if args.from_export else load_papers()
    if args.export:
        export_papers(papers, args.export)

    from neo4j import GraphDatabase

    with GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ.get("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"]),
    ) as drv:
        drv.verify_connectivity()
        ingest(drv, papers)
