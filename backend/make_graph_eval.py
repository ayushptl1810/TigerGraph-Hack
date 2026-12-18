"""Generate graph-shaped eval questions: each needs 2-3 papers linked by CITES edges.

    SSL_CERT_FILE=$(python -m certifi) python make_graph_eval.py [--pairs 28] [--chains 12] [--seed 7]

Writes evaluation/evaluation_graph.json (a bare --out name goes to evaluation/) in the evaluation_set.json schema, plus `source_ids` and `split`
("dev" for the first 10 shuffled questions, "test" for the rest).
"""
import argparse
import json
import logging
import os
import random
import re

from dotenv import load_dotenv
from groq import Groq, RateLimitError

from core.pipeline_3.graph import PaperGraph
from services.graph_eval import leaks_title
from services.llm_utils import GROQ_GEN_KWARGS, require_text

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL = "openai/gpt-oss-120b"
OUT_PATH = "evaluation_graph.json"
EVAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluation")
DEV_SIZE = 10

SYSTEM = (
    "You write evaluation questions for a research-paper question-answering system.\n"
    "You get the abstracts of 2 or 3 papers; each cites the next one in the list.\n"
    "Write ONE question that can only be answered by combining facts from EVERY paper, "
    "and a reference answer of 2-4 sentences that uses only facts stated in the abstracts.\n"
    "Rules for the question: describe each paper by what it does or finds; NEVER use a paper's "
    "title, a method or system name, or an acronym coined by that paper. A reader who has not "
    "seen these papers must still understand the question. The question may mention that one "
    "line of work builds on another.\n"
    'Reply with ONLY JSON: {"question": "...", "answer": "..."}'
)


RELATIONAL_SYSTEM = (
    "You write HARD evaluation questions for a research-paper question-answering system.\n"
    "You get the abstracts of 2 or 3 papers; each cites the next one in the list.\n"
    "Write ONE short question (under 30 words) that briefly identifies ONLY PAPER 1 by its general "
    "topic, and asks for a specific fact that appears ONLY in the LAST paper (the earlier work it "
    "builds on). Do not describe the last paper's topic in the question. The reader should need to "
    "follow the citation to find the answer. Give a reference answer of 1-3 sentences using only "
    "facts stated in the abstracts.\n"
    "Rules: NEVER use any paper's title, method or system name, or acronym coined by a paper.\n"
    'Reply with ONLY JSON: {"question": "...", "answer": "..."}'
)


def _clients() -> list[Groq]:
    keys = [os.environ.get(f"GROQ_API_KEY_{i}") for i in range(1, 4)]
    return [Groq(api_key=k) for k in keys if k]


def _generate(clients: list[Groq], papers: list[dict], system: str = SYSTEM) -> dict:
    user = "\n\n".join(
        f"PAPER {i + 1}: {p['title']}\nABSTRACT: {p['abstract']}" for i, p in enumerate(papers)
    )
    for client in clients:
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.4,
                **GROQ_GEN_KWARGS,
            )
            break
        except RateLimitError:
            continue
    else:
        raise RuntimeError("all Groq keys rate-limited")
    raw = require_text(resp.choices[0].message.content, "question generation")
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    return json.loads(raw)


def _collect(clients, groups: list[list[dict]], kind: str, want: int, system: str = SYSTEM) -> list[dict]:
    kept: list[dict] = []
    for papers in groups:
        if len(kept) >= want:
            break
        try:
            out = _generate(clients, papers, system)
            question, answer = out["question"].strip(), out["answer"].strip()
        except Exception as e:
            logger.warning(f"generation failed: {e}")
            continue
        if not question or not answer or leaks_title(question, [p["title"] for p in papers]):
            logger.info(f"rejected (empty or names a paper): {question[:80]}")
            continue
        kept.append({
            "work_id": papers[0]["paper_id"],
            "type": kind,
            "question": question,
            "correct_answer": answer,
            "source_ids": [p["paper_id"] for p in papers],
        })
        logger.info(f"kept {kind} {len(kept)}/{want}: {question[:80]}")
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=28)
    ap.add_argument("--chains", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--style", choices=["detailed", "relational"], default="detailed")
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()
    system = RELATIONAL_SYSTEM if args.style == "relational" else SYSTEM
    kind_prefix = "rel" if args.style == "relational" else "graph"

    graph = PaperGraph()
    clients = _clients()
    # Sample 3x the target: some generations fail the leak filter.
    items = _collect(clients, graph.citation_pairs(args.pairs * 3), f"{kind_prefix}-pair", args.pairs, system)
    items += _collect(clients, graph.citation_chains(args.chains * 3), f"{kind_prefix}-chain", args.chains, system)

    random.Random(args.seed).shuffle(items)
    for i, item in enumerate(items):
        item["split"] = "dev" if i < DEV_SIZE else "test"
    out = args.out if os.sep in args.out else os.path.join(EVAL_DIR, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(items, f, indent=2)
    logger.info(f"Wrote {len(items)} questions to {out}")


if __name__ == "__main__":
    main()
