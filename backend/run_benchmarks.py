"""Benchmark / ablation runner.

    python run_benchmarks.py --set evaluation_graph.json --split test \\
        --arms p2,off,legacy,filtered --out results_graph.json [--no-bert] [--limit N]

A bare --set name is read from evaluation/, a bare --out name is written to results/.

Arms:  baseline (P1) | p2 (hybrid RAG) | off, legacy, filtered (P3 graph modes).
Results are saved after every question and a rerun skips (arm, question) pairs already saved.
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
for noisy in ("httpx", "httpcore", "sentence_transformers", "huggingface_hub"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# arm -> P3 graph_mode
P3_ARMS = {"off": "off", "legacy": "legacy", "filtered": "filtered"}


def discordant(a: list[bool], b: list[bool]) -> tuple[int, int]:
    """(only a passes, only b passes) over paired per-question pass/fail results."""
    return (
        sum(1 for x, y in zip(a, b) if x and not y),
        sum(1 for x, y in zip(a, b) if y and not x),
    )


def source_recall(returned_ids: list[str], source_ids: list[str]) -> float:
    """Fraction of a question's source papers present in the pipeline's final papers."""
    short = {i.rsplit("/", 1)[-1] for i in returned_ids if i}
    return sum(1 for s in source_ids if s in short) / len(source_ids)


def _resolve(name: str, folder: str) -> str:
    """A bare file name lives in `folder`; anything with a directory part is used as given."""
    return name if os.sep in name else str(Path(__file__).parent / folder / name)


def _is_rate_limit(text: str) -> bool:
    text = str(text).lower()
    return "429" in text and ("rate_limit" in text or "rate limit" in text)


def _load(path: str) -> dict:
    if Path(path).exists():
        try:
            return json.loads(Path(path).read_text())
        except json.JSONDecodeError:
            pass
    return {"detailed_results": {}}


def _save_one(path: str, arm: str, result: dict) -> None:
    data = _load(path)
    entries = data["detailed_results"].setdefault(arm, [])
    entries[:] = [e for e in entries if e.get("question_number") != result["question_number"]]
    entries.append(result)
    entries.sort(key=lambda r: r["question_number"])
    Path(path).write_text(json.dumps(data, indent=2))


def _summarize(path: str) -> dict:
    """Pass counts per arm, and discordant counts of every arm vs p2 and vs off."""
    detailed = _load(path)["detailed_results"]
    passes = {
        arm: {e["question_number"]: e.get("judge") == "PASS" for e in entries if e.get("judge")}
        for arm, entries in detailed.items()
    }
    summary: dict = {arm: {"pass": sum(p.values()), "n": len(p)} for arm, p in passes.items()}
    for arm in detailed:
        summary.setdefault(arm, {"pass": 0, "n": 0})
    for arm, entries in detailed.items():
        recalls = [e["source_recall"] for e in entries if e.get("source_recall") is not None]
        if recalls:
            summary[arm]["source_recall"] = round(sum(recalls) / len(recalls), 3)
    for arm, p in passes.items():
        for ref in ("p2", "off"):
            if ref == arm or ref not in passes:
                continue
            shared = sorted(set(p) & set(passes[ref]))
            only_arm, only_ref = discordant([p[q] for q in shared], [passes[ref][q] for q in shared])
            summary[arm][f"vs_{ref}"] = {"only_this": only_arm, f"only_{ref}": only_ref}
    data = _load(path)
    data["summary"] = summary
    Path(path).write_text(json.dumps(data, indent=2))
    return summary


def _build_pipelines(arms: list[str]) -> dict:
    pipes: dict = {}
    if "baseline" in arms:
        from core.pipeline_1.logic import PipelineLLMOnly
        pipes["baseline"] = PipelineLLMOnly(top_n=5, max_full_text=5)
    if "p2" in arms:
        from core.pipeline_2.logic import PipelineRAG
        pipes["p2"] = PipelineRAG(retrieval_top_k=50, rerank_top_n=10)
    if any(a in P3_ARMS for a in arms):
        from core.pipeline_3.logic import PipelineGraphRAG
        # One embedded Qdrant store allows one client, so P3 reuses P2's retriever when present.
        retriever = pipes["p2"].retriever if "p2" in pipes else None
        pipes["p3"] = PipelineGraphRAG(rerank_top_n=10, retriever=retriever)
    return pipes


def _run_arm(pipes: dict, arm: str, question: str, ground_truth: str, retrieval_only: bool = False) -> dict:
    if arm in P3_ARMS:
        pipes["p3"].graph_mode = P3_ARMS[arm]
        pipe = pipes["p3"]
    else:
        pipe = pipes[arm]
    if retrieval_only:
        return pipe.retrieval_only(question)
    return pipe.run(question, ground_truth=ground_truth)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="qset", default="evaluation_set.json")
    ap.add_argument("--arms", default="p2,filtered")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-bert", action="store_true", help="skip BERTScore (judge verdict only)")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="skip generation and judge; record source_recall only (p2 and P3 arms)")
    args = ap.parse_args()
    args.qset, args.out = _resolve(args.qset, "evaluation"), _resolve(args.out, "results")
    Path(args.out).parent.mkdir(exist_ok=True)

    if args.no_bert:
        os.environ["SKIP_BERTSCORE"] = "1"
    arms = args.arms.split(",")
    unknown = [a for a in arms if a not in P3_ARMS and a not in ("baseline", "p2")]
    if unknown:
        sys.exit(f"unknown arms: {unknown}")
    if args.retrieval_only and "baseline" in arms:
        sys.exit("baseline has no retrieval; drop it with --retrieval-only")

    questions = list(enumerate(json.loads(Path(args.qset).read_text()), start=1))
    if args.split != "all":
        questions = [(n, q) for n, q in questions if q.get("split", "test") == args.split]
    if args.limit:
        questions = questions[: args.limit]

    pipes = _build_pipelines(arms)
    done = {
        (arm, e["question_number"])
        for arm, entries in _load(args.out)["detailed_results"].items()
        for e in entries
        if (e.get("source_recall") is not None if args.retrieval_only else e.get("judge"))
    }

    for n, item in questions:
        question = item["question"]
        truth = item.get("correct_answer") or item.get("exact_answer")
        for arm in arms:
            if (arm, n) in done:
                continue
            logger.info(f"[Q{n}] {arm}: {question[:80]}")
            try:
                out = _run_arm(pipes, arm, question, truth, args.retrieval_only)
            except Exception as e:
                out = {"error": str(e)}
            from services.gpu import free_gpu_cache
            free_gpu_cache()
            if out.get("error"):
                if _is_rate_limit(out["error"]):
                    logger.warning(f"Rate limit on Q{n}; stopping. Rerun to resume.")
                    print(json.dumps(_summarize(args.out), indent=2))
                    return
                logger.error(f"{arm} failed on Q{n}: {out['error']}")
                continue
            m = out.get("metrics", {})
            if args.retrieval_only and not item.get("source_ids"):
                logger.warning(f"Q{n} has no source_ids; skipped")
                continue
            _save_one(args.out, arm, {
                "question_number": n,
                "question": question,
                "type": item.get("type", "factual"),
                "answer": out.get("answer"),
                "judge": m.get("accuracy", {}).get("llm_judge"),
                "bert_score": m.get("accuracy", {}).get("bert_score"),
                "latency": m.get("latency_seconds"),
                "cost": m.get("cost_usd"),
                "tokens": m.get("tokens", {}).get("total"),
                "timings": out.get("timings"),
                "source_recall": (
                    source_recall(out["source_ids"], item["source_ids"])
                    if item.get("source_ids") and out.get("source_ids") is not None else None
                ),
            })

    print(json.dumps(_summarize(args.out), indent=2))


if __name__ == "__main__":
    main()
