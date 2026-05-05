import json
import time
import logging
from pathlib import Path
from core.pipeline_1.logic import PipelineLLMOnly
from core.pipeline_2.logic import PipelineRAG

# Configuration: Toggle which pipelines to run
RUN_BASELINE = False
RUN_HYBRID = True
LIMIT_QUESTIONS = 5 # Set to None to run all questions

# Evaluation Config
GOLDEN_SET_PATH = "evaluation_set.json"
RESULTS_PATH = "benchmark_results.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def load_golden_set():
    with open(GOLDEN_SET_PATH, "r") as f:
        return json.load(f)

def run_benchmark():
    golden_set = load_golden_set()
    if LIMIT_QUESTIONS:
        golden_set = golden_set[:LIMIT_QUESTIONS]
    logger.info(f"Running benchmark on {len(golden_set)} questions...")

    # Initialize Pipelines
    pipelines = {}
    if RUN_BASELINE:
        logger.info("Initializing Baseline Pipeline...")
        pipelines["Baseline (LLM Only)"] = PipelineLLMOnly(top_n=5, max_full_text=5)
    
    if RUN_HYBRID:
        logger.info("Initializing Hybrid RAG Pipeline...")
        # Use small top_k for faster benchmarking
        pipelines["Hybrid RAG (Pipeline 2)"] = PipelineRAG(retrieval_top_k=20, rerank_top_n=5)

    results = {name: [] for name in pipelines.keys()}

    for i, item in enumerate(golden_set):
        question = item["question"]
        correct_answer = item.get("correct_answer") or item.get("exact_answer")
        
        logger.info(f"\n[{i+1}/{len(golden_set)}] Testing Question: {question[:80]}...")

        for name, pipe in pipelines.items():
            logger.info(f"Running {name}...")
            try:
                # Both pipelines have a .run(query, ground_truth) method
                output = pipe.run(question, ground_truth=correct_answer)
                
                # Extract metrics
                m = output.get("metrics", {})
                res = {
                    "question": question,
                    "answer": output.get("answer"),
                    "judge": m.get("accuracy", {}).get("llm_judge"),
                    "bert_score": m.get("accuracy", {}).get("bert_score"),
                    "latency": m.get("latency_seconds"),
                    "cost": m.get("cost_usd"),
                    "tokens": m.get("tokens", {}).get("total")
                }
                results[name].append(res)
                logger.info(f"Result: {res['judge']} | BERT: {res['bert_score']}")
            except Exception as e:
                logger.error(f"Error running {name}: {e}")

    # Calculate Summary Statistics
    summary = {}
    for name, data in results.items():
        if not data: continue
        passes = sum(1 for r in data if r["judge"] == "PASS")
        avg_bert = sum(float(r["bert_score"]) for r in data) / len(data)
        avg_latency = sum(r["latency"] for r in data) / len(data)
        
        summary[name] = {
            "pass_rate": f"{(passes / len(data)) * 100:.1f}%",
            "avg_bert_score": f"{avg_bert:.4f}",
            "avg_latency": f"{avg_latency:.2f}s",
            "total_questions": len(data)
        }

    final_output = {
        "summary": summary,
        "detailed_results": results
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(final_output, f, indent=4)

    # Print Pretty Summary
    print("\n" + "="*50)
    print("BENCHMARK SUMMARY")
    print("="*50)
    for name, stats in summary.items():
        print(f"\nPipeline: {name}")
        print(f"  - Pass Rate:    {stats['pass_rate']}")
        print(f"  - Avg BERTScore: {stats['avg_bert_score']}")
        print(f"  - Avg Latency:   {stats['avg_latency']}")
    print("="*50)
    print(f"Detailed results saved to {RESULTS_PATH}")

if __name__ == "__main__":
    run_benchmark()
