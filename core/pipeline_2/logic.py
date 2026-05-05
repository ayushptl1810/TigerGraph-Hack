"""Pipeline 2: Hybrid RAG — vector search + reranker + Groq LLM."""
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

# Project root on path so services/ imports resolve
sys.path.append(str(Path(__file__).parents[2]))
# pipeline-2 dir on path so indexer/retriever imports resolve
sys.path.append(str(Path(__file__).parent))

from indexer import build_index
from retriever import HybridRetriever
from services.metrics_service import MetricsService
from services.paper_fetcher import PaperFetcher

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_STORAGE_PATH = str(Path(__file__).parent / "qdrant_storage")
_DEFAULT_MODEL = "llama-3.1-8b-instant"


@dataclass
class _GroqUsage:
    """Maps Groq usage fields to the shape MetricsService expects."""
    prompt_token_count: int
    candidates_token_count: int


class PipelineRAG:
    """
    Pipeline 2: Hybrid RAG.
    Flow: hybrid search (RRF) → cross-encoder rerank → full-text fetch → Groq synthesis.

    Run the indexer once before starting the server:
        .venv/bin/python core/pipeline-2/indexer.py
    """

    def __init__(
        self,
        retrieval_top_k: int = 50,
        rerank_top_n: int = 10,
        max_full_text: int = 10,
    ):
        self.retrieval_top_k = retrieval_top_k
        self.rerank_top_n = rerank_top_n
        self.max_full_text = max_full_text

        self.model_name = os.environ.get("GROQ_MODEL", _DEFAULT_MODEL)
        self.groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
        self.fetcher = PaperFetcher()
        self.metrics = MetricsService(self.model_name)

        logger.info("Ensuring Qdrant index exists...")
        build_index(storage_path=_STORAGE_PATH)

        logger.info("Initializing retriever (loading models)...")
        self.retriever = HybridRetriever(storage_path=_STORAGE_PATH)

    def _select_best_paper(self, query: str, candidates: list[dict]) -> int:
        """Step 1: Ask LLM to pick the best paper that HAS full text available."""
        selection_parts = []
        for i, c in enumerate(candidates):
            has_full = " [FULL TEXT AVAILABLE]" if (c.get("pdf_url") or c.get("landing_page")) else " [Abstract Only]"
            selection_parts.append(f"[{i}] {c.get('title')}{has_full}\nAbstract: {c.get('abstract', '')[:300]}...")
        
        selection_context = "\n\n".join(selection_parts)
        logger.info(f"Selection candidates:\n{selection_context}")
        
        prompt = (
            f"Query: '{query}'\n\n"
            "Task: Select the most RELEVANT paper to answer this query.\n"
            "Rules:\n"
            "1. Relevance to the specific technical query is the #1 priority.\n"
            "2. If multiple papers are equally relevant, prefer those with [FULL TEXT AVAILABLE].\n"
            "3. If no paper is relevant, pick the best available match.\n\n"
            f"Candidates:\n{selection_context}\n\n"
            "Return ONLY the index number [0-9]."
        )
        
        try:
            res = self.groq_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0.0
            )
            idx_str = res.choices[0].message.content.strip().strip("[]")
            return int(''.join(filter(str.isdigit, idx_str)))
        except Exception:
            return 0

    def run(self, query: str, ground_truth: str = None) -> dict:
        start = time.time()
        logger.info(f"Pipeline 2 query: {query}")

        candidates = self.retriever.search(query, top_k=self.retrieval_top_k)
        top_papers = self.retriever.rerank(query, candidates, top_n=10)
        
        logger.info("Step 1: Access-Aware agentic selection...")
        best_idx = self._select_best_paper(query, top_papers)
        best_idx = min(best_idx, len(top_papers) - 1)
        
        context_parts = []
        abstracts = []
        selected_paper_title = top_papers[best_idx].get("title")

        for i, paper in enumerate(top_papers):
            abstracts.append(paper.get("abstract", ""))
            
            # If this is the one we want to read in full
            if i == best_idx:
                logger.info(f"Attempting full text fetch for: {selected_paper_title[:50]}")
                full_text = self.fetcher.fetch_full_text(paper["paper_id"])
                
                if full_text and len(full_text) > 1000: # Verify it's actually substantial
                    content = full_text[:12000] # Increased to 12k chars
                    context_parts.append(f"--- SELECTED PAPER {i} (FULL TEXT) ---\n{content}\n")
                else:
                    logger.warning("Selected paper fetch failed or returned abstract. Falling back.")
                    context_parts.append(f"--- PAPER {i} (ABSTRACT ONLY) ---\n{paper.get('abstract', '')}\n")
            else:
                context_parts.append(f"--- PAPER {i} (ABSTRACT ONLY) ---\n{paper.get('abstract', '')[:800]}\n")

        full_context = "\n".join(context_parts)

        # 5. Groq synthesis
        system_msg = (
            "You are an AI research assistant. Answer based ONLY on the provided context. "
            "Prioritize the SELECTED PAPER for details. Cite sources like [Paper 0]."
        )
        user_msg = f"QUERY: {query}\n\nCONTEXT:\n{full_context}"

        try:
            response = self.groq_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.1,
                max_tokens=1024,
            )

            answer = response.choices[0].message.content
            usage = _GroqUsage(
                prompt_token_count=response.usage.prompt_tokens,
                candidates_token_count=response.usage.completion_tokens,
            )

            stats = self.metrics.process_metrics(
                client=None,
                query=query,
                answer=answer,
                context=full_context,
                usage_metadata=usage,
                start_time=start,
                abstracts_list=abstracts,
                ground_truth=ground_truth
            )

            return {
                "answer": answer,
                "sources": [p.get("title", "") for p in top_papers],
                "metrics": stats,
                "selected_paper": top_papers[best_idx].get("title")
            }

        except Exception as e:
            logger.error(f"Pipeline 2 error: {e}")
            return {"error": str(e), "answer": "Error generating response."}
