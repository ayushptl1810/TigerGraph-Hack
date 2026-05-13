"""Pipeline 3: GraphRAG — TigerGraph vector search + graph traversal + Groq LLM.

Flow: query decomposition → TG vector search + topic entity linking
      → 1-hop citation expansion → RRF merge → cross-encoder rerank
      → full-text context assembly → Groq synthesis.
"""
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pyTigerGraph as tg
from dotenv import load_dotenv
from groq import Groq, RateLimitError as GroqRateLimitError
from sentence_transformers import CrossEncoder, SentenceTransformer

sys.path.append(str(Path(__file__).parents[2]))

from services.metrics_service import MetricsService
from services.paper_fetcher import PaperFetcher
from core.pipeline_3.queries import (
    install_queries,
    parse_paper_results,
    TG_HOST, TG_PORT, TG_USER, TG_PASS, GRAPH,
)

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_DEFAULT_MODEL   = "llama-3.3-70b-versatile"
_DECOMPOSE_MODEL = "llama-3.1-8b-instant"
_DENSE_MODEL     = "BAAI/bge-large-en-v1.5"
_RERANKER_MODEL  = "BAAI/bge-reranker-v2-m3"

_PIN_K = 3  # top vector seeds always guaranteed a slot in final top_n

_STOP_WORDS = {
    "what", "which", "when", "where", "who", "how", "why", "does", "do",
    "is", "are", "was", "were", "the", "this", "that", "these", "those",
    "a", "an", "and", "or", "but", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "into", "about", "between", "each", "other",
    "have", "has", "had", "their", "they", "both", "used", "uses", "using",
    "also", "can", "its", "such", "more", "than", "some", "any", "only",
}


@dataclass
class _GroqUsage:
    """Maps Groq usage fields to the shape MetricsService expects."""
    prompt_token_count: int
    candidates_token_count: int


class PipelineGraphRAG:
    """Pipeline 3: TigerGraph GraphRAG.

    Retrieval uses three independent signals merged with RRF:
    (a) Dense vector search on Paper.embedding
    (b) Topic entity linking via HAS_TOPIC edges (score-weighted)
    (c) 1-hop citation expansion via CITES (both directions)
    Final ranking by cross-encoder (bge-reranker-v2-m3).
    """

    def __init__(
        self,
        vector_top_k: int = 50,
        rerank_top_n: int = 10,
        max_full_text: int = 3,
    ):
        self.vector_top_k = vector_top_k
        self.rerank_top_n = rerank_top_n
        self.max_full_text = max_full_text

        self.model_name = os.environ.get("GROQ_MODEL", _DEFAULT_MODEL)
        _keys = [os.environ.get(f"GROQ_API_KEY_{i}") for i in range(1, 4)]
        _keys = [k for k in _keys if k]
        if not _keys:
            _keys = [os.environ["GROQ_API_KEY"]]
        self._groq_clients = [Groq(api_key=k) for k in _keys]
        self._groq_key_idx = 0
        logger.info(f"Loaded {len(self._groq_clients)} Groq API key(s).")

        self.fetcher = PaperFetcher()
        self.metrics = MetricsService(self.model_name)

        logger.info("Connecting to TigerGraph...")
        self.conn = tg.TigerGraphConnection(
            host=TG_HOST,
            graphname=GRAPH,
            username=TG_USER,
            password=TG_PASS,
            restppPort=TG_PORT,
            gsPort=TG_PORT,
        )

        logger.info("Installing/verifying GSQL queries...")
        install_queries()

        logger.info("Loading embeddings and paper index...")
        self._embeddings, self._paper_ids = self._load_embeddings()

        logger.info("Loading dense embedding model...")
        self.dense = SentenceTransformer(_DENSE_MODEL)

        logger.info("Loading cross-encoder reranker...")
        self.reranker = CrossEncoder(_RERANKER_MODEL, max_length=1024)

        logger.info("PipelineGraphRAG ready.")

    # ------------------------------------------------------------------
    # Groq call with key rotation on rate limit
    # ------------------------------------------------------------------
    def _groq_call(self, **kwargs):
        for _ in range(len(self._groq_clients)):
            try:
                return self._groq_clients[self._groq_key_idx].chat.completions.create(**kwargs)
            except GroqRateLimitError:
                next_idx = (self._groq_key_idx + 1) % len(self._groq_clients)
                if next_idx == self._groq_key_idx:
                    raise
                logger.warning(
                    f"Rate limit on Groq key {self._groq_key_idx + 1}, "
                    f"rotating to key {next_idx + 1}..."
                )
                self._groq_key_idx = next_idx
        raise GroqRateLimitError("All Groq API keys exhausted.")

    # ------------------------------------------------------------------
    # Query decomposition (same logic as Pipeline 2)
    # ------------------------------------------------------------------
    def _decompose_query(self, query: str) -> dict:
        """Detect true multi-paper questions and split into sub-queries.

        Returns {"is_multi_hop": bool, "sub_queries": [str, ...]}.
        """
        try:
            response = self._groq_call(
                model=_DECOMPOSE_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You classify scientific search queries as single-hop or multi-hop.\n\n"
                            "MULTI-HOP = the question EXPLICITLY references 2+ DISTINCT papers or methods "
                            "that must each be independently retrieved. "
                            "Look for: 'Both X and Y', 'X paper and Y paper', 'X review and Y review', "
                            "or a comparison between two named systems from different papers.\n\n"
                            "SINGLE-HOP = anything else, INCLUDING multi-part questions about ONE topic.\n\n"
                            "SINGLE-HOP examples (is_multi_hop=false):\n"
                            "  'What three components does X have and what does each do?' → one paper\n"
                            "  'What does ADMET stand for and why does ADMETlab 2.0 address it?' → one paper\n"
                            "  'What makes DPMD first-principles based and what symmetries does it preserve?' → one paper\n\n"
                            "MULTI-HOP examples (is_multi_hop=true, max 2 sub-queries):\n"
                            "  'Both CGCNN and DPMD apply neural networks... what does each predict?' → two papers\n"
                            "  'The HuggingFace paper and the molecular representations paper both...' → two papers\n\n"
                            "Return ONLY valid JSON, no markdown fences:\n"
                            '{"is_multi_hop": false, "sub_queries": ["original query"]}\n'
                            "or\n"
                            '{"is_multi_hop": true, "sub_queries": ["focused query about paper A", "focused query about paper B"]}'
                        ),
                    },
                    {"role": "user", "content": query},
                ],
                temperature=0.0,
                max_tokens=256,
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            result = json.loads(raw)
            if not isinstance(result.get("sub_queries"), list) or not result["sub_queries"]:
                return {"is_multi_hop": False, "sub_queries": [query]}

            if result.get("is_multi_hop") and len(result["sub_queries"]) >= 2:
                subs = result["sub_queries"]
                override = False

                def _cap_pairs(text):
                    tokens = text.split()
                    return {
                        (tokens[i].lower(), tokens[i + 1].lower())
                        for i in range(len(tokens) - 1)
                        if tokens[i][0].isupper() and tokens[i + 1][0].isupper()
                        and len(tokens[i]) > 1 and len(tokens[i + 1]) > 1
                    }
                if _cap_pairs(subs[0]) & _cap_pairs(subs[1]):
                    override = True

                if not override and re.search(r'\bit\b', subs[1], re.IGNORECASE):
                    has_named_system = re.search(
                        r'\b([A-Z]{2,}|[A-Z][a-z]+[A-Z][a-zA-Z]*)\b',
                        subs[0] + " " + subs[1]
                    )
                    if not has_named_system:
                        override = True

                # "the library/paper/model/system/method/framework" in sub_q[1]
                # is a definite backreference to the entity named in sub_q[0] → same paper
                if not override and re.search(
                    r'\bthe\s+(library|paper|model|system|method|framework|approach|algorithm|tool|platform)\b',
                    subs[1], re.IGNORECASE,
                ):
                    override = True

                if override:
                    logger.info("Multi-hop override: sub-queries target same paper — single-hop.")
                    result = {"is_multi_hop": False, "sub_queries": [query]}

            logger.info(f"Decomposition: multi_hop={result['is_multi_hop']}, subs={result['sub_queries']}")
            return result
        except Exception as e:
            logger.warning(f"Query decomposition failed ({e}), using original query.")
            return {"is_multi_hop": False, "sub_queries": [query]}

    # ------------------------------------------------------------------
    # Startup loaders
    # ------------------------------------------------------------------
    def _load_embeddings(self) -> tuple[np.ndarray, list[str]]:
        embed_path = Path(__file__).parent / "embeddings.npy"
        data_dir = Path(__file__).parents[2] / "data"
        if not embed_path.exists():
            logger.warning(f"embeddings.npy not found at {embed_path}. Vector search disabled.")
            return np.zeros((0, 1024), dtype=np.float32), []
        embeddings = np.load(embed_path).astype(np.float32)
        paper_ids = [f.stem for f in sorted(data_dir.glob("*.json"))]
        if len(paper_ids) != len(embeddings):
            n = min(len(paper_ids), len(embeddings))
            logger.warning(
                f"Embedding count ({len(embeddings)}) != paper file count ({len(paper_ids)}). "
                f"Truncating to {n}."
            )
            paper_ids = paper_ids[:n]
            embeddings = embeddings[:n]
        logger.info(f"Loaded {len(paper_ids)} paper embeddings.")
        return embeddings, paper_ids

    # ------------------------------------------------------------------
    # Graph retrieval
    # ------------------------------------------------------------------
    def _embed_query(self, query: str) -> list[float]:
        return self.dense.encode(query, normalize_embeddings=True).tolist()

    def _get_papers_by_ids(self, paper_ids: list[str]) -> list[dict]:
        if not paper_ids:
            return []
        try:
            response = self.conn.runInstalledQuery(
                "get_papers_by_ids", {"paper_ids": paper_ids}
            )
            return parse_paper_results(response)
        except Exception as e:
            logger.warning(f"get_papers_by_ids failed: {e}")
            return []

    def _vector_search(self, query_vec: list[float], top_k: int = 50) -> list[dict]:
        if self._embeddings.size == 0:
            return []
        q = np.array(query_vec, dtype=np.float32)
        scores = self._embeddings @ q
        n = min(top_k, len(self._paper_ids))
        top_indices = scores.argsort()[-n:][::-1]
        top_ids = [self._paper_ids[i] for i in top_indices]
        return self._get_papers_by_ids(top_ids)

    def _extract_topic_keywords(self, query: str) -> list[str]:
        words = re.findall(r'\b[a-zA-Z]{4,}\b', query)
        keywords = [w for w in words if w.lower() not in _STOP_WORDS]
        return sorted(set(keywords), key=len, reverse=True)[:3]

    def _topic_search(self, keywords: list[str], top_k: int = 20) -> list[dict]:
        if not keywords:
            return []

        def _search_one(kw: str) -> list[dict]:
            try:
                response = self.conn.runInstalledQuery(
                    "search_papers_by_topic",
                    {"pattern": f"%{kw}%", "top_k": top_k},
                )
                return parse_paper_results(response)
            except Exception as e:
                logger.warning(f"Topic search for '{kw}' failed: {e}")
                return []

        papers: list[dict] = []
        seen: set[str] = set()
        with ThreadPoolExecutor(max_workers=len(keywords)) as pool:
            for result in pool.map(_search_one, keywords):
                for p in result:
                    pid = p.get("paper_id", "")
                    if pid and pid not in seen:
                        seen.add(pid)
                        papers.append(p)
        return papers

    def _expand_neighborhood(self, paper_ids: list[str]) -> list[dict]:
        if not paper_ids:
            return []
        try:
            response = self.conn.runInstalledQuery(
                "expand_paper_neighborhood",
                {"seed_ids": paper_ids},
            )
            return parse_paper_results(response)
        except Exception as e:
            logger.warning(f"Neighborhood expansion failed: {e}")
            return []

    def _rrf_merge(self, *result_lists: list[dict], k: int = 60) -> list[dict]:
        """Reciprocal Rank Fusion across multiple ranked result lists."""
        scores: dict[str, float] = {}
        paper_map: dict[str, dict] = {}
        for result_list in result_lists:
            for rank, paper in enumerate(result_list, start=1):
                pid = paper.get("paper_id", "")
                if not pid:
                    continue
                scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
                if pid not in paper_map:
                    paper_map[pid] = paper
        sorted_pids = sorted(scores, key=lambda p: scores[p], reverse=True)
        return [paper_map[pid] for pid in sorted_pids]

    # ------------------------------------------------------------------
    # Sub-query retrieval (vector + topic in parallel, then expand)
    # ------------------------------------------------------------------
    def _retrieve_for_sub_query(self, sub_q: str) -> tuple[list[dict], list[dict]]:
        """Return (full_candidate_pool, top_vector_seeds) for pinning."""
        q_vec = self._embed_query(sub_q)
        keywords = self._extract_topic_keywords(sub_q)
        with ThreadPoolExecutor(max_workers=2) as pool:
            vec_fut = pool.submit(self._vector_search, q_vec, 30)
            topic_fut = pool.submit(self._topic_search, keywords, 20)
            vec_results = vec_fut.result()
            topic_results = topic_fut.result()
        merged = self._rrf_merge(vec_results, topic_results)
        seed_ids = [p["paper_id"] for p in merged[:20] if p.get("paper_id")]
        expanded = self._expand_neighborhood(seed_ids)
        return self._rrf_merge(merged, expanded), vec_results[:_PIN_K]

    def _merge_pinned(
        self, reranked: list[dict], seeds: list[dict], top_n: int, max_pin: int = _PIN_K
    ) -> list[dict]:
        """Guarantee top max_pin vector seeds appear first, fill remaining from reranked."""
        pinned = self._deduplicate_papers(seeds, max_pin)
        pinned_ids = {p.get("paper_id") for p in pinned}
        fill = [p for p in reranked if p.get("paper_id") not in pinned_ids]
        return pinned + fill[: top_n - len(pinned)]

    # ------------------------------------------------------------------
    # Reranking
    # ------------------------------------------------------------------
    def _rerank(self, query: str, candidates: list[dict], top_n: int = 10) -> list[dict]:
        if not candidates:
            return []
        pairs = [
            [query, f"{c.get('title', '')}\n{c.get('abstract', '')}"]
            for c in candidates
        ]
        scores = self.reranker.predict(pairs, batch_size=16)
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        return [c for _, c in ranked[:top_n]]

    # ------------------------------------------------------------------
    # Structure-aware passage extraction (same as Pipeline 2)
    # ------------------------------------------------------------------
    def _extract_relevant_passages(
        self, full_text: str, query: str, paper_title: str = "",
        top_k: int = 8, target_tokens: int = 600,
    ) -> str:
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', full_text)
        if not sentences:
            return full_text

        passages: list[str] = []
        current: list[str] = []
        current_len = 0
        for sent in sentences:
            current.append(sent)
            current_len += len(sent)
            if current_len >= target_tokens:
                passages.append(" ".join(current))
                current = [current[-1]] if len(current) > 1 else []
                current_len = len(current[0]) if current else 0
        if current:
            passages.append(" ".join(current))

        if len(passages) <= top_k:
            return full_text

        texts = [query] + passages
        embeddings = self.dense.encode(
            texts, normalize_embeddings=True, show_progress_bar=False, batch_size=64
        )
        dense_scores = embeddings[1:] @ embeddings[0]
        stage1_k = min(30, len(passages))
        stage1_indices = dense_scores.argsort()[-stage1_k:][::-1].tolist()

        mandatory = {0}
        stage1_pool = sorted(set(stage1_indices) | mandatory)

        pairs = [[query, passages[i]] for i in stage1_pool]
        rerank_scores = self.reranker.predict(pairs, batch_size=32)
        scored = sorted(zip(rerank_scores, stage1_pool), key=lambda x: x[0], reverse=True)

        top_by_reranker = [idx for _, idx in scored if idx not in mandatory][: top_k - 1]
        top_indices = sorted(mandatory | set(top_by_reranker))

        prefix = f"[Source: {paper_title}]" if paper_title else ""
        selected = []
        for idx in top_indices:
            passage_text = passages[idx].strip()
            selected.append(f"{prefix}\n{passage_text}" if prefix else passage_text)

        return "\n\n[...]\n\n".join(selected)

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------
    def _deduplicate_papers(self, papers: list[dict], top_n: int) -> list[dict]:
        seen: set[str] = set()
        deduped = []
        for p in papers:
            pid = p.get("paper_id")
            if pid and pid not in seen:
                seen.add(pid)
                deduped.append(p)
            if len(deduped) >= top_n:
                break
        return deduped

    # ------------------------------------------------------------------
    # Sub-query coverage enforcement (adapted from Pipeline 2)
    # ------------------------------------------------------------------
    def _ensure_sub_query_coverage(
        self, top_papers: list[dict], sub_queries: list[str], top_n: int
    ) -> list[dict]:
        if not top_papers:
            return []
        COVERAGE_THRESHOLD = 0.1
        for sub_q in sub_queries:
            pairs = [
                [sub_q, f"{p.get('title', '')}\n{p.get('abstract', '')}"]
                for p in top_papers
            ]
            scores = self.reranker.predict(pairs)
            if float(max(scores)) > COVERAGE_THRESHOLD:
                continue
            logger.info(f"Coverage gap for: {sub_q[:60]}... fetching targeted paper.")
            q_vec = self._embed_query(sub_q)
            extra = self._vector_search(q_vec, top_k=5)
            reranked_extra = self._rerank(sub_q, extra, top_n=1)
            if reranked_extra:
                pid = reranked_extra[0].get("paper_id")
                if pid not in {p.get("paper_id") for p in top_papers}:
                    # Insert after the pinned block so it lands in the full-text fetch window
                    insert_pos = min(_PIN_K, len(top_papers))
                    top_papers.insert(insert_pos, reranked_extra[0])
        return self._deduplicate_papers(top_papers, top_n)

    # ------------------------------------------------------------------
    # Context assembly with parallel full-text fetch (adapted from Pipeline 2)
    # ------------------------------------------------------------------
    def _build_context(
        self, top_papers: list[dict], query: str, max_full_text: int = None
    ) -> tuple[str, list[str], list[str]]:
        if max_full_text is None:
            max_full_text = self.max_full_text
        papers_to_fetch = top_papers[:max_full_text]
        remaining = top_papers[max_full_text:]

        def _fetch(args: tuple[int, dict]) -> tuple[int, dict, str | None]:
            i, paper = args
            logger.info(f"Fetching full text: {paper.get('title', '')[:60]}")
            return i, paper, self.fetcher.fetch_full_text(paper["paper_id"])

        _FETCH_TIMEOUT = 25  # seconds per PDF — prevents slow servers from blocking forever
        fetch_results: dict[int, tuple[dict, str | None]] = {}
        with ThreadPoolExecutor(max_workers=max(1, max_full_text)) as pool:
            futures = {pool.submit(_fetch, args): args[0] for args in enumerate(papers_to_fetch)}
            for future, idx in futures.items():
                try:
                    i, paper, text = future.result(timeout=_FETCH_TIMEOUT)
                    fetch_results[i] = (paper, text)
                except Exception as exc:
                    logger.warning(f"Full text fetch timed out or failed for paper {idx}: {exc}")
                    fetch_results[idx] = (papers_to_fetch[idx], None)

        context_parts: list[str] = []
        abstracts: list[str] = []
        full_text_titles: list[str] = []

        full_text_count = sum(
            1 for i in range(len(papers_to_fetch))
            if fetch_results[i][1] and len(fetch_results[i][1]) > 1000
        )
        adaptive_top_k = max(6, 12 // max(1, full_text_count))

        for i in range(len(papers_to_fetch)):
            paper, full_text = fetch_results[i]
            abstract = paper.get("abstract", "")
            title = paper.get("title", "")
            abstracts.append(abstract)
            if full_text and len(full_text) > 1000:
                content = self._extract_relevant_passages(
                    full_text, query, paper_title=title, top_k=adaptive_top_k
                )
                context_parts.append(
                    f"--- PAPER {i} [{title}] (FULL TEXT, RELEVANT PASSAGES) ---\n{content}\n"
                )
                full_text_titles.append(title)
            else:
                context_parts.append(f"--- PAPER {i} [{title}] (ABSTRACT) ---\n{abstract}\n")

        for j, paper in enumerate(remaining, start=len(papers_to_fetch)):
            abstract = paper.get("abstract", "")
            title = paper.get("title", "")
            abstracts.append(abstract)
            context_parts.append(f"--- PAPER {j} [{title}] (ABSTRACT) ---\n{abstract}\n")

        if not full_text_titles:
            logger.info("No full text in top papers — scanning remaining for fallback...")
            for paper in remaining:
                title = paper.get("title", "")
                try:
                    with ThreadPoolExecutor(max_workers=1) as _pool:
                        full_text = _pool.submit(
                            self.fetcher.fetch_full_text, paper["paper_id"]
                        ).result(timeout=_FETCH_TIMEOUT)
                except Exception:
                    full_text = None
                if full_text and len(full_text) > 1000:
                    content = self._extract_relevant_passages(
                        full_text, query, paper_title=title, top_k=8
                    )
                    context_parts.append(
                        f"--- FALLBACK PAPER [{title}] (FULL TEXT, RELEVANT PASSAGES) ---\n{content}\n"
                    )
                    full_text_titles.append(title)
                    break

        return "\n".join(context_parts), abstracts, full_text_titles

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def run(self, query: str, ground_truth: str = None) -> dict:
        start = time.time()
        logger.info(f"Pipeline 3 (GraphRAG) query: {query}")

        decomposition = self._decompose_query(query)

        if decomposition["is_multi_hop"]:
            all_candidates: list[dict] = []
            all_seeds: list[dict] = []
            with ThreadPoolExecutor(max_workers=len(decomposition["sub_queries"])) as pool:
                futures = [
                    pool.submit(self._retrieve_for_sub_query, sq)
                    for sq in decomposition["sub_queries"]
                ]
                for fut in as_completed(futures):
                    candidates, seeds = fut.result()
                    all_candidates.extend(candidates)
                    all_seeds.extend(seeds)
            unique_candidates = self._deduplicate_papers(all_candidates, top_n=self.vector_top_k)
            reranked = self._rerank(query, unique_candidates, top_n=self.rerank_top_n)
            n_subs = len(decomposition["sub_queries"])
            top_papers = self._merge_pinned(
                reranked, all_seeds, self.rerank_top_n, max_pin=_PIN_K * n_subs
            )
            top_papers = self._ensure_sub_query_coverage(
                top_papers, decomposition["sub_queries"], top_n=self.rerank_top_n
            )
        else:
            candidates, seeds = self._retrieve_for_sub_query(query)
            reranked = self._rerank(query, candidates, top_n=self.rerank_top_n)
            top_papers = self._merge_pinned(reranked, seeds, self.rerank_top_n)

        max_ft = self.max_full_text if decomposition["is_multi_hop"] else min(2, self.max_full_text)
        full_context, abstracts, full_text_titles = self._build_context(
            top_papers, query, max_full_text=max_ft
        )

        system_msg = (
            "You are an expert AI research assistant specializing in scientific literature synthesis. "
            "Answer the query using ONLY the provided paper context. Speak with absolute certainty.\n\n"
            "Rules:\n"
            "1. Answer directly and immediately. Do NOT use any preamble like 'Based on the provided papers', "
            "'According to the context', or 'It can be inferred'. Start the response with the subject of the question.\n"
            "2. Quote technical terms EXACTLY as they appear in the papers. "
            "For any list of methods, data sources, properties, or named items: copy the exact words. "
            "Do NOT substitute synonyms or rephrase — "
            "e.g. 'large-scale simulations' must not become 'multi-scale simulations'; "
            "'field measurements' must not become 'real data from the field'.\n"
            "3. Be complete — address EVERY part of the question. For list questions, include "
            "every item. For comparison questions, cover EACH paper explicitly.\n"
            "4. Never add disclaimers, caveats, hedges, or uncertainty statements. "
            "Do not state that information is missing or unclear. If a detail is missing, omit it silently.\n"
            "5. Do not use square brackets or cite PAPER numbers in the final text.\n"
            "6. Prefer concise, precise, and highly technical language."
        )
        user_msg = f"QUERY: {query}\n\nCONTEXT:\n{full_context}"

        try:
            response = self._groq_call(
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
                ground_truth=ground_truth,
            )

            return {
                "answer": answer,
                "sources": [p.get("title", "") for p in top_papers],
                "metrics": stats,
                "selected_papers": full_text_titles,
                "query_decomposition": decomposition,
            }

        except Exception as e:
            logger.error(f"Pipeline 3 error: {e}")
            return {"error": str(e), "answer": "Error generating response."}
