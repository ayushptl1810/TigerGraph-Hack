"""Pipeline 3: GraphRAG — Qdrant hybrid retrieval + TigerGraph graph traversal + Groq LLM.

Architecture:
  Qdrant (dense + BM25)  →  seed papers          [same quality as Pipeline 2]
  TigerGraph             →  graph expansion       [CITES / HAS_TOPIC, only when query warrants]
  RRF merge + cross-encoder rerank → Groq synthesis

TigerGraph is used exclusively for what it does uniquely: traversing citation and topic
edges to surface papers that are graph-adjacent to the retrieval seeds. Everything else
(hybrid text search, reranking, context assembly) reuses Pipeline 2's stack.
"""
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pyTigerGraph as tg
from dotenv import load_dotenv
from groq import Groq, RateLimitError as GroqRateLimitError
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).parents[2]))

from core.pipeline_2.retriever import HybridRetriever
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

_PIN_K = 3  # top Qdrant seeds always guaranteed a slot in final top_n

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
    prompt_token_count: int
    candidates_token_count: int


class PipelineGraphRAG:
    """Pipeline 3: Qdrant hybrid retrieval + TigerGraph graph expansion.

    Differentiator over Pipeline 2: citation (CITES) and topic (HAS_TOPIC)
    graph expansion via TigerGraph, activated only when the query semantically
    justifies it (decided by the decomposition layer).
    """

    def __init__(self, rerank_top_n: int = 10, max_full_text: int = 3, retriever=None):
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

        logger.info("Initializing Qdrant retriever (dense + BM25)...")
        self.retriever = retriever if retriever is not None else HybridRetriever()
        self.dense = self.retriever.dense
        self.reranker = self.retriever.reranker

        logger.info("Loading fast passage embedding model (bge-small-en-v1.5)...")
        self.fast_dense = SentenceTransformer("BAAI/bge-small-en-v1.5")

        logger.info("Connecting to TigerGraph (graph traversal only)...")
        _tg_secret = os.environ.get("TG_SECRET", "")
        if _tg_secret:
            self.conn = tg.TigerGraphConnection(
                host=TG_HOST,
                graphname=GRAPH,
                gsqlSecret=_tg_secret,
                restppPort=str(TG_PORT),
                gsPort=str(TG_PORT),
            )
            self.conn._token = self.conn.getToken(_tg_secret)[0]
            self.conn._session.headers["Authorization"] = f"Bearer {self.conn._token}"
        else:
            self.conn = tg.TigerGraphConnection(
                host=TG_HOST,
                graphname=GRAPH,
                username=TG_USER,
                password=TG_PASS,
                restppPort=str(TG_PORT),
                gsPort=str(TG_PORT),
            )

        logger.info("Installing/verifying GSQL queries...")
        try:
            install_queries()
        except Exception as e:
            logger.warning(f"install_queries failed (non-fatal): {e}")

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
    # Query decomposition + graph signal selection
    # ------------------------------------------------------------------
    def _decompose_query(self, query: str) -> dict:
        """Classify query and select which graph signals to activate.

        Returns:
          is_multi_hop  — True if 2+ distinct papers must be retrieved
          sub_queries   — list of focused retrieval queries
          use_topic     — True if HAS_TOPIC expansion should run
          use_cites     — True if CITES expansion should run
        """
        _FALLBACK = {
            "is_multi_hop": False,
            "sub_queries": [query],
            "use_topic": False,
            "use_cites": False,
        }
        try:
            response = self._groq_call(
                model=_DECOMPOSE_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You classify scientific search queries to decide retrieval strategy.\n\n"
                            "## HOP CLASSIFICATION\n"
                            "MULTI-HOP (is_multi_hop=true): question EXPLICITLY references 2+ DISTINCT "
                            "papers/methods that must each be independently retrieved. "
                            "Look for: 'Both X and Y', 'X paper and Y paper', comparison between two "
                            "named systems from different papers.\n"
                            "SINGLE-HOP (is_multi_hop=false): anything else, including multi-part "
                            "questions about ONE topic or ONE named paper.\n\n"
                            "## GRAPH SIGNAL SELECTION\n"
                            "use_topic=true: query is a broad survey of a research area or field "
                            "(e.g. 'approaches to X', 'methods for Y', 'overview of Z'). "
                            "False for questions about a specific named paper.\n"
                            "use_cites=true: query asks about related/influential work, requires "
                            "synthesis across papers, or is multi-hop. "
                            "False for specific factual questions about one named paper.\n\n"
                            "## EXAMPLES\n"
                            "  'What two factors drove NLP progress according to HuggingFace Transformers?' "
                            "→ is_multi_hop=false, use_topic=false, use_cites=false\n"
                            "  'What are the main approaches to knowledge graph embeddings?' "
                            "→ is_multi_hop=false, use_topic=true, use_cites=true\n"
                            "  'Both CGCNN and DPMD apply neural networks — what does each predict?' "
                            "→ is_multi_hop=true, use_topic=false, use_cites=true\n"
                            "  'How does ADMETlab relate to de novo drug design?' "
                            "→ is_multi_hop=true, use_topic=true, use_cites=true\n\n"
                            "Return ONLY valid JSON, no markdown:\n"
                            '{"is_multi_hop": false, "sub_queries": ["original query"], '
                            '"use_topic": false, "use_cites": false}'
                        ),
                    },
                    {"role": "user", "content": query},
                ],
                temperature=0.0,
                max_tokens=300,
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            result = json.loads(raw)
            if not isinstance(result.get("sub_queries"), list) or not result["sub_queries"]:
                return _FALLBACK

            result.setdefault("use_topic", False)
            result.setdefault("use_cites", False)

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

                if not override and re.search(
                    r'\bthe\s+(library|paper|model|system|method|framework|approach|algorithm|tool|platform)\b',
                    subs[1], re.IGNORECASE,
                ):
                    override = True

                if override:
                    logger.info("Multi-hop override: sub-queries target same paper — single-hop.")
                    result = {
                        "is_multi_hop": False,
                        "sub_queries": [query],
                        "use_topic": result["use_topic"],
                        "use_cites": result["use_cites"],
                    }

            logger.info(
                f"Decomposition: multi_hop={result['is_multi_hop']}, "
                f"use_topic={result['use_topic']}, use_cites={result['use_cites']}, "
                f"subs={result['sub_queries']}"
            )
            return result
        except Exception as e:
            logger.warning(f"Query decomposition failed ({e}), using original query.")
            return _FALLBACK

    # ------------------------------------------------------------------
    # TigerGraph graph traversal
    # ------------------------------------------------------------------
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
            futs = [pool.submit(_search_one, kw) for kw in keywords]
            for fut in futs:
                try:
                    for p in fut.result(timeout=15):
                        pid = p.get("paper_id", "")
                        if pid and pid not in seen:
                            seen.add(pid)
                            papers.append(p)
                except Exception:
                    pass
        return papers

    def _expand_neighborhood(self, paper_ids: list[str]) -> list[dict]:
        if not paper_ids:
            return []
        try:
            # Run GSQL query with timeout and limited seeds to avoid hangs
            response = self.conn.runInstalledQuery(
                "expand_paper_neighborhood",
                {"seed_ids": paper_ids[:10]},
                timeout=15000  # 15s timeout
            )
            return parse_paper_results(response)
        except Exception as e:
            logger.warning(f"Neighborhood expansion failed or timed out: {e}")
            return []

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_ids(papers: list[dict]) -> list[dict]:
        """Strip OpenAlex URL prefix from paper_id so Qdrant and TG IDs match.

        Qdrant stores full URLs (https://openalex.org/W...).
        TigerGraph uses short IDs (W...). Normalize to short form for RRF merge.
        """
        for p in papers:
            pid = p.get("paper_id", "")
            if "/" in pid:
                p["paper_id"] = pid.rsplit("/", 1)[-1]
        return papers

    def _rrf_merge(
        self, *lists: list[dict], weights: list[float] = None, k: int = 60
    ) -> list[dict]:
        """Reciprocal Rank Fusion with optional list weighting.
        
        Weights allow favoring trust-worthy sources (like Vector Search) 
        over noisy expansions (like broad topic search).
        """
        if not weights:
            weights = [1.0] * len(lists)
            
        scores: dict[str, float] = {}
        paper_map: dict[str, dict] = {}
        
        for i, result_list in enumerate(lists):
            w = weights[i] if i < len(weights) else 1.0
            for rank, paper in enumerate(result_list, start=1):
                pid = paper.get("paper_id", "")
                if not pid:
                    continue
                # RRF Score = weight * (1 / (k + rank))
                scores[pid] = scores.get(pid, 0.0) + w * (1.0 / (k + rank))
                if pid not in paper_map:
                    paper_map[pid] = paper
                    
        sorted_pids = sorted(scores, key=lambda p: scores[p], reverse=True)
        return [paper_map[pid] for pid in sorted_pids]

    def _retrieve_for_sub_query(
        self, sub_q: str, use_topic: bool = False, use_cites: bool = False
    ) -> list[dict]:
        """Return candidate_pool from hybrid search + optional graph expansion.

        Qdrant handles dense + BM25 hybrid retrieval (same as Pipeline 2).
        TigerGraph adds citation and/or topic expansion only when the query
        decomposition layer determined those signals are relevant.
        """
        qdrant_results = self._normalize_ids(self.retriever.search(sub_q, top_k=50))

        if not use_topic and not use_cites:
            return qdrant_results

        seed_ids = [p["paper_id"] for p in qdrant_results[:20] if p.get("paper_id")]

        with ThreadPoolExecutor(max_workers=2) as pool:
            cites_fut = (
                pool.submit(self._expand_neighborhood, seed_ids) if use_cites else None
            )
            topic_fut = (
                pool.submit(self._topic_search, self._extract_topic_keywords(sub_q), 20)
                if use_topic else None
            )
            cites_results = cites_fut.result() if cites_fut else []
            topic_results = topic_fut.result() if topic_fut else []

        # Prioritize Vector Search (2.0) over Graph Expansions (1.0)
        return self._rrf_merge(
            qdrant_results, topic_results, cites_results, weights=[4.0, 1.0, 1.0]
        )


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
    # Structure-aware passage extraction
    # ------------------------------------------------------------------
    def _extract_relevant_passages(
        self, full_text: str, query: str, paper_title: str = "",
        top_k: int = 8, target_tokens: int = 600,
        sub_queries: list[str] | None = None,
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

        # Cap to avoid slow CPU encoding on very long papers
        MAX_PASSAGES = 50
        if len(passages) > MAX_PASSAGES:
            step = len(passages) / MAX_PASSAGES
            passages = [passages[int(i * step)] for i in range(MAX_PASSAGES)]

        # Multi-query dense selection: each sub-query gets its own top slots.
        # Uses fast bge-small (10x faster than bge-large on CPU, same relative accuracy
        # for within-document passage selection where only relative scores matter).
        search_queries = sub_queries if sub_queries else [query]
        n_q = len(search_queries)
        per_q = min(max(4, top_k // n_q + 2), len(passages))

        all_texts = search_queries + passages
        embeddings = self.fast_dense.encode(
            all_texts, normalize_embeddings=True, show_progress_bar=False, batch_size=64
        )
        query_vecs = embeddings[:n_q]
        passage_vecs = embeddings[n_q:]

        best_score: dict[int, float] = {}
        for q_vec in query_vecs:
            scores = passage_vecs @ q_vec
            for idx in scores.argsort()[-per_q:][::-1]:
                best_score[int(idx)] = max(best_score.get(int(idx), -1.0), float(scores[idx]))

        top_indices = sorted(
            idx for idx, _ in sorted(best_score.items(), key=lambda x: x[1], reverse=True)[:top_k]
        )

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
    # Sub-query coverage enforcement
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
            extra = self._normalize_ids(self.retriever.search(sub_q, top_k=5))
            reranked_extra = self._rerank(sub_q, extra, top_n=1)
            if reranked_extra:
                pid = reranked_extra[0].get("paper_id")
                if pid not in {p.get("paper_id") for p in top_papers}:
                    insert_pos = min(_PIN_K, len(top_papers))
                    top_papers.insert(insert_pos, reranked_extra[0])
        return self._deduplicate_papers(top_papers, top_n)

    # ------------------------------------------------------------------
    # Context assembly with parallel full-text fetch
    # ------------------------------------------------------------------
    def _build_context(
        self, top_papers: list[dict], query: str, max_full_text: int = None,
        sub_queries: list[str] | None = None,
    ) -> tuple[str, list[str], list[str]]:
        if max_full_text is None:
            max_full_text = self.max_full_text
        papers_to_fetch = top_papers[:max_full_text]
        remaining = top_papers[max_full_text:]

        def _fetch(args: tuple[int, dict]) -> tuple[int, dict, str | None]:
            i, paper = args
            logger.info(f"Fetching full text: {paper.get('title', '')[:60]}")
            return i, paper, self.fetcher.fetch_full_text(paper["paper_id"])

        _FETCH_TIMEOUT = 30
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
        # Match Pipeline 2's adaptive context logic
        adaptive_top_k = max(6, 12 // max(1, full_text_count))

        for i in range(len(papers_to_fetch)):
            paper, full_text = fetch_results[i]
            abstract = paper.get("abstract", "")
            title = paper.get("title", "")
            abstracts.append(abstract)
            if full_text and len(full_text) > 1000:
                # Process sequentially to avoid CPU thrashing on ML models
                content = self._extract_relevant_passages(
                    full_text, query, paper_title=title, top_k=adaptive_top_k,
                    sub_queries=sub_queries,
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
            logger.info("No full text in top papers — scanning remaining for fallback (max 3)...")
            for paper in remaining[:3]:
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
                        full_text, query, paper_title=title, top_k=8,
                        sub_queries=sub_queries,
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
    def run_stream(self, query: str, ground_truth: str = None):
        """Streaming version of Pipeline 3"""
        start = time.time()
        decomposition = self._decompose_query(query)
        use_topic, use_cites = decomposition["use_topic"], decomposition["use_cites"]

        if use_topic or use_cites:
            unique_candidates = self._retrieve_for_sub_query(query, use_topic, use_cites)
        else:
            unique_candidates = self._normalize_ids(self.retriever.search(query, top_k=50))

        top_papers = self._rerank(query, unique_candidates[:50], top_n=self.rerank_top_n)
        
        # Entity pinning
        query_acronyms = list(dict.fromkeys(re.findall(r'\b[A-Z]{2,}\b', query)))
        if query_acronyms:
            top_ids = {p.get("paper_id") for p in top_papers}
            for acronym in query_acronyms[:3]:
                hits = self._normalize_ids(self.retriever.search(acronym, top_k=5))
                if hits and hits[0].get("paper_id") not in top_ids:
                    top_papers.insert(min(_PIN_K, len(top_papers)), hits[0])
                    top_papers = top_papers[:self.rerank_top_n]
                    top_ids.add(hits[0].get("paper_id"))

        sources = [p.get("title", "") for p in top_papers]
        yield {"type": "sources", "data": sources}
        
        max_ft = self.max_full_text if decomposition["is_multi_hop"] else min(2, self.max_full_text)
        full_context, abstracts, full_text_titles = self._build_context(top_papers, query, max_full_text=max_ft, sub_queries=decomposition["sub_queries"])

        system_msg = (
            "You are an expert AI research assistant specializing in scientific literature synthesis. "
            "Answer the query using ONLY the provided paper context. Speak with absolute certainty.\n\n"
            "Rules:\n"
            "1. Answer directly and immediately. Start with the subject.\n"
            "2. Quote technical terms EXACTLY.\n"
            "3. Be complete.\n"
            "4. No hedges.\n"
            "5. No citations.\n"
            "6. Precise, technical language."
        )

        full_answer = ""
        try:
            stream = self._groq_call(
                model=self.model_name,
                messages=[{"role": "system", "content": system_msg}, {"role": "user", "content": f"QUERY: {query}\n\nCONTEXT:\n{full_context}"}],
                temperature=0.1,
                max_tokens=1024,
                stream=True
            )
            
            usage = None
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    full_answer += token
                    yield {"type": "token", "data": token}
                if chunk.x_groq and chunk.x_groq.usage:
                    usage = _GroqUsage(
                        prompt_token_count=chunk.x_groq.usage.prompt_tokens,
                        candidates_token_count=chunk.x_groq.usage.completion_tokens
                    )

            stats = self.metrics.process_metrics(
                client=None, query=query, answer=full_answer, context=full_context,
                usage_metadata=usage, start_time=start, abstracts_list=abstracts, ground_truth=ground_truth
            )
            yield {"type": "metrics", "data": stats}
            
        except Exception as e:
            logger.error(f"Pipeline 3 stream error: {e}")
            yield {"type": "error", "data": str(e)}

    def run_stream(self, query: str, ground_truth: str = None):
        """Streaming version of Pipeline 3 with status tracing"""
        start = time.time()
        
        yield {"type": "status", "data": "INITIATING QUERY DECOMPOSITION LAYER..."}
        decomposition = self._decompose_query(query)
        use_topic, use_cites = decomposition["use_topic"], decomposition["use_cites"]
        is_multi_hop = decomposition["is_multi_hop"]
        
        yield {"type": "status", "data": f"PLAN: multi_hop={is_multi_hop}, use_topic={use_topic}, use_cites={use_cites}"}
        
        yield {"type": "status", "data": "EXECUTING HYBRID VECTOR SEARCH (DENSE + BM25)..."}
        if use_topic or use_cites:
            unique_candidates = self._retrieve_for_sub_query(query, use_topic, use_cites)
            if use_cites: yield {"type": "status", "data": "TIGERGRAPH: EXPANDING CITATION NEIGHBORHOOD..."}
            if use_topic: yield {"type": "status", "data": "TIGERGRAPH: TRAVERSING TOPIC NODES..."}
        else:
            unique_candidates = self._normalize_ids(self.retriever.search(query, top_k=50))
        
        yield {"type": "status", "data": f"RETRIEVED {len(unique_candidates)} CANDIDATE PAPERS."}
        
        yield {"type": "status", "data": "RUNNING CROSS-ENCODER RERANKING..."}
        top_papers = self._rerank(query, unique_candidates[:50], top_n=self.rerank_top_n)
        
        # Entity pinning
        query_acronyms = list(dict.fromkeys(re.findall(r'\b[A-Z]{2,}\b', query)))
        if query_acronyms:
            yield {"type": "status", "data": f"PINNING ENTITIES: {', '.join(query_acronyms[:3])}"}
            top_ids = {p.get("paper_id") for p in top_papers}
            for acronym in query_acronyms[:3]:
                hits = self._normalize_ids(self.retriever.search(acronym, top_k=5))
                if hits and hits[0].get("paper_id") not in top_ids:
                    top_papers.insert(min(_PIN_K, len(top_papers)), hits[0])
                    top_papers = top_papers[:self.rerank_top_n]
                    top_ids.add(hits[0].get("paper_id"))

        sources = [p.get("title", "") for p in top_papers]
        yield {"type": "sources", "data": sources}
        
        yield {"type": "status", "data": "FETCHING FULL-TEXT DOCUMENTS..."}
        max_ft = self.max_full_text if is_multi_hop else min(2, self.max_full_text)
        full_context, abstracts, full_text_titles = self._build_context(top_papers, query, max_full_text=max_ft, sub_queries=decomposition["sub_queries"])

        yield {"type": "status", "data": "ASSEMBLING CONTEXT & SYNTHESIZING VIA GROQ..."}
        system_msg = (
            "You are an expert AI research assistant specializing in scientific literature synthesis. "
            "Answer the query using ONLY the provided paper context. Speak with absolute certainty.\n\n"
            "Rules:\n"
            "1. Answer directly and immediately. Start with the subject.\n"
            "2. Quote technical terms EXACTLY.\n"
            "3. Be complete.\n"
            "4. No hedges.\n"
            "5. No citations.\n"
            "6. Precise, technical language."
        )

        full_answer = ""
        try:
            stream = self._groq_call(
                model=self.model_name,
                messages=[{"role": "system", "content": system_msg}, {"role": "user", "content": f"QUERY: {query}\n\nCONTEXT:\n{full_context}"}],
                temperature=0.1,
                max_tokens=1024,
                stream=True
            )
            
            usage = None
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    full_answer += token
                    yield {"type": "token", "data": token}
                if chunk.x_groq and chunk.x_groq.usage:
                    usage = _GroqUsage(
                        prompt_token_count=chunk.x_groq.usage.prompt_tokens,
                        candidates_token_count=chunk.x_groq.usage.completion_tokens
                    )

            yield {"type": "status", "data": "GENERATION COMPLETE. CALCULATING BENCHMARK METRICS..."}
            stats = self.metrics.process_metrics(
                client=None, query=query, answer=full_answer, context=full_context,
                usage_metadata=usage, start_time=start, abstracts_list=abstracts, ground_truth=ground_truth, model_name=self.model_name
            )
            yield {"type": "metrics", "data": stats}
            yield {"type": "status", "data": "PIPELINE EXECUTION SUCCESSFUL."}
            
        except Exception as e:
            logger.error(f"Pipeline 3 stream error: {e}")
            yield {"type": "error", "data": str(e)}
            yield {"type": "status", "data": f"FATAL ERROR: {str(e)}"}

    def run(self, query: str, ground_truth: str = None) -> dict:
        start = time.time()
        logger.info(f"Pipeline 3 (GraphRAG) query: {query}")

        decomposition = self._decompose_query(query)
        use_topic = decomposition["use_topic"]
        use_cites = decomposition["use_cites"]

        # 1. Retrieval — always use the original query for Qdrant search.
        # Sub-queries (used for passage extraction) are too vague/generic to be
        # reliable Qdrant queries and introduce noise when used independently.
        if use_topic or use_cites:
            unique_candidates = self._retrieve_for_sub_query(query, use_topic, use_cites)
        else:
            unique_candidates = self._normalize_ids(self.retriever.search(query, top_k=50))

        # 2. Final Single Rerank — cap at 50 to bound cross-encoder CPU time
        top_papers = self._rerank(query, unique_candidates[:50], top_n=self.rerank_top_n)

        # 3. Entity pinning: if an acronym is explicitly named in the query (CGCNN, DPMD, CFD…),
        # guarantee at least one matching paper in top_papers. The cross-encoder optimizes
        # for global relevance and can demote a paper that is explicitly the subject of the query.
        query_acronyms = list(dict.fromkeys(re.findall(r'\b[A-Z]{2,}\b', query)))
        if query_acronyms:
            top_ids = {p.get("paper_id") for p in top_papers}
            for acronym in query_acronyms[:3]:
                hits = self._normalize_ids(self.retriever.search(acronym, top_k=5))
                if hits and hits[0].get("paper_id") not in top_ids:
                    logger.info(f"Pinning '{acronym}': {hits[0].get('title', '')[:60]}")
                    top_papers.insert(min(_PIN_K, len(top_papers)), hits[0])
                    top_papers = top_papers[:self.rerank_top_n]
                    top_ids.add(hits[0].get("paper_id"))

        max_ft = self.max_full_text if decomposition["is_multi_hop"] else min(2, self.max_full_text)
        full_context, abstracts, full_text_titles = self._build_context(
            top_papers, query, max_full_text=max_ft,
            sub_queries=decomposition["sub_queries"],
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
                ground_truth=ground_truth, model_name=self.model_name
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
