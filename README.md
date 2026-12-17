# GyanCortex — GraphRAG with Neo4j

A multi-pipeline retrieval-augmented generation (RAG) system for answering factual and multi-hop questions over a corpus of AI/ML research papers. Originally built for the TigerGraph Hackathon (the graph layer has since moved to Neo4j so it can run on a free AuraDB instance), the project explores three progressively more sophisticated retrieval architectures and evaluates them against a hand-crafted golden benchmark set.

---

## Table of Contents

- [Dataset](#dataset)
- [Corpus Token Counts](#corpus-token-counts)
- [Project Structure](#project-structure)
- [Architecture Overview](#architecture-overview)
  - [Pipeline 1 — LLM-Only Baseline](#pipeline-1--llm-only-baseline)
  - [Pipeline 2 — Hybrid RAG](#pipeline-2--hybrid-rag)
  - [Pipeline 3 — GraphRAG (Neo4j)](#pipeline-3--graphrag-neo4j)
- [Evaluation & Benchmark](#evaluation--benchmark)
- [Comparative Results](#comparative-results)
- [Example Queries](#example-queries)
- [Setup & Installation](#setup--installation)
- [Running the Server](#running-the-server)

---

## Dataset

### Source

Papers are sourced from **[OpenAlex](https://openalex.org/)**, a fully open catalog of scholarly works. The corpus is filtered to high-quality AI/ML research published between **2018–2024** with a minimum of 20 citations, covering two OpenAlex topic clusters:

| Topic ID | Description                       |
| -------- | --------------------------------- |
| `T12072` | Machine Learning and Algorithms   |
| `T11948` | Deep Learning and Neural Networks |

### Download

The `backend/utils/download_aiml_data.py` script uses the `openalex` CLI to batch-download papers as individual JSON files into a local `backend/data/` directory. The download is resumable (`--resume`) and parallelized across 10 workers.

```bash
python backend/utils/download_aiml_data.py
```

### Paper Format

Each paper is stored as a raw OpenAlex JSON file (`<work_id>.json`) containing:

- `title`, `abstract_inverted_index` (reconstructed to plain text at index time)
- `publication_year`, `cited_by_count`, `doi`
- `best_oa_location.pdf_url` — open-access full text URL
- `authorships` — author names, IDs, and corresponding author flag
- `topics` — up to 3 OpenAlex topic objects with relevance scores
- `referenced_works` — list of cited work IDs (used for CITES edges in Pipeline 3)

### Evaluation Set

`backend/evaluation_set.json` contains **16 human-authored questions** across two difficulty tiers:

| Type        | Count | Description                                                               |
| ----------- | ----- | ------------------------------------------------------------------------- |
| `factual`   | 10    | Single-paper questions requiring precise, specific answers                |
| `multi_hop` | 6     | Questions referencing 2 distinct papers that must be synthesized together |

Each entry includes:

- `work_id` / `work_ids` — the source paper(s) being tested
- `question` — the natural language question
- `correct_answer` — the gold-standard answer used for LLM judging and BERTScore

---

## Corpus Token Counts

Measured across all **14,247 papers** in the corpus using `backend/utils/token_count.py` (1 token ≈ 4 chars, GPT/Llama heuristic). Three tiers reflect what the pipeline actually touches at each stage.

| Tier                     | What it measures                      | Size (MB) | Est. Tokens | Reduction vs Raw |
| ------------------------ | ------------------------------------- | :-------: | :---------: | :--------------: |
| **Tier 1 — Raw**         | Full OpenAlex JSON as-is on disk      | 428.1 MB  | **107.02M** |        —         |
| **Tier 2 — Optimised**   | Pipeline-relevant fields only ¹       |  49.6 MB  | **12.37M**  |      −88.4%      |
| **Tier 3 — LLM Context** | What the embedding model + LLM sees ² |  14.7 MB  |  **3.66M**  |      −96.6%      |

> ¹ **Optimised fields:** `id`, `title`, `abstract` (reconstructed from inverted index), `authorships` (name + position only), `topics` (display names), `keywords`, `referenced_works` (short IDs), `doi`, `publication_year`, `cited_by_count`, `best_oa_location.pdf_url`
>
> ² **LLM context format:** `"Title: {title}\n\nAbstract: {abstract}"` — the exact string passed to `BAAI/bge-large-en-v1.5` for indexing and used as the base context when no full-text PDF is available.

The 96.6% reduction from raw to LLM context (107M → 3.66M tokens) reflects how much of the OpenAlex metadata (citation lists, institution affiliations, grant details, hosting platform metadata, etc.) is never fed to the model — only title and abstract matter for retrieval and synthesis.

---

## Project Structure

```
TigerGraph-Hack/
├── backend/                        # Python Backend (FastAPI)
│   ├── app.py                      # FastAPI server
│   ├── run_benchmarks.py           # Benchmark harness
│   ├── evaluation_set.json         # 16-question golden test set
│   ├── benchmark_results.json      # Benchmark output
│   ├── requirements.txt
│   ├── utils/
│   │   ├── download_aiml_data.py
│   │   └── token_count.py
│   ├── services/
│   │   ├── paper_fetcher.py
│   │   └── metrics_service.py
│   └── core/
│       ├── pipeline_1/             # Baseline: LLM-only
│       ├── pipeline_2/             # Hybrid RAG
│       └── pipeline_3/             # GraphRAG (Neo4j)
├── frontend/                       # React Dashboard (GyanCortex)
│   ├── src/
│   └── public/
└── flowchart/                      # Architecture Diagrams
```

---

## Architecture Overview

All three pipelines share the same **evaluation harness** (`backend/run_benchmarks.py`) which measures:

- **Pass/Fail** — Llama-3.1-8B-Instruct acting as LLM judge
- **BERTScore F1** — semantic similarity between system answer and gold answer (rescaled with baseline)
- **Latency** — wall-clock time in seconds
- **Token count** — total prompt + completion tokens
- **Cost (USD)** — computed from Groq pricing tiers

---

### Pipeline 1 — LLM-Only Baseline

The simplest approach: keyword-based metadata filtering over the paper corpus followed by direct full-text injection into a Gemini prompt. No vector search, no reranking.

![Baseline LLM Flowchart](flowchart/baseline_flow.png)

```
┌─────────────────────────────────────────────────────────────────┐
│                     Pipeline 1: LLM-Only                        │
└─────────────────────────────────────────────────────────────────┘

  User Query
      │
      ▼
┌─────────────┐
│  Metadata   │  Keyword match on title/abstract
│   Filter    │  Returns top-N papers by relevance score
└──────┬──────┘
       │  top-N paper IDs
       ▼
┌─────────────┐
│ Full Text   │  Fetches open-access PDFs/HTML via OpenAlex URLs
│   Fetch     │  Falls back to abstract if unavailable
└──────┬──────┘
       │  paper content strings
       ▼
┌─────────────┐
│  Context    │  Concatenate: "--- PAPER i ---\n{content}\n"
│  Assembly   │
└──────┬──────┘
       │  context (up to max_full_text papers)
       ▼
┌─────────────┐
│   Gemini    │  gemini-1.5-flash
│  Flash LLM  │  System: "Answer from provided papers only"
└──────┬──────┘
       │
       ▼
    Answer + Metrics
```

**Key characteristics:**

- Model: `gemini-1.5-flash`
- No semantic search — purely lexical filtering
- Suited as a cost/latency baseline
- No query decomposition for multi-hop questions

---

### Pipeline 2 — Hybrid RAG

A production-grade RAG pipeline built on Qdrant with dense + sparse hybrid retrieval, cross-encoder reranking, LLM query decomposition, and structure-aware passage extraction.

![Hybrid RAG Flowchart](flowchart/hybrid_rag_flow.png)

```
┌─────────────────────────────────────────────────────────────────┐
│                    Pipeline 2: Hybrid RAG                       │
└─────────────────────────────────────────────────────────────────┘

  User Query
      │
      ▼
┌──────────────────┐
│ Query            │  llama-3.1-8b-instant (cheap classifier)
│ Decomposition    │  → is_multi_hop? + sub_queries[]
└────────┬─────────┘
         │
    ┌────┴──────────────────────┐
    │ single-hop                │ multi-hop
    ▼                           ▼
┌──────────┐          ┌──────────────────────┐
│ Qdrant   │          │ Parallel Sub-Query   │
│ Search   │          │ Retrieval (threaded) │
│ (top-50) │          │ → merge candidates   │
└────┬─────┘          └──────────┬───────────┘
     │                           │
     └─────────────┬─────────────┘
                   │  candidate papers
                   ▼
        ┌──────────────────┐
        │  Cross-Encoder   │  BAAI/bge-reranker-v2-m3
        │  Rerank (top-10) │  scores title + abstract pairs
        └────────┬─────────┘
                 │
                 ▼
        ┌──────────────────┐
        │  Sub-Query       │  For multi-hop: ensure each sub-query
        │  Coverage Check  │  has at least one representative paper
        └────────┬─────────┘
                 │  top papers (up to 10)
                 ▼
        ┌──────────────────┐
        │ Full-Text Fetch  │  Parallel fetch (ThreadPoolExecutor)
        │ (top-2/3 papers) │  Falls back to abstract on failure
        └────────┬─────────┘
                 │
                 ▼
        ┌──────────────────┐
        │ Structure-Aware  │  1. Split text into sentences
        │ Passage Extract  │  2. Group into ~600-char passages
        │                  │  3. Bi-encoder stage: top-30 by cosine
        │                  │  4. Cross-encoder rerank: select top-k
        │                  │  5. Prepend [Source: title] to each
        └────────┬─────────┘
                 │  curated context string
                 ▼
        ┌──────────────────┐
        │  Groq LLM        │  llama-3.3-70b-versatile
        │  Synthesis       │  temperature=0.1, max_tokens=1024
        │                  │  API key rotation on rate limit
        └────────┬─────────┘
                 │
                 ▼
            Answer + Sources + Metrics
```

**Key components:**

| Component        | Model / Tool                        | Purpose                                |
| ---------------- | ----------------------------------- | -------------------------------------- |
| Vector index     | Qdrant (local)                      | Dense + BM25 hybrid storage            |
| Dense encoder    | `BAAI/bge-large-en-v1.5` (1024-dim) | Semantic similarity                    |
| Sparse encoder   | `Qdrant/bm25`                       | Lexical overlap                        |
| Fusion           | RRF (Reciprocal Rank Fusion)        | Merge dense + sparse rankings          |
| Reranker         | `BAAI/bge-reranker-v2-m3`           | Query-document cross-attention scoring |
| Query decomposer | `llama-3.1-8b-instant`              | Detect multi-hop, generate sub-queries |
| LLM              | `llama-3.3-70b-versatile` via Groq  | Final answer synthesis                 |

---

### Pipeline 3 — GraphRAG (Neo4j)

Extends Pipeline 2 with a **knowledge graph layer** powered by Neo4j. Beyond vector search, the pipeline traverses citation (`CITES`) and topic (`HAS_TOPIC`) edges to surface papers that are graph-adjacent to the initial retrieval seeds. Graph signals are activated selectively based on query type.

![GraphRAG Pipeline Architecture](flowchart/graph_rag_flow.png)

#### Neo4j Schema

```
        ┌────────────────────────────────────────┐
        │               Paper                    │
        │  paper_id, title, abstract, year        │
        │  cited_by_count, doi, pdf_url           │
        └────┬────────────────────┬──────────────┘
             │ CITES (directed)   │ HAS_TOPIC (directed, score: FLOAT)
             ▼                    ▼
        ┌────────┐         ┌─────────────┐
        │ Paper  │         │    Topic    │
        │  ...   │         │  topic_id   │
        └────────┘         │ display_name│
                           │  subfield   │
                           │   field     │
                           │   domain    │
                           └─────────────┘
```

Only what the pipeline traverses is loaded (no authors, no embeddings — vectors live in Qdrant), so the graph stays well inside AuraDB Free's limits (200k nodes / 400k relationships).

**Cypher queries** ([`core/pipeline_3/graph.py`](backend/core/pipeline_3/graph.py)):

| Method                 | Purpose                                                                              |
| ---------------------- | ------------------------------------------------------------------------------------ |
| `expand_neighborhood`  | Seed papers plus their 1-hop `CITES` neighbours (either direction)                   |
| `topic_search`         | Case-insensitive match on Topic name/subfield/field; papers ranked by `HAS_TOPIC` score |

If Neo4j is unreachable the pipeline logs a warning and falls back to plain hybrid retrieval (`/health` reports `graph: unavailable`).

#### Full Pipeline Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                  Pipeline 3: GraphRAG                           │
└─────────────────────────────────────────────────────────────────┘

  User Query
      │
      ▼
┌──────────────────────┐
│ Query Decomposition  │  llama-3.1-8b-instant
│                      │  → is_multi_hop?
│                      │  → use_topic? (broad survey queries)
│                      │  → use_cites? (synthesis/multi-hop)
│                      │  → sub_queries[]
└─────────┬────────────┘
          │
          ▼
┌──────────────────────┐
│  Qdrant Hybrid       │  BAAI/bge-large-en-v1.5 (dense)
│  Retrieval (top-50)  │  Qdrant/bm25 (sparse)
│                      │  RRF fusion → normalized paper IDs
└─────────┬────────────┘
          │  qdrant_results
          │
          ├──── use_topic=true? ──────────────────┐
          │                                       │
          │                              ┌────────▼────────┐
          │                              │  Neo4j           │
          │                              │  Topic Search    │
          │                              │  (HAS_TOPIC)     │
          │                              │  extract keywords│
          │                              │  → parallel kw   │
          │                              │    Cypher queries│
          └────────┬─────────┘
          │                                       │
          ├──── use_cites=true? ──────────────────┤
          │                                       │
          │                              ┌────────▼────────┐
          │                              │  Neo4j           │
          │                              │  Citation Expand │
          │                              │  (CITES edges)   │
          │                              │  seeds: top-20   │
          │                              │  paper IDs       │
          └────────┬─────────┘
          │                                       │
          └───────────────────┬───────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Weighted RRF    │  Qdrant: weight=4.0
                    │  Merge           │  Topic:  weight=1.0
                    │                  │  Cites:  weight=1.0
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │  Cross-Encoder   │  BAAI/bge-reranker-v2-m3
                    │  Rerank (top-10) │  capped at 50 candidates
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │  Entity Pinning  │  Guarantee acronyms named in
                    │                  │  query (CGCNN, DPMD…) have
                    │                  │  at least one paper in top-10
                    └────────┬─────────┘
                             │  top papers (up to 10)
                             ▼
                    ┌──────────────────┐
                    │ Full-Text Fetch  │  Parallel fetch with 30s timeout
                    │ (top-2/3 papers) │  Falls back to abstract
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ Multi-Query      │  bge-small-en-v1.5 (fast CPU)
                    │ Passage Extract  │  Each sub-query gets passage
                    │                  │  slots; dense scoring selects
                    │                  │  top-k passages
                    └────────┬─────────┘
                             │  curated context string
                             ▼
                    ┌──────────────────┐
                    │  Groq LLM        │  llama-3.3-70b-versatile
                    │  Synthesis       │  temperature=0.1, max_tokens=1024
                    └────────┬─────────┘
                             │
                             ▼
                        Answer + Sources + Metrics
```

**Key differentiators over Pipeline 2:**

| Feature             | Pipeline 2       | Pipeline 3                                       |
| ------------------- | ---------------- | ------------------------------------------------ |
| Graph traversal     | None             | Neo4j CITES + HAS_TOPIC                          |
| Citation expansion  | None             | 1-hop neighborhood via Cypher                    |
| Topic linking       | None             | Score-weighted HAS_TOPIC edges                   |
| Graph signal gating | N/A              | LLM-decided per query (`use_topic`, `use_cites`) |
| RRF weighting       | Unweighted       | Qdrant×4, Graph×1 (trust calibration)            |
| Passage encoder     | bge-large (slow) | bge-small (10× faster, same relative accuracy)   |
| Entity pinning      | None             | Acronym-based guaranteed inclusion               |

---

## Evaluation & Benchmark

### Metrics

| Metric           | Method                                                                                                                |
| ---------------- | --------------------------------------------------------------------------------------------------------------------- |
| **Pass Rate**    | `meta-llama/Llama-3.1-8B-Instruct` via HuggingFace Inference API grades each answer PASS/FAIL against the gold answer |
| **BERTScore F1** | `bert-score` library, `rescale_with_baseline=True`, English model                                                     |
| **Latency**      | Wall-clock time from query receipt to answer returned (seconds)                                                       |
| **Token Count**  | Total prompt + completion tokens (from Groq `usage` field)                                                            |
| **Cost (USD)**   | `(input_tokens / 1M) × input_price + (output_tokens / 1M) × output_price`                                             |

### Cost Tiers

| Model                            | Input ($/1M tokens) | Output ($/1M tokens) |
| -------------------------------- | ------------------- | -------------------- |
| `llama-3.3-70b-versatile` (Groq) | $0.59               | $0.79                |
| `llama-3.1-8b-instant` (Groq)    | $0.05               | $0.08                |
| `gemini-1.5-flash`               | $0.075              | $0.30                |

### Benchmark Configuration

```python
# backend/run_benchmarks.py
RUN_HYBRID      = True   # Pipeline 2
RUN_GRAPH       = True   # Pipeline 3
retrieval_top_k = 50     # Qdrant candidate pool size
rerank_top_n    = 10     # Papers after cross-encoder reranking
max_full_text   = 3      # Max papers with full-text fetch
```

---

## Comparative Results

Results computed over the full **16-question evaluation set** (10 factual + 6 multi-hop).

> **BERTScore note:** Individual per-question scores shown below are computed in single-sample mode during the run. The official aggregated scores use batch BERTScore (`rescale_with_baseline=True` over all 16 predictions simultaneously).

### Summary Table

| Metric                   | Pipeline 1 — Baseline | Pipeline 2 — Hybrid RAG | Pipeline 3 — GraphRAG |
| ------------------------ | :-------------------: | :---------------------: | :-------------------: |
| **Pass Rate**            |    31.2% (5 / 16)     |     93.8% (15 / 16)     | **100.0% (16 / 16)**  |
| **Bulk BERTScore F1**    |        0.1656         |         0.5523          |      **0.5599**       |
| **Avg Latency**          |      **29.02s**       |         114.76s         |        50.09s.        |
| **Avg Tokens / Query**   |        40,951         |          5,292          |       **4,848**       |
| **Avg Cost / Query**     |       $0.003117       |        $0.003145        |     **$0.002885**     |
| **Total Tokens (16 Qs)** |        655,223        |         84,670          |      **77,574**       |
| **Total Cost (16 Qs)**   |        $0.0499        |         $0.0503         |      **$0.0462**      |

### Analysis

**Pass Rate (Pipeline 3 wins — 100.0%):** Pipeline 3 achieves a perfect pass rate across the 16-question set. It successfully resolved the multi-hop symmetry comparison that previously failed by utilizing entity pinning for key technical terms (like CGCNN and DPMD). Pipeline 2 maintains a high 93.8% pass rate, only failing on a specific de novo drug design question where the simple vector retrieval pulled slightly off-topic papers compared to the graph-expanded set.

**BERTScore (Pipeline 3 wins — 0.5599):** GraphRAG's graph-expanded retrieval surfaces more semantically aligned context for multi-hop questions. The largest gains are seen in drug-development synthesis questions where topic and citation edges pull in closely related papers that vector search alone sometimes misses.

**Latency (Pipeline 1 is fastest; Pipeline 3 is best RAG):** While the Baseline is the fastest (29.02s), it lacks the accuracy for complex queries. Among the advanced pipelines, Pipeline 3 is 2.3× faster than Pipeline 2 (50.09s vs 114.76s). This efficiency comes from using the `bge-small` encoder for passage scoring and more parallelized fetch routines.

---

## Example Queries

### Single-hop

**1. What three coupled functions does the neural network construct in the automatic chemical design paper and what does each one do?**

```bash
curl -X POST http://localhost:8000/query/graph \
  -H "Content-Type: application/json" \
  -d '{"query": "What three coupled functions does the neural network construct in the automatic chemical design paper and what does each one do?"}'
```

**2. What does ADMET stand for, why are these properties the primary reason for drug development failure, and what does ADMETlab 2.0 provide to address this?**

```bash
curl -X POST http://localhost:8000/query/graph \
  -H "Content-Type: application/json" \
  -d '{"query": "What does ADMET stand for, why are these properties the primary reason for drug development failure, and what does ADMETlab 2.0 provide to address this?"}'
```

**3. According to the 2021 review on de novo drug design by Bai et al., what are the three main types of deep learning architectures used for molecule generation, and how do they benefit molecular dynamics simulations?**

```bash
curl -X POST http://localhost:8000/query/graph \
  -H "Content-Type: application/json" \
  -d '{"query": "According to the 2021 review on de novo drug design by Bai et al., what are the three main types of deep learning architectures used for molecule generation, and how do they benefit molecular dynamics simulations?"}'
```

### Multi-hop

**1. The ADMETlab 2.0 paper and the de novo drug design review both describe ML applications to drug development. At what specific stage does ADMETlab 2.0 intervene, and how does this complement generative design described in the review?**

```bash
curl -X POST http://localhost:8000/query/graph \
  -H "Content-Type: application/json" \
  -d '{"query": "The ADMETlab 2.0 paper and the de novo drug design review both describe ML applications to drug development. At what specific stage does ADMETlab 2.0 intervene, and how does this complement generative design described in the review?"}'
```

**2. How does the challenge of screening de novo designed molecules relate to the integrated platform provided by ADMETlab 2.0?**

```bash
curl -X POST http://localhost:8000/query/graph \
  -H "Content-Type: application/json" \
  -d '{"query": "How does the challenge of screening de novo designed molecules relate to the integrated platform provided by ADMETlab 2.0?"}'
```

---

## Setup & Installation

### Prerequisites

- Python 3.11+
- A Neo4j database for Pipeline 3 (free [AuraDB](https://neo4j.com/cloud/platform/aura-graph-database/) works; or `docker run neo4j`)
- OpenAlex API key — needed for corpus download **and** at runtime by `paper_fetcher.py` to resolve full-text URLs
- Groq API key
- HuggingFace token (for LLM judge)

### Install Dependencies

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the `backend/` directory:

```env
# Required for all pipelines
OPENALEX_API_KEY=your_key

# Pipeline 1
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-1.5-flash

# Pipelines 2 & 3
GROQ_API_KEY=your_key
GROQ_MODEL=llama-3.3-70b-versatile

# Pipeline 3 (Neo4j — AuraDB's downloaded .env uses these names)
NEO4J_URI=neo4j+s://xxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j

# Evaluation
HF_TOKEN=your_huggingface_token
```

### One-Time Setup

**Step 1 — Download corpus:**

```bash
cd backend
python utils/download_aiml_data.py
```

**Step 2 — Build Qdrant index (Pipelines 2 & 3):**

```bash
cd backend
python core/pipeline_2/indexer.py
```

**Step 3 — Load the Neo4j graph (Pipeline 3 only):**

Create a free AuraDB instance (or run Neo4j locally), put the `NEO4J_*` values in `backend/.env`, then load the graph from the downloaded corpus. Safe to re-run — everything is `MERGE`d:

```bash
cd backend
python core/pipeline_3/setup.py
```

---

## Running the Server

### Backend

```bash
cd backend
uvicorn app:app --reload --port 8000
```

### Frontend Dashboard

```bash
cd frontend
npm install
npm run dev
```

### Running Benchmarks

```bash
cd backend
python run_benchmarks.py
```
