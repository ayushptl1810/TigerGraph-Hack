# GyanCortex — GraphRAG with Neo4j

A multi-pipeline retrieval-augmented generation (RAG) system for answering factual and multi-hop questions over a corpus of AI/ML research papers. The project explores three progressively more sophisticated retrieval architectures and evaluates them against a hand-crafted golden benchmark set.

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
- [Graph Ablation](#graph-ablation)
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

`backend/evaluation/evaluation_set.json` contains **16 human-authored questions** across two difficulty tiers:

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

Measured across all **29,950 papers** in the corpus using `backend/utils/token_count.py` (1 token ≈ 4 chars, GPT/Llama heuristic). Three tiers reflect what the pipeline actually touches at each stage.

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
│   ├── make_graph_eval.py          # Generates the graph-shaped eval sets
│   ├── evaluation/                 # Question sets
│   │   ├── evaluation_set.json         # 16-question golden test set
│   │   ├── evaluation_graph.json       # 40 generated citation-pair/chain questions
│   │   └── evaluation_relational.json  # 30 generated short relational questions
│   ├── results/                    # Benchmark and ablation output
│   ├── requirements.txt
│   ├── utils/
│   │   ├── download_aiml_data.py
│   │   └── token_count.py
│   ├── services/
│   │   ├── paper_fetcher.py
│   │   ├── metrics_service.py
│   │   └── graph_eval.py           # Question-leak filter for generated eval sets
│   └── core/
│       ├── pipeline_1/             # Baseline: LLM-only
│       ├── pipeline_2/             # Hybrid RAG
│       └── pipeline_3/             # GraphRAG (Neo4j)
├── frontend/                       # React Dashboard (GyanCortex)
│   ├── src/
│   └── public/
└── flowchart/                      # Architecture diagrams (.png rendered from .dot with Graphviz)
```

---

## Architecture Overview

All three pipelines share the same **evaluation harness** (`backend/run_benchmarks.py`) which measures:

- **Pass/Fail** — `openai/gpt-oss-20b` (via Groq) acting as LLM judge
- **BERTScore F1** — semantic similarity between system answer and gold answer (rescaled with baseline)
- **Latency** — wall-clock time in seconds
- **Token count** — total prompt + completion tokens
- **Cost (USD)** — computed from Groq pricing tiers

---

### Pipeline 1 — LLM-Only Baseline

The simplest approach: keyword-based metadata filtering over the paper corpus followed by direct full-text injection into a Gemini prompt. No vector search, no reranking.

![Baseline LLM Flowchart](flowchart/baseline_flow.png)

**Key characteristics:**

- Model: `gemini-3.5-flash-lite`
- No semantic search — purely lexical filtering
- Suited as a cost/latency baseline
- No query decomposition for multi-hop questions

---

### Pipeline 2 — Hybrid RAG

A production-grade RAG pipeline built on Qdrant with dense + sparse hybrid retrieval, cross-encoder reranking, LLM query decomposition, and structure-aware passage extraction.

![Hybrid RAG Flowchart](flowchart/hybrid_rag_flow.png)

**Key components:**

| Component        | Model / Tool                        | Purpose                                |
| ---------------- | ----------------------------------- | -------------------------------------- |
| Vector index     | Qdrant (local)                      | Dense + BM25 hybrid storage            |
| Dense encoder    | `BAAI/bge-large-en-v1.5` (1024-dim) | Semantic similarity                    |
| Sparse encoder   | `Qdrant/bm25`                       | Lexical overlap                        |
| Fusion           | RRF (Reciprocal Rank Fusion)        | Merge dense + sparse rankings          |
| Reranker         | `BAAI/bge-reranker-v2-m3`           | Query-document cross-attention scoring |
| Query decomposer | `openai/gpt-oss-20b`              | Detect multi-hop, generate sub-queries |
| LLM              | `openai/gpt-oss-120b` via Groq  | Final answer synthesis                 |

---

### Pipeline 3 — GraphRAG (Neo4j)

Extends Pipeline 2 with a **knowledge graph layer** powered by Neo4j. Retrieval runs in one of three modes (`graph_mode`):

- `off` — plain hybrid retrieval (Pipeline 2 without multi-hop sub-queries).
- `filtered` (default) — the top 20 hybrid results seed a 1-hop `CITES` lookup in Neo4j; the neighbouring papers are then ranked by a **dense Qdrant search restricted to those paper ids**. The top 40 hybrid results plus up to 10 graph papers go to the cross-encoder, so graph papers always get reranker slots.
- `legacy` — the original design: citation and topic neighbours merged with the vector results by weighted RRF, gated by the query decomposer.

The `CITES` edges among the final top papers are also written into the prompt (`CITATIONS AMONG THESE PAPERS: PAPER 2 cites PAPER 5 ...`) so the model can follow citation chains.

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
| `neighbor_ids`         | 1-hop `CITES` neighbour ids of the seed papers, either direction (`filtered` mode)   |
| `citations_among`      | `CITES` edges among a set of papers, for the prompt's citation block                 |
| `expand_neighborhood`  | Seed papers plus their most-cited 1-hop neighbours (`legacy` mode)                   |
| `topic_search`         | Case-insensitive match on Topic name/subfield/field; papers ranked by `HAS_TOPIC` score (`legacy` mode) |
| `citation_pairs` / `citation_chains` | Random citing pairs and 3-paper chains, used to generate eval questions |

If Neo4j is unreachable the pipeline logs a warning and falls back to plain hybrid retrieval (`/health` reports `graph: unavailable`).

`graph_mode=off` skips the Neo4j steps; `legacy` replaces the filtered search with a weighted-RRF merge of citation and topic neighbours (Qdrant ×4, graph ×1).

**Key differentiators over Pipeline 2:**

| Feature             | Pipeline 2       | Pipeline 3                                              |
| ------------------- | ---------------- | ------------------------------------------------------- |
| Graph traversal     | None             | Neo4j `CITES` 1-hop neighbours of the top hybrid hits   |
| Graph retrieval     | None             | Dense search filtered to the neighbour ids (`filtered`) |
| Reranker input      | Top 50 hybrid    | Top 40 hybrid + up to 10 graph papers                   |
| Citation context    | None             | `CITES` edges among final papers added to the prompt    |
| Passage encoder     | bge-large (slow) | bge-small (10× faster, same relative accuracy)          |
| Entity pinning      | None             | Acronym-based guaranteed inclusion                      |

---

## Evaluation & Benchmark

### Metrics

| Metric           | Method                                                                                                                |
| ---------------- | --------------------------------------------------------------------------------------------------------------------- |
| **Pass Rate**    | `openai/gpt-oss-20b` via Groq grades each answer PASS/FAIL against the gold answer |
| **Source recall** | Fraction of a question's source papers that are in the final top-10 papers (objective, needs no LLM) |
| **BERTScore F1** | `bert-score` library, `rescale_with_baseline=True`, English model                                                     |
| **Latency**      | Wall-clock time from query receipt to answer returned (seconds)                                                       |
| **Token Count**  | Total prompt + completion tokens (from Groq `usage` field)                                                            |
| **Cost (USD)**   | `(input_tokens / 1M) × input_price + (output_tokens / 1M) × output_price`                                             |

### Cost Tiers

| Model                              | Input ($/1M tokens) | Output ($/1M tokens) |
| ---------------------------------- | ------------------- | -------------------- |
| `openai/gpt-oss-120b` (Groq)       | $0.59               | $0.79                |
| `openai/gpt-oss-20b` (Groq)        | $0.05               | $0.08                |
| `gemini-3.5-flash-lite`            | $0.075              | $0.30                |

### Evaluation Sets

| File | Questions | Shape |
| ---- | --------- | ----- |
| `evaluation/evaluation_set.json` | 16 | Hand-written factual and multi-hop questions |
| `evaluation/evaluation_graph.json` | 40 | Generated from citation pairs/chains; each question describes every source paper in detail |
| `evaluation/evaluation_relational.json` | 30 | Generated; short questions that name only the citing paper and ask for a fact from the paper it cites |

`backend/make_graph_eval.py` generates the last two from the Neo4j graph (`--style detailed|relational`) and rejects questions that name a source paper. Bare `--set` names are read from `backend/evaluation/` and bare `--out` names are written to `backend/results/`. Each set has a `dev` split for tuning and a `test` split for the reported numbers.

### Graph Ablation

Arms: `p2` (hybrid RAG), `off`, `legacy`, `filtered` (the three Pipeline 3 modes). Retrieval quality on the held-out `test` splits, measured as mean source recall:

| Arm | Detailed set (30 q) | Relational set (20 q) |
| --- | :---: | :---: |
| `p2` | 0.867 | 0.692 |
| `off` | 0.867 | 0.692 |
| `filtered` | 0.856 | 0.692 |

Judged answers on the relational `test` split (p2 vs `filtered`, 19 completed questions): **2 vs 1 passes**; `filtered` passed one question `p2` failed and `p2` passed two that `filtered` failed.

**Result: on this corpus the citation graph gives no measurable improvement over hybrid RAG.** Retrieval recall is the same within noise, and the judged pass rates are too low and too close to separate the arms. Where graph search does surface a cited paper that plain retrieval missed, it also displaces another relevant paper from the final ten (widening the graph slots to 40 or 80 traded one win for one loss on the dev split). The cited paper is hard to reach from the query because the question does not describe it. Pipeline 3 is kept as a working graph-filtered retrieval design, not as a proven accuracy gain.

### Latency

The dominant cost is fetching and reading full-text PDFs for the top papers (the `context` stage, about 50–60 s of a ~70 s query on a cold cache). Retrieval is about 10 s on CPU and generation about 1 s. Each pipeline run returns per-stage `timings`.

### Running the Evaluation

```bash
cd backend
python run_benchmarks.py --set evaluation_relational.json --split test --arms p2,off,filtered --retrieval-only --out results.json
python run_benchmarks.py --set evaluation_relational.json --split test --arms p2,filtered --no-bert --out results_graph.json
```

`--retrieval-only` skips generation and the judge and records source recall only. Results are saved after every question; rerunning resumes where it stopped.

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
GEMINI_MODEL=gemini-3.5-flash-lite

# Pipelines 2 & 3
GROQ_API_KEY=your_key
GROQ_MODEL=openai/gpt-oss-120b

# Pipeline 3 (Neo4j — AuraDB's downloaded .env uses these names)
NEO4J_URI=neo4j+s://xxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j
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
python run_benchmarks.py --set evaluation_graph.json --split test --arms p2,off,filtered --out results.json
```

See [Graph Ablation](#graph-ablation) for the flags. Set `RAG_DEVICE=cpu` to force CPU inference.
