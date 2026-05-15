from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import importlib.util
import os
import sys
from pathlib import Path

import requests as _requests

from core.pipeline_1.logic import PipelineLLMOnly
from core.pipeline_2.logic import PipelineRAG
from core.pipeline_3.logic import PipelineGraphRAG

app = FastAPI(
    title="SEC Dataset API",
    description="A simple FastAPI setup to fetch and interact with the PleIAs/SEC dataset.",
    version="1.0.0"
)

# Request model
class QueryRequest(BaseModel):
    query: str

# Initialize Pipeline (Scaling up for full context)
pipeline_baseline = PipelineLLMOnly(top_n=20, max_full_text=20)
pipeline_rag = PipelineRAG(retrieval_top_k=50, rerank_top_n=10, max_full_text=3)
pipeline_graph = PipelineGraphRAG(rerank_top_n=10, max_full_text=3, retriever=pipeline_rag.retriever)

@app.get("/")
async def root():
    return {"message": "Welcome to the SEC Dataset API", "status": "running"}


@app.get("/health")
async def health():
    tg_host = os.environ.get("TG_HOST", "")
    tg_secret = os.environ.get("TG_SECRET", "")
    tg_status = "skipped"
    tg_paper_count = None

    if tg_host and tg_secret:
        try:
            import pyTigerGraph as tg
            conn = tg.TigerGraphConnection(
                host=tg_host, graphname="PaperGraph",
                gsqlSecret=tg_secret,
                restppPort=os.environ.get("TG_PORT", "443"),
                gsPort=os.environ.get("TG_PORT", "443"),
            )
            token = conn.getToken(tg_secret)[0]
            resp = _requests.get(
                f"{tg_host}/restpp/graph/PaperGraph/vertices/Paper",
                params={"count_only": True},
                headers={"Authorization": f"Bearer {token}"},
                timeout=10,
            )
            data = resp.json()
            tg_paper_count = data["results"][0]["count"]
            tg_status = "ok"
        except Exception as e:
            tg_status = f"error: {e}"

    qdrant_status = "skipped"
    try:
        cols = pipeline_rag.retriever.client.get_collections().collections
        qdrant_status = f"ok ({len(cols)} collection(s))"
    except Exception as e:
        qdrant_status = f"error: {e}"

    return {
        "app": "ok",
        "tigergraph": tg_status,
        "tigergraph_paper_count": tg_paper_count,
        "qdrant": qdrant_status,
    }

@app.post("/query/baseline")
async def query_baseline(request: QueryRequest):
    """
    Pipeline 1: LLM-Only Baseline.
    Performs metadata filtering and LLM synthesis.
    """
    if not request.query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    result = pipeline_baseline.run(request.query)
    return result


@app.post("/query/rag")
async def query_rag(request: QueryRequest):
    """
    Pipeline 2: Hybrid RAG.
    Hybrid vector search + cross-encoder rerank + Groq LLM synthesis.
    """
    if not request.query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    result = pipeline_rag.run(request.query)
    return result


@app.post("/query/graph")
async def query_graph(request: QueryRequest):
    """
    Pipeline 3: GraphRAG.
    TigerGraph vector search + topic linking + citation expansion + Groq LLM synthesis.
    """
    if not request.query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    result = pipeline_graph.run(request.query)
    return result