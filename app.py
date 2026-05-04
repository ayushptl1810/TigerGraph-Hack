from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import importlib.util
import sys
from pathlib import Path

# Dynamic import for hyphenated folder name 'pipeline-1'
pipeline_1_path = Path("core/pipeline-1/logic.py")
spec = importlib.util.spec_from_file_location("pipeline_1_logic", pipeline_1_path)
pipeline_1_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline_1_module)
PipelineLLMOnly = pipeline_1_module.PipelineLLMOnly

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

@app.get("/")
async def root():
    return {"message": "Welcome to the SEC Dataset API", "status": "running"}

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