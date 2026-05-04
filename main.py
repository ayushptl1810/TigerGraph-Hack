from fastapi import FastAPI, HTTPException
import uvicorn

app = FastAPI(
    title="SEC Dataset API",
    description="A simple FastAPI setup to fetch and interact with the PleIAs/SEC dataset.",
    version="1.0.0"
)

# Global variable to hold the dataset (for demonstration)
dataset_cache = None

@app.get("/")
async def root():
    return {"message": "Welcome to the SEC Dataset API", "status": "running"}