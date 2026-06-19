"""
api/app.py

FastAPI REST API exposing the RAG pipeline.

Endpoints:
  POST /ask           - ask a question, get a grounded answer
  POST /ingest/dir    - ingest all docs from a directory
  POST /ingest/urls   - ingest from a list of URLs
  GET  /health        - health check
"""

from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from loguru import logger

from src.rag_pipeline import RAGPipeline


# ------------------------------------------------------------------ #
#  Pydantic schemas                                                    #
# ------------------------------------------------------------------ #

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    use_rewriter: bool = True

class AskResponse(BaseModel):
    question: str
    answer: str
    sources: List[str]
    rewritten_query: str
    num_chunks_used: int

class IngestDirRequest(BaseModel):
    directory: str

class IngestURLsRequest(BaseModel):
    urls: List[str]

class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int


# ------------------------------------------------------------------ #
#  App lifecycle                                                        #
# ------------------------------------------------------------------ #

pipeline: RAGPipeline | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    logger.info("Starting RAG QA API...")
    pipeline = RAGPipeline()
    try:
        pipeline.load()
        logger.info("Vector store loaded — ready to answer questions.")
    except FileNotFoundError:
        logger.warning(
            "No vector store found. Ingest documents via POST /ingest/dir first."
        )
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="RAG QA System",
    description="Production RAG pipeline with RAGAS evaluation metrics.",
    version="1.0.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------------ #
#  Routes                                                              #
# ------------------------------------------------------------------ #

@app.get("/health")
def health():
    return {"status": "ok", "store_loaded": pipeline._store is not None if pipeline else False}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if pipeline is None or pipeline.store._store is None:
        raise HTTPException(
            status_code=503,
            detail="Vector store not loaded. Ingest documents first via POST /ingest/dir.",
        )
    try:
        response = pipeline.ask(request.question)
        return AskResponse(**response.to_dict())
    except Exception as e:
        logger.exception(f"Error during /ask: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/dir", response_model=IngestResponse)
def ingest_directory(request: IngestDirRequest):
    try:
        count = pipeline.ingest_directory(request.directory)
        pipeline.store.load()  # reload so /ask picks it up immediately
        return IngestResponse(status="success", chunks_indexed=count)
    except Exception as e:
        logger.exception(f"Error during ingestion: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/urls", response_model=IngestResponse)
def ingest_urls(request: IngestURLsRequest):
    try:
        count = pipeline.ingest_urls(request.urls)
        pipeline.store.load()
        return IngestResponse(status="success", chunks_indexed=count)
    except Exception as e:
        logger.exception(f"Error during URL ingestion: {e}")
        raise HTTPException(status_code=500, detail=str(e))
