"""
rag_pipeline.py

Orchestrates the full RAG pipeline:
  ingestion → retrieval (with optional query rewrite) → generation

This is the single entry point for the API layer.
"""

import os
from typing import List, Optional

from dotenv import load_dotenv
from loguru import logger

from src.ingestion.document_loader import DocumentLoader
from src.retrieval.vector_store import VectorStore
from src.retrieval.query_rewriter import QueryRewriter
from src.generation.generator import Generator, RAGResponse

load_dotenv()


class RAGPipeline:
    """
    Full RAG pipeline: load → embed → retrieve → generate.

    Two modes:
      1. Build mode: ingest documents and build the vector store.
      2. Query mode: load existing store and answer questions.
    """

    def __init__(
        self,
        persist_dir: str = None,
        embedding_model: str = None,
        llm_model: str = None,
        top_k: int = None,
        chunk_size: int = None,
        chunk_overlap: int = None,
        use_query_rewriter: bool = True,
    ):
        self.persist_dir    = persist_dir    or os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
        self.embedding_model= embedding_model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self.llm_model      = llm_model      or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.top_k          = top_k          or int(os.getenv("TOP_K", 5))
        self.chunk_size     = chunk_size     or int(os.getenv("CHUNK_SIZE", 512))
        self.chunk_overlap  = chunk_overlap  or int(os.getenv("CHUNK_OVERLAP", 64))

        self.loader  = DocumentLoader(self.chunk_size, self.chunk_overlap)
        self.store   = VectorStore(self.persist_dir, embedding_model=self.embedding_model)
        self.rewriter= QueryRewriter(model=self.llm_model) if use_query_rewriter else None
        self.generator = Generator(model=self.llm_model)

    # ------------------------------------------------------------------ #
    #  Build                                                               #
    # ------------------------------------------------------------------ #

    def ingest_directory(self, directory: str) -> int:
        """Load all documents from a directory, embed, and persist."""
        docs = self.loader.load_directory(directory)
        if not docs:
            raise ValueError(f"No supported documents found in '{directory}'")
        self.store.index_documents(docs)
        return len(docs)

    def ingest_urls(self, urls: List[str]) -> int:
        """Ingest a list of web URLs."""
        docs = []
        for url in urls:
            docs.extend(self.loader.load_url(url))
        self.store.index_documents(docs)
        return len(docs)

    # ------------------------------------------------------------------ #
    #  Query                                                               #
    # ------------------------------------------------------------------ #

    def load(self) -> None:
        """Load persisted vector store for querying."""
        self.store.load()

    def ask(self, question: str) -> RAGResponse:
        """
        End-to-end: question → (rewrite) → retrieve → generate → response.
        """
        # Optional query rewrite for better retrieval recall
        search_query = question
        rewritten = ""
        if self.rewriter:
            rewritten = self.rewriter.rewrite(question)
            search_query = rewritten

        # Retrieve relevant chunks
        context_docs = self.store.search(search_query, top_k=self.top_k)

        if not context_docs:
            logger.warning("No relevant documents found for query.")

        # Generate grounded answer
        response = self.generator.generate(
            question=question,
            context_docs=context_docs,
            rewritten_query=rewritten,
        )
        return response
