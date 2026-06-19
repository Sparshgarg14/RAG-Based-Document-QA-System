"""
retrieval/vector_store.py

ChromaDB-backed vector store.
Handles embedding, indexing, and similarity search.
"""

import os
from typing import List, Tuple

import chromadb
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from loguru import logger


class VectorStore:
    """
    Wraps ChromaDB with LangChain embeddings.
    Persists to disk so you don't re-embed on every restart.
    """

    def __init__(
        self,
        persist_dir: str = "./data/chroma_db",
        collection_name: str = "rag_documents",
        embedding_model: str = "text-embedding-3-small",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self._store: Chroma | None = None

    def index_documents(self, documents: List[Document]) -> None:
        """Embed and store documents. Replaces existing collection."""
        logger.info(f"Indexing {len(documents)} chunks into ChromaDB...")

        self._store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_dir,
            collection_name=self.collection_name,
        )
        logger.info(f"Indexed successfully → {self.persist_dir}")

    def load(self) -> None:
        """Load an existing persisted store (no re-embedding)."""
        if not os.path.exists(self.persist_dir):
            raise FileNotFoundError(
                f"No persisted store at '{self.persist_dir}'. "
                "Run the ingestion pipeline first."
            )
        self._store = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embeddings,
            collection_name=self.collection_name,
        )
        count = self._store._collection.count()
        logger.info(f"Loaded vector store: {count} chunks")

    def search(self, query: str, top_k: int = 5) -> List[Document]:
        """Return top-k most relevant chunks for a query."""
        self._check_loaded()
        results = self._store.similarity_search(query, k=top_k)
        return results

    def search_with_scores(
        self, query: str, top_k: int = 5
    ) -> List[Tuple[Document, float]]:
        """Return top-k chunks with their cosine similarity scores."""
        self._check_loaded()
        return self._store.similarity_search_with_score(query, k=top_k)

    def _check_loaded(self) -> None:
        if self._store is None:
            raise RuntimeError(
                "Vector store not loaded. Call .load() or .index_documents() first."
            )
